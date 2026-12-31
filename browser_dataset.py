#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["playwright==1.66.1"]
# ///
"""Build and verify the browser-control dataset from DATASET.md.

Commands (browse uses only the standard library):

  ../cookbook/examples/voice-assistant/.venv/bin/python -u browser_dataset.py build --pilot --audio
  uv run browser_dataset.py verify
  python3 browser_dataset.py browse

With --audio, `build` synthesizes TTS, runs the base-model ASR sanity check, measures the
2048-token budget, and writes examples under data/pilot or data/scale.
Use verify --scale for scale builds. Plain verify selects the pilot.
`verify` drives browser_controller.Browser on a fresh offline fixture for every episode,
asserts byte-equal DOM snapshots, and writes the final manifest, smoke/overfit
batches, and audit report.

Options:
  --pilot       Generate pilot data (default: False, generates at scale)
  --audio       Synthesize TTS audio (default: False, skip audio generation)
"""

import argparse
import hashlib
import itertools
import json
import os
import re
import string
import subprocess
import tempfile
from pathlib import Path

from browser_actions import CLICK_PREFIX, GOBACK, GRAMMAR_VERSION, click

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "pilot"
SCALE_DATA = ROOT / "data" / "scale"
AUDIO = DATA / "audio"
ALL_EXAMPLES = DATA / "all_examples.jsonl"
EXAMPLE_GROUPS = DATA / "example_groups.jsonl"
QUARANTINED_EXAMPLES = DATA / "quarantined_examples.jsonl"
AUDIT_SAMPLE = DATA / "asr_audit_sample.jsonl"
MANIFEST_EXAMPLE_SET = DATA / "manifest_example_set.jsonl"
SMOKE_EXAMPLE_SET = DATA / "smoke_example_set.jsonl"
OVERFIT_EXAMPLE_SET = DATA / "overfit_example_set.jsonl"
VERIFY_REPORT = DATA / "verify_report.json"

SCHEMA_VERSION = "pilot-1"
PROMPT_VERSION = "pilot-2"
GENERATOR_SEED = 20261230
SYSTEM_PROMPT = (
    f"Follow the spoken command. Reply only with {CLICK_PREFIX}ID or {GOBACK}. Replace ID with the product ID."
)
ASR_PROMPT = "Perform ASR."
ASR_MODEL = "LiquidAI/LFM2.5-Audio-1.5B"
ASR_REV = "95d7e5a0ca706151aa7b7989275a902007a04cbe"
TOKEN_BUDGET = 2048
MAX_NEW_TOKENS = 16

ORDINALS = ("first", "second", "third")
VOICES = {
    "train": ("Samantha", "Tessa"),
    "val": ("Daniel",),
    "test": ("Moira",),
}
SCALE_VOICES = {
    "train": ("Albert", "Ellen", "Mike"),
    "val": ("Patricia",),
    "test": ("Quinn",),
}
# template_id -> (split, heading, names). Label sets are disjoint across splits.
TEMPLATES = {
    "T1": ("train", "Products", ("Laptop", "Phone")),
    "T2": ("train", "Catalog", ("Tablet", "Camera", "Speaker")),
    "T3": ("val", "Items", ("Mug", "Lamp")),
    "T4": ("test", "Store", ("Bottle", "Keyboard", "Monitor")),
}
# Scale templates: fresh templates, speakers, and phrasings for scaled-up training.
SCALE_TEMPLATES = {
    "S1": ("train", "Electronics", ("Headphones", "Mouse", "Keyboard")),
    "S2": ("train", "Furniture", ("Chair", "Desk", "Lamp", "Shelf")),
    "S3": ("val", "Books", ("Novel", "Textbook", "Magazine")),
    "S4": ("test", "Clothing", ("Shirt", "Pants", "Jacket", "Shoes", "Hat")),
}
FIELDS = (
    "schema_version", "prompt_version", "grammar_version", "generator_seed",
    "example_id", "group_id", "trajectory_id", "turn_index",
    "template_id", "phrasing_id", "split",
    "state", "snapshot", "elements", "expected_next_state",
    "audio_ref", "audio_hash", "audio_duration", "speaker_id", "transcript", "asr_check",
    "action", "target_id", "command_type", "contrast_edge", "verified",
    "expected_relation", "subset", "input_positions",
)


def norm(text):
    return re.sub(r"\s+", " ", text.lower().translate(
        str.maketrans("", "", string.punctuation))).strip()


def critical_words(command_type, **kwargs):
    if command_type == "ordinal_click":
        return (kwargs["ordinal"],)
    if command_type == "named_click":
        return tuple(kwargs["name"].lower().split())
    if command_type == "goback":
        return ("go", "back")
    raise ValueError(command_type)


def phrasing(command_type, **kwargs):
    if command_type == "ordinal_click":
        return f"Click the {kwargs['ordinal']} product.", f"ordinal_{kwargs['ordinal']}"
    if command_type == "named_click":
        return f"Click {kwargs['name']}.", f"named_{kwargs['name']}"
    if command_type == "goback":
        return "Go back.", "goback"
    raise ValueError(command_type)


def voice_for(split, transcript, pilot=True):
    voices = SCALE_VOICES[split] if not pilot else VOICES[split]
    digest = hashlib.sha256(("pilot-1:" + transcript).encode()).digest()
    return voices[int.from_bytes(digest[:4], "big") % len(voices)]


def list_snapshot(heading, items):
    return "\n".join([heading] + [f"[{key}] button {name}" for key, name in items])


def detail_snapshot(name):
    return f"{name} details"


def elements_from_items(items):
    return {
        str(key): {"label": name, "position": pos}
        for pos, (key, name) in enumerate(items, 1)
    }


def canonical_snapshot(snapshot):
    """Order- and ID-invariant visible structure of a list snapshot."""
    lines = snapshot.splitlines()
    return lines[0] + "\n" + "\n".join(sorted(
        "button " + line.split("] button ", 1)[1] for line in lines[1:]
    ))


def read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def cookbook_row(record, directory):
    """Adapt one browser turn to the cookbook's raw chat columns on demand."""
    def message(role, text, audio_chat=False):
        item = {"modality": "text", "text": text}
        if audio_chat:
            item["audio"] = None
        return {"role": role, "content": [item]}

    context = record["snapshot"] + "\n"
    action = record["action"]
    row = {
        "id": record["example_id"], "split": record["split"],
        "text_chat": [message("user", context + record["transcript"]),
                      message("assistant", action)],
        "audio_chat": None,
    }
    if record["audio_ref"]:
        user = message("user", context, True)
        user["content"].append({"modality": "audio", "text": None,
                                "audio": (directory / record["audio_ref"]).read_bytes()})
        row["audio_chat"] = [user, message("assistant", action, True)]
    return row


def browse(source):
    """Embed the JSONL for file:// browsing, keeping WAV files external."""
    if source.suffix != ".jsonl" or not source.is_file():
        raise ValueError(f"Expected an existing JSONL file: {source}")
    rows = read_jsonl(source)
    payload = json.dumps(rows, ensure_ascii=False).replace("<", r"\u003c")
    template = ROOT / "dataset_viewer.html"
    output = source.with_suffix(".html")
    output.write_text(template.read_text().replace("/*ROWS*/null", payload))
    print(output.resolve().as_uri())


def encode_pilot(proc, audio, snapshot):
    """Frozen pilot turn layout: system, user = snapshot then audio, assistant."""
    from liquid_audio.processor import ChatState

    chat = ChatState(proc)
    chat.new_turn("system")
    chat.add_text(SYSTEM_PROMPT)
    chat.end_turn()
    chat.new_turn("user")
    chat.add_text(snapshot + "\n")
    chat.add_audio(*audio)
    chat.end_turn()
    chat.new_turn("assistant")
    return chat


def build_specs(pilot=True):
    """Generate episodes (sequential turns) and their declared contrast groups."""
    episodes = []
    groups = []

    def add_group(group_id, split, edge, relation, description, factors):
        groups.append({
            "group_id": group_id, "split": split, "contrast_edge": edge,
            "expected_relation": relation, "description": description,
            "factors": factors, "example_ids": [],
        })

    def add_turn(episode_key, fixture_key, items, group_id, trajectory_id, turn_index,
                 state, snapshot, expected_next_state, command_type, edge, relation,
                 template_id, split, **speech):
        transcript, phrasing_id = phrasing(command_type, **speech)
        speaker = voice_for(split, transcript, pilot=pilot)
        action = GOBACK if command_type == "goback" else click(speech["target_id"])
        return {
            "episode_key": episode_key,
            "fixture_key": fixture_key,
            "group_id": group_id,
            "trajectory_id": trajectory_id,
            "turn_index": turn_index,
            "template_id": template_id,
            "split": split,
            "state": state,
            "snapshot": snapshot,
            "elements": elements_from_items(items) if state == "list" else {},
            "expected_next_state": expected_next_state,
            "command_type": command_type,
            "contrast_edge": edge,
            "expected_relation": relation,
            "phrasing_id": phrasing_id,
            "speaker_id": speaker,
            "transcript": transcript,
            "critical_words": list(critical_words(command_type, **speech)),
            "action": action,
            "target_id": speech.get("target_id"),
        }

    record_no = 0
    templates = SCALE_TEMPLATES if not pilot else TEMPLATES
    for template_id, (split, heading, names) in templates.items():
        n = len(names)
        id_perms = list(itertools.permutations(range(1, n + 1)))
        orders = list(itertools.permutations(names))
        identity = tuple(range(1, n + 1))
        # Fixed non-positional ID->name map for one-factor contrast groups.
        fixed = {name: (i + 1) % n + 1 for i, name in enumerate(names)}

        # Trajectory edge: click -> goback -> click, every order x ID permutation.
        for oi, order in enumerate(orders):
            for pi, id_perm in enumerate(id_perms):
                items = tuple(zip(id_perm, order))
                fixture_key = (heading, items)
                episode_key = f"{template_id}:traj:o{oi}:p{pi}"
                group_id = f"{split}:{template_id}:traj:o{oi}:p{pi}"
                add_group(
                    group_id, split, "trajectory", "trajectory_valid",
                    "click to detail, goback restores exact start list, then click another product",
                    {"held_fixed": ["snapshot order"], "varied": ["turn", "state"]},
                )
                first_list = list_snapshot(heading, items)
                second_id, second_name = items[1]
                first_id, first_name = items[0]
                detail = detail_snapshot(second_name)
                turns = [
                    add_turn(episode_key, fixture_key, items, group_id, group_id, 1,
                             "list", first_list, detail, "ordinal_click", "trajectory",
                             "trajectory_valid", template_id, split,
                             ordinal="second", target_id=second_id),
                    add_turn(episode_key, fixture_key, items, group_id, group_id, 2,
                             "detail", detail, first_list, "goback", "trajectory",
                             "trajectory_valid", template_id, split),
                    add_turn(episode_key, fixture_key, items, group_id, group_id, 3,
                             "list", first_list, detail_snapshot(first_name),
                             "named_click", "trajectory", "trajectory_valid",
                             template_id, split, name=first_name, target_id=first_id),
                ]
                for turn in turns:
                    record_no += 1
                    turn["example_id"] = f"ex{record_no:04d}"
                    groups[-1]["example_ids"].append(turn["example_id"])
                episodes.append({
                    "episode_key": episode_key, "fixture_key": fixture_key,
                    "split": split, "template_id": template_id, "turns": turns,
                })

        # Re-ID edge: same audio and order, permute temporary IDs -> target ID changes.
        for speech in (("ordinal_click", {"ordinal": "first"}),
                       ("named_click", {"name": names[0]})):
            command_type, speech_args = speech
            transcript, _ = phrasing(command_type, **speech_args)
            group_id = f"{split}:{template_id}:reid:{speech_args.get('ordinal') or speech_args['name']}"
            add_group(
                group_id, split, "reid", "target_changes",
                "same audio and order; permute temporary IDs",
                {"held_fixed": ["audio", "order"], "varied": ["IDs"]},
            )
            for pi, id_perm in enumerate(id_perms):
                items = tuple(zip(id_perm, names))
                fixture_key = (heading, items)
                episode_key = f"{template_id}:reid:{group_id}:p{pi}"
                target_id = id_perm[0] if command_type == "ordinal_click" else id_perm[names.index(speech_args["name"])]
                turn = add_turn(
                    episode_key, fixture_key, items, group_id, None, 1,
                    "list", list_snapshot(heading, items),
                    detail_snapshot(dict(items)[target_id]),
                    command_type, "reid", "target_changes", template_id, split,
                    **speech_args, target_id=target_id,
                )
                record_no += 1
                turn["example_id"] = f"ex{record_no:04d}"
                groups[-1]["example_ids"].append(turn["example_id"])
                episodes.append({
                    "episode_key": episode_key, "fixture_key": fixture_key,
                    "split": split, "template_id": template_id, "turns": [turn],
                })

        # Reorder edge (ordinal): same audio and IDs, swap positions -> ordinal target follows position.
        for ordinal in ORDINALS[:2]:
            group_id = f"{split}:{template_id}:reorder:ordinal_{ordinal}"
            add_group(
                group_id, split, "reorder", "order_sensitive",
                "same ordinal audio and IDs; target follows the item now at that ordinal position",
                {"held_fixed": ["audio", "IDs"], "varied": ["order"]},
            )
            for oi, order in enumerate(orders):
                items = tuple((fixed[name], name) for name in order)
                fixture_key = (heading, items)
                episode_key = f"{template_id}:reorder:{group_id}:o{oi}"
                target_id = fixed[order[ORDINALS.index(ordinal)]]
                turn = add_turn(
                    episode_key, fixture_key, items, group_id, None, 1,
                    "list", list_snapshot(heading, items),
                    detail_snapshot(dict(items)[target_id]),
                    "ordinal_click", "reorder", "order_sensitive", template_id, split,
                    ordinal=ordinal, target_id=target_id,
                )
                record_no += 1
                turn["example_id"] = f"ex{record_no:04d}"
                groups[-1]["example_ids"].append(turn["example_id"])
                episodes.append({
                    "episode_key": episode_key, "fixture_key": fixture_key,
                    "split": split, "template_id": template_id, "turns": [turn],
                })

        # Reorder edge (named): same audio and IDs, swap positions -> target ID invariant.
        named_name = names[0]
        group_id = f"{split}:{template_id}:reorder:named_{named_name}"
        add_group(
            group_id, split, "reorder", "target_invariant",
            "same named audio and IDs; swap item positions",
            {"held_fixed": ["audio", "IDs"], "varied": ["order"]},
        )
        for oi, order in enumerate(orders):
            items = tuple((fixed[name], name) for name in order)
            fixture_key = (heading, items)
            episode_key = f"{template_id}:reorder:{group_id}:o{oi}"
            turn = add_turn(
                episode_key, fixture_key, items, group_id, None, 1,
                "list", list_snapshot(heading, items),
                detail_snapshot(named_name),
                "named_click", "reorder", "target_invariant", template_id, split,
                name=named_name, target_id=fixed[named_name],
            )
            record_no += 1
            turn["example_id"] = f"ex{record_no:04d}"
            groups[-1]["example_ids"].append(turn["example_id"])
            episodes.append({
                "episode_key": episode_key, "fixture_key": fixture_key,
                "split": split, "template_id": template_id, "turns": [turn],
            })

        # Swap speech edge: one snapshot, ordinal series and named series separately.
        items = tuple((fixed[name], name) for name in names)
        fixture_key = (heading, items)
        snapshot = list_snapshot(heading, items)
        for series, command_type, variants_list in (
            ("ordinals", "ordinal_click", [
                {"ordinal": ordinal, "target_id": fixed[names[i]]}
                for i, ordinal in enumerate(ORDINALS[:n])
            ]),
            ("names", "named_click", [
                {"name": name, "target_id": fixed[name]}
                for i, name in enumerate(names)
            ]),
        ):
            group_id = f"{split}:{template_id}:swap_speech:{series}"
            add_group(
                group_id, split, "swap_speech", "target_changes",
                f"same snapshot; swap spoken {series}",
                {"held_fixed": ["snapshot"], "varied": ["speech"]},
            )
            for vi, speech_args in enumerate(variants_list):
                episode_key = f"{template_id}:swap:{group_id}:v{vi}"
                target_id = speech_args["target_id"]
                turn = add_turn(
                    episode_key, fixture_key, items, group_id, None, 1,
                    "list", snapshot, detail_snapshot(dict(items)[target_id]),
                    command_type, "swap_speech", "target_changes", template_id, split,
                    **speech_args,
                )
                record_no += 1
                turn["example_id"] = f"ex{record_no:04d}"
                groups[-1]["example_ids"].append(turn["example_id"])
                episodes.append({
                    "episode_key": episode_key, "fixture_key": fixture_key,
                    "split": split, "template_id": template_id, "turns": [turn],
                })

    return episodes, groups


def intended_target_id(record):
    """Deterministic label from the visible snapshot and the spoken transcript."""
    if record["command_type"] == "goback":
        assert record["state"] == "detail"
        return None
    elements = record["elements"]
    if record["command_type"] == "ordinal_click":
        ordinal = record["phrasing_id"].split("_")[1]
        index = ORDINALS.index(ordinal)
        return next(k for k, v in sorted(elements.items(), key=lambda kv: kv[1]["position"])
                    if v["position"] == index + 1)
    name = record["phrasing_id"].split("_", 1)[1]
    matches = [k for k, v in elements.items() if v["label"] == name]
    assert len(matches) == 1, (record["example_id"], name)
    return matches[0]


def validate_groups(records, groups):
    """Reject any group whose generated labels violate its declared relation."""
    by_id = {r["example_id"]: r for r in records}
    for group in groups:
        members = [by_id[eid] for eid in group["example_ids"]]
        assert len(members) == len(group["example_ids"]), group["group_id"]
        for r in members:
            expected = intended_target_id(r)
            assert r["action"] == (GOBACK if expected is None else click(expected)), r["example_id"]
            assert r["target_id"] == (None if expected is None else int(expected)), r["example_id"]
        relation = group["expected_relation"]
        if relation == "target_changes":
            assert len({r["action"] for r in members}) > 1, group["group_id"]
        elif relation == "target_invariant":
            assert len({r["action"] for r in members}) == 1, group["group_id"]
            assert len({r["snapshot"] for r in members}) > 1, group["group_id"]
        elif relation == "order_sensitive":
            assert len({r["action"] for r in members}) > 1, group["group_id"]
            for r in members:
                ordinal = r["phrasing_id"].split("_")[1]
                index = ORDINALS.index(ordinal)
                visible = sorted(r["elements"].items(), key=lambda kv: kv[1]["position"])
                assert r["action"] == click(visible[index][0]), r["example_id"]
        elif relation == "trajectory_valid":
            assert len(members) == 3, group["group_id"]
            t1, t2, t3 = members
            assert t1["state"] == "list" and t2["state"] == "detail" and t3["state"] == "list"
            assert t1["action"].startswith(CLICK_PREFIX) and t2["action"] == GOBACK
            assert t3["action"].startswith(CLICK_PREFIX) and t1["action"] != t3["action"]
            assert t2["snapshot"] == t1["expected_next_state"]
            assert t3["snapshot"] == t1["snapshot"]
            assert t2["expected_next_state"] == t1["snapshot"]
        else:
            raise ValueError(relation)
        factors = group["factors"]
        if group["contrast_edge"] in ("reid", "reorder"):
            assert len({(r["speaker_id"], r["transcript"]) for r in members}) == 1, group["group_id"]
            assert len({r.get("audio_hash") for r in members}) == 1, group["group_id"]
        if group["contrast_edge"] == "reid":
            assert len({tuple(line.split("] button ", 1)[1]
                              for line in r["snapshot"].splitlines()[1:]) for r in members}) == 1
            assert len({r["action"] for r in members}) > 1
        if group["contrast_edge"] == "reorder":
            id_maps = {tuple(sorted((int(k), v["label"]) for k, v in r["elements"].items()))
                       for r in members}
            assert len(id_maps) == 1, group["group_id"]
            assert len({r["snapshot"] for r in members}) > 1, group["group_id"]
        if group["contrast_edge"] == "swap_speech":
            assert len({r["snapshot"] for r in members}) == 1, group["group_id"]
        assert factors["held_fixed"] and factors["varied"]


def cmd_build(pilot=False, audio=False):
    """Build and verify specs; synthesize audio and run ASR only when --audio is set."""
    directory = DATA if pilot else SCALE_DATA
    episodes, groups = build_specs(pilot=pilot)
    records = [turn for episode in episodes for turn in episode["turns"]]
    validate_groups(records, groups)
    print(f"Specs: {len(records)} turns in {len(groups)} groups, {len(episodes)} episodes", flush=True)

    recordings = sorted({(r["speaker_id"], r["transcript"]) for r in records})
    print(f"Unique recordings to synthesize: {len(recordings)}", flush=True)

    if audio:
        os.environ["HF_HUB_OFFLINE"] = "1"
        import soundfile as sf
        import torch
        from liquid_audio import LFM2AudioProcessor
        from liquid_audio.processor import ChatState, mel2emb_len
        from browser_probe import encode, load_model, MODEL, REV

        assert MODEL == ASR_MODEL and REV == ASR_REV
        (directory / AUDIO.name).mkdir(parents=True, exist_ok=True)

        # Synthesize once per (voice, transcript), store canonical PCM float32 WAV.
        audio_meta = {}
        with tempfile.TemporaryDirectory() as tmp:
            for voice, transcript in recordings:
                path = Path(tmp) / "clip.aiff"
                subprocess.run(["say", "-v", voice, "-o", str(path), transcript],
                               check=True, timeout=30)
                wave, rate = sf.read(path, dtype="float32")
                if wave.ndim != 1 or not wave.size or not wave.any():
                    raise ValueError(f"Bad TTS output for {voice}: {transcript!r}")
                audio_hash = hashlib.sha256(wave.astype("<f4").tobytes()).hexdigest()
                out = directory / AUDIO.name / f"{audio_hash}.wav"
                if not out.exists():
                    sf.write(out, wave, rate, subtype="FLOAT")
                audio_meta[(voice, transcript)] = {
                    "wave": torch.from_numpy(wave)[None],
                    "rate": rate,
                    "audio_ref": f"audio/{audio_hash}.wav",
                    "audio_hash": audio_hash,
                    "audio_duration": round(len(wave) / rate, 6),
                }
        print("Synthesized all recordings", flush=True)

        proc = LFM2AudioProcessor.from_pretrained(MODEL, revision=REV, device="cpu").eval()
        model = load_model("mps")
        critical_by_transcript = {r["transcript"]: tuple(r["critical_words"]) for r in records}

        @torch.inference_mode()
        def transcribe(wave, rate):
            chat = encode(proc, (wave, rate))
            inputs = {k: v.to("mps") for k, v in chat.items()}
            ids = []
            for token in model.generate_sequential(**inputs, max_new_tokens=MAX_NEW_TOKENS,
                                                   text_top_k=1):
                if token.numel() != 1:
                    return "<audio output>"
                ids.append(token.item())
            return proc.text.decode(ids, skip_special_tokens=True).strip()

        quarantine = []
        audit = []
        for voice, transcript in recordings:
            meta = audio_meta[(voice, transcript)]
            raw = transcribe(meta["wave"], meta["rate"])
            tokens = norm(raw).split()
            words = list(critical_by_transcript[transcript])
            ok = any(tokens[i:i + len(words)] == words for i in range(len(tokens) - len(words) + 1))
            entry = {
                "speaker_id": voice, "transcript": transcript,
                "audio_hash": meta["audio_hash"], "asr_raw": raw,
                "critical_words": list(words), "passed": ok,
            }
            audit.append(entry)
            if not ok:
                quarantine.append(entry)
        write_jsonl(directory / QUARANTINED_EXAMPLES.name, quarantine)
        write_jsonl(directory / AUDIT_SAMPLE.name, audit[:12] + [q for q in quarantine if q not in audit[:12]])
        quarantine_rate = len(quarantine) / len(recordings)
        print(f"ASR sanity: {len(recordings) - len(quarantine)}/{len(recordings)} passed "
              f"(quarantine rate {quarantine_rate:.1%})", flush=True)
        for q in quarantine:
            print("  QUARANTINED_EXAMPLES", q["speaker_id"], repr(q["transcript"]), "->", repr(q["asr_raw"]))

        asr_checks = {
            (e["speaker_id"], e["transcript"]): {
                "prompt": ASR_PROMPT, "model_revision": ASR_REV,
                "raw": e["asr_raw"], "critical_words": e["critical_words"],
                "passed": e["passed"],
            }
            for e in audit
        }
        bad = {(e["speaker_id"], e["transcript"]) for e in quarantine}
        records = [r for r in records if (r["speaker_id"], r["transcript"]) not in bad]

        # Drop any group that lost contrast members so every declared edge stays intact.
        kept_ids = {r["example_id"] for r in records}
        groups = [g for g in groups if all(eid in kept_ids for eid in g["example_ids"])]
        valid_groups = {g["group_id"] for g in groups}
        records = [r for r in records if r["group_id"] in valid_groups]
        kept_ids = {r["example_id"] for r in records}
        groups = [{**g, "example_ids": [eid for eid in g["example_ids"] if eid in kept_ids]}
                  for g in groups]

        # Token budget and exact input preservation on actual encoded tensors.
        for idx, r in enumerate(records):
            meta = audio_meta[(r["speaker_id"], r["transcript"])]
            r.update({k: meta[k] for k in ("audio_ref", "audio_hash", "audio_duration")})
            r["asr_check"] = asr_checks[(r["speaker_id"], r["transcript"])]
            r["subset"] = "pilot" if pilot else "scale"
            r["verified"] = False
            r["schema_version"] = SCHEMA_VERSION
            r["prompt_version"] = PROMPT_VERSION
            r["grammar_version"] = GRAMMAR_VERSION
            r["generator_seed"] = GENERATOR_SEED
            chat = encode_pilot(proc, (meta["wave"], meta["rate"]), r["snapshot"])
            decoded = proc.text.decode(chat["text"][0].tolist())
            assert SYSTEM_PROMPT in decoded and r["snapshot"] in decoded, r["example_id"]
            input_positions = int(chat["text"].shape[1]) + sum(
                int(mel2emb_len(int(length))) for length in chat["audio_in_lens"].tolist()
            )
            assert input_positions + MAX_NEW_TOKENS <= TOKEN_BUDGET, r["example_id"]
            r["input_positions"] = input_positions
            tokens = proc.text.encode(r["action"], add_special_tokens=False)
            assert 0 < len(tokens) <= MAX_NEW_TOKENS and proc.text.decode(tokens) == r["action"], r["action"]
            if idx % 100 == 0:
                print(f"  budget checked {idx}/{len(records)}", flush=True)
    else:
        # No audio synthesis: write prepared specs with placeholder audio fields.
        for r in records:
            r["audio_ref"] = ""
            r["audio_hash"] = ""
            r["audio_duration"] = 0.0
            r["asr_check"] = {"prompt": ASR_PROMPT, "model_revision": ASR_REV,
                              "raw": "<skipped>", "critical_words": [], "passed": True}
            r["subset"] = "pilot" if pilot else "scale"
            r["verified"] = False
            r["schema_version"] = SCHEMA_VERSION
            r["prompt_version"] = PROMPT_VERSION
            r["grammar_version"] = GRAMMAR_VERSION
            r["generator_seed"] = GENERATOR_SEED
            r["input_positions"] = 0
        print("Skipped audio synthesis (--audio not set)", flush=True)

    validate_groups(records, groups)
    write_jsonl(directory / ALL_EXAMPLES.name, [{k: r.get(k) for k in FIELDS} | {"episode_key": r["episode_key"],
                                                "fixture_key": r["fixture_key"]}
                           for r in records])
    write_jsonl(directory / EXAMPLE_GROUPS.name, groups)
    print("Prepared", len(records), "turns;", len(groups), "groups", flush=True)

def cmd_verify(directory=DATA):
    """Verify every prepared turn against a freshly reset fixture in real Chrome."""
    from playwright.sync_api import sync_playwright
    from browser_controller import Browser, Fixture, install

    prepared = read_jsonl(directory / ALL_EXAMPLES.name)
    groups = read_jsonl(directory / EXAMPLE_GROUPS.name)
    by_episode = {}
    for record in prepared:
        by_episode.setdefault(record["episode_key"], []).append(record)
    for episode in by_episode.values():
        episode.sort(key=lambda r: r["turn_index"])

    with sync_playwright() as playwright:
        chrome = playwright.chromium.launch(channel="chrome", headless=True)
        try:
            context = chrome.new_context(offline=True)
            page = context.new_page()
            page.set_default_timeout(3000)
            installed = None
            for episode_key, turns in by_episode.items():
                heading, items = turns[0]["fixture_key"]
                fixture = Fixture(heading=heading, items=tuple((int(k), v["label"])
                                  for k, v in turns[0]["elements"].items()))
                if installed != fixture:
                    install(page, fixture)
                    installed = fixture
                browser = Browser(page)
                browser.reset()
                for turn in turns:
                    snapshot = browser.capture()
                    assert snapshot.description == turn["snapshot"], (episode_key, turn["turn_index"])
                    assert bool(snapshot.targets) == (turn["state"] == "list")
                    elements = {
                        str(key): {"label": loc.inner_text(), "position": pos}
                        for pos, (key, loc) in enumerate(snapshot.targets.items(), 1)
                    }
                    assert elements == turn["elements"], (episode_key, turn["turn_index"])
                    updated = browser.execute(snapshot, turn["action"])
                    assert updated.description == turn["expected_next_state"], (episode_key, turn["turn_index"])
                    turn["elements"] = elements
                    turn["verified"] = True
        finally:
            chrome.close()

    records = [{k: r[k] for k in FIELDS} for r in prepared]
    assert all(r["verified"] for r in records)
    validate_groups(records, groups)
    write_jsonl(directory / MANIFEST_EXAMPLE_SET.name, records)

    # Engineering smoke test (one trajectory per template) and Phase 4 overfit batch.
    traj_by_id = {}
    for record in records:
        if record["trajectory_id"]:
            traj_by_id.setdefault(record["trajectory_id"], []).append(record)
    first_traj = {}
    for traj_id, turns in traj_by_id.items():
        if traj_id.endswith(":o0:p0"):
            first_traj.setdefault(turns[0]["template_id"], traj_id)
    smoke = [
        {**record, "example_id": "smoke:" + record["example_id"], "subset": "smoke"}
        for traj_id in first_traj.values() for record in traj_by_id[traj_id]
    ]
    overfit_ids = [traj_id for traj_id in traj_by_id
                   if traj_id.startswith("train:T1:traj:o0:p")][:2]
    overfit = [
        {**record, "example_id": "overfit:" + record["example_id"], "subset": "overfit"}
        for traj_id in overfit_ids for record in traj_by_id[traj_id]
    ]
    write_jsonl(directory / SMOKE_EXAMPLE_SET.name, smoke)
    if directory == DATA:
        write_jsonl(directory / OVERFIT_EXAMPLE_SET.name, overfit)
    report = audit_report(records, groups, directory)
    (directory / VERIFY_REPORT.name).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "turns": len(records), "groups": len(groups),
        "smoke": len(smoke), "overfit": len(overfit),
        "quarantine_rate": report["asr_sanity"]["quarantine_rate"],
    }, indent=2))


def audit_report(records, groups, directory=DATA):
    """Uniqueness, split, coverage, budget and trivial-baseline audits."""
    splits = ("train", "val", "test")
    by_split = {}
    for s in splits:
        by_split[s] = [r for r in records if r["split"] == s]

    def baseline_acc(predict, rows):
        correct = sum(predict(r) == r["action"] for r in rows)
        return {"correct": correct, "total": len(rows),
                "accuracy": round(correct / len(rows), 4) if rows else None}

    def first_id(r):
        if r["state"] == "detail":
            return GOBACK
        key = next(k for k, v in r["elements"].items() if v["position"] == 1)
        return click(key)

    baselines = {}
    for s in splits:
        baselines[s] = {
            "always_first": baseline_acc(first_id, by_split[s]),
            "always_ID_1": baseline_acc(lambda r: click(1), by_split[s]),
            "always_goback": baseline_acc(lambda r: GOBACK, by_split[s]),
        }

    # Cross-split disjointness.
    for field in ("template_id", "speaker_id", "audio_hash"):
        sets = {}
        for s in splits:
            sets[s] = {r[field] for r in by_split[s]}
        for a, b in itertools.combinations(splits, 2):
            assert not (sets[a] & sets[b]), (field, a, b, sets[a] & sets[b])
    canon = {}
    for s in splits:
        canon[s] = {canonical_snapshot(r["snapshot"]) for r in by_split[s]}
    for a, b in itertools.combinations(splits, 2):
        assert not (canon[a] & canon[b]), ("canonical snapshot", a, b)

    # No contradictory labels for identical (snapshot, canonical transcript) or (snapshot, audio_hash).
    for key_fields in (("snapshot", "transcript"), ("snapshot", "audio_hash")):
        seen = {}
        for r in records:
            key = tuple(norm(r[f]) if f == "transcript" else r[f] for f in key_fields)
            assert seen.setdefault(key, r["action"]) == r["action"], (key_fields, key)

    # Full order x ID coverage per template; phrasing and command-type coverage per split.
    coverage = {}
    for template_id, (split, heading, names) in (SCALE_TEMPLATES if directory == SCALE_DATA else TEMPLATES).items():
        rows = [r for r in by_split[split] if r["template_id"] == template_id and r["state"] == "list"]
        n = len(names)
        variants = set()
        for r in rows:
            t1 = tuple(v["label"] for v in sorted(r["elements"].values(), key=lambda e: e["position"]))
            t2 = tuple(int(k) for k, v in sorted(r["elements"].items(), key=lambda kv: kv[1]["position"]))
            variants.add((t1, t2))
        expected = set(itertools.product(itertools.permutations(names), itertools.permutations(range(1, n + 1))))
        assert variants == expected, (template_id, len(variants), len(expected))
        coverage[template_id] = len(variants)
    for s in splits:
        assert {r["command_type"] for r in by_split[s]} == {"ordinal_click", "named_click", "goback"}
        assert len({r["template_id"] for r in by_split[s]}) >= (2 if s == "train" else 1)

    quarantine = read_jsonl(directory / QUARANTINED_EXAMPLES.name)
    total_recordings = len(quarantine) + len({(r["speaker_id"], r["transcript"]) for r in records})
    budget = {}
    for s in splits:
        budget[s] = {
            "min": min(r["input_positions"] for r in by_split[s]),
            "max": max(r["input_positions"] for r in by_split[s]),
            "max_plus_decode": max(r["input_positions"] for r in by_split[s]) + MAX_NEW_TOKENS,
            "limit": TOKEN_BUDGET,
        }
    return {
        "asr_sanity": {
            "retained_recordings": total_recordings - len(quarantine),
            "quarantined": len(quarantine),
            "quarantine_rate": round(len(quarantine) / total_recordings, 4) if total_recordings else None,
            "audit_sample": str((directory / AUDIT_SAMPLE.name).relative_to(ROOT)),
        },
        "turns": {s: len(by_split[s]) for s in splits},
        "command_types": {s: {c: sum(r["command_type"] == c for r in by_split[s])
                              for c in ("ordinal_click", "named_click", "goback")} for s in splits},
        "contrast_edges": {s: {e: sum(r["contrast_edge"] == e for r in by_split[s])
                               for e in ("trajectory", "reid", "reorder", "swap_speech")} for s in splits},
        "order_id_coverage": coverage,
        "token_budget": budget,
        "trivial_baselines": baselines,
        "splits_disjoint": {
            "template_id": True, "speaker_id": True, "audio_hash": True,
            "canonical_snapshot_text": True, "phrasing_policy": "balanced coverage",
        },
        "verified": sum(r["verified"] for r in records),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("build", "verify", "browse"))
    parser.add_argument("--pilot", action="store_true", default=False,
                        help="Generate pilot data (default: False, generates at scale)")
    parser.add_argument("--audio", action="store_true", default=False,
                        help="Synthesize TTS audio (default: False, skip audio generation)")
    parser.add_argument("--scale", action="store_true", help="Verify the scale dataset (verify only)")
    parser.add_argument("--source", type=Path, default=ALL_EXAMPLES,
                        help="JSONL file for browse (defaults to all_examples.jsonl)")
    args = parser.parse_args()
    if args.scale and (args.step != "verify" or args.pilot):
        parser.error("--scale is for verify only, without --pilot")
    if args.step == "browse":
        browse(args.source)
    elif args.step == "build":
        cmd_build(pilot=args.pilot, audio=args.audio)
    else:
        cmd_verify(SCALE_DATA if args.scale else DATA)


if __name__ == "__main__":
    main()

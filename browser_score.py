"""Offline pilot-2 scorer for complete train and validation predictions."""
import argparse
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from browser_actions import GOBACK, GRAMMAR_VERSION, click
from browser_dataset import MANIFEST_EXAMPLE_SET

SPLITS = ("train", "val")


def records(path):
    with path.open() as source:
        for line in source:
            yield json.loads(line)


def development():
    rows = {}
    for row in records(MANIFEST_EXAMPLE_SET):
        if row["split"] not in SPLITS:
            continue
        key = row["example_id"]
        if key in rows or not row["verified"] or row["grammar_version"] != GRAMMAR_VERSION:
            raise ValueError(f"Invalid pilot record {key}")
        rows[key] = row
    return rows


def predictions(path, rows):
    result = {}
    for item in records(path):
        key, raw = item["example_id"], item["prediction"]
        if key not in rows or key in result or not isinstance(raw, str):
            raise ValueError(f"Unexpected, duplicate or malformed prediction {key}")
        result[key] = raw
    if result.keys() != rows.keys():
        raise ValueError(f"Missing {len(rows.keys() - result.keys())} predictions")
    return result


def first(row):
    if row["state"] == "detail":
        return GOBACK
    target = next(k for k, v in row["elements"].items() if v["position"] == 1)
    return click(target)


def metric(values):
    values = list(values)
    count = sum(values)
    return dict(count=count, total=len(values), rate=count / len(values) if values else None)


def score(rows, output):
    valid, correct, groups = {}, {}, defaultdict(list)
    for key, row in rows.items():
        allowed = {GOBACK} if row["state"] == "detail" else {
            click(target) for target in row["elements"]
        }
        if row["action"] not in allowed:
            raise ValueError(f"Invalid reference {key}")
        valid[key] = output[key] in allowed
        correct[key] = output[key] == row["action"]
        trajectory = row["contrast_edge"] == "trajectory"
        groups[row["trajectory_id"] if trajectory else row["group_id"]].append(key)

    pairs, trajectories = defaultdict(list), []
    for keys in groups.values():
        edge = rows[keys[0]]["contrast_edge"]
        if edge == "trajectory":
            if sorted(rows[k]["turn_index"] for k in keys) != [1, 2, 3]:
                raise ValueError("Incomplete trajectory")
            trajectories.append(all(correct[k] for k in keys))
            continue
        for a, b in combinations(keys, 2):
            change = rows[a]["action"] != rows[b]["action"]
            follows = valid[a] and valid[b] and (output[a] != output[b]) == change
            for label in ("all", edge, "change" if change else "invariant"):
                pairs[label].append((correct[a] and correct[b], follows))

    # In this pilot each state allows exactly one action type.
    return dict(
        action=metric(valid.values()),
        target=metric(correct[k] for k in rows if rows[k]["state"] == "list"),
        joint=metric(correct.values()),
        invalid=metric(not v for v in valid.values()),
        no_action=None,
        trajectory=metric(trajectories),
        pairs={label: dict(both_correct=metric(c for c, _ in items),
                           relation=metric(r for _, r in items))
               for label, items in pairs.items()},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, nargs="?")
    args = parser.parse_args()
    rows = development()
    methods = {"always_first": {k: first(r) for k, r in rows.items()},
               "always_ID_1": dict.fromkeys(rows, click(1)),
               "always_goback": dict.fromkeys(rows, GOBACK)}
    if args.predictions:
        methods["model"] = predictions(args.predictions, rows)
    report = {}
    for split in SPLITS:
        subset = {k: r for k, r in rows.items() if r["split"] == split}
        report[split] = {name: score(subset, outputs) for name, outputs in methods.items()}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

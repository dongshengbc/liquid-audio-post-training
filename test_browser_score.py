import unittest

from browser_actions import click, parse_action
from browser_score import first, score


class PilotScoreTest(unittest.TestCase):
    def test_grammar(self):
        self.assertEqual(click(2), "click|$id=2")
        self.assertEqual(parse_action("click|$id=2"), 2)
        self.assertIsNone(parse_action("goback"))
        for raw in ("click(2)", "goback()", "click|id=2", "click|$id=0", "click|$id=02",
                    "click|$id=2|$id=1", "goback|$id=1", "click|$id=2\n", " goback"):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_action(raw)

    def test_detail(self):
        row = dict(state="detail", action="goback", group_id="detail", contrast_edge="single")
        self.assertEqual(first(row), "goback")
        self.assertEqual(score({"a": row}, {"a": "goback"})["joint"]["count"], 1)
        self.assertEqual(score({"a": row}, {"a": "click|$id=1"})["invalid"]["count"], 1)

    def test_contrast(self):
        rows = {k: dict(state="list", elements={"1": {"position": 2}, "2": {"position": 1}},
                        action=f"click|$id={k}", group_id="pair", contrast_edge="reid")
                for k in ("1", "2")}
        self.assertEqual(first(rows["1"]), "click|$id=2")
        output = {"1": "click|$id=2", "2": "click|$id=1"}
        result = score(rows, output)
        self.assertEqual(result["action"]["count"], 2)
        self.assertEqual(result["target"]["count"], 0)
        self.assertEqual(result["pairs"]["all"]["relation"]["count"], 1)
        self.assertEqual(result["pairs"]["all"]["both_correct"]["count"], 0)
        rows["1"]["action"] = output["2"] = "click|$id=2"
        rows["1"]["contrast_edge"] = rows["2"]["contrast_edge"] = "reorder"
        self.assertEqual(score(rows, output)["pairs"]["invariant"]["both_correct"]["count"], 1)
        for raw in ("click|$id=2\n", "click|$id=02", "click|$id=3", "goback", "click(2)", "", "Click|$id=2"):
            result = score(rows, dict.fromkeys(rows, raw))
            self.assertEqual(result["invalid"]["count"], 2)
            self.assertEqual(result["pairs"]["all"]["relation"]["count"], 0)

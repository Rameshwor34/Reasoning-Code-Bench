import json
import tempfile
import unittest
from pathlib import Path
from bench_lab.gsm8k import convert, extract, number
from bench_lab.analyze import load, summarize

class GSM8KTests(unittest.TestCase):
    def test_numeric_normalization(self):
        self.assertEqual(number("-0.00"), "0")
        self.assertEqual(number("1,234.500."), "1234.5")
        self.assertIsNone(number("1,23"))
        self.assertIsNone(number("3/4"))
        self.assertEqual(number("123456789012345678901234567890.1"), "123456789012345678901234567890.1")

    def test_extraction_is_conservative(self):
        self.assertEqual(extract("reasoning 5\nFinal answer: 42."), "42")
        self.assertEqual(extract("#### 1\n#### 2"), "2")
        self.assertIsNone(extract("I think 42"))
        self.assertIsNone(extract("42", gold=True))

    def test_conversion_and_analysis(self):
        row = dict(id="x", dataset="gsm8k", split="test", model="m", variant="direct", gold="work\n#### 42", completions=["42", "Final answer: 42.0", "43", "maybe 42"])
        judged = convert(row)
        self.assertEqual([s["correct"] for s in judged["samples"]], [True, True, False, False])
        self.assertEqual(judged["samples"][-1]["error"], "parse")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "judged.jsonl"
            p.write_text(json.dumps(judged) + "\n", encoding="utf-8")
            rows, _, _ = load(p)
            self.assertEqual(summarize(rows, 1)["majority_vote_accuracy"], 1.0)

    def test_bad_gold_and_empty_samples(self):
        with self.assertRaises(ValueError):
            convert(dict(gold="42", completions=["42"]))
        with self.assertRaises(ValueError):
            convert(dict(gold="#### 42", completions=[]))

if __name__ == "__main__":
    unittest.main()

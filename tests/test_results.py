import json
from pathlib import Path
import unittest

from bench_lab.analyze import load, summarize


class Reports(unittest.TestCase):
    def test_reproduce_every_published_score(self):
        root = Path(__file__).resolve().parents[1] / "reports"
        self.assertTrue((root / "humaneval-full.json").exists())
        self.assertTrue((root / "mbpp-full.json").exists())
        for path in root.glob("*.json"):
            with self.subTest(name=path.name):
                report = json.loads(path.read_bytes())
                rows, cohort, digest = load(path.with_suffix(".jsonl"))
                self.assertEqual(cohort, report["cohort"])
                self.assertEqual(digest, report["input_sha256"])
                self.assertEqual(report["summary"], summarize(rows, 1))
                self.assertEqual(report["three"], summarize(rows, 3))
                self.assertTrue(all(len(r["samples"]) == 3 for r in rows))
                if path.stem == "humaneval-full":
                    self.assertEqual({r["id"] for r in rows}, {f"HumanEval/{i}" for i in range(164)})
                if path.stem == "mbpp-full":
                    self.assertEqual({r["id"] for r in rows}, {f"MBPP/{i}" for i in range(11, 511)})

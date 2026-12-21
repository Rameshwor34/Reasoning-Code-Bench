import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from bench_lab.prepare_mbpp import prepare

ROOT = Path(__file__).resolve().parents[1]
ROW = {"task_id": 11, "text": "Add one", "test_list": ["assert f(1) == 2"], "code": "SECRET", "challenge_test_list": ["HIDDEN"]}
def data(rows):
    return ("\n".join(json.dumps(r) for r in rows) + "\n").encode()

class PrepareMBPPTests(unittest.TestCase):
    def test_projection_and_provenance(self):
        raw = data([ROW, {"task_id": 601, "text": "train", "test_list": ["assert True"]}])
        rows = prepare(raw, "test")
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["task_id"], "MBPP/11")
        self.assertEqual(row["source_sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(row["source_line_1based"], 1)
        self.assertIn("Add one\n\nYour code should pass these tests:\nassert f(1) == 2\n[BEGIN]\n", row["prompt"])
        self.assertNotIn("SECRET", row["prompt"])
        self.assertNotIn("HIDDEN", row["prompt"])
    def test_rejects_duplicate_invalid_and_empty_split(self):
        with self.assertRaises(ValueError): prepare(data([ROW, ROW]), "test")
        with self.assertRaises(ValueError): prepare(data([dict(ROW, test_list=[])]), "test")
        with self.assertRaises(ValueError): prepare(data([dict(ROW, task_id=True)]), "test")
        with self.assertRaises(ValueError): prepare(data([ROW]), "train")
    def test_cli_does_not_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            src, out = Path(d) / "in.jsonl", Path(d) / "out.jsonl"
            src.write_bytes(data([ROW])); out.write_text("keep", encoding="utf-8")
            cmd = [sys.executable, "-m", "bench_lab.prepare_mbpp", str(src), "--out", str(out), "--split", "test"]
            result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(out.read_text(encoding="utf-8"), "keep")
            result = subprocess.run(cmd[:3] + [str(src), "--out", str(src), "--split", "test"], cwd=ROOT, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(src.read_bytes(), data([ROW]))

if __name__ == "__main__": unittest.main()

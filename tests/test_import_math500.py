import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from bench_lab.import_math500 import convert

class ImportMathTests(unittest.TestCase):
    def setUp(self):
        self.data = (json.dumps({"problem": "Q", "answer": "1/2", "unique_id": "test/a.json"}) + "\n").encode()

    def test_provenance_and_limit(self):
        second = (json.dumps({"problem": "R", "answer": "2", "unique_id": "test/b.json"}) + "\n").encode()
        data = self.data + second
        rows = convert(data, "test", 1)
        self.assertEqual(len(rows), 1)
        self.assertIn(hashlib.sha256(data).hexdigest(), rows[0]["id"])
        self.assertTrue(rows[0]["id"].endswith(":1:test/a.json"))
        self.assertEqual(rows[0]["gold"], "1/2")
        self.assertEqual(len(convert(data)), 2)

    def test_invalid_rows(self):
        for bad in (b"", b"{}\n", self.data + self.data):
            self.assertRaises(ValueError, convert, bad)
        self.assertRaises(ValueError, convert, self.data, "test", 0)
        self.assertRaises(ValueError, convert, self.data, "", None)

    def test_cli_refuses_overwrite_and_same_path(self):
        with tempfile.TemporaryDirectory() as d:
            source, target = Path(d)/"in.jsonl", Path(d)/"out.jsonl"
            source.write_bytes(self.data)
            target.write_text("sentinel", encoding="utf-8")
            cmd = [sys.executable, "-m", "bench_lab.import_math500", str(source), "--out"]
            self.assertNotEqual(subprocess.run(cmd+[str(target)], capture_output=True).returncode, 0)
            self.assertEqual(target.read_text(encoding="utf-8"), "sentinel")
            self.assertNotEqual(subprocess.run(cmd+[str(source)], capture_output=True).returncode, 0)
            self.assertEqual(source.read_bytes(), self.data)

if __name__ == "__main__":
    unittest.main()

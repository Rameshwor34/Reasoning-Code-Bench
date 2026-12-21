import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from bench_lab.generate import prepare
from bench_lab.import_gsm8k import convert

class ImportTests(unittest.TestCase):
    def setUp(self):
        self.data = (json.dumps({"question": "Q1", "answer": "work\n#### 2"}) + "\n" +
                     json.dumps({"question": "Q2", "answer": "work\n#### 3"}) + "\n").encode()

    def test_provenance_and_limit(self):
        rows = convert(self.data, "test")
        digest = hashlib.sha256(self.data).hexdigest()
        self.assertEqual([r["id"] for r in rows], [f"gsm8k:test:{digest}:1", f"gsm8k:test:{digest}:2"])
        self.assertEqual(convert(self.data, "test", 1), rows[:1])
        self.assertEqual(prepare(rows), rows)

    def test_rejects_invalid_input(self):
        bad = [b"", b"\n", b"{", b"[]",
               json.dumps({"question": "", "answer": "#### 1"}).encode(),
               json.dumps({"question": "Q", "answer": "no number"}).encode(), self.data + b"\n"]
        for data in bad:
            with self.subTest(data=data), self.assertRaises(ValueError):
                convert(data, "test")
        for limit in (0, -1, True, 1.5):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                convert(self.data, "test", limit)
        with self.assertRaises(ValueError):
            convert(self.data, "dev")
        with self.assertRaises(UnicodeDecodeError):
            convert(b"\xff", "test")

    def test_cli_exclusive_output(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.jsonl"
            target = Path(directory) / "input.jsonl"
            source.write_bytes(self.data)
            cmd = [sys.executable, "-m", "bench_lab.import_gsm8k", str(source),
                   "--split", "test", "--out", str(target), "--limit", "1"]
            first = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(first.returncode, 0, first.stderr)
            original = target.read_bytes()
            self.assertEqual(json.loads(original), convert(self.data, "test", 1)[0])
            second = subprocess.run(cmd, capture_output=True, text=True)
            self.assertNotEqual(second.returncode, 0)
            self.assertEqual(target.read_bytes(), original)
            same = subprocess.run([sys.executable, "-m", "bench_lab.import_gsm8k", str(source),
                                   "--split", "test", "--out", str(source)], capture_output=True)
            self.assertNotEqual(same.returncode, 0)
            self.assertEqual(source.read_bytes(), self.data)
            source.write_bytes(b"{")
            bad_target = Path(directory) / "bad.jsonl"
            failed = subprocess.run([sys.executable, "-m", "bench_lab.import_gsm8k", str(source),
                                     "--split", "test", "--out", str(bad_target)], capture_output=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertFalse(bad_target.exists())

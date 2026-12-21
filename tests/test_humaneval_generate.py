import gzip
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from bench_lab.humaneval_generate import read_prompts, generate_rows

class HumanEvalGenerationTests(unittest.TestCase):
    def test_gzip_retains_only_exact_prompt(self):
        prompt = "def f():\n    "
        record = {"task_id": "HumanEval/0", "prompt": prompt, "canonical_solution": "SECRET", "test": "SECRET"}
        data = (json.dumps(record) + "\n").encode()
        self.assertEqual(read_prompts(gzip.compress(data)), [{"task_id": "HumanEval/0", "prompt": prompt}])
        self.assertEqual(read_prompts(data), read_prompts(gzip.compress(data)))

    def test_invalid_and_duplicate_ids(self):
        row = json.dumps({"task_id": "t", "prompt": "p"}).encode()
        with self.assertRaises(ValueError):
            read_prompts(row + b"\n" + row)
        for data in (b"", b"[]", b'{"task_id": "t", "prompt": ""}'):
            with self.assertRaises(ValueError):
                read_prompts(data)

    def test_raw_prefix_samples_and_metadata(self):
        prompt = "def f():\n    "
        calls = []
        def backend(p):
            calls.append(p)
            return "return 1\n"
        rows = generate_rows([{"task_id": "t", "prompt": prompt}], backend, 2, {"seed": 4})
        self.assertEqual(calls, [prompt, prompt])
        self.assertEqual([r["sample_index"] for r in rows], [0, 1])
        self.assertEqual(rows[0]["completion"], "return 1\n")
        self.assertEqual(rows[0]["prompt_sha256"], hashlib.sha256(prompt.encode()).hexdigest())
        self.assertEqual(rows[0]["generation"]["seed"], 4)
        with self.assertRaises(ValueError):
            generate_rows([{"task_id": "t", "prompt": prompt}], lambda p: 3, 1, {})

    def test_cli_refuses_existing_output_before_model_load(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source, target = root / "input.jsonl", root / "out.jsonl"
            source.write_text('{"task_id":"t","prompt":"p"}\n', encoding="utf-8")
            target.write_text("sentinel", encoding="utf-8")
            cmd = [sys.executable, "-m", "bench_lab.humaneval_generate", "--input", str(source), "--out", str(target), "--model", str(root), "--model-label", "test"]
            result = subprocess.run(cmd, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(target.read_text(encoding="utf-8"), "sentinel")

if __name__ == "__main__":
    unittest.main()

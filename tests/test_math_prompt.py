import hashlib
import unittest
from bench_lab.generate import prompt, generate_rows

class MathPromptTests(unittest.TestCase):
    def test_protocols(self):
        self.assertIn(r"\boxed{...}", prompt("q", "direct", "math"))
        self.assertIn("step by step", prompt("q", "cot", "math"))
        self.assertIn("final number", prompt("q", "direct"))
        self.assertRaises(ValueError, prompt, "q", "bad", "math")
        self.assertRaises(ValueError, prompt, "q", "direct", "other")

    def test_generation_uses_math_prompt_and_records_hash(self):
        row = {"id": "i", "dataset": "math500", "split": "test", "question": "q", "gold": "1/2"}
        seen = []
        result = generate_rows([row], lambda p: seen.append(p) or "sample", "fake", "cot", 1, {"answer_format": "math"})
        self.assertIn(r"\boxed{...}", seen[0])
        self.assertEqual(result[0]["prompt_sha256"], hashlib.sha256(seen[0].encode("utf-8")).hexdigest())
        self.assertEqual(result[0]["generation"]["answer_format"], "math")

if __name__ == "__main__":
    unittest.main()

import unittest
from bench_lab.generate import prepare, prompt, generate_rows

class GenerationTests(unittest.TestCase):
    def setUp(self):
        self.row = {"id": "one", "dataset": "synthetic", "split": "test", "question": "What is 1+1?", "gold": "#### 2"}

    def test_prompt_and_output(self):
        calls = []
        def fake(p):
            calls.append(p)
            return "Final answer: 2"
        row = generate_rows([self.row], fake, "fake", "cot", 2, {"seed": 42})[0]
        self.assertEqual(len(calls), 2)
        self.assertEqual(row["completions"], ["Final answer: 2"] * 2)
        self.assertEqual(row["gold"], self.row["gold"])
        self.assertEqual(len(row["prompt_sha256"]), 64)
        self.assertNotEqual(prompt("q", "cot"), prompt("q", "direct"))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            prepare([self.row, self.row])
        with self.assertRaises(ValueError):
            prepare([])
        with self.assertRaises(ValueError):
            generate_rows([self.row], lambda _: None, "fake", "direct", 1, {})
        with self.assertRaises(ValueError):
            prompt("q", "other")

if __name__ == "__main__":
    unittest.main()

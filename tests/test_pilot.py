import unittest
from fractions import Fraction
from bench_lab.math_exact import boxed, calculate, judge
from bench_lab.grade_pilot import program_for


class Pilot(unittest.TestCase):
    def test_nested_box(self):
        self.assertEqual(boxed(r"\boxed{2} \boxed{\frac{1}{2}}"), r"\frac{1}{2}")
        self.assertIsNone(boxed(r"\boxed{{1}"))
        self.assertFalse(judge("2", {"dataset":"math500", "gold":"2"}, "cot")["correct"])

    def test_restricted_tool(self):
        self.assertEqual(calculate("-(3+4)/9"), Fraction(-7, 9))
        for x in ["foo()", "2**300", "True", "a.b", "1+"*64+"1", "9"*300]:
            with self.assertRaises(ValueError):
                calculate(x)
        row = dict(dataset="gsm8k", gold="#### 0.5")
        self.assertTrue(judge("1/2\nExtra", row, "calculator")["correct"])
        self.assertEqual(judge("1/0", row, "calculator")["error"], "parse")

    def test_grader_appends_tests(self):
        row = dict(dataset="humaneval", prompt="def f():\n")
        ref = dict(prompt=row["prompt"], entry_point="f", test="def check(f): assert f()==1")
        code = program_for(row, ref, "  return 1\ndef unrelated(): pass")
        self.assertNotIn("unrelated", code)
        self.assertTrue(code.endswith("check(f)\n"))

    def test_reject_mismatched_mbpp(self):
        row = dict(dataset="mbpp", prompt="A")
        ref = dict(prompt="B", test_list=["assert foo() == 3"])
        with self.assertRaises(ValueError):
            program_for(row, ref, "def foo(): return 3")
        code = program_for(dict(row, prompt="B"), ref, "def foo(): return 3[END]extra")
        self.assertIn("assert foo() == 3", code)
        self.assertNotIn("extra", code)

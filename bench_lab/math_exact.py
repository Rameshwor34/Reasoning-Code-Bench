"""Conservative answer parsing. Equivalent algebraic forms can fail exact match."""
import ast
import operator
from fractions import Fraction
from .gsm8k import extract


def boxed(text):
    marker = r"\boxed{"
    start = text.rfind(marker)
    if start < 0:
        return None
    start += len(marker)
    depth = 1
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start:i].strip() or None
    return None


OPS = {ast.Add: operator.add, ast.Sub: operator.sub,
       ast.Mult: operator.mul, ast.Div: operator.truediv}


def calculate(text):
    """Interpret a bounded Python arithmetic expression with rational division."""
    if len(text) > 256:
        raise ValueError("expression too long")
    root = ast.parse(text.strip(), mode="eval")
    if len(list(ast.walk(root))) > 64:
        raise ValueError("too many operations")

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return Fraction(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return (-1 if isinstance(node.op, ast.USub) else 1) * visit(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](visit(node.left), visit(node.right))
        raise ValueError("unsupported syntax")

    return visit(root.body)


def judge(text, row, variant):
    if row["dataset"] == "math500":
        answer, gold = boxed(text), row["gold"].strip()
        mismatch = "exact_mismatch"
    else:
        gold = extract(row["gold"], gold=True)
        if gold is None:
            raise ValueError("invalid gold answer")
        mismatch = "numeric_mismatch"
        if variant == "calculator":
            try:
                answer = str(calculate(text.strip().splitlines()[0]))
            except (IndexError, ValueError, SyntaxError, ArithmeticError):
                answer = None
            gold = str(Fraction(gold))
        else:
            answer = extract(text)
    return dict(answer=answer or "__unparsed__", correct=answer == gold,
                error="parse" if not answer else "none" if answer == gold else mismatch)

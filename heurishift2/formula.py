"""Formulas as text, with PySR's complexity and the kernel's postfix program."""
import ast
from dataclasses import dataclass
import math
import re

import numpy as np

from . import kernel
from .config import FEATURES

BINARY = {ast.Add: kernel.ADD, ast.Sub: kernel.SUB, ast.Mult: kernel.MUL, ast.Div: kernel.DIV}
CALLS = {"min": (kernel.MIN, 2), "max": (kernel.MAX, 2), "abs": (kernel.ABS, 1),
         "square": (kernel.SQUARE, 1), "sqrtabs": (kernel.SQRTABS, 1),
         "logabs1": (kernel.LOGABS1, 1)}


@dataclass(frozen=True)
class Formula:
    text: str
    ops: np.ndarray
    vals: np.ndarray

    @property
    def complexity(self):
        """Constants, variables and operators count one each (section 4)."""
        return len(self.ops)

    def __call__(self, rows):
        """Raw output, before clipping at zero."""
        return kernel.predict(self.ops, self.vals, np.ascontiguousarray(rows, dtype=float))


def parse(text):
    program = []

    def visit(node):
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) \
                and isinstance(node.operand, ast.Constant):
            node = ast.Constant(-number(node.operand))      # a signed constant is one node
        if isinstance(node, ast.Constant):
            program.append((kernel.CONST, number(node)))
        elif isinstance(node, ast.Name) and re.fullmatch(r"x\d+", node.id) \
                and int(node.id[1:]) < len(FEATURES):
            program.append((kernel.VAR, float(node.id[1:])))
        elif isinstance(node, ast.BinOp) and type(node.op) in BINARY:
            visit(node.left)
            visit(node.right)
            program.append((BINARY[type(node.op)], 0.))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id in CALLS and not node.keywords \
                and len(node.args) == CALLS[node.func.id][1]:
            for arg in node.args:
                visit(arg)
            program.append((CALLS[node.func.id][0], 0.))
        else:
            raise ValueError(f"unsupported term in {text!r}: {ast.dump(node)[:80]}")

    try:
        tree = ast.parse(text.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"invalid formula {text!r}") from exc
    visit(tree.body)
    ops, vals = zip(*program)
    return Formula(text, np.array(ops, np.int64), np.array(vals))


def number(node):
    value = node.value
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"invalid constant {value!r}")
    return float(value)


def loss(prediction, target, penalty):
    """Mean of e**2, with overestimates (e > 0) multiplied by the penalty."""
    e = prediction-target
    return float(np.mean(np.where(e > 0, penalty, 1)*e*e))

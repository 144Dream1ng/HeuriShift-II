"""PySR 수식 문자열을 읽어 복잡도를 세고 엔진용 후위 표기 프로그램으로 바꾼다."""
import ast
from functools import lru_cache
import math
import re

import numpy as np

BINARY = {"add": 2, "sub": 3, "mul": 4, "div": 5, "min": 6, "max": 7}
UNARY = {"abs": 8, "square": 9, "sqrtabs": 10, "logabs1": 11}
OPERATORS = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul", ast.Div: "div"}
CONST, VAR = 0, 1
FEATURE_COUNT = 6       # 후보의 입력은 x0~x4이고 x5는 H4다.

H2, H4 = "1 + x1", "x5"


def parse(text):
    def walk(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            if not math.isfinite(node.value):
                raise ValueError("유한하지 않은 상수")
            return ("const", float(node.value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            kind, *rest = walk(node.operand)
            if kind != "const":
                raise ValueError("단항 음수는 상수에만 쓸 수 있다")
            return ("const", -rest[0])
        if isinstance(node, ast.Name) and re.fullmatch(r"x\d", node.id):
            if int(node.id[1:]) >= FEATURE_COUNT:
                raise ValueError(f"없는 입력 {node.id}")
            return ("var", int(node.id[1:]))
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            return (OPERATORS[type(node.op)], walk(node.left), walk(node.right))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            name, args = node.func.id, node.args
            if (name in UNARY and len(args) == 1) or (name in ("min", "max") and len(args) == 2):
                return (name, *map(walk, args))
        raise ValueError(f"허용하지 않은 식: {ast.dump(node)}")

    try:
        return walk(ast.parse(text, mode="eval").body)
    except SyntaxError as error:
        raise ValueError(f"읽을 수 없는 수식: {text!r}") from error


def complexity(text):
    """상수, 변수, 연산자를 각각 1로 센다."""
    def count(tree):
        return 1 + (0 if tree[0] in ("const", "var") else sum(map(count, tree[1:])))
    return count(parse(text))


@lru_cache(maxsize=None)
def compile_program(text):
    """(연산 코드, 값, 쓰는 입력의 비트마스크)"""
    code, value, uses = [], [], 0

    def emit(tree):
        nonlocal uses
        kind = tree[0]
        if kind in ("const", "var"):
            code.append(CONST if kind == "const" else VAR)
            value.append(float(tree[1]))
            if kind == "var":
                uses |= 1 << tree[1]
            return
        for child in tree[1:]:
            emit(child)
        code.append(BINARY.get(kind) or UNARY[kind])
        value.append(0.0)

    emit(parse(text))
    if len(code) > 64:
        raise ValueError("수식이 너무 길다")
    code, value = np.array(code, np.int32), np.array(value, np.float64)
    code.flags.writeable = value.flags.writeable = False
    return code, value, uses


def linear(intercept, coefficients, features):
    return " + ".join([repr(float(intercept))]
                      + [f"{float(c)!r}*x{i}" for c, i in zip(coefficients, features)])

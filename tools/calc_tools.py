"""Finite arithmetic only. No eval, names, calls, attributes, or comprehensions."""
import ast
import math
import operator

_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}


def run_python_calc(expression: str) -> dict:
    if not isinstance(expression, str) or not expression.strip() or len(expression) > 256:
        raise ValueError("expression must be 1..256 characters")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError("invalid arithmetic syntax") from exc
    if sum(1 for _ in ast.walk(tree)) > 64:
        raise ValueError("expression exceeds 64 AST nodes")

    def visit(node, depth=0):
        if depth > 12:
            raise ValueError("expression nesting exceeds 12")
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            result = node.value
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            result = visit(node.operand, depth + 1) * (-1 if isinstance(node.op, ast.USub) else 1)
        elif isinstance(node, ast.BinOp):
            left, right = visit(node.left, depth + 1), visit(node.right, depth + 1)
            if isinstance(node.op, ast.Pow):
                if abs(right) > 12 or abs(left) > 1e6:
                    raise ValueError("power budget exceeded")
                result = left ** right
            elif type(node.op) in _BINARY:
                result = _BINARY[type(node.op)](left, right)
            else:
                raise ValueError("operator not allowed")
        else:
            raise ValueError("only numeric arithmetic is allowed")
        if type(result) not in (int, float) or not math.isfinite(result) or abs(result) > 1e15:
            raise ValueError("result outside finite +/-1e15 budget")
        return result
    try:
        value = visit(tree.body)
    except (ZeroDivisionError, OverflowError) as exc:
        raise ValueError("arithmetic undefined or overflow") from exc
    return {"expression": expression, "value": value}

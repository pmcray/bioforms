"""Robust parser for parametric, stochastic, conditional, and context-sensitive L-systems.

Fixes limitations of the legacy ``cosmic_engine/lexer.py``:
- Balanced parenthesis parsing (supports nested expressions like ``F(sin(x*pi/7))``)
- Multi-character exotic anatomy symbols (``@C``, ``@J``, ``@O``, ``@S``, ``@E``, ``@M``, ``@K``)
- Rules with BOTH conditions and probabilities (``A(x) : x > 1 : 0.6 -> ...``)
- Safe AST-based expression evaluator with built-in math functions and ``hept_angle``
- ``ignore:`` directive for branch-aware context matching (ABOP §1.6.3)
"""
from __future__ import annotations

import ast
import operator
import re
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from .symbol import LSystemContext, ProductionRule, SAFE_MATH_ENV, Symbol


_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Not: operator.not_,
}

_CMP_OPS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}


def safe_eval(expr: str, scope: Dict[str, object]) -> float | bool:
    """Safely evaluate an arithmetic or boolean expression using Python's AST."""
    tree = ast.parse(expr.strip(), mode="eval")
    return _eval_node(tree.body, scope)


def _eval_node(node: ast.AST, scope: Dict[str, object]):
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float, bool)):
            return node.value
        raise ValueError(f"Unsupported constant: {node.value!r}")

    if isinstance(node, ast.Name):
        if node.id in scope:
            return scope[node.id]
        if node.id in SAFE_MATH_ENV:
            return SAFE_MATH_ENV[node.id]
        raise NameError(f"Unknown identifier in L-system expression: {node.id!r}")

    if isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type not in _UNARY_OPS:
            raise ValueError(f"Unsupported unary operator: {op_type}")
        return _UNARY_OPS[op_type](_eval_node(node.operand, scope))

    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in _BIN_OPS:
            raise ValueError(f"Unsupported binary operator: {op_type}")
        return _BIN_OPS[op_type](_eval_node(node.left, scope), _eval_node(node.right, scope))

    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            return all(bool(_eval_node(v, scope)) for v in node.values)
        if isinstance(node.op, ast.Or):
            return any(bool(_eval_node(v, scope)) for v in node.values)
        raise ValueError(f"Unsupported boolean op: {type(node.op)}")

    if isinstance(node, ast.Compare):
        left = _eval_node(node.left, scope)
        for op, comparator in zip(node.ops, node.comparators):
            op_type = type(op)
            if op_type not in _CMP_OPS:
                raise ValueError(f"Unsupported comparison op: {op_type}")
            right = _eval_node(comparator, scope)
            if not _CMP_OPS[op_type](left, right):
                return False
            left = right
        return True

    if isinstance(node, ast.IfExp):
        cond = bool(_eval_node(node.test, scope))
        return _eval_node(node.body if cond else node.orelse, scope)

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("Only direct calls to math functions are allowed")
        fn = SAFE_MATH_ENV.get(node.func.id)
        if not callable(fn):
            raise ValueError(f"Unknown function: {node.func.id!r}")
        args = [_eval_node(a, scope) for a in node.args]
        return fn(*args)

    raise ValueError(f"Disallowed AST node in L-system expression: {type(node).__name__}")


def _find_matching_paren(text: str, open_idx: int) -> int:
    """Return index of the closing ')' matching ``text[open_idx] == '('``."""
    depth = 0
    for idx in range(open_idx, len(text)):
        ch = text[idx]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return idx
    raise ValueError(f"Unmatched parenthesis starting at index {open_idx} in {text!r}")


def _split_top_level(text: str, sep: str = ",") -> List[str]:
    """Split ``text`` on ``sep`` only when parenthesis depth is zero."""
    parts: List[str] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(text):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == sep and depth == 0:
            parts.append(text[start:idx].strip())
            start = idx + 1
    tail = text[start:].strip()
    if tail or parts:
        parts.append(tail)
    return [p for p in parts if p]


def tokenize_symbol_string(text: str) -> List[Tuple[str, List[str]]]:
    """Tokenize an L-system string into ``(symbol_name, [raw_param_exprs])`` pairs.

    Supports single-character symbols (``F``, ``+``, ``[``, ``!``) as well as
    two-character ``@`` exotic anatomy symbols (``@C``, ``@J``, ``@O``, ``@S``,
    ``@E``, ``@M``, ``@K``) and balanced nested parentheses in parameter lists.
    """
    tokens: List[Tuple[str, List[str]]] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
            continue

        if ch == "@" and i + 1 < n and text[i + 1].isalpha():
            name = text[i : i + 2]
            i += 2
        else:
            name = ch
            i += 1

        if i < n and text[i] == "(":
            close_idx = _find_matching_paren(text, i)
            inner = text[i + 1 : close_idx].strip()
            raw_params = _split_top_level(inner, ",") if inner else []
            i = close_idx + 1
        else:
            raw_params = []

        tokens.append((name, raw_params))

    return tokens


def _is_float_literal(text: str) -> bool:
    try:
        float(text)
        return True
    except ValueError:
        return False


class LSystemParser:
    """Parser for ``.l`` L-system definition files."""

    def __init__(self) -> None:
        self.context = LSystemContext()
        self.axiom: List[Symbol] = []
        self.rules: List[ProductionRule] = []

    def parse_file(self, filename: str | Path) -> Tuple[List[Symbol], List[ProductionRule], LSystemContext]:
        content = Path(filename).read_text(encoding="utf-8")
        return self.parse(content)

    def parse(self, content: str) -> Tuple[List[Symbol], List[ProductionRule], LSystemContext]:
        self.context = LSystemContext()
        self.axiom = []
        self.rules = []

        for raw_line in content.splitlines():
            # Strip inline comments (but preserve `#` only if we ever need; standard ABOP comments start with #)
            line = raw_line.split("#", 1)[0].strip()
            if not line:
                continue

            if line.startswith("axiom:"):
                axiom_str = line.split(":", 1)[1].strip()
                self.axiom = self._eval_symbol_tokens(tokenize_symbol_string(axiom_str), self.context.variables)
            elif line.startswith("ignore:"):
                ignore_str = line.split(":", 1)[1].strip()
                self.context.ignore = {tok for tok, _ in tokenize_symbol_string(ignore_str)}
            elif "->" in line:
                rule = self._parse_rule(line)
                if rule is not None:
                    self.rules.append(rule)
            elif "=" in line:
                self._parse_assignment(line)

        return self.axiom, self.rules, self.context

    def _parse_assignment(self, line: str) -> None:
        var_name, expr = line.split("=", 1)
        var_name = var_name.strip()
        expr = expr.strip()
        try:
            val = safe_eval(expr, dict(self.context.variables))
            self.context.set(var_name, float(val))
        except Exception:
            self.context.set(var_name, expr.strip("\"'"))

    def _eval_symbol_tokens(
        self,
        tokens: List[Tuple[str, List[str]]],
        scope: Dict[str, object],
    ) -> List[Symbol]:
        out: List[Symbol] = []
        for name, raw_params in tokens:
            params = [float(safe_eval(expr, scope)) for expr in raw_params]
            out.append(Symbol(name, params))
        return out

    def _parse_module_signature(self, text: str) -> Tuple[str, List[str]]:
        tokens = tokenize_symbol_string(text.strip())
        if len(tokens) != 1:
            raise ValueError(f"Expected single module signature, got {text!r}")
        name, raw_params = tokens[0]
        return name, [p.strip() for p in raw_params]

    def _parse_rule(self, line: str) -> Optional[ProductionRule]:
        lhs, rhs = line.split("->", 1)
        lhs = lhs.strip()
        rhs = rhs.strip()

        # Split LHS on top-level ':' into [pred_with_context, optional condition/prob, optional prob]
        colon_parts = _split_top_level(lhs, ":")
        pred_with_context = colon_parts[0].strip()
        condition_str: Optional[str] = None
        probability = 1.0

        for part in colon_parts[1:]:
            part = part.strip()
            if not part:
                continue
            if _is_float_literal(part):
                probability = float(part)
            else:
                condition_str = part

        # Parse optional left (<) and right (>) context on pred_with_context
        left_ctx: Optional[str] = None
        left_params: List[str] = []
        right_ctx: Optional[str] = None
        right_params: List[str] = []

        # Carefully split on '<' and '>' at paren depth 0
        lt_parts = _split_top_level(pred_with_context, "<")
        if len(lt_parts) == 2:
            left_ctx, left_params = self._parse_module_signature(lt_parts[0])
            rem = lt_parts[1]
        elif len(lt_parts) == 1:
            rem = lt_parts[0]
        else:
            raise ValueError(f"Invalid left context in rule: {line!r}")

        gt_parts = _split_top_level(rem, ">")
        if len(gt_parts) == 2:
            pred_name, pred_params = self._parse_module_signature(gt_parts[0])
            right_ctx, right_params = self._parse_module_signature(gt_parts[1])
        elif len(gt_parts) == 1:
            pred_name, pred_params = self._parse_module_signature(gt_parts[0])
        else:
            raise ValueError(f"Invalid right context in rule: {line!r}")

        succ_tokens = tokenize_symbol_string(rhs)

        def build_scope(
            variables: Dict[str, float],
            params: List[float],
            l_params: Optional[List[float]],
            r_params: Optional[List[float]],
        ) -> Dict[str, object]:
            scope: Dict[str, object] = dict(variables)
            if l_params is not None:
                for pname, val in zip(left_params, l_params):
                    scope[pname] = val
            if r_params is not None:
                for pname, val in zip(right_params, r_params):
                    scope[pname] = val
            for pname, val in zip(pred_params, params):
                scope[pname] = val
            return scope

        condition_fn: Optional[Callable] = None
        if condition_str is not None:
            cond_expr = condition_str

            def _cond(variables, params, l_params, r_params) -> bool:
                try:
                    return bool(safe_eval(cond_expr, build_scope(variables, params, l_params, r_params)))
                except Exception:
                    return False

            condition_fn = _cond

        def _succ(variables, params, l_params, r_params) -> List[Symbol]:
            scope = build_scope(variables, params, l_params, r_params)
            return self._eval_symbol_tokens(succ_tokens, scope)

        return ProductionRule(
            predecessor=pred_name,
            successor=_succ,
            param_names=pred_params,
            probability=probability,
            left_context=left_ctx,
            left_param_names=left_params,
            right_context=right_ctx,
            right_param_names=right_params,
            condition=condition_fn,
        )


def parse_lsystem(content: str) -> Tuple[List[Symbol], List[ProductionRule], LSystemContext]:
    """Convenience wrapper to parse an L-system grammar from string."""
    return LSystemParser().parse(content)


def parse_lsystem_file(path: str | Path) -> Tuple[List[Symbol], List[ProductionRule], LSystemContext]:
    """Convenience wrapper to parse an L-system grammar from a ``.l`` file."""
    return LSystemParser().parse_file(path)

"""Deterministic L-system rewriter with branch-aware context matching (ABOP §1.6.3)."""
from __future__ import annotations

from typing import List, Optional, Set
import numpy as np

from .symbol import LSystemContext, ProductionRule, Symbol


def find_left_context(
    string: List[Symbol],
    index: int,
    ignore: Set[str],
) -> Optional[Symbol]:
    """Find topological left context of ``string[index]`` in a bracketed L-system.

    Walks backward from ``index - 1``:
    - Skips any complete sibling branch ``[...]`` encountered on the left.
    - Climbs out of enclosing ``[`` brackets so a branch child sees its parent stem.
    - Skips symbols in ``ignore``.
    """
    i = index - 1
    bracket_depth = 0
    while i >= 0:
        ch = string[i].char
        if ch == "]":
            bracket_depth += 1
        elif ch == "[":
            if bracket_depth > 0:
                bracket_depth -= 1
            # Else: climbing into parent branch; keep scanning left!
        elif bracket_depth == 0:
            if ch not in ignore:
                return string[i]
        i -= 1
    return None


def find_right_context(
    string: List[Symbol],
    index: int,
    ignore: Set[str],
    target_char: Optional[str] = None,
) -> Optional[Symbol]:
    """Find topological right context of ``string[index]`` in a bracketed L-system.

    Walks forward from ``index + 1``:
    - Stops at ``]`` (end of current branch).
    - If a branch ``[`` is encountered, optionally checks the first non-ignored
      symbol inside the child branch (when ``target_char`` is given and matches),
      otherwise skips the entire ``[...]`` subtree to inspect the continuation
      along the same axis (per ABOP §1.6.3).
    """
    i = index + 1
    n = len(string)
    while i < n:
        ch = string[i].char
        if ch == "]":
            return None
        if ch == "[":
            # Peek inside immediate child branch if target_char matches its first visible module
            if target_char is not None:
                j = i + 1
                inner_depth = 0
                while j < n:
                    c2 = string[j].char
                    if c2 == "[":
                        inner_depth += 1
                    elif c2 == "]":
                        if inner_depth == 0:
                            break
                        inner_depth -= 1
                    elif inner_depth == 0 and c2 not in ignore:
                        if c2 == target_char:
                            return string[j]
                        break
                    j += 1
            # Skip entire [...] subtree
            depth = 1
            i += 1
            while i < n and depth > 0:
                if string[i].char == "[":
                    depth += 1
                elif string[i].char == "]":
                    depth -= 1
                i += 1
            continue
        if ch not in ignore:
            return string[i]
        i += 1
    return None


class LSystemRewriter:
    """Deterministic parametric, stochastic, and branch-aware context-sensitive rewriter."""

    def __init__(
        self,
        rules: List[ProductionRule],
        context: LSystemContext,
        seed: int = 42,
    ) -> None:
        self.rules = rules
        self.context = context
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def reset_rng(self, seed: Optional[int] = None) -> None:
        self.rng = np.random.default_rng(self.seed if seed is None else seed)

    def rewrite(self, axiom: List[Symbol], iterations: int = 1) -> List[Symbol]:
        current = [s.copy() for s in axiom]
        for _ in range(iterations):
            current = self.rewrite_once(current)
        return current

    def rewrite_once(self, current: List[Symbol]) -> List[Symbol]:
        out: List[Symbol] = []
        ignore = self.context.ignore
        variables = self.context.variables

        for i, sym in enumerate(current):
            matching: List[tuple[ProductionRule, Optional[Symbol], Optional[Symbol]]] = []

            # Compute left context lazily only if any candidate rule uses it
            left_cached: Optional[Symbol] = None
            left_computed = False

            for rule in self.rules:
                if rule.predecessor != sym.char:
                    continue

                l_sym: Optional[Symbol] = None
                if rule.left_context is not None:
                    if not left_computed:
                        left_cached = find_left_context(current, i, ignore)
                        left_computed = True
                    l_sym = left_cached

                r_sym: Optional[Symbol] = None
                if rule.right_context is not None:
                    r_sym = find_right_context(current, i, ignore, target_char=rule.right_context)

                if rule.matches(sym, l_sym, r_sym, variables):
                    matching.append((rule, l_sym, r_sym))

            if matching:
                if len(matching) > 1:
                    probs = np.array([m[0].probability for m in matching], dtype=np.float64)
                    total = probs.sum()
                    probs = probs / total if total > 0 else np.ones(len(matching)) / len(matching)
                    idx = int(self.rng.choice(len(matching), p=probs))
                    selected_rule, l_sym, r_sym = matching[idx]
                else:
                    selected_rule, l_sym, r_sym = matching[0]

                l_params = l_sym.params if l_sym is not None else None
                r_params = r_sym.params if r_sym is not None else None
                out.extend(selected_rule.successor(variables, sym.params, l_params, r_params))
            else:
                out.append(sym.copy())

        return out

    @staticmethod
    def to_string(symbols: List[Symbol]) -> str:
        return "".join(repr(s) for s in symbols)

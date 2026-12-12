"""Tests for L-system parser and branch-aware context-sensitive rewriter."""
from __future__ import annotations

import math
from bioforms.lsystem import LSystemRewriter, parse_lsystem


def test_parser_handles_nested_parens_and_math_functions():
    grammar = """
    scale = 2.0
    axiom: A(1)
    A(x) : x > 0 -> @C(sin(pi/2)*scale, (x*0.1), ((x*0.05)))
    """
    axiom, rules, ctx = parse_lsystem(grammar)
    rw = LSystemRewriter(rules, ctx, seed=1)
    out = rw.rewrite(axiom, iterations=1)
    assert len(out) == 1
    assert out[0].char == "@C"
    assert math.isclose(out[0].params[0], 2.0, rel_tol=1e-6)
    assert math.isclose(out[0].params[1], 0.1, rel_tol=1e-6)
    assert math.isclose(out[0].params[2], 0.05, rel_tol=1e-6)


def test_parser_supports_condition_and_probability_together():
    grammar = """
    axiom: A(5)
    A(x) : x > 2 : 0.7 -> B(x)
    A(x) : x > 2 : 0.3 -> C(x)
    """
    axiom, rules, ctx = parse_lsystem(grammar)
    assert len(rules) == 2
    assert math.isclose(rules[0].probability, 0.7)
    assert math.isclose(rules[1].probability, 0.3)

    # Deterministic across identical seeds
    r1 = [LSystemRewriter(rules, ctx, seed=123).rewrite(axiom, 1)[0].char for _ in range(5)]
    r2 = [LSystemRewriter(rules, ctx, seed=123).rewrite(axiom, 1)[0].char for _ in range(5)]
    assert r1 == r2

    # Stochastic distribution produces both B and C across seeds
    outcomes = {LSystemRewriter(rules, ctx, seed=s).rewrite(axiom, 1)[0].char for s in range(30)}
    assert outcomes == {"B", "C"}


def test_branch_aware_context_sensitive_signal_propagation():
    """ABOP §1.6.3: Left context climbs out of '[' and skips sibling '[...]' branches."""
    grammar = """
    ignore: + -
    axiom: S[+A][-B]C
    S < A -> X
    S < B -> Y
    S < C -> Z
    """
    axiom, rules, ctx = parse_lsystem(grammar)
    out = LSystemRewriter(rules, ctx, seed=0).rewrite(axiom, iterations=1)
    chars = "".join(s.char for s in out)
    # S is left context for A (climbs out of '['), B (skips '[+A]' and climbs out of '['),
    # and C (skips both '[+A]' and '[-B]')!
    assert chars == "S[+X][-Y]Z"


def test_context_sensitive_right_context_skips_branches():
    grammar = """
    ignore: + -
    axiom: A[+X]B
    A > B -> Q
    """
    axiom, rules, ctx = parse_lsystem(grammar)
    out = LSystemRewriter(rules, ctx, seed=0).rewrite(axiom, iterations=1)
    assert "".join(s.char for s in out) == "Q[+X]B"

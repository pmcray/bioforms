"""Tests for closed-loop Pipe Model thickening and substrate-grasping tropism."""
from __future__ import annotations

import numpy as np
from bioforms.lsystem import LSystemRewriter, parse_lsystem
from bioforms.lsystem.turtle import BioformTurtle
from bioforms.biosim import TropismConfig


def test_closed_loop_pipe_model_thickens_trunk_relative_to_tips():
    grammar = """
    angle = 25
    pipe_exponent = 1.6
    axiom: F(2)A(3)
    A(n) : n > 0 -> F(1)[+(30)A(n-1)][-(30)A(n-1)]
    """
    axiom, rules, ctx = parse_lsystem(grammar)
    derived = LSystemRewriter(rules, ctx).rewrite(axiom, iterations=4)
    scene_raw = BioformTurtle().interpret(derived, context=ctx, use_pipe_model=False)
    scene_pipe = BioformTurtle().interpret(derived, context=ctx, use_pipe_model=True)

    # Root segment must be visibly thicker than terminal twigs under closed-loop Pipe Model
    root_r = scene_pipe.capsules[0].r0
    tip_r = min(c.r1 for c in scene_pipe.capsules)
    assert root_r > tip_r * 2.0
    assert root_r != scene_raw.capsules[0].r0


def test_substrate_attraction_pulls_splayed_limbs_downward():
    grammar = """
    axiom: f(2.0)[&(85)F(1.0)F(1.0)F(1.0)]
    """
    axiom, rules, ctx = parse_lsystem(grammar)
    derived = LSystemRewriter(rules, ctx).rewrite(axiom, iterations=0)

    scene_flat = BioformTurtle().interpret(derived)
    scene_pulled = BioformTurtle(
        tropism=TropismConfig(substrate_attraction=0.5, substrate_y=0.0, substrate_min_radius=0.3)
    ).interpret(derived)

    tip_flat_y = scene_flat.capsules[-1].end[1]
    tip_pulled_y = scene_pulled.capsules[-1].end[1]
    assert tip_pulled_y < tip_flat_y - 0.3

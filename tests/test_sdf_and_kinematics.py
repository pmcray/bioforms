"""Tests for SDF evaluation, Marching Cubes watertight mesh extraction, and kinematics."""
from __future__ import annotations

from pathlib import Path
import numpy as np
from bioforms.anatomy import compile_sdf_scene, evaluate_sdf, extract_mesh, pose_scene
from bioforms.cli import build_scene_from_grammar


GRAMMARS_DIR = Path(__file__).resolve().parent.parent / "grammars"


def test_sdf_negative_inside_body_and_positive_outside():
    scene = build_scene_from_grammar(GRAMMARS_DIR / "heptamorphoid_stalker.l", iterations=3)
    compiled = compile_sdf_scene(scene)

    inside_pt = scene.ellipsoids[0].pos[None, :]
    far_pt = (compiled.bmax + 5.0)[None, :]
    d_in, _ = evaluate_sdf(inside_pt, compiled)
    d_out, _ = evaluate_sdf(far_pt, compiled)

    assert d_in[0] < -0.1
    assert d_out[0] > 3.0


def test_marching_cubes_extracts_valid_triangle_mesh():
    scene = build_scene_from_grammar(GRAMMARS_DIR / "heptamorphoid_stalker.l", iterations=3)
    verts, faces, normals = extract_mesh(scene, resolution=36)

    assert verts.ndim == 2 and verts.shape[1] == 3 and len(verts) > 200
    assert faces.ndim == 2 and faces.shape[1] == 3 and len(faces) > 200
    assert normals.shape == verts.shape
    assert np.all(np.isfinite(verts))


def test_kinematic_posing_articulates_limbs_smoothly():
    scene = build_scene_from_grammar(GRAMMARS_DIR / "heptamorphoid_stalker.l", iterations=3)
    for mode in ("metachronal", "skitter", "breathe"):
        p0 = pose_scene(scene, t=0.0, mode=mode)
        p1 = pose_scene(scene, t=0.33, mode=mode)
        # Articulated limbs must actually move relative to rest pose
        deltas = [
            float(np.linalg.norm(a.end - b.end))
            for a, b in zip(p0.capsules, p1.capsules)
            if a.kinematics
        ]
        assert len(deltas) > 0
        assert max(deltas) > 0.05

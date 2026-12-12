"""Tests for deterministic SDF raymarching, OBJ/PLY export, and CLI workflows."""
from __future__ import annotations

from pathlib import Path
import numpy as np
from bioforms.cli import build_scene_from_grammar, main as cli_main
from bioforms.render import CameraConfig, render_bioform


GRAMMARS_DIR = Path(__file__).resolve().parent.parent / "grammars"


def test_raymarch_is_deterministic_and_non_empty():
    scene = build_scene_from_grammar(GRAMMARS_DIR / "heptamorphoid_stalker.l", iterations=3)
    cam = CameraConfig(width=96, height=96, max_steps=48)
    img1 = render_bioform(scene, camera=cam)
    img2 = render_bioform(scene, camera=cam)

    assert img1.shape == (96, 96, 3)
    assert img1.dtype == np.uint8
    assert np.array_equal(img1, img2)
    # Image must have meaningful contrast (not blank/flat)
    assert float(img1.std()) > 10.0


def test_cli_inspect_render_and_export(tmp_path):
    grammar = str(GRAMMARS_DIR / "heptamorphoid_stalker.l")
    assert cli_main(["list"]) == 0
    assert cli_main(["inspect", grammar]) == 0

    png_out = tmp_path / "stalker.png"
    assert cli_main(["render", grammar, "--width", "80", "--height", "80", "--out", str(png_out)]) == 0
    assert png_out.exists() and png_out.stat().st_size > 500

    obj_out = tmp_path / "stalker.obj"
    json_out = tmp_path / "stalker.json"
    assert cli_main([
        "export", grammar, "--resolution", "32",
        "--out", str(obj_out), "--scene-json", str(json_out),
    ]) == 0
    assert obj_out.exists() and obj_out.stat().st_size > 1000
    assert json_out.exists() and json_out.stat().st_size > 1000

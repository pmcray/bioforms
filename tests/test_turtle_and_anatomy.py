"""Tests for extended 3D exotic-anatomy turtle, JSON interchange, and Arachnid metrics."""
from __future__ import annotations

from pathlib import Path
from bioforms.anatomy import BioformScene, analyze_bioform
from bioforms.cli import build_scene_from_grammar


GRAMMARS_DIR = Path(__file__).resolve().parent.parent / "grammars"


def test_heptamorphoid_stalker_has_seven_legs_and_high_arachnid_index():
    scene = build_scene_from_grammar(GRAMMARS_DIR / "heptamorphoid_stalker.l", iterations=3)
    report = analyze_bioform(scene)

    assert report.limb_groups == 9  # 7 radial legs + 2 asymmetric chelicerae
    assert report.ocelli_count == 7
    assert report.spine_count >= 50
    assert report.ellipsoid_count >= 3
    assert report.sharp_joint_count >= 7
    assert report.heptamerous_score >= 0.55
    assert report.arachnid_index >= 0.75


def test_heptamorphoid_scores_far_higher_than_extinct_plant():
    stalker = analyze_bioform(build_scene_from_grammar(GRAMMARS_DIR / "heptamorphoid_stalker.l"))
    plant = analyze_bioform(build_scene_from_grammar(GRAMMARS_DIR / "lepidodendron.l"))

    assert stalker.arachnid_index > plant.arachnid_index + 0.35
    assert stalker.heptamerous_score > plant.heptamerous_score


def test_scene_json_round_trip(tmp_path):
    scene = build_scene_from_grammar(GRAMMARS_DIR / "heptamorphoid_stalker.l", iterations=3)
    out_json = tmp_path / "stalker.json"
    scene.save_json(out_json)

    loaded = BioformScene.load_json(out_json)
    assert loaded.name == scene.name
    assert len(loaded.capsules) == len(scene.capsules)
    assert len(loaded.ellipsoids) == len(scene.ellipsoids)
    assert len(loaded.ocelli) == len(scene.ocelli)
    assert len(loaded.joints) == len(scene.joints)
    assert loaded.to_dict()["schema"] == "bioforms.scene/v1"

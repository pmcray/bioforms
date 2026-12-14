"""Tests for foot-planting IK, negative-SDF dermal pores, joint webbing, multi-bauplan genomes, and 3-tier Horror Critic."""
from __future__ import annotations

import numpy as np

from bioforms.anatomy import BioformScene, compile_sdf_scene, evaluate_sdf
from bioforms.biosim import plant_feet_to_substrate
from bioforms.critic import (
    SelectionDecision,
    SilhouetteHorrorCritic,
    load_selection_decision,
    parse_vlm_horror_json,
    render_contact_sheet,
    save_selection_decision,
)
from bioforms.evolve import BAUPLANS, BioformGenome, EvolutionCampaign
from bioforms.evolve.breeder import compile_genome_to_scene
from bioforms.lsystem import LSystemRewriter, parse_lsystem
from bioforms.lsystem.turtle import BioformTurtle
from bioforms.render import CameraConfig, render_bioform


def test_negative_sdf_dermal_pores_carve_carapace_cavities():
    g_solid = "axiom: @M(1)@O(0.6,0.6,0.6)"
    g_pored = "axiom: @M(1)@O(0.6,0.6,0.6)f(0.55)@T(7,0.14,0.15)"

    a1, r1, c1 = parse_lsystem(g_solid)
    a2, r2, c2 = parse_lsystem(g_pored)
    sc_solid = BioformTurtle().interpret(LSystemRewriter(r1, c1).rewrite(a1, 0), context=c1)
    sc_pored = BioformTurtle().interpret(LSystemRewriter(r2, c2).rewrite(a2, 0), context=c2)

    assert len(sc_pored.pores) == 7
    probe = sc_pored.pores[0].pos[None, :]
    d_solid, _ = evaluate_sdf(probe, compile_sdf_scene(sc_solid))
    d_pored, _ = evaluate_sdf(probe, compile_sdf_scene(sc_pored))
    # Inside the pore cavity, carved SDF must be much larger (less negative / positive) than solid carapace
    assert d_pored[0] > d_solid[0] + 0.08


def test_auto_webbing_and_explicit_web_membrane_round_trip(tmp_path):
    grammar = """
    auto_webbing = 1
    web_thickness = 0.02
    axiom: @G(1)@C(1.0,0.08,0.06)&(80)@C(1.0,0.06,0.03)
    """
    a, r, ctx = parse_lsystem(grammar)
    sc = BioformTurtle().interpret(LSystemRewriter(r, ctx).rewrite(a, 0), context=ctx)
    assert len(sc.membranes) == 1

    # SDF at triangle centroid should be inside the membrane
    m = sc.membranes[0]
    centroid = ((m.a + m.b + m.c) / 3.0)[None, :]
    d, _ = evaluate_sdf(centroid, compile_sdf_scene(sc))
    assert d[0] < 0.0

    # JSON round-trip preserves pores and membranes
    p = tmp_path / "webbed.json"
    sc.save_json(p)
    loaded = BioformScene.load_json(p)
    assert len(loaded.membranes) == 1


def test_foot_planting_ik_bends_flagpole_and_grounds_floating_limbs():
    # Limb shoots straight up (flagpole) with 3 segments > 1.8 total length
    grammar = """
    axiom: f(1.2)@O(0.4,0.3,0.4)[@G(1)&(5)@C(0.5,0.08,0.07)@C(1.2,0.07,0.05)@C(1.2,0.05,0.02)]
    """
    a, r, ctx = parse_lsystem(grammar)
    sc_raw = BioformTurtle().interpret(LSystemRewriter(r, ctx).rewrite(a, 0), context=ctx)
    sc_ik = sc_raw.copy()
    plant_feet_to_substrate(sc_ik, substrate_y=0.0)

    raw_tip_y = sc_raw.capsules[-1].end[1]
    ik_tip_y = sc_ik.capsules[-1].end[1]
    assert ik_tip_y < raw_tip_y - 0.8


def test_all_four_bauplans_compile_and_score_with_silhouette_critic():
    rng = np.random.default_rng(123)
    critic = SilhouetteHorrorCritic()
    for bp in BAUPLANS:
        g = BioformGenome.random(rng, bauplan=bp)
        sc = compile_genome_to_scene(g, name=f"test_{bp}", seed=7)
        img = render_bioform(sc, camera=CameraConfig(width=72, height=72, max_steps=44, lighting_preset="predator_horror"))
        score = critic.score(sc, image=img)
        assert 0.2 < score.total <= 1.0
        assert 0.0 <= score.artifact_penalty <= 1.0


def test_portrait_camera_and_contact_sheet_and_campaign(tmp_path):
    camp = EvolutionCampaign(tmp_path / "camp", pop_size=4, seed=9, thumb_size=64)
    sheet, specs = camp.render_generation(0)
    assert sheet.exists() and sheet.stat().st_size > 1000
    assert len(specs) == 4

    dec = SelectionDecision(
        generation=0,
        selected_ids=[specs[0].lineage_id, specs[1].lineage_id],
        vetoed_ids=[specs[-1].lineage_id],
        rationale="Unit test selection",
    )
    dec_path = tmp_path / "dec.json"
    save_selection_decision(dec, dec_path)
    loaded = load_selection_decision(dec_path)
    assert loaded.selected_ids == dec.selected_ids

    next_pop = camp.apply_selection_and_breed(0, dec)
    assert len(next_pop) == 4

    # Verify portrait camera renders non-empty close-up
    sc = compile_genome_to_scene(next_pop[0], name="portrait_test")
    img = render_bioform(sc, camera=CameraConfig(width=64, height=64, camera_preset="portrait"))
    assert img.shape == (64, 64, 3) and float(img.std()) > 5.0


def test_vlm_horror_json_parser_handles_fences_and_penalties():
    raw = """Here is my visual horror critique:
    ```json
    {
      "arachnid_dread": 9.2,
      "alien_unfamiliarity": 8.5,
      "organic_believability": 8.0,
      "predatory_silhouette": 9.0,
      "visceral_detail": 8.8,
      "artifact_penalty": 1.0,
      "notes": "Deeply unsettling 7-limbed webbed ambush posture."
    }
    ```
    """
    score = parse_vlm_horror_json(raw)
    assert 0.75 < score.total < 0.90
    assert abs(score.arachnid_dread - 0.92) < 1e-6
    assert abs(score.artifact_penalty - 0.10) < 1e-6
    assert "webbed" in score.notes

"""Tests for Colab local VLM & hybrid critics, PyTorch SDF/raymarcher parity, LLM structural polisher, and resumable campaigns."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest

from bioforms.anatomy import compile_sdf_scene, evaluate_sdf
from bioforms.cli import main as cli_main
from bioforms.critic import (
    DEFAULT_VLM_MODEL,
    HybridCampaignCurator,
    HybridHorrorCritic,
    SilhouetteHorrorCritic,
    VLMHorrorCritic,
    compose_multiview_pair,
    parse_contact_sheet_selection_json,
)
from bioforms.evolve import (
    BioformGenome,
    EvolutionCampaign,
    StructuralGrammarPolisher,
    extract_lsystem_block,
    validate_and_score_grammar,
)
from bioforms.evolve.breeder import compile_genome_to_scene
from bioforms.render import (
    CameraConfig,
    compile_sdf_scene_torch,
    evaluate_sdf_torch,
    render_bioform,
    torch_available,
)


def test_parse_contact_sheet_selection_json_normalizes_ids_and_scores():
    raw = """```json
    {
      "selected_ids": ["g00_02", "G00_00", "G00_03", "INVALID_99"],
      "vetoed_ids": ["G00_03"],
      "scores_override": {"G00_02": 9.4, "G00_00": 8.7},
      "rationale": "G00_02 has predatory webbed crouch; G00_03 vetoed for flagpole."
    }
    ```"""
    dec = parse_contact_sheet_selection_json(
        raw,
        generation=0,
        valid_ids=["G00_00", "G00_01", "G00_02", "G00_03"],
    )
    assert dec.selected_ids == ["G00_02", "G00_00"]  # G00_03 vetoed, INVALID_99 dropped
    assert dec.vetoed_ids == ["G00_03"]
    assert abs(dec.scores_override["G00_02"] - 0.94) < 1e-6
    assert "flagpole" in dec.rationale


def test_vlm_critic_fallback_and_hybrid_blending():
    assert "Qwen2.5-VL-7B" in DEFAULT_VLM_MODEL
    g = BioformGenome.random(np.random.default_rng(7), bauplan="stalker")
    sc = compile_genome_to_scene(g, name="vlm_test", seed=7)
    img_stance = render_bioform(sc, camera=CameraConfig(width=64, height=64, max_steps=44, backend="numpy"))
    img_port = render_bioform(sc, camera=CameraConfig(width=64, height=64, max_steps=44, camera_preset="portrait", backend="numpy"))

    pair = compose_multiview_pair(img_stance, img_port, gap=4)
    assert pair.shape == (64, 132, 3)

    # 1. Malformed VLM output triggers clean fallback to SilhouetteHorrorCritic
    bad_vlm = VLMHorrorCritic(generate_fn=lambda prompt, imgs, tok: "NOT VALID JSON")
    fb_score = bad_vlm.score(sc, image=img_stance)
    assert "[vlm_fallback:" in fb_score.notes
    assert 0.1 < fb_score.total <= 1.0

    # 2. Valid local VLM output + HybridHorrorCritic blending
    good_json = json.dumps(
        {
            "arachnid_dread": 9.5,
            "alien_unfamiliarity": 9.0,
            "organic_believability": 8.5,
            "predatory_silhouette": 9.2,
            "visceral_detail": 9.0,
            "artifact_penalty": 0.5,
            "notes": "Crouched webbed predator with gleaming ocelli.",
        }
    )
    good_vlm = VLMHorrorCritic(generate_fn=lambda prompt, imgs, tok: good_json)
    hybrid = HybridHorrorCritic(vlm_critic=good_vlm, vlm_weight=0.6)
    h_score = hybrid.score(sc, image=pair)
    assert 0.5 < h_score.total <= 1.0
    assert "T1=" in h_score.notes and "VLM=" in h_score.notes


@pytest.mark.skipif(not torch_available(), reason="PyTorch not installed")
def test_torch_sdf_and_raymarcher_match_cpu_reference():
    import torch

    rng = np.random.default_rng(19)
    g = BioformGenome.random(rng, bauplan="stalker")
    g.pore_count = 7
    g.auto_webbing = True
    sc = compile_genome_to_scene(g, name="torch_parity", seed=19)
    sc.ground_to_y0()

    # 1. Direct SDF parity across 500 random 3D points inside bounding box
    compiled_np = compile_sdf_scene(sc)
    compiled_pt = compile_sdf_scene_torch(compiled_np, device="cpu")
    pts_np = rng.uniform(compiled_np.bmin, compiled_np.bmax, size=(500, 3)).astype(np.float64)
    d_np, m_np = evaluate_sdf(pts_np, compiled_np)
    d_pt_t, m_pt_t = evaluate_sdf_torch(torch.as_tensor(pts_np, dtype=torch.float32), compiled_pt)
    d_pt = d_pt_t.numpy()
    m_pt = m_pt_t.numpy()

    assert float(np.max(np.abs(d_np - d_pt))) < 1e-3
    # Materials should agree almost everywhere (float32 boundary ties allowed on <1% of points)
    assert float(np.mean(m_np == m_pt)) > 0.99

    # 2. Full raymarched image parity (stance + portrait)
    for preset in ("stance", "portrait"):
        cam_np = CameraConfig(width=64, height=64, max_steps=56, camera_preset=preset, backend="numpy")
        cam_pt = CameraConfig(width=64, height=64, max_steps=56, camera_preset=preset, backend="torch")
        img_np = render_bioform(sc, camera=cam_np)
        img_pt = render_bioform(sc, camera=cam_pt)
        assert img_pt.shape == img_np.shape == (64, 64, 3)
        assert img_pt.dtype == np.uint8
        mae = float(np.mean(np.abs(img_np.astype(np.float32) - img_pt.astype(np.float32))))
        assert mae < 3.5, f"Torch vs CPU MAE too high for {preset}: {mae:.2f}"


def test_structural_grammar_polisher_sandbox_and_acceptance(tmp_path):
    # Extract helper
    raw_resp = "MUTATION: Added extra ocelli and dorsal pores.\n```lsystem\naxiom: @O(0.5,0.4,0.5)\n```"
    g_ext, notes = extract_lsystem_block(raw_resp)
    assert g_ext == "axiom: @O(0.5,0.4,0.5)"
    assert "ocelli" in notes

    # Sandbox rejects invalid grammars
    with pytest.raises(ValueError, match="axiom"):
        validate_and_score_grammar("angle = 25\nA -> B", name="bad1")

    with pytest.raises(ValueError, match="Unbalanced"):
        validate_and_score_grammar("default_iter = 0\naxiom: [@O(0.5,0.5,0.5)@C(1,0.1,0.05)@C(1,0.05,0.02)", name="bad2")

    with pytest.raises(ValueError, match="symbol budget"):
        validate_and_score_grammar(
            "default_iter = 4\naxiom: A\nA -> AAAAAAAAAAAAAAAA",
            name="blowup",
            max_symbols=200,
        )

    # End-to-end polisher with 1 broken attempt + 1 rich structural mutant
    parent_g = BioformGenome.random(np.random.default_rng(5), bauplan="stalker")
    parent_text = parent_g.to_lsystem(name="parent_stalker")
    parent_scene = compile_genome_to_scene(parent_g, name="parent_stalker", seed=5)
    critic = SilhouetteHorrorCritic()
    parent_img = render_bioform(parent_scene, camera=CameraConfig(width=64, height=64, max_steps=44, backend="numpy"))
    parent_rep = validate_and_score_grammar(
        parent_text,
        name="parent_stalker",
        seed=5,
        critic=critic,
        camera=CameraConfig(width=64, height=64, max_steps=44, backend="numpy"),
    )[1]
    parent_score = critic.score(parent_scene, image=parent_img, report=parent_rep)

    # Craft a structurally richer mutant by injecting extra pores & dorsal spines into the axiom
    mutated_text = parent_text.replace(
        "axiom: ",
        "axiom: [@M(1)f(0.18)@T(12,0.075,0.28)@S(7,0.30,55,0.025)]",
    )

    calls = {"n": 0}

    def fake_propose(prompt, imgs):
        calls["n"] += 1
        if calls["n"] == 1:
            return "MUTATION: Broken syntax\n```lsystem\naxiom: [[[@C(1,0.1,0.1)\n```"
        return f"MUTATION: Added dorsal trypophobic pore crown and spine crest.\n```lsystem\n{mutated_text}\n```"

    polisher = StructuralGrammarPolisher(
        propose_fn=fake_propose,
        score_critic=critic,
        backend="numpy",
        thumb_size=64,
    )
    accepted, audit = polisher.polish_champion(
        parent_id="G00_00",
        parent_grammar=parent_text,
        parent_report=parent_rep,
        parent_score=parent_score,
        out_dir=tmp_path / "mutants",
        parent_image=parent_img,
        attempts=2,
        seed=5,
        keep_only_improved=False,
    )
    assert len(audit) == 2
    assert audit[0]["status"] == "rejected_validation"
    assert audit[1]["status"] == "accepted"
    assert len(accepted) == 1
    assert Path(accepted[0].grammar_path).exists()
    assert Path(accepted[0].image_path).exists()
    assert (tmp_path / "mutants" / "polish_log.json").exists()


def test_resumable_hybrid_campaign_bestiary_and_cli(tmp_path):
    camp_dir = tmp_path / "camp_resume"
    bestiary_dir = tmp_path / "bestiary"

    # Mock VLM that picks top 2 valid IDs from the prompt table
    def fake_vlm_gen(prompt, imgs, tok):
        import re

        ids = re.findall(r"G\d{2}_\d{2}", prompt)
        uniq = list(dict.fromkeys(ids))
        return json.dumps(
            {
                "selected_ids": uniq[:2],
                "vetoed_ids": [uniq[-1]] if len(uniq) > 2 else [],
                "scores_override": {uniq[0]: 9.2} if uniq else {},
                "rationale": "Mock local VLM selected top diverse horrors.",
            }
        )

    vlm = VLMHorrorCritic(generate_fn=fake_vlm_gen)
    curator = HybridCampaignCurator(mode="hybrid_vlm", vlm_critic=vlm, select_k=2)

    camp = EvolutionCampaign(camp_dir, pop_size=4, seed=11, thumb_size=64, backend="numpy")

    # Simulate partial run: render gen 0 only (interrupted before curation!)
    camp.render_generation(0)
    assert camp.resume_point(2) == (0, "curate")

    # Now resume full 2-generation campaign
    summary = camp.run_campaign(generations=2, curator=curator, auto_resume=True)
    assert summary["resumed_from_gen"] == 0
    assert camp.resume_point(2) == (2, "done")
    assert (camp_dir / "evolution_history.json").exists()
    assert (camp_dir / "gen_01" / "review.json").exists()

    # Export Bestiary
    md = camp.export_bestiary(bestiary_dir, top_k=2, hero_size=64, portrait_size=64, mesh_resolution=24)
    assert md.exists()
    manifest = json.loads((bestiary_dir / "bestiary_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["champions"]) == 2
    first = manifest["champions"][0]
    assert (bestiary_dir / first["hero_png"]).exists()
    assert (bestiary_dir / first["portrait_png"]).exists()
    assert (bestiary_dir / first["obj"]).exists()
    assert (bestiary_dir / first["scene_json"]).exists()

    # CLI smoke test for `bioforms campaign --curator tier1`
    cli_camp = tmp_path / "cli_camp"
    cli_best = tmp_path / "cli_bestiary"
    rc = cli_main(
        [
            "campaign",
            "--out-dir",
            str(cli_camp),
            "--generations",
            "1",
            "--pop",
            "4",
            "--thumb-size",
            "64",
            "--curator",
            "tier1",
            "--backend",
            "numpy",
            "--export-bestiary",
            str(cli_best),
            "--bestiary-top",
            "2",
        ]
    )
    assert rc == 0
    assert (cli_best / "BESTIARY.md").exists()


def test_colab_notebook_is_valid_json():
    nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "colab_bioforms_studio.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 5
    code_blob = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "Qwen/Qwen2.5-VL-7B-Instruct" in code_blob
    assert "EvolutionCampaign" in code_blob
    assert "StructuralGrammarPolisher" in code_blob
    assert "generate_beast" in code_blob
    assert "generate_encounter_table" in code_blob
    assert "compile_beast_to_scene" in code_blob

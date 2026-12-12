"""Tests for 3D Gray-Scott Turing textures, armor/mandible primitives, evolution, and MP4 animation."""
from __future__ import annotations

from pathlib import Path
import numpy as np

from bioforms.anatomy import TURING_PRESETS, analyze_bioform, generate_turing_volume, sample_turing_and_grad
from bioforms.cli import build_scene_from_grammar, main as cli_main
from bioforms.evolve import BioformGenome, evaluate_genome, evolve_bioforms


GRAMMARS_DIR = Path(__file__).resolve().parent.parent / "grammars"


def test_turing_volume_is_deterministic_normalized_and_periodic():
    v1 = generate_turing_volume("trypo_pores", grid_size=24, seed=11)
    v2 = generate_turing_volume("trypo_pores", grid_size=24, seed=11)
    assert np.array_equal(v1, v2)
    assert v1.shape == (24, 24, 24)
    assert float(v1.min()) >= 0.0 and float(v1.max()) <= 1.0
    assert float(v1.std()) > 0.05

    pts = np.array([[0.12, 0.34, 0.56], [1.12, 0.34, 0.56]], dtype=np.float64)
    vals, grads = sample_turing_and_grad(pts, v1, scale=1.0)
    # Periodic boundary wrap: x and x+1 must sample identically
    assert np.isclose(vals[0], vals[1], atol=1e-9)
    assert grads.shape == (2, 3)


def test_reaper_grammar_has_shingled_armor_mandibles_and_high_arachnid_score():
    scene = build_scene_from_grammar(GRAMMARS_DIR / "heptamorphoid_reaper.l")
    report = analyze_bioform(scene)

    assert scene.turing_preset == "trypo_pores"
    # 1 cephalothorax + 6 shingled dorsal armor plates + 1 pedicel + 1 biolum tail = 9 ellipsoids
    assert report.ellipsoid_count >= 8
    assert report.ocelli_count == 11
    assert report.limb_groups == 9
    assert report.arachnid_index >= 0.80


def test_genome_mutation_crossover_and_evolution_produce_diverse_elites(tmp_path):
    rng = np.random.default_rng(7)
    g1 = BioformGenome.random(rng)
    g2 = BioformGenome.random(rng)
    child = BioformGenome.crossover(g1, g2, rng).mutate(rng, rate=0.5, strength=0.25)

    spec = evaluate_genome(child, lineage_id="test_child")
    assert 0.0 < spec.fitness <= 1.0
    assert spec.report.capsule_count > 10

    elites, history = evolve_bioforms(generations=3, pop_size=8, elite_count=3, seed=99)
    assert len(elites) == 3
    assert len(history) == 3
    assert elites[0].fitness >= elites[-1].fitness
    # Verify CLI evolve writes standalone .l grammars and log
    out_dir = tmp_path / "evo"
    rc = cli_main(["evolve", "--generations", "2", "--pop", "6", "--top", "2", "--seed", "7", "--out-dir", str(out_dir)])
    assert rc == 0
    assert (out_dir / "evolution_log.json").exists()
    l_files = list(out_dir.glob("*.l"))
    assert len(l_files) == 2
    # Each generated .l file must parse and build cleanly
    sc = build_scene_from_grammar(l_files[0])
    assert len(sc.capsules) > 10


def test_animate_cli_produces_skitter_mp4(tmp_path):
    mp4_out = tmp_path / "reaper_skitter.mp4"
    rc = cli_main([
        "animate",
        str(GRAMMARS_DIR / "heptamorphoid_reaper.l"),
        "--mode", "skitter",
        "--frames", "4",
        "--fps", "8",
        "--width", "96",
        "--height", "96",
        "--out", str(mp4_out),
    ])
    assert rc == 0
    assert mp4_out.exists() and mp4_out.stat().st_size > 1000

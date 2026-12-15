"""Tests for the BeastMaker planetary exobiology generator, 3D L-system compiler, encounter tables, and CLI."""
from __future__ import annotations

import json
import numpy as np

from bioforms.beastmaker import (
    WorldEnvironment,
    compile_beast_to_lsystem,
    compile_beast_to_scene,
    format_encounter_table,
    generate_beast,
    generate_encounter_table,
)
from bioforms.cli import main as cli_main
from bioforms.critic import SilhouetteHorrorCritic
from bioforms.render import CameraConfig, render_bioform


def test_world_environment_uwp_parsing_and_modifiers():
    low_g = WorldEnvironment.from_uwp("X342000-0", world_name="LowGravRock")
    assert low_g.size == 3
    assert low_g.atmosphere == 4
    assert low_g.hydrographics == 2
    assert low_g.gravity_dm == 2
    assert low_g.terrain_dm == -1  # Siz 5-

    high_g_ocean = WorldEnvironment.from_uwp("A9A9888-D", world_name="AbyssalPrime")
    assert high_g_ocean.size == 9
    assert high_g_ocean.atmosphere == 10
    assert high_g_ocean.hydrographics == 9
    assert high_g_ocean.gravity_dm == -1
    # Atm 8+ (-2) + Hyd 6+ (+1) + Hyd 9+ (+1) = 0
    assert high_g_ocean.terrain_dm == 0


def test_generate_beast_deterministic_and_covers_morphologies():
    world = WorldEnvironment.from_uwp("A788899-C", world_name="Regina")
    b1 = generate_beast(seed=101, world=world, terrain="Exotic", niche="Carnivore")
    b2 = generate_beast(seed=101, world=world, terrain="Exotic", niche="Carnivore")
    assert b1.to_dict() == b2.to_dict()
    assert b1.terrain == "Exotic"
    assert b1.niche == "Carnivore"
    assert b1.dimensions.mass_kg > 0.0
    assert b1.dimensions.length_m > 0.0
    assert "Regina" in b1.summary()

    # Check explicit overrides across symmetry, locomotion, profile, skeleton, skin, weapon
    radial_horror = generate_beast(
        seed=77,
        world=world,
        terrain="Exotic",
        niche="Carnivore",
        locomotion="Walker",
        symmetry="Radial",
        limbs_per_group=7,
        profile="Flat",
        skeleton="Segmented Shell",
        skin="Plates",
        weapon="Sting",
    )
    assert radial_horror.structure.symmetry == "Radial"
    assert radial_horror.structure.limbs_per_group == 7
    assert radial_horror.features.weapon == "Sting"
    assert radial_horror.dimensions.profile == "Flat"


def test_compile_beast_to_3d_scene_and_render_across_archetypes():
    critic = SilhouetteHorrorCritic()
    world = WorldEnvironment.from_uwp("A788899-C", world_name="XenoPrime")
    archetypes = [
        dict(seed=11, locomotion="Walker", symmetry="Radial", limbs_per_group=7, skeleton="Exoskeleton", skin="Plates", weapon="Sting"),
        dict(seed=22, locomotion="Flyer", symmetry="Bilateral", profile="Vflat", skeleton="Cartilage Interior", skin="Leather", weapon="Claws"),
        dict(seed=33, locomotion="Swimmer", symmetry="Trilateral", profile="Thin", skeleton="Fluid Interior Sacs", skin="Skin", weapon="Tusks"),
        dict(seed=44, locomotion="Walker", symmetry="Asymmetrical", profile="Globular", skeleton="Bony Interior", skin="Spines", weapon="Thag"),
    ]
    for cfg in archetypes:
        beast = generate_beast(world=world, **cfg)
        grammar = compile_beast_to_lsystem(beast)
        assert "axiom:" in grammar and "B ->" in grammar
        scene = compile_beast_to_scene(beast)
        assert len(scene.capsules) + len(scene.ellipsoids) >= 4
        bmin, bmax = scene.bounds()
        assert np.all(np.isfinite(bmin)) and np.all(np.isfinite(bmax))
        assert "beastmaker" in scene.metadata

        img = render_bioform(scene, camera=CameraConfig(width=64, height=64, max_steps=44, backend="numpy"))
        assert img.shape == (64, 64, 3) and float(img.std()) > 5.0
        score = critic.score(scene, image=img)
        assert 0.0 < score.total <= 1.0


def test_encounter_table_and_beast_cli(tmp_path):
    world = WorldEnvironment.from_uwp("A667899-B", world_name="Vland")
    entries = generate_encounter_table(world=world, terrain="Wetland", seed=55)
    assert len(entries) == 6
    assert [e.niche_code for e in entries] == ["P", "H", "O", "C", "S", "E"]
    assert all(e.beast is not None for e in entries[:5])
    assert entries[5].beast is None and entries[5].event_name
    table_txt = format_encounter_table(entries, world=world, terrain="Wetland")
    assert "Vland" in table_txt and "[EVENT]" in table_txt

    # CLI single beast with PNG + .l + JSON + OBJ
    png_p = tmp_path / "beast.png"
    l_p = tmp_path / "beast.l"
    json_p = tmp_path / "beast.json"
    obj_p = tmp_path / "beast.obj"
    rc = cli_main(
        [
            "beast",
            "--uwp",
            "A788899-C",
            "--world",
            "Regina",
            "--terrain",
            "Exotic",
            "--niche",
            "Carnivore",
            "--symmetry",
            "Radial",
            "--limbs-per-group",
            "7",
            "--seed",
            "42",
            "--width",
            "64",
            "--height",
            "64",
            "--backend",
            "numpy",
            "--out",
            str(png_p),
            "--grammar-out",
            str(l_p),
            "--json-out",
            str(json_p),
            "--export-obj",
            str(obj_p),
            "--resolution",
            "24",
        ]
    )
    assert rc == 0
    assert png_p.exists() and png_p.stat().st_size > 500
    assert l_p.exists() and "axiom:" in l_p.read_text(encoding="utf-8")
    assert json_p.exists() and json.loads(json_p.read_text(encoding="utf-8"))["structure"]["symmetry"] == "Radial"
    assert obj_p.exists() and obj_p.stat().st_size > 500

    # CLI encounter table + contact sheet PNG
    sheet_p = tmp_path / "bet_sheet.png"
    bet_json = tmp_path / "bet.json"
    rc2 = cli_main(
        [
            "beast",
            "--uwp",
            "A788899-C",
            "--world",
            "Regina",
            "--terrain",
            "Exotic",
            "--encounter-table",
            "--width",
            "64",
            "--height",
            "64",
            "--backend",
            "numpy",
            "--out",
            str(sheet_p),
            "--json-out",
            str(bet_json),
        ]
    )
    assert rc2 == 0
    assert sheet_p.exists() and sheet_p.stat().st_size > 1000
    assert len(json.loads(bet_json.read_text(encoding="utf-8"))["entries"]) == 6

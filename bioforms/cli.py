"""Command-line interface for the Bioforms engine."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .lsystem.parser import parse_lsystem_file
from .lsystem.rewriter import LSystemRewriter
from .lsystem.turtle import BioformTurtle
from .anatomy.metrics import analyze_bioform
from .anatomy.primitives import BioformScene
from .anatomy.turing import TURING_PRESETS
from .beastmaker import (
    WorldEnvironment,
    compile_beast_to_lsystem,
    compile_beast_to_scene,
    format_encounter_table,
    generate_beast,
    generate_encounter_table,
)
from .critic import (
    DEFAULT_VLM_MODEL,
    HybridCampaignCurator,
    HybridHorrorCritic,
    SilhouetteHorrorCritic,
    VLMHorrorCritic,
    render_contact_sheet,
)
from .evolve import EvolutionCampaign, StructuralGrammarPolisher, evolve_bioforms
from .evolve.breeder import save_evolved_elites
from .render.raymarch import CameraConfig, render_animation_mp4, render_bioform, save_png
from .render.export import export_capsule_obj, export_sdf_obj, export_sdf_ply


def build_scene_from_grammar(
    grammar_path: str | Path,
    iterations: int | None = None,
    seed: int = 42,
    use_pipe_model: bool = False,
) -> BioformScene:
    path = Path(grammar_path)
    axiom, rules, ctx = parse_lsystem_file(path)
    iters = iterations if iterations is not None else int(ctx.get("default_iter", 3))
    rewriter = LSystemRewriter(rules, ctx, seed=seed)
    derived = rewriter.rewrite(axiom, iterations=iters)
    turtle = BioformTurtle()
    pipe_flag = use_pipe_model or bool(ctx.get("use_pipe_model", 0))
    scene = turtle.interpret(derived, context=ctx, name=path.stem, use_pipe_model=pipe_flag)
    scene.metadata["grammar_file"] = str(path)
    scene.metadata["iterations"] = iters
    scene.metadata["seed"] = seed
    return scene


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="bioforms",
        description="Procedural L-system, SDF, and kinematic engine for alien heptamorphoids and exotic bioforms.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # list
    sub.add_parser("list", help="List bundled bioform grammars")

    # inspect
    p_insp = sub.add_parser("inspect", help="Build a bioform and report morphology & Arachnid-reaction metrics")
    p_insp.add_argument("grammar", help="Path to .l grammar file")
    p_insp.add_argument("--iter", type=int, default=None, help="L-system iterations")
    p_insp.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    p_insp.add_argument("--pipe-model", action="store_true", help="Apply closed-loop Pipe Model thickening")

    # render
    p_ren = sub.add_parser("render", help="Render a deterministic 3D SDF still PNG")
    p_ren.add_argument("grammar", help="Path to .l grammar file")
    p_ren.add_argument("--iter", type=int, default=None)
    p_ren.add_argument("--seed", type=int, default=42)
    p_ren.add_argument("--width", type=int, default=512)
    p_ren.add_argument("--height", type=int, default=512)
    p_ren.add_argument("--azimuth", type=float, default=32.0)
    p_ren.add_argument("--elevation", type=float, default=26.0)
    p_ren.add_argument("--distance-scale", type=float, default=2.55)
    p_ren.add_argument("--no-ground", action="store_true")
    p_ren.add_argument("--pipe-model", action="store_true")
    p_ren.add_argument("--turing", choices=sorted(TURING_PRESETS.keys()), default=None, help="Override 3D Turing surface preset")
    p_ren.add_argument("--lighting", choices=["predator_horror", "clinical"], default="predator_horror")
    p_ren.add_argument("--camera", choices=["stance", "portrait", "top_silhouette"], default="stance")
    p_ren.add_argument("--backend", choices=["auto", "torch", "numpy"], default="auto", help="Raymarch backend")
    p_ren.add_argument("--out", required=True, help="Output PNG path")

    # animate
    p_anim = sub.add_parser("animate", help="Render a kinematic MP4 animation (metachronal / skitter / breathe)")
    p_anim.add_argument("grammar", help="Path to .l grammar file")
    p_anim.add_argument("--iter", type=int, default=None)
    p_anim.add_argument("--seed", type=int, default=42)
    p_anim.add_argument("--mode", choices=["metachronal", "skitter", "breathe"], default="metachronal")
    p_anim.add_argument("--frames", type=int, default=36)
    p_anim.add_argument("--fps", type=int, default=18)
    p_anim.add_argument("--width", type=int, default=384)
    p_anim.add_argument("--height", type=int, default=384)
    p_anim.add_argument("--azimuth", type=float, default=28.0)
    p_anim.add_argument("--elevation", type=float, default=24.0)
    p_anim.add_argument("--turntable", type=float, default=45.0)
    p_anim.add_argument("--turing", choices=sorted(TURING_PRESETS.keys()), default=None)
    p_anim.add_argument("--lighting", choices=["predator_horror", "clinical"], default="predator_horror")
    p_anim.add_argument("--camera", choices=["stance", "portrait", "top_silhouette"], default="stance")
    p_anim.add_argument("--backend", choices=["auto", "torch", "numpy"], default="auto")
    p_anim.add_argument("--out", required=True, help="Output MP4 path")

    # evolve
    p_evo = sub.add_parser("evolve", help="Evolutionarily breed diverse, high-Arachnid-Index alien bioform grammars")
    p_evo.add_argument("--generations", type=int, default=8)
    p_evo.add_argument("--pop", type=int, default=16)
    p_evo.add_argument("--top", type=int, default=4, help="Number of diverse elite species to save")
    p_evo.add_argument("--seed", type=int, default=42)
    p_evo.add_argument("--any-symmetry", action="store_true", help="Do not bias toward 7-fold heptamerous symmetry")
    p_evo.add_argument("--critic", choices=["none", "silhouette", "vlm", "hybrid"], default="none")
    p_evo.add_argument("--render-for-critic", action="store_true", help="Render thumbnail per specimen for visual critics")
    p_evo.add_argument("--vlm-model", default=DEFAULT_VLM_MODEL, help="Local HuggingFace VLM model ID")
    p_evo.add_argument("--no-4bit", action="store_true", help="Disable 4-bit NF4 quantization (use fp16/bf16)")
    p_evo.add_argument("--backend", choices=["auto", "torch", "numpy"], default="auto")
    p_evo.add_argument("--out-dir", default="evolved", help="Directory to save evolved .l grammars and evolution_log.json")
    p_evo.add_argument("--render-top", action="store_true", help="Also render PNG stills for the saved elites")
    p_evo.add_argument("--width", type=int, default=384)
    p_evo.add_argument("--height", type=int, default=384)

    # campaign (resumable Colab/local contact-sheet + local VLM + structural polisher)
    p_camp = sub.add_parser(
        "campaign",
        help="Run or resume a checkpointed contact-sheet evolution campaign with local VLM curation & structural polishing",
    )
    p_camp.add_argument("--out-dir", default="evolved_campaign", help="Persistent campaign directory (e.g. Google Drive path)")
    p_camp.add_argument("--generations", type=int, default=8)
    p_camp.add_argument("--pop", type=int, default=12)
    p_camp.add_argument("--seed", type=int, default=2026)
    p_camp.add_argument("--thumb-size", type=int, default=192)
    p_camp.add_argument("--curator", choices=["hybrid_vlm", "contact_vlm", "tier1"], default="hybrid_vlm")
    p_camp.add_argument("--select-k", type=int, default=4, help="Number of parents selected per generation")
    p_camp.add_argument("--vlm-model", default=DEFAULT_VLM_MODEL, help="Local HuggingFace VLM model ID")
    p_camp.add_argument("--no-4bit", action="store_true", help="Disable 4-bit NF4 quantization (use fp16/bf16)")
    p_camp.add_argument("--polish-every", type=int, default=0, help="Run LLM structural polisher every N generations (0=off)")
    p_camp.add_argument("--no-polish-final", action="store_true", help="Skip final champion structural polishing")
    p_camp.add_argument("--polish-top-k", type=int, default=2, help="Number of top elites to structurally polish")
    p_camp.add_argument("--polish-attempts", type=int, default=2, help="LLM structural mutation attempts per champion")
    p_camp.add_argument("--no-resume", action="store_true", help="Start fresh from generation 0 instead of resuming checkpoints")
    p_camp.add_argument("--export-bestiary", default=None, help="Optional directory to export final Bestiary assets")
    p_camp.add_argument("--bestiary-top", type=int, default=6)
    p_camp.add_argument("--animate-top", type=int, default=0, help="Also render MP4 animations for top N bestiary champions")
    p_camp.add_argument("--backend", choices=["auto", "torch", "numpy"], default="auto")

    # beast (BeastMaker planetary exobiology generator + 3D compiler + encounter tables)
    p_bst = sub.add_parser(
        "beast",
        help="Generate a planetary BeastMaker alien creature (or 6-entry terrain Encounter Table) and optionally render/export it in 3D",
    )
    p_bst.add_argument("--uwp", default="A788899-C", help="Planetary UWP string (e.g. A788899-C, X432000-0)")
    p_bst.add_argument("--world", default="Unnamed World", help="World name")
    p_bst.add_argument("--name", default=None, help="Explicit beast name")
    p_bst.add_argument("--seed", type=int, default=42)
    p_bst.add_argument("--terrain", default=None, help="Native terrain override (e.g. Exotic, Mountain, Ocean, Wetland)")
    p_bst.add_argument("--niche", default=None, help="Ecological niche override (Producer/Herbivore/Omnivore/Carnivore/Scavenger)")
    p_bst.add_argument("--locomotion", default=None, help="Locomotion override (Walker/Flyer/Amphibian/Aquatic/Diver/Swimmer/etc.)")
    p_bst.add_argument("--symmetry", default=None, help="Symmetry override (Asymmetrical/Bilateral/Trilateral/Radial)")
    p_bst.add_argument("--limbs-per-group", type=int, default=None, help="Limbs per group (e.g. 7 for radial heptamorphoid)")
    p_bst.add_argument("--profile", default=None, help="Body profile override (Sheet..Globular)")
    p_bst.add_argument("--skeleton", default=None, help="Skeleton override (e.g. Exoskeleton, Segmented Shell, Fluid Interior Sacs)")
    p_bst.add_argument("--skin", default=None, help="Skin/integument override (e.g. Plates, Spines, Scales, Leather)")
    p_bst.add_argument("--weapon", default=None, help="Weapon override (e.g. Claws, Tusks, Sting, Thag, Horns, Spikes)")
    p_bst.add_argument("--encounter-table", action="store_true", help="Generate a 6-entry terrain Beast Encounter Table (P/H/O/C/S/Event)")
    p_bst.add_argument("--out", default=None, help="Optional PNG render path (or contact sheet PNG when --encounter-table is set)")
    p_bst.add_argument("--grammar-out", default=None, help="Optional output `.l` L-system grammar path")
    p_bst.add_argument("--json-out", default=None, help="Optional output BeastProfile / EncounterTable JSON path")
    p_bst.add_argument("--export-obj", default=None, help="Optional output watertight SDF `.obj` mesh path")
    p_bst.add_argument("--resolution", type=int, default=72, help="Marching Cubes resolution when --export-obj is set")
    p_bst.add_argument("--width", type=int, default=384)
    p_bst.add_argument("--height", type=int, default=384)
    p_bst.add_argument("--lighting", choices=["predator_horror", "clinical"], default="predator_horror")
    p_bst.add_argument("--camera", choices=["stance", "portrait", "top_silhouette"], default="stance")
    p_bst.add_argument("--backend", choices=["auto", "torch", "numpy"], default="auto")

    # export
    p_exp = sub.add_parser("export", help="Export watertight SDF OBJ/PLY and/or Cosmic Engine JSON scene")
    p_exp.add_argument("grammar", help="Path to .l grammar file")
    p_exp.add_argument("--iter", type=int, default=None)
    p_exp.add_argument("--seed", type=int, default=42)
    p_exp.add_argument("--mode", choices=["sdf", "capsules"], default="sdf")
    p_exp.add_argument("--resolution", type=int, default=72, help="Marching Cubes grid resolution")
    p_exp.add_argument("--pipe-model", action="store_true")
    p_exp.add_argument("--out", required=True, help="Output .obj or .ply path")
    p_exp.add_argument("--scene-json", default=None, help="Optional BioformScene JSON interchange path")

    args = parser.parse_args(argv)

    if args.command == "list":
        root = Path(__file__).resolve().parent.parent / "grammars"
        for g in sorted(root.glob("*.l")):
            first_line = ""
            for line in g.read_text(encoding="utf-8").splitlines():
                if line.strip().startswith("#"):
                    first_line = line.strip().lstrip("# ")
                    break
            print(f"  {g.name:<28s} {first_line}")
        return 0

    if args.command == "evolve":
        critic = None
        render_for_critic = bool(args.render_for_critic)
        load_4bit = False if args.no_4bit else None
        if args.critic == "silhouette":
            critic = SilhouetteHorrorCritic()
        elif args.critic == "vlm":
            critic = VLMHorrorCritic(model_name=args.vlm_model, load_in_4bit=load_4bit)
            render_for_critic = True
        elif args.critic == "hybrid":
            vlm = VLMHorrorCritic(model_name=args.vlm_model, load_in_4bit=load_4bit)
            critic = HybridHorrorCritic(vlm_critic=vlm)
            render_for_critic = True

        elites, history = evolve_bioforms(
            generations=args.generations,
            pop_size=args.pop,
            elite_count=args.top,
            seed=args.seed,
            prefer_heptamerous=not args.any_symmetry,
            critic=critic,
            render_for_critic=render_for_critic,
            backend=args.backend,
        )
        saved = save_evolved_elites(elites, history, args.out_dir)
        print(f"Evolution complete ({args.generations} gens x {args.pop} pop). Top {len(elites)} diverse elites:")
        for rank, (spec, g_path) in enumerate(zip(elites, saved), start=1):
            print(
                f"  #{rank} {spec.lineage_id:<14s} fitness={spec.fitness:.3f} "
                f"arachnid={spec.report.arachnid_index:.2f} hept={spec.report.heptamerous_score:.2f} "
                f"limbs={spec.genome.n_limbs} turing={spec.genome.turing_preset} -> {g_path}"
            )
            if args.render_top:
                sc = build_scene_from_grammar(g_path)
                img = render_bioform(
                    sc,
                    camera=CameraConfig(
                        width=args.width,
                        height=args.height,
                        azimuth_deg=28.0,
                        elevation_deg=24.0,
                        backend=args.backend,
                    ),
                )
                png_path = g_path.with_suffix(".png")
                save_png(img, png_path)
                print(f"       rendered {png_path}")
        return 0

    if args.command == "campaign":
        load_4bit = False if args.no_4bit else None
        vlm = None
        if args.curator in ("hybrid_vlm", "contact_vlm"):
            vlm = VLMHorrorCritic(model_name=args.vlm_model, load_in_4bit=load_4bit)

        curator = HybridCampaignCurator(
            mode=args.curator,
            vlm_critic=vlm,
            select_k=args.select_k,
        )
        polisher = None
        if vlm is not None and (args.polish_every > 0 or not args.no_polish_final):
            polisher = StructuralGrammarPolisher(
                vlm_critic=vlm,
                score_critic=SilhouetteHorrorCritic(),
                backend=args.backend,
                thumb_size=args.thumb_size,
            )

        camp = EvolutionCampaign(
            campaign_dir=args.out_dir,
            pop_size=args.pop,
            seed=args.seed,
            thumb_size=args.thumb_size,
            backend=args.backend,
        )

        def _log_gen(gen, sheet_path, specs, dec):
            best = max(specs, key=lambda s: s.fitness)
            print(
                f"[Gen {gen:02d}] best={best.lineage_id} ({best.genome.bauplan}) H={best.fitness:.3f} "
                f"selected={dec.selected_ids} vetoed={dec.vetoed_ids} -> {sheet_path}"
            )

        summary = camp.run_campaign(
            generations=args.generations,
            curator=curator,
            polisher=polisher,
            polish_every=args.polish_every,
            polish_top_k=args.polish_top_k,
            polish_attempts=args.polish_attempts,
            polish_final=not args.no_polish_final,
            auto_resume=not args.no_resume,
            on_generation_complete=_log_gen,
        )
        print(
            f"Campaign complete in {summary['campaign_dir']} "
            f"(resumed_from_gen={summary['resumed_from_gen']}, "
            f"accepted_structural_mutants={len(summary['accepted_mutants'])})"
        )
        if args.export_bestiary:
            md_path = camp.export_bestiary(
                args.export_bestiary,
                top_k=args.bestiary_top,
                animate_top=args.animate_top,
            )
            print(f"Exported Bestiary: {md_path}")
        return 0

    if args.command == "beast":
        world = WorldEnvironment.from_uwp(args.uwp, world_name=args.world)
        if args.encounter_table:
            terrain_name = args.terrain or "Exotic"
            entries = generate_encounter_table(world=world, terrain=terrain_name, seed=args.seed)
            print(format_encounter_table(entries, world=world, terrain=terrain_name))
            if args.json_out:
                import json

                jp = Path(args.json_out)
                jp.parent.mkdir(parents=True, exist_ok=True)
                jp.write_text(
                    json.dumps(
                        {"world": world.to_dict(), "terrain": terrain_name, "entries": [e.to_dict() for e in entries]},
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                print(f"Saved encounter table JSON: {jp}")
            if args.out:
                cam = CameraConfig(
                    width=args.width,
                    height=args.height,
                    lighting_preset=args.lighting,
                    camera_preset=args.camera,
                    backend=args.backend,
                )
                sheet_items = []
                for e in entries:
                    if e.beast is None:
                        continue
                    sc = compile_beast_to_scene(e.beast)
                    img = render_bioform(sc, camera=cam)
                    sub_txt = f"{e.niche_code}:{e.beast.subniche[:10]} {e.beast.structure.overview_code}"
                    sheet_items.append((f"1D={e.roll} {e.beast.structure.symmetry[:5]}", img, sub_txt))
                sheet_path = render_contact_sheet(
                    sheet_items,
                    args.out,
                    cols=min(3, len(sheet_items)),
                    title=f"Beast Encounter Table — {world.world_name} ({world.uwp}) | {terrain_name}",
                )
                print(f"Rendered encounter contact sheet: {sheet_path}")
            return 0

        beast = generate_beast(
            seed=args.seed,
            world=world,
            name=args.name,
            terrain=args.terrain,
            niche=args.niche,
            locomotion=args.locomotion,
            symmetry=args.symmetry,
            limbs_per_group=args.limbs_per_group,
            profile=args.profile,
            skeleton=args.skeleton,
            skin=args.skin,
            weapon=args.weapon,
        )
        print(beast.summary())

        if args.json_out:
            jp = beast.save_json(args.json_out)
            print(f"Saved beast profile JSON: {jp}")

        grammar_text = compile_beast_to_lsystem(beast)
        if args.grammar_out:
            gp = Path(args.grammar_out)
            gp.parent.mkdir(parents=True, exist_ok=True)
            gp.write_text(grammar_text, encoding="utf-8")
            print(f"Saved L-system grammar: {gp}")

        if args.out or args.export_obj:
            sc = compile_beast_to_scene(beast)
            report = analyze_bioform(sc)
            print(report.summary())
            if args.out:
                cam = CameraConfig(
                    width=args.width,
                    height=args.height,
                    lighting_preset=args.lighting,
                    camera_preset=args.camera,
                    backend=args.backend,
                )
                img = render_bioform(sc, camera=cam)
                out_p = save_png(img, args.out)
                print(f"Rendered beast still: {out_p}")
            if args.export_obj:
                sc.ground_to_y0()
                nv, nf = export_sdf_obj(sc, args.export_obj, resolution=args.resolution)
                print(f"Exported watertight mesh: {args.export_obj} ({nv} vertices, {nf} faces)")
        return 0

    scene = build_scene_from_grammar(
        args.grammar,
        iterations=getattr(args, "iter", None),
        seed=getattr(args, "seed", 42),
        use_pipe_model=getattr(args, "pipe_model", False),
    )
    if getattr(args, "turing", None):
        scene.turing_preset = args.turing

    if args.command == "inspect":
        report = analyze_bioform(scene)
        print(report.summary())
        return 0

    if args.command == "render":
        cam = CameraConfig(
            width=args.width,
            height=args.height,
            azimuth_deg=args.azimuth,
            elevation_deg=args.elevation,
            distance_scale=args.distance_scale,
            ground_plane=not args.no_ground,
            lighting_preset=args.lighting,
            camera_preset=args.camera,
            backend=args.backend,
        )
        img = render_bioform(scene, camera=cam)
        out = save_png(img, args.out)
        report = analyze_bioform(scene)
        print(report.summary())
        print(f"Rendered: {out}")
        return 0

    if args.command == "animate":
        cam = CameraConfig(
            width=args.width,
            height=args.height,
            azimuth_deg=args.azimuth,
            elevation_deg=args.elevation,
            lighting_preset=args.lighting,
            camera_preset=args.camera,
            backend=args.backend,
        )
        out = render_animation_mp4(
            scene,
            out_path=args.out,
            frames=args.frames,
            fps=args.fps,
            mode=args.mode,
            turntable_deg=args.turntable,
            camera=cam,
        )
        print(f"Rendered animation: {out}")
        return 0

    if args.command == "export":
        scene.ground_to_y0()
        out_path = Path(args.out)
        if args.mode == "capsules":
            nv, nf = export_capsule_obj(scene, out_path)
        elif out_path.suffix.lower() == ".ply":
            nv, nf = export_sdf_ply(scene, out_path, resolution=args.resolution)
        else:
            nv, nf = export_sdf_obj(scene, out_path, resolution=args.resolution)
        print(f"Exported mesh: {out_path} ({nv} vertices, {nf} faces)")
        if args.scene_json:
            scene.save_json(args.scene_json)
            print(f"Exported scene JSON: {args.scene_json}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())

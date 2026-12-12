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
    p_anim.add_argument("--turntable", type=float, default=45.0)
    p_anim.add_argument("--out", required=True, help="Output MP4 path")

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

    scene = build_scene_from_grammar(
        args.grammar,
        iterations=getattr(args, "iter", None),
        seed=getattr(args, "seed", 42),
        use_pipe_model=getattr(args, "pipe_model", False),
    )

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
        )
        img = render_bioform(scene, camera=cam)
        out = save_png(img, args.out)
        report = analyze_bioform(scene)
        print(report.summary())
        print(f"Rendered: {out}")
        return 0

    if args.command == "animate":
        cam = CameraConfig(width=args.width, height=args.height)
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

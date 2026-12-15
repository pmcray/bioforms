"""Compile BeastMaker ``BeastProfile`` specifications into editable `.l` L-systems and 3D ``BioformScene`` objects."""
from __future__ import annotations

from typing import List, Tuple
import numpy as np

from ..anatomy.primitives import BioformScene
from ..lsystem.parser import parse_lsystem
from ..lsystem.rewriter import LSystemRewriter
from ..lsystem.turtle import BioformTurtle
from .generator import BeastProfile


def _choose_material_and_turing(beast: BeastProfile) -> Tuple[int, int, str, float, float, float, bool]:
    """Map BeastMaker skeleton/skin/fluids to ``(body_mat, limb_mat, turing, smooth_k, rib_freq, rib_amp, auto_web)``."""
    skel = beast.features.skeleton.lower()
    skin = beast.features.skin.lower()
    fluids = beast.features.fluids.lower()

    if "shell" in skel or "plates" in skin:
        return 1, 0, "venom_warning" if beast.niche == "Carnivore" else "labyrinth_carapace", 0.050, 26.0, 0.020, True
    if "exoskeleton" in skel:
        turing = "trypo_pores" if beast.features.armor_value >= 6 else "labyrinth_carapace"
        return 1, 0, turing, 0.055, 24.0, 0.018, True
    if "fluid" in skel or "slime" in fluids or "scum" in fluids:
        return 2, 2, "trypo_pores", 0.088, 12.0, 0.008, True
    if "spines" in skin:
        return 1, 0, "venom_warning", 0.056, 22.0, 0.017, False
    if "scales" in skin:
        return 1, 0, "leopard_chitin", 0.060, 20.0, 0.014, False
    if "pelt" in skin:
        return 6, 0, "labyrinth_carapace", 0.074, 14.0, 0.008, False
    # Bony/Cartilage + Leather/Skin
    return 0, 0, "leopard_chitin", 0.068, 16.0, 0.010, beast.locomotion in ("Flyer", "Flyphib", "Triphibian", "Amphibian")


def _torso_radii(beast: BeastProfile) -> Tuple[float, float, float]:
    """Convert BeastMaker Body Profile into normalized 3D torso ellipsoid radii ``(rx, ry, rz)``."""
    prof = beast.dimensions.profile.lower()
    if prof == "sheet":
        return 0.95, 0.14, 0.92
    if prof == "vflat":
        return 0.80, 0.19, 0.88
    if prof == "flat":
        return 0.72, 0.24, 0.85
    if prof == "vthin":
        return 0.34, 0.28, 1.08
    if prof == "thin":
        return 0.40, 0.32, 0.98
    if prof == "typical":
        return 0.50, 0.36, 0.84
    if prof == "thick":
        return 0.58, 0.42, 0.82
    if prof == "fat":
        return 0.66, 0.48, 0.80
    if prof == "obese":
        return 0.74, 0.54, 0.78
    if prof in ("globular", "max"):
        return 0.76, 0.66, 0.78
    return 0.52, 0.36, 0.84


def _azimuths_for_group(symmetry: str, count: int, is_front: bool, rng: np.random.Generator) -> List[float]:
    """Compute limb attachment azimuth angles (degrees around vertical axis; 0 = forward +Z)."""
    if symmetry == "Bilateral":
        base = 52.0 if is_front else 124.0
        return [base, -base]
    if symmetry == "Trilateral":
        offset = 0.0 if is_front else 60.0
        return [offset + 120.0 * k for k in range(3)]
    if symmetry == "Radial":
        n = max(count, 3)
        offset = 0.0 if is_front else (180.0 / n)
        return [offset + (360.0 / n) * k for k in range(n)]
    # Asymmetrical: uneven chiral spread
    n = max(count, 2)
    step = 360.0 / n
    offset = 18.0 if is_front else 54.0
    return [offset + step * k + float(rng.uniform(-22.0, 22.0)) for k in range(n)]


def _manipulator_tip(manip: str, r: float, is_carnivore: bool) -> str:
    m = manip.lower()
    if m == "tentacles":
        return (
            f"@M(2)@C(0.30,{r:.4f},{r*0.72:.4f})&(26)+(14)"
            f"@C(0.28,{r*0.72:.4f},{r*0.45:.4f})&(32)-(18)"
            f"@C(0.24,{r*0.45:.4f},0.012)"
        )
    if m in ("grippers", "graspers"):
        return (
            f"[@M(4)+(26)@H(0.36,{max(r*0.85,0.016):.4f},-52)]"
            f"[@M(4)-(26)@H(0.36,{max(r*0.85,0.016):.4f},52)]"
        )
    if m in ("hands", "paws"):
        claw = f"@M(4)@H(0.18,{max(r*0.5,0.010):.4f},28)" if is_carnivore else ""
        return (
            f"@J({r*1.15:.4f})"
            f"[+(28)&(14)@C(0.22,{r*0.55:.4f},0.012){claw}]"
            f"[&(10)@C(0.25,{r*0.58:.4f},0.012){claw}]"
            f"[-(28)&(14)@C(0.22,{r*0.55:.4f},0.012){claw}]"
        )
    if m == "sockets":
        return f"@M(2)@J({r*1.55:.4f})f({r*0.8:.4f})@T(5,{max(r*0.55,0.022):.4f},{r*0.95:.4f})"
    return f"@M(4)@H(0.26,{max(r*0.8,0.014):.4f},36)"


def _emit_limb_branch(
    limb_type: str,
    az_deg: float,
    gid: int,
    phase: float,
    limb_mat: int,
    manip: str,
    weapon: str,
    is_front: bool,
    is_carnivore: bool,
    has_spines: bool,
    scale: float,
) -> str:
    """Emit a single L-system bracketed limb branch for code ``A | L | W | F``."""
    r0 = 0.088 * scale
    r1 = r0 * 0.76
    r2 = r0 * 0.50
    r3 = max(r0 * 0.24, 0.015)
    spine_tok = f"@S(4,{0.20*scale:.3f},60)" if has_spines else ""
    claw_tok = f"@M(4)@H({0.30*scale:.3f},{max(r3*0.9,0.014):.4f},38)" if (weapon.lower() == "claws" or is_carnivore) else f"@J({r3*1.2:.4f})"

    if limb_type == "W":
        # Swept articulated wing spar + stretched translucent patagium membrane
        span1 = 0.95 * scale
        span2 = 1.15 * scale
        return (
            f"[/( {az_deg:.1f})@G({gid})@K({phase:.2f},20,0)@M({limb_mat})"
            f"&(68)@C({span1:.3f},{r0*0.85:.4f},{r1*0.75:.4f})@J({r1:.4f})"
            f"&(24)@W({0.78*scale:.3f},0.018)"
            f"@C({span2:.3f},{r1*0.75:.4f},{r3:.4f})"
            f"[+(38)@C({0.68*scale:.3f},{r2:.4f},0.010)@W({0.58*scale:.3f},0.015)]"
            f"[-(32)@C({0.58*scale:.3f},{r2:.4f},0.010)@W({0.52*scale:.3f},0.015)]]"
        )

    if limb_type == "F":
        # Hydrodynamic flipper / paddle
        return (
            f"[/( {az_deg:.1f})@G({gid})@K({phase:.2f},16,0)@M({limb_mat})"
            f"&(86)@C({0.42*scale:.3f},{r0*0.95:.4f},{r1*0.85:.4f})"
            f"@M(2)@O({0.36*scale:.3f},{0.07*scale:.3f},{0.58*scale:.3f})"
            f"&(12)@C({0.46*scale:.3f},{r2:.4f},0.014)]"
        )

    if limb_type == "A":
        # Forward-sweeping raptorial / manipulator arm
        tip = _manipulator_tip(manip, r2, is_carnivore)
        return (
            f"[/( {az_deg:.1f})@G({gid})@K({phase:.2f},14,0)@M({limb_mat})"
            f"&(74)@C({0.48*scale:.3f},{r0*0.92:.4f},{r1:.4f})@J({r0*1.05:.4f}){spine_tok}"
            f"&(36)@K({phase+0.9:.2f},12,0)"
            f"@C({0.72*scale:.3f},{r1:.4f},{r2:.4f})@J({r1*0.95:.4f})"
            f"&(28)@C({0.56*scale:.3f},{r2:.4f},{r3:.4f}){tip}]"
        )

    # Default 'L': crouched walking leg grounded by foot-planting IK
    coxa_pitch = 58.0 if is_front else 64.0
    return (
        f"[/( {az_deg:.1f})@G({gid})@K({phase:.2f},14,0)@M({limb_mat})"
        f"&({coxa_pitch:.1f})@C({0.36*scale:.3f},{r0:.4f},{r1:.4f})@J({r0*1.06:.4f})"
        f"&(-8)@C({0.95*scale:.3f},{r1:.4f},{r2:.4f})@J({r1*1.08:.4f}){spine_tok}"
        f"&(82)@K({phase+1.1:.2f},11,0)"
        f"@C({1.08*scale:.3f},{r2:.4f},{r3:.4f})@J({r2*0.95:.4f})"
        f"&(32)@C({0.84*scale:.3f},{r3:.4f},{max(r3*0.75,0.012):.4f}){claw_tok}]"
    )


def compile_beast_to_lsystem(beast: BeastProfile) -> str:
    """Compile a ``BeastProfile`` into a complete, human-editable `.l` L-system grammar."""
    rng = np.random.default_rng(beast.seed * 37 + 13)
    body_mat, limb_mat, turing_preset, smooth_k, rib_freq, rib_amp, auto_web = _choose_material_and_turing(beast)
    rx, ry, rz = _torso_radii(beast)

    s = beast.structure
    f = beast.features
    is_carn = beast.niche == "Carnivore"
    has_spines = f.skin.lower() == "spines" or f.weapon.lower() in ("spikes", "quills")
    is_armored = f.armor_value >= 5 or "shell" in f.skeleton.lower() or "plates" in f.skin.lower()
    is_aquatic_only = beast.locomotion in ("Swimmer", "Diver", "Aquatic", "Drifter")
    has_walking_legs = any(c in ("L", "M") for c in (s.front_limbs + s.rear_limbs))
    plant_feet = has_walking_legs and not is_aquatic_only

    # Vertical vs horizontal body offset height
    elev_y = 1.48 if s.stance == "vertical" else 1.25
    turing_seed = (beast.seed % 97) + 3

    tokens: List[str] = []

    # 1. Core Torso (+ braincase dome if TB/TBS, + shingled dorsal armor if armored, + dermal pores if fleshy/exotic)
    tokens.append(f"@M({body_mat})@O({rx:.3f},{ry:.3f},{rz:.3f})")

    if "B" in s.torso_code:
        # Swollen dorsal torso brain-dome
        tokens.append(f"[f({ry*0.78:.3f})@M({body_mat})@O({rx*0.62:.3f},{ry*0.58:.3f},{rz*0.55:.3f})]")

    if is_armored:
        n_plates = min(max(3 + f.armor_value // 2, 4), 7)
        tokens.append(
            f"[&(92)|(180)f({rz*0.20:.3f})@M(1)@P({n_plates},{rx*1.05:.3f},{rz*0.26:.3f},10.0)]"
        )

    if "fluid" in f.skeleton.lower() or turing_preset == "trypo_pores" or beast.terrain == "Exotic":
        n_pores = 11 if "fluid" in f.skeleton.lower() else 7
        tokens.append(f"[f({ry*0.88:.3f})@T({n_pores},{min(rx*0.12,0.068):.3f},{rx*0.55:.3f})]")

    if has_spines:
        tokens.append(f"[f({ry*0.85:.3f})@S(6,{0.28:.3f},52,0.022)]")

    # 2. Head & Senses (HBS, HS, or headless N+TBS)
    ocelli_n = 7 if s.symmetry in ("Radial", "Asymmetrical") else (5 if is_carn else 3)
    ocelli_r = 0.052 if is_carn else 0.044
    if s.has_head:
        head_rx = rx * (0.58 if s.brain_in_head else 0.42)
        head_ry = ry * (0.64 if s.brain_in_head else 0.46)
        head_rz = rz * (0.44 if s.brain_in_head else 0.34)
        neck_len = rz * 0.72
        head_branch = [
            f"&(86)f({neck_len:.3f})@M({body_mat})@C({rz*0.34:.3f},{rx*0.36:.4f},{head_rx*0.78:.4f})",
            f"@O({head_rx:.3f},{head_ry:.3f},{head_rz:.3f})",
            f"[f({head_rz*0.82:.3f})@E({ocelli_n},{ocelli_r:.3f},{head_rx*0.62:.3f})]",
        ]
        # Anterior cranial weapons (Tusks, Teeth, Mouth, Horns, Antlers)
        w = f.weapon.lower()
        if w in ("tusks", "teeth", "mouth"):
            m_len = 0.62 if w == "tusks" else 0.44
            m_curve = 58.0 if w == "tusks" else 68.0
            head_branch.append(f"[+(24)f({head_rx*0.65:.3f})@M(4)@H({m_len:.3f},0.052,-{m_curve:.1f})]")
            head_branch.append(f"[-(24)f({head_rx*0.65:.3f})@M(4)@H({m_len:.3f},0.052,{m_curve:.1f})]")
        elif w in ("horns", "antlers"):
            fork = f"[+(35)@C(0.32,0.030,0.010)][-(35)@C(0.32,0.030,0.010)]" if w == "antlers" else ""
            head_branch.append(f"[^(48)+(26)@M(4)@C(0.54,0.052,0.018){fork}]")
            head_branch.append(f"[^(48)-(26)@M(4)@C(0.54,0.052,0.018){fork}]")
        # Anterior Proboscis or Antennae from Head
        if s.tail_code == "P":
            head_branch.append(
                f"f({head_rz*0.72:.3f})@M(2)@C(0.38,0.068,0.052)&(22)@C(0.36,0.052,0.038)&(24)@C(0.32,0.038,0.024)"
            )
        elif s.tail_code == "A":
            head_branch.append(f"[^(32)+(28)@M(0)@C(0.60,0.026,0.014)&(18)@C(0.55,0.014,0.008)]")
            head_branch.append(f"[^(32)-(28)@M(0)@C(0.60,0.026,0.014)&(18)@C(0.55,0.014,0.008)]")
        tokens.append("[" + "".join(head_branch) + "]")
    else:
        # Headless (N+TBS): ocelli and anterior weapons embedded directly into anterior torso!
        face_branch = [
            f"&(90)f({rz*0.92:.3f})@E({max(ocelli_n, 7)},{ocelli_r*1.12:.3f},{rx*0.58:.3f})",
        ]
        if f.weapon.lower() in ("tusks", "teeth", "mouth"):
            face_branch.append(f"[+(28)f({rx*0.48:.3f})@M(4)@H(0.56,0.054,-62.0)]")
            face_branch.append(f"[-(28)f({rx*0.48:.3f})@M(4)@H(0.56,0.054,62.0)]")
        if s.tail_code == "P":
            face_branch.append("@M(2)@C(0.42,0.072,0.054)&(20)@C(0.38,0.054,0.032)&(22)@C(0.34,0.032,0.018)")
        elif s.tail_code == "A":
            face_branch.append("[^(30)+(32)@M(0)@C(0.65,0.026,0.012)&(20)@C(0.55,0.012,0.007)]")
            face_branch.append("[^(30)-(32)@M(0)@C(0.65,0.026,0.012)&(20)@C(0.55,0.012,0.007)]")
        tokens.append("[" + "".join(face_branch) + "]")

    # 3. Limb Groups (Front CD and Rear EF)
    gid = 1
    limb_specs: List[Tuple[str, bool, float]] = []
    for ch in s.front_limbs:
        if ch == "M":
            limb_specs.extend([("L", True, 0.92), ("L", True, 0.86)])
        elif ch != "N":
            limb_specs.append((ch, True, 1.0))
    for ch in s.rear_limbs:
        if ch == "M":
            limb_specs.extend([("L", False, 0.96), ("L", False, 0.88)])
        elif ch != "N":
            limb_specs.append((ch, False, 1.0))

    # Guarantee producers / limbless drifters still have rich organic tendrils/fronds
    if not limb_specs:
        limb_specs = [("A", True, 0.85)]

    n_rows = len(limb_specs)
    for row_idx, (ltype, is_front, sc_mult) in enumerate(limb_specs):
        # Offset attachment longitudinally along torso Z when multiple rows exist
        z_frac = (0.45 - 0.90 * (row_idx / max(n_rows - 1, 1))) if n_rows > 1 else (0.25 if is_front else -0.25)
        z_off = rz * z_frac * 0.65
        az_list = _azimuths_for_group(s.symmetry, s.limbs_per_group, is_front=is_front, rng=rng)
        for k, az in enumerate(az_list):
            phase = (2.0 * np.pi * (row_idx * len(az_list) + k)) / max(n_rows * len(az_list), 1)
            branch = _emit_limb_branch(
                limb_type=ltype,
                az_deg=az,
                gid=gid,
                phase=phase,
                limb_mat=limb_mat,
                manip=f.manipulators,
                weapon=f.weapon,
                is_front=is_front,
                is_carnivore=is_carn,
                has_spines=has_spines,
                scale=sc_mult,
            )
            if abs(z_off) > 0.04:
                pitch_dir = "&(90)" if z_off > 0 else "^(90)"
                tokens.append(f"[{pitch_dir}f({abs(z_off):.3f}){'^' if z_off > 0 else '&'}(90){branch}]")
            else:
                tokens.append(branch)
            gid += 1

    # 4. Posterior Tail / Stinger / Thagomizer
    w_low = f.weapon.lower()
    if w_low == "sting":
        # Overhead scorpion stinger arc
        tokens.append(
            f"[&(100)|(180)f({rz*0.82:.3f})@G({gid})@K(0.4,12,0)@M({body_mat})"
            f"^(28)@C(0.45,0.12,0.095)^(32)@C(0.44,0.095,0.072)^(36)@C(0.40,0.072,0.052)"
            f"@M(5)@J(0.068)@M(4)@H(0.42,0.040,54)]"
        )
    elif w_low == "thag":
        # Heavy spiked thagomizer tail
        tokens.append(
            f"[&(96)|(180)f({rz*0.84:.3f})@G({gid})@K(0.8,14,1)@M({body_mat})"
            f"@C(0.55,0.14,0.10)&(10)@C(0.55,0.10,0.072)@S(4,0.36,68,0.028)"
            f"&(8)@C(0.48,0.072,0.036)@S(4,0.32,64,0.024)]"
        )
    elif s.tail_code == "T":
        tokens.append(
            f"[&(98)|(180)f({rz*0.84:.3f})@G({gid})@K(0.6,12,1)@M({body_mat})"
            f"@C(0.50,0.11,0.08)&(12)@C(0.48,0.08,0.048)&(14)@C(0.45,0.048,0.018)]"
        )
    elif s.tail_code == "M":
        # Prehensile manipulator tail
        tokens.append(
            f"[&(96)|(180)f({rz*0.84:.3f})@G({gid})@K(0.6,16,0)@M({body_mat})"
            f"^(18)@C(0.48,0.10,0.075)^(24)@C(0.46,0.075,0.052)^(26)@C(0.42,0.052,0.030)"
            f"@M(4)@H(0.32,0.030,62)]"
        )
    elif s.tail_code == "V":
        tokens.append(
            f"[&(102)|(180)f({rz*0.84:.3f})@M({body_mat})@C(0.28,0.09,0.03)]"
        )

    lines = [
        f"# BeastMaker Alien Bioform: {beast.name}",
        f"# World: {beast.world.world_name} (UWP {beast.world.uwp}) | Terrain: {beast.terrain} | Locomotion: {beast.locomotion}",
        f"# Niche: {beast.niche} ({beast.subniche}) | Structure: {s.overview_code} ({s.symmetry}, {s.limbs_per_group}x/group)",
        f"# Features: Skeleton={f.skeleton} | Skin={f.skin} (AV {f.armor_value}) | Weapon={f.weapon} | Manipulators={f.manipulators}",
        f"# Size: {beast.dimensions.size_code} ({beast.dimensions.length_m:.2f}m, {beast.dimensions.profile}, {beast.dimensions.mass_kg:.1f} kg)",
        "",
        "default_iter = 1",
        "angle = 30.0",
        f"smooth_k = {smooth_k:.4f}",
        f"chitin_rib_freq = {rib_freq:.2f}",
        f"chitin_rib_amp = {rib_amp:.4f}",
        f"turing_preset = {turing_preset}",
        f"turing_seed = {turing_seed}",
        f"auto_webbing = {1 if auto_web else 0}",
        "web_thickness = 0.0170",
        f"plant_feet = {1 if plant_feet else 0}",
        "",
        f"axiom: f({elev_y:.2f})B",
        "",
        "B -> " + "".join(tokens),
        "",
    ]
    return "\n".join(lines)


def compile_beast_to_scene(beast: BeastProfile) -> BioformScene:
    """Compile a ``BeastProfile`` all the way into a 3D ``BioformScene`` ready for rendering/export."""
    grammar = compile_beast_to_lsystem(beast)
    axiom, rules, ctx = parse_lsystem(grammar)
    iters = int(ctx.get("default_iter", 1))
    derived = LSystemRewriter(rules, ctx, seed=beast.seed).rewrite(axiom, iterations=iters)
    scene = BioformTurtle().interpret(derived, context=ctx, name=beast.name)
    scene.metadata["beastmaker"] = beast.to_dict()
    return scene

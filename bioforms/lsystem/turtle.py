"""Extended 3D Exotic-Anatomy Turtle Interpreter for ABOP + Heptamorphoid L-systems."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np

from .symbol import LSystemContext, Symbol
from ..anatomy.primitives import (
    BioformScene,
    DermalPore,
    Ellipsoid,
    JointNode,
    KinematicBinding,
    MAT_CHITIN,
    MAT_CLAW,
    MAT_MEMBRANE,
    MAT_OCELLUS,
    Ocellus,
    TaperedCapsule,
    WebMembrane,
)
from ..biosim.tropism import TropismConfig, apply_tropism_to_heading
from ..biosim.metabolism import apply_pipe_model
from ..biosim.ik import plant_feet_to_substrate


def _rot_matrix(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    n = float(np.linalg.norm(axis))
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    ax = axis / n
    c = float(np.cos(angle_rad))
    s = float(np.sin(angle_rad))
    t = 1.0 - c
    x, y, z = ax
    return np.array(
        [
            [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
            [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
            [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
        ],
        dtype=np.float64,
    )


@dataclass
class TurtleState:
    position: np.ndarray
    heading: np.ndarray  # Forward (+Y initially)
    left: np.ndarray     # Left (+X initially)
    up: np.ndarray       # Up (+Z initially)
    radius: float = 0.08
    material: int = MAT_CHITIN
    branch_depth: int = 0
    limb_group: int = 0
    parent_seg_id: Optional[int] = None
    last_heading: Optional[np.ndarray] = None
    last_start: Optional[np.ndarray] = None
    kinematics: List[KinematicBinding] = field(default_factory=list)

    def copy(self) -> "TurtleState":
        return TurtleState(
            position=self.position.copy(),
            heading=self.heading.copy(),
            left=self.left.copy(),
            up=self.up.copy(),
            radius=float(self.radius),
            material=self.material,
            branch_depth=self.branch_depth,
            limb_group=self.limb_group,
            parent_seg_id=self.parent_seg_id,
            last_heading=None if self.last_heading is None else self.last_heading.copy(),
            last_start=None if self.last_start is None else self.last_start.copy(),
            kinematics=[k.copy() for k in self.kinematics],
        )


class BioformTurtle:
    """Interprets L-system symbol streams into an articulated ``BioformScene``.

    Supported symbols:
    - Standard ABOP 3D turtle: ``F(l)``, ``f(l)``, ``+(a)``, ``-(a)``, ``&(a)``,
      ``^(a)``, ``/(a)``, ``\\(a)``, ``|``, ``$``, ``[``, ``]``, ``!(r)``,
      ``{``, ``.``, ``}``
    - Exotic / Arachnid anatomy extensions:
      - ``@C(len, r0, r1)`` — tapered chitinous capsule segment
      - ``@J(r)`` — swollen articulated joint condyle
      - ``@O(rx, ry, rz)`` — oriented carapace / organ ellipsoid
      - ``@S(n, len, angle_deg)`` — whorl of ``n`` sharp sensory spines / setae
      - ``@E(n, r, spread_deg)`` — cluster of ``n`` glossy obsidian ocelli
      - ``@M(mat_id)`` — switch active material ID
      - ``@K(phase, amp_deg, axis)`` — bind kinematic joint oscillation to subtree
      - ``@G(group_id)`` — explicitly set limb group ID (for radial heptamorphoids)
    """

    def __init__(
        self,
        default_angle: float = 25.7,
        default_length: float = 1.0,
        default_radius: float = 0.08,
        tropism: Optional[TropismConfig] = None,
    ) -> None:
        self.default_angle = float(default_angle)
        self.default_length = float(default_length)
        self.default_radius = float(default_radius)
        self.tropism = tropism

    def interpret(
        self,
        symbols: List[Symbol],
        context: Optional[LSystemContext] = None,
        name: str = "bioform",
        use_pipe_model: bool = False,
        pipe_blend: float = 1.0,
    ) -> BioformScene:
        angle = self.default_angle
        length = self.default_length
        radius = self.default_radius
        tropism = self.tropism
        smooth_k = 0.08
        rib_freq = 18.0
        rib_amp = 0.012
        pipe_exp = 2.0
        turing_preset = "labyrinth_carapace"
        turing_seed = 7
        auto_webbing = False
        web_thickness = 0.016
        plant_feet = False

        if context is not None:
            angle = float(context.get("angle", angle))
            length = float(context.get("length", length))
            radius = float(context.get("radius", context.get("width", radius * 2.0) * 0.5))
            smooth_k = float(context.get("smooth_k", smooth_k))
            rib_freq = float(context.get("chitin_rib_freq", rib_freq))
            rib_amp = float(context.get("chitin_rib_amp", rib_amp))
            pipe_exp = float(context.get("pipe_exponent", pipe_exp))
            turing_preset = str(context.get("turing_preset", turing_preset))
            turing_seed = int(float(context.get("turing_seed", turing_seed)))
            auto_webbing = bool(int(float(context.get("auto_webbing", 0))))
            web_thickness = float(context.get("web_thickness", web_thickness))
            plant_feet = bool(int(float(context.get("plant_feet", 0))))
            if tropism is None:
                grav = float(context.get("gravity", 0.0))
                photo = float(context.get("phototropism", 0.0))
                sub = float(context.get("substrate_attraction", 0.0))
                sub_y = float(context.get("substrate_y", 0.0))
                sub_r = float(context.get("substrate_min_radius", 0.6))
                if any(abs(v) > 1e-9 for v in (grav, photo, sub)):
                    tropism = TropismConfig(
                        gravity=grav,
                        phototropism=photo,
                        substrate_attraction=sub,
                        substrate_y=sub_y,
                        substrate_min_radius=sub_r,
                    )

        scene = BioformScene(
            name=name,
            smooth_k=smooth_k,
            chitin_rib_freq=rib_freq,
            chitin_rib_amp=rib_amp,
            turing_preset=turing_preset,
            turing_seed=turing_seed,
            metadata=dict(context.metadata) if context is not None else {},
        )
        if context is not None:
            scene.metadata["variables"] = dict(context.variables)

        state = TurtleState(
            position=np.array([0.0, 0.0, 0.0], dtype=np.float64),
            heading=np.array([0.0, 1.0, 0.0], dtype=np.float64),
            left=np.array([1.0, 0.0, 0.0], dtype=np.float64),
            up=np.array([0.0, 0.0, 1.0], dtype=np.float64),
            radius=radius,
        )
        stack: List[TurtleState] = []
        current_poly: Optional[List[List[float]]] = None
        next_seg_id = 0
        auto_limb_counter = 0

        def _rotate(axis_vec: np.ndarray, deg: float) -> None:
            R = _rot_matrix(axis_vec, np.radians(deg))
            state.heading = R @ state.heading
            state.left = R @ state.left
            state.up = R @ state.up
            # Re-orthonormalize
            state.heading /= np.linalg.norm(state.heading)
            state.left -= np.dot(state.left, state.heading) * state.heading
            state.left /= np.linalg.norm(state.left)
            state.up = np.cross(state.heading, state.left)
            state.up /= np.linalg.norm(state.up)

        def _apply_tropism_step() -> None:
            if tropism is None:
                return
            state.heading, state.left, state.up = apply_tropism_to_heading(
                state.position,
                state.heading,
                state.left,
                state.up,
                tropism,
                branch_depth=state.branch_depth,
            )

        def _emit_capsule(seg_len: float, r0: float, r1: float, is_spine: bool = False) -> None:
            nonlocal next_seg_id
            if not is_spine:
                _apply_tropism_step()
            start = state.position.copy()
            end = start + state.heading * seg_len

            # Record joint bend acuity if heading bent significantly from previous segment
            if not is_spine and state.last_heading is not None:
                dot = float(np.clip(np.dot(state.last_heading, state.heading), -1.0, 1.0))
                bend_deg = float(np.degrees(np.arccos(dot)))
                if bend_deg >= 20.0:
                    scene.joints.append(
                        JointNode(
                            pos=start.copy(),
                            radius=max(r0, 0.02) * 1.15,
                            material=state.material,
                            limb_group=state.limb_group,
                            bend_angle_deg=bend_deg,
                            kinematics=[k.copy() for k in state.kinematics],
                        )
                    )
                if auto_webbing and bend_deg >= 52.0 and state.last_start is not None:
                    a_pt = start + (state.last_start - start) * 0.34
                    c_pt = start + (end - start) * 0.34
                    scene.membranes.append(
                        WebMembrane(
                            a=a_pt,
                            b=start.copy(),
                            c=c_pt,
                            thickness=web_thickness,
                            material=MAT_MEMBRANE,
                            limb_group=state.limb_group,
                            kinematics=[k.copy() for k in state.kinematics],
                        )
                    )

            seg = TaperedCapsule(
                seg_id=next_seg_id,
                parent_id=state.parent_seg_id,
                start=start,
                end=end,
                r0=max(float(r0), 0.005),
                r1=max(float(r1), 0.005),
                material=MAT_CLAW if is_spine else state.material,
                branch_depth=state.branch_depth,
                limb_group=state.limb_group,
                is_spine=is_spine,
                kinematics=[k.copy() for k in state.kinematics],
            )
            scene.capsules.append(seg)
            if not is_spine:
                state.last_start = start.copy()
                state.position = end
                state.parent_seg_id = next_seg_id
                state.last_heading = state.heading.copy()
                state.radius = max(float(r1), 0.005)
            next_seg_id += 1

        for sym in symbols:
            ch = sym.char
            p = sym.params

            if ch == "F":
                seg_len = p[0] if p else length
                r0 = state.radius
                r1 = p[1] if len(p) >= 2 else r0 * 0.92
                _emit_capsule(seg_len, r0, r1, is_spine=False)

            elif ch == "@C":
                seg_len = p[0] if len(p) >= 1 else length
                r0 = p[1] if len(p) >= 2 else state.radius
                r1 = p[2] if len(p) >= 3 else r0 * 0.7
                _emit_capsule(seg_len, r0, r1, is_spine=False)

            elif ch == "f":
                seg_len = p[0] if p else length
                state.position = state.position + state.heading * seg_len

            elif ch == "+":
                _rotate(state.up, p[0] if p else angle)
            elif ch == "-":
                _rotate(state.up, -(p[0] if p else angle))
            elif ch == "&":
                _rotate(state.left, p[0] if p else angle)
            elif ch == "^":
                _rotate(state.left, -(p[0] if p else angle))
            elif ch == "/":
                _rotate(state.heading, p[0] if p else angle)
            elif ch == "\\":
                _rotate(state.heading, -(p[0] if p else angle))
            elif ch == "|":
                _rotate(state.up, 180.0)
            elif ch == "$":
                # Roll turtle so Left is horizontal (ABOP §2.2)
                world_up = np.array([0.0, 1.0, 0.0])
                new_left = np.cross(world_up, state.heading)
                nl_norm = float(np.linalg.norm(new_left))
                if nl_norm > 1e-6:
                    state.left = new_left / nl_norm
                    state.up = np.cross(state.heading, state.left)
                    state.up /= np.linalg.norm(state.up)

            elif ch == "[":
                stack.append(state.copy())
                state.branch_depth += 1
                if state.branch_depth == 1 and state.limb_group == 0:
                    auto_limb_counter += 1
                    state.limb_group = auto_limb_counter

            elif ch == "]":
                if stack:
                    state = stack.pop()

            elif ch == "!":
                if p:
                    state.radius = max(float(p[0]), 0.005)

            elif ch == "@M":
                if p:
                    state.material = int(round(p[0]))

            elif ch == "@G":
                if p:
                    state.limb_group = int(round(p[0]))

            elif ch == "@J":
                jr = float(p[0]) if p else state.radius * 1.45
                scene.joints.append(
                    JointNode(
                        pos=state.position.copy(),
                        radius=max(jr, 0.01),
                        material=state.material,
                        limb_group=state.limb_group,
                        bend_angle_deg=0.0,
                        kinematics=[k.copy() for k in state.kinematics],
                    )
                )

            elif ch == "@O":
                rx = float(p[0]) if len(p) >= 1 else state.radius * 2.0
                ry = float(p[1]) if len(p) >= 2 else rx * 1.4
                rz = float(p[2]) if len(p) >= 3 else rx
                basis = np.column_stack([state.left, state.heading, state.up])
                scene.ellipsoids.append(
                    Ellipsoid(
                        pos=state.position.copy(),
                        radii=np.array([rx, ry, rz], dtype=np.float64),
                        basis=basis,
                        material=state.material,
                        limb_group=state.limb_group,
                        kinematics=[k.copy() for k in state.kinematics],
                    )
                )

            elif ch == "@P":
                # Overlapping segmented thoracic / abdominal armor tergite plates
                # @P(count, width, step_len, arch_deg)
                n_plates = max(int(round(p[0])) if len(p) >= 1 else 5, 1)
                w_base = float(p[1]) if len(p) >= 2 else max(state.radius * 4.0, 0.35)
                step_l = float(p[2]) if len(p) >= 3 else w_base * 0.42
                arch_deg = float(p[3]) if len(p) >= 4 else 14.0
                for k in range(n_plates):
                    frac = k / float(max(n_plates - 1, 1))
                    # Spindle profile: swells through mid-abdomen, tapers sharply at rear
                    profile = 0.62 + 0.55 * np.sin(np.pi * (0.15 + 0.78 * frac))
                    rx = w_base * profile
                    ry = step_l * 0.78
                    rz = w_base * profile * 0.56
                    # Slight shingled dorsal overlap pitch
                    R_shingle = _rot_matrix(state.left, np.radians(-arch_deg))
                    plate_basis = R_shingle @ np.column_stack([state.left, state.heading, state.up])
                    scene.ellipsoids.append(
                        Ellipsoid(
                            pos=state.position.copy(),
                            radii=np.array([rx, ry, rz], dtype=np.float64),
                            basis=plate_basis,
                            material=state.material,
                            limb_group=state.limb_group,
                            kinematics=[kb.copy() for kb in state.kinematics],
                        )
                    )
                    if k < n_plates - 1:
                        _rotate(state.left, arch_deg * 0.32)
                        state.position = state.position + state.heading * step_l

            elif ch == "@H":
                # Curved serrated hooked mandible / fang / tarsal sickle claw
                # @H(length, base_radius, curve_deg)
                tot_len = float(p[0]) if len(p) >= 1 else 0.55
                r_base = float(p[1]) if len(p) >= 2 else max(state.radius * 0.9, 0.03)
                curve_deg = float(p[2]) if len(p) >= 3 else 58.0
                n_segs = 3
                seg_l = tot_len / n_segs
                step_ang = curve_deg / n_segs
                for k in range(n_segs):
                    r0 = r_base * (1.0 - 0.28 * k)
                    r1 = max(r_base * (1.0 - 0.31 * (k + 1)), 0.005)
                    start = state.position.copy()
                    end = start + state.heading * seg_l
                    scene.capsules.append(
                        TaperedCapsule(
                            seg_id=next_seg_id,
                            parent_id=state.parent_seg_id,
                            start=start,
                            end=end,
                            r0=r0,
                            r1=r1,
                            material=MAT_CLAW,
                            branch_depth=state.branch_depth,
                            limb_group=state.limb_group,
                            is_spine=False,
                            kinematics=[kb.copy() for kb in state.kinematics],
                        )
                    )
                    state.parent_seg_id = next_seg_id
                    next_seg_id += 1
                    # Inner serrated denticle tooth along the concave edge
                    if k < n_segs - 1:
                        tooth_dir = (
                            np.sign(curve_deg if curve_deg != 0 else 1.0) * state.left * 0.85
                            + state.heading * 0.35
                        )
                        tooth_dir /= np.linalg.norm(tooth_dir)
                        t_start = 0.5 * (start + end)
                        t_end = t_start + tooth_dir * (r0 * 2.1)
                        scene.capsules.append(
                            TaperedCapsule(
                                seg_id=next_seg_id,
                                parent_id=state.parent_seg_id,
                                start=t_start,
                                end=t_end,
                                r0=max(r0 * 0.38, 0.008),
                                r1=0.004,
                                material=MAT_CLAW,
                                branch_depth=state.branch_depth + 1,
                                limb_group=state.limb_group,
                                is_spine=True,
                                kinematics=[kb.copy() for kb in state.kinematics],
                            )
                        )
                        next_seg_id += 1
                    state.position = end
                    _rotate(state.up, step_ang)

            elif ch == "@S":
                # Emit a radial whorl of sharp sensory spines / setae around current axis
                n_spines = int(round(p[0])) if len(p) >= 1 else 5
                s_len = float(p[1]) if len(p) >= 2 else state.radius * 3.5
                s_pitch = float(p[2]) if len(p) >= 3 else 55.0
                s_rad = float(p[3]) if len(p) >= 4 else max(state.radius * 0.28, 0.012)
                for k in range(max(n_spines, 1)):
                    az = 2.0 * np.pi * k / max(n_spines, 1)
                    radial_dir = np.cos(az) * state.left + np.sin(az) * state.up
                    pitch_rad = np.radians(s_pitch)
                    spine_dir = np.cos(pitch_rad) * state.heading + np.sin(pitch_rad) * radial_dir
                    spine_dir /= np.linalg.norm(spine_dir)
                    start = state.position + radial_dir * (state.radius * 0.65)
                    end = start + spine_dir * s_len
                    scene.capsules.append(
                        TaperedCapsule(
                            seg_id=next_seg_id,
                            parent_id=state.parent_seg_id,
                            start=start,
                            end=end,
                            r0=s_rad,
                            r1=max(s_rad * 0.18, 0.005),
                            material=MAT_CLAW,
                            branch_depth=state.branch_depth + 1,
                            limb_group=state.limb_group,
                            is_spine=True,
                            kinematics=[kb.copy() for kb in state.kinematics],
                        )
                    )
                    next_seg_id += 1

            elif ch == "@E":
                # Clustered obsidian ocelli (eyes) arranged in an eerie heptamerous/arachnid arc
                n_eyes = int(round(p[0])) if len(p) >= 1 else 7
                eye_r = float(p[1]) if len(p) >= 2 else max(state.radius * 0.35, 0.03)
                spread_r = float(p[2]) if len(p) >= 3 else eye_r * 3.2
                # Central dominant ocellus + surrounding asymmetric ring
                for k in range(max(n_eyes, 1)):
                    if k == 0 and n_eyes >= 5:
                        offset = state.heading * (spread_r * 0.15)
                        r_k = eye_r * 1.25
                    else:
                        ring_count = max(n_eyes - (1 if n_eyes >= 5 else 0), 1)
                        ring_idx = k - (1 if n_eyes >= 5 else 0)
                        az = 2.0 * np.pi * ring_idx / ring_count + 0.25
                        rad_mod = spread_r * (0.85 + 0.22 * np.sin(ring_idx * 2.1))
                        offset = (
                            np.cos(az) * state.left * rad_mod
                            + np.sin(az) * state.up * (rad_mod * 0.68)
                            + state.heading * (spread_r * 0.08 * np.cos(az))
                        )
                        r_k = eye_r * (0.72 + 0.38 * (ring_idx % 2))
                    scene.ocelli.append(
                        Ocellus(
                            pos=state.position + offset,
                            radius=r_k,
                            material=MAT_OCELLUS,
                            limb_group=state.limb_group,
                            kinematics=[kb.copy() for kb in state.kinematics],
                        )
                    )

            elif ch == "@T":
                # Negative-SDF trypophobic dermal pore cluster carved into carapace
                # @T(count, pore_radius, spread)
                n_pores = max(int(round(p[0])) if len(p) >= 1 else 9, 1)
                p_rad = float(p[1]) if len(p) >= 2 else 0.065
                p_spread = float(p[2]) if len(p) >= 3 else p_rad * 3.8
                golden = 2.399963229728653  # golden angle phyllotaxis cluster
                for k in range(n_pores):
                    r_frac = np.sqrt((k + 0.5) / n_pores)
                    az = k * golden
                    offset = (
                        np.cos(az) * state.left * (p_spread * r_frac)
                        + np.sin(az) * state.up * (p_spread * r_frac * 0.85)
                        + state.heading * (p_rad * 0.35 * (1.0 - r_frac))
                    )
                    rk = p_rad * (0.68 + 0.42 * (1.0 - 0.5 * r_frac))
                    scene.pores.append(
                        DermalPore(
                            pos=state.position + offset,
                            radius=rk,
                            limb_group=state.limb_group,
                            kinematics=[kb.copy() for kb in state.kinematics],
                        )
                    )

            elif ch == "@W":
                # Explicit translucent fleshy web/tendon stretched across current joint
                # @W(span, thickness)
                span = float(p[0]) if len(p) >= 1 else 0.42
                thick = float(p[1]) if len(p) >= 2 else web_thickness
                if state.last_start is not None:
                    prev_dir = state.last_start - state.position
                    pn = float(np.linalg.norm(prev_dir))
                    if pn > 1e-5:
                        prev_dir /= pn
                        scene.membranes.append(
                            WebMembrane(
                                a=state.position + prev_dir * span,
                                b=state.position.copy(),
                                c=state.position + state.heading * span,
                                thickness=thick,
                                material=MAT_MEMBRANE,
                                limb_group=state.limb_group,
                                kinematics=[kb.copy() for kb in state.kinematics],
                            )
                        )

            elif ch == "@K":
                phase = float(p[0]) if len(p) >= 1 else 0.0
                amp = float(p[1]) if len(p) >= 2 else 14.0
                axis_id = int(round(p[2])) if len(p) >= 3 else 0
                if axis_id == 0:
                    pivot_axis = state.left.copy()
                elif axis_id == 1:
                    pivot_axis = state.up.copy()
                else:
                    pivot_axis = state.heading.copy()
                state.kinematics.append(
                    KinematicBinding(
                        phase=phase,
                        amplitude_deg=amp,
                        axis=axis_id,
                        pivot_pos=state.position.copy(),
                        pivot_axis=pivot_axis,
                    )
                )

            elif ch == "{":
                current_poly = []
            elif ch == ".":
                if current_poly is not None:
                    current_poly.append(state.position.tolist())
            elif ch == "}":
                if current_poly is not None and len(current_poly) >= 3:
                    scene.polygons.append(current_poly)
                current_poly = None

        if use_pipe_model:
            apply_pipe_model(scene, exponent=pipe_exp, blend=pipe_blend)

        if plant_feet:
            plant_feet_to_substrate(scene, substrate_y=0.0)

        return scene

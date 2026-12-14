"""Uncanny kinematic articulation for heptamorphoid and arachnid bioforms.

Motion is a primary trigger of the human Arachnid reaction:
- ``metachronal``: 7-limb phase-shifted traveling gait wave (inherently
  asynchronous compared to terrestrial tetrapod/hexapod/octopod gaits).
- ``skitter``: eerie stillness punctuated by rapid high-frequency limb bursts
  and abrupt freezes.
- ``breathe``: subtle dorsal carapace heave with nervous distal tarsus quiver.
"""
from __future__ import annotations

import numpy as np

from .primitives import BioformScene, KinematicBinding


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


def _kinematic_angle_rad(binding: KinematicBinding, t: float, mode: str) -> float:
    """Compute articulated rotation angle in radians for a joint binding at time ``t``."""
    omega = 2.0 * np.pi * t
    phase = binding.phase
    amp = np.radians(binding.amplitude_deg)

    if mode == "metachronal":
        # Non-sinusoidal snappy wave: rapid lift + lingering stance (spider-like stepping)
        raw = np.sin(omega + phase) + 0.35 * np.sin(2.0 * (omega + phase) - 0.6)
        return float(amp * raw / 1.25)

    if mode == "skitter":
        # Stillness-to-skitter burst envelope: holds near-frozen, then darts rapidly
        burst = np.clip((np.sin(omega * 0.5) - 0.25) / 0.75, 0.0, 1.0) ** 2
        twitch = np.sin(omega * 4.0 + phase * 1.7) + 0.4 * np.sin(omega * 7.0 + phase * 3.1)
        return float(amp * (0.12 * np.sin(omega + phase) + 1.1 * burst * twitch))

    if mode == "breathe":
        return float(amp * 0.45 * np.sin(omega * 0.5 + phase) + amp * 0.1 * np.sin(omega * 5.0 + phase * 2.3))

    raise ValueError(f"Unknown kinematic mode: {mode!r}")


def _apply_chain_point(pt: np.ndarray, chain: list[KinematicBinding], t: float, mode: str) -> np.ndarray:
    """Apply hierarchical joint rotations from distal to proximal so limbs stay cleanly hinged."""
    p = pt.copy()
    for binding in reversed(chain):
        ang = _kinematic_angle_rad(binding, t, mode)
        if abs(ang) < 1e-12:
            continue
        R = _rot_matrix(binding.pivot_axis, ang)
        p = binding.pivot_pos + R @ (p - binding.pivot_pos)
    return p


def _apply_chain_basis(basis: np.ndarray, chain: list[KinematicBinding], t: float, mode: str) -> np.ndarray:
    B = basis.copy()
    for binding in reversed(chain):
        ang = _kinematic_angle_rad(binding, t, mode)
        if abs(ang) < 1e-12:
            continue
        R = _rot_matrix(binding.pivot_axis, ang)
        B = R @ B
    return B


def pose_scene(scene: BioformScene, t: float, mode: str = "metachronal") -> BioformScene:
    """Return a posed copy of ``scene`` at normalized cycle time ``t`` (in seconds/cycles)."""
    posed = scene.copy()

    # Subtle body-wide dorsal respiration heave proportional to height
    heave = 0.025 * np.sin(2.0 * np.pi * t * (0.5 if mode == "breathe" else 1.0))

    for cap in posed.capsules:
        if cap.kinematics:
            cap.start = _apply_chain_point(cap.start, cap.kinematics, t, mode)
            cap.end = _apply_chain_point(cap.end, cap.kinematics, t, mode)
        else:
            cap.start[1] += heave
            cap.end[1] += heave

    for ell in posed.ellipsoids:
        if ell.kinematics:
            ell.pos = _apply_chain_point(ell.pos, ell.kinematics, t, mode)
            ell.basis = _apply_chain_basis(ell.basis, ell.kinematics, t, mode)
        else:
            ell.pos[1] += heave

    for jnt in posed.joints:
        if jnt.kinematics:
            jnt.pos = _apply_chain_point(jnt.pos, jnt.kinematics, t, mode)
        else:
            jnt.pos[1] += heave

    for oc in posed.ocelli:
        if oc.kinematics:
            oc.pos = _apply_chain_point(oc.pos, oc.kinematics, t, mode)
        else:
            oc.pos[1] += heave

    for pore in posed.pores:
        if pore.kinematics:
            pore.pos = _apply_chain_point(pore.pos, pore.kinematics, t, mode)
        else:
            pore.pos[1] += heave

    for mem in posed.membranes:
        if mem.kinematics:
            mem.a = _apply_chain_point(mem.a, mem.kinematics, t, mode)
            mem.b = _apply_chain_point(mem.b, mem.kinematics, t, mode)
            mem.c = _apply_chain_point(mem.c, mem.kinematics, t, mode)
        else:
            mem.a[1] += heave
            mem.b[1] += heave
            mem.c[1] += heave

    return posed

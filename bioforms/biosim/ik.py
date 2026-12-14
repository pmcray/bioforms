"""Substrate-contact foot-planting IK and anti-flagpole posture correction.

Ensures splayed walking appendages plant firmly onto ``y = substrate_y`` rather
than floating in mid-air, plunging through the floor, or sticking straight up
like rigid poles—while keeping all attached joint condyles, spines, and webbed
tendon membranes strictly locked to their parent capsules.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Set
import numpy as np

from ..anatomy.primitives import BioformScene, TaperedCapsule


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


def _rotate_subtree(
    scene: BioformScene,
    seg_ids: Set[int],
    limb_group: int,
    pivot: np.ndarray,
    axis: np.ndarray,
    angle_rad: float,
) -> None:
    """Rotate all capsules in ``seg_ids`` plus strictly attached spines, joints, and membranes."""
    R = _rot_matrix(axis, angle_rad)

    # Snapshot anchor endpoints of capsules in seg_ids BEFORE rotation
    # (excluding the pivot itself, which stays fixed)
    anchor_pts: List[np.ndarray] = []
    for cap in scene.capsules:
        if cap.seg_id in seg_ids:
            if np.linalg.norm(cap.start - pivot) > 1e-3:
                anchor_pts.append(cap.start.copy())
            if np.linalg.norm(cap.end - pivot) > 1e-3:
                anchor_pts.append(cap.end.copy())

    def _is_attached(pt: np.ndarray, tol: float = 0.08) -> bool:
        return any(float(np.linalg.norm(pt - ap)) <= tol for ap in anchor_pts)

    # Rotate capsules & attached spines
    for cap in scene.capsules:
        if cap.seg_id in seg_ids or (cap.is_spine and cap.parent_id in seg_ids):
            cap.start = pivot + R @ (cap.start - pivot)
            cap.end = pivot + R @ (cap.end - pivot)
            for k in cap.kinematics:
                if np.linalg.norm(k.pivot_pos - pivot) > 1e-3:
                    k.pivot_pos = pivot + R @ (k.pivot_pos - pivot)
                    k.pivot_axis = R @ k.pivot_axis

    # Rotate ONLY joints strictly attached to rotated capsule endpoints
    for jnt in scene.joints:
        if jnt.limb_group != limb_group:
            continue
        if np.linalg.norm(jnt.pos - pivot) > 1e-3 and _is_attached(jnt.pos):
            jnt.pos = pivot + R @ (jnt.pos - pivot)

    # Rotate ONLY membranes whose vertices belong to rotated segments (vertex b at pivot stays fixed;
    # distal endpoint c moves with the rotated knee segment)
    for mem in scene.membranes:
        if mem.limb_group != limb_group:
            continue
        if np.linalg.norm(mem.b - pivot) <= 0.04:
            # Membrane straddles the pivot knee itself: rotate only the distal edge vertex c
            mem.c = pivot + R @ (mem.c - pivot)
        elif _is_attached(mem.b):
            mem.a = pivot + R @ (mem.a - pivot)
            mem.b = pivot + R @ (mem.b - pivot)
            mem.c = pivot + R @ (mem.c - pivot)


def plant_feet_to_substrate(
    scene: BioformScene,
    substrate_y: float = 0.0,
    skip_groups: Set[int] | None = None,
    max_adjust_deg: float = 48.0,
) -> BioformScene:
    """Analytically adjust distal knee angles so splayed walking limbs plant on ``y = substrate_y``.

    Also catches extreme vertical "flagpole" limb artifacts (femur pointing > 57 deg
    straight up) by bending the proximal coxa outward/downward into a crouched,
    menacing stance.
    """
    skip = set(skip_groups) if skip_groups else set()

    groups: Dict[int, List[TaperedCapsule]] = defaultdict(list)
    children: Dict[int, List[int]] = defaultdict(list)
    for c in scene.capsules:
        if not c.is_spine and c.limb_group > 0:
            groups[c.limb_group].append(c)
        if c.parent_id is not None:
            children[c.parent_id].append(c.seg_id)

    def _descendants(root_id: int) -> Set[int]:
        out = {root_id}
        stack = [root_id]
        while stack:
            cur = stack.pop()
            for ch in children.get(cur, []):
                if ch not in out:
                    out.add(ch)
                    stack.append(ch)
        return out

    if not groups:
        return scene

    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    for gid, segs in groups.items():
        if gid in skip or len(segs) < 3:
            continue

        root_seg = segs[0]
        total_len = sum(s.length for s in segs)
        if total_len < 1.8:
            continue

        # 1. Anti-flagpole check: bend overly vertical proximal limbs outward & down
        prox = segs[1] if len(segs) > 1 else segs[0]
        if prox.direction[1] > 0.82:
            radial = np.array([prox.end[0] - root_seg.start[0], 0.0, prox.end[2] - root_seg.start[2]])
            rn = float(np.linalg.norm(radial))
            if rn < 1e-4:
                ang = 2.0 * np.pi * gid / max(len(groups), 1)
                radial = np.array([np.cos(ang), 0.0, np.sin(ang)])
            else:
                radial /= rn
            # cross(world_up, radial) rotates +world_up toward +radial with positive angle
            bend_axis = np.cross(world_up, radial)
            if np.linalg.norm(bend_axis) > 1e-6:
                bend_axis /= np.linalg.norm(bend_axis)
                all_ids = _descendants(root_seg.seg_id)
                _rotate_subtree(
                    scene,
                    all_ids,
                    gid,
                    pivot=root_seg.start.copy(),
                    axis=bend_axis,
                    angle_rad=np.radians(44.0),
                )

        # 2. Distal foot-planting around knee pivot (segment index min(2, len-1))
        knee_idx = min(2, len(segs) - 1)
        knee_seg = segs[knee_idx]
        pivot = knee_seg.start.copy()

        distal_ids = _descendants(knee_seg.seg_id)
        distal_caps = [s for s in segs if s.seg_id in distal_ids]
        tip_cap = min(distal_caps, key=lambda s: float(s.end[1]))
        tip = tip_cap.end.copy()

        rel = tip - pivot
        r_len = float(np.linalg.norm(rel))
        if r_len < 0.1:
            continue

        radial_xz = np.array([rel[0], 0.0, rel[2]], dtype=np.float64)
        rn = float(np.linalg.norm(radial_xz))
        if rn < 0.08:
            continue
        radial_hat = radial_xz / rn

        # Right-hand rule: cross(radial_hat, world_up) rotates +radial_hat UPWARD for +angle,
        # so delta = target_elevation - current_elevation moves tip smoothly toward substrate_y.
        tangent_axis = np.cross(radial_hat, world_up)
        tn = float(np.linalg.norm(tangent_axis))
        if tn < 1e-6:
            continue
        tangent_axis /= tn

        target_dy = substrate_y - pivot[1]
        if abs(target_dy) > r_len * 0.96:
            target_dy = np.sign(target_dy) * r_len * 0.90

        cur_el = float(np.arcsin(np.clip(rel[1] / r_len, -0.99, 0.99)))
        tgt_el = float(np.arcsin(np.clip(target_dy / r_len, -0.99, 0.99)))
        delta_rad = float(np.clip(tgt_el - cur_el, -np.radians(max_adjust_deg), np.radians(max_adjust_deg)))

        if abs(delta_rad) > np.radians(1.5):
            _rotate_subtree(
                scene,
                distal_ids,
                gid,
                pivot=pivot,
                axis=tangent_axis,
                angle_rad=delta_rad,
            )

    return scene

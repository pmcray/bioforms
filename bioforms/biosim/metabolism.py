"""Closed-loop Pipe Model thickening for BioformScene capsule skeletons.

Fixes the legacy ``cosmic_engine/simulator.py`` bug where Pipe Model widths
were computed on a temporary graph and never written back to exported geometry.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List
import numpy as np

from ..anatomy.primitives import BioformScene


def apply_pipe_model(
    scene: BioformScene,
    exponent: float = 2.0,
    tip_radius: float = 0.04,
    blend: float = 1.0,
) -> BioformScene:
    """Propagate Pipe Model radii (``r_parent^p = sum(r_child^p)``) from tips to root.

    Spines (``is_spine=True``) are excluded from pipe accumulation so sensory
    hairs/setae do not artificially bloat leg segments.

    Args:
        scene: BioformScene whose ``capsules`` will be updated in place.
        exponent: Pipe Model exponent ``p`` (low ~1.5 -> thick prehistoric trunks;
            high ~2.8 -> spindly top-heavy alien structures).
        tip_radius: Minimum radius assigned to terminal non-spine segments.
        blend: Interpolation factor in ``[0, 1]`` between original turtle radii
            and Pipe Model radii.
    """
    if not scene.capsules:
        return scene

    by_id: Dict[int, int] = {c.seg_id: idx for idx, c in enumerate(scene.capsules)}
    children: Dict[int, List[int]] = defaultdict(list)

    for c in scene.capsules:
        if c.is_spine:
            continue
        if c.parent_id is not None and c.parent_id in by_id:
            children[c.parent_id].append(c.seg_id)

    # Process from deepest/latest segments back to root (segments are appended parent-before-child)
    computed_r0: Dict[int, float] = {}
    computed_r1: Dict[int, float] = {}

    for c in reversed(scene.capsules):
        if c.is_spine:
            continue
        ch_ids = children.get(c.seg_id, [])
        if not ch_ids:
            r_end = max(tip_radius, min(c.r1, tip_radius * 1.5))
            r_start = max(r_end * 1.15, tip_radius)
        else:
            acc = sum((computed_r0[cid] ** exponent) for cid in ch_ids)
            r_end = float(acc ** (1.0 / exponent))
            r_start = r_end * 1.06

        computed_r0[c.seg_id] = r_start
        computed_r1[c.seg_id] = r_end

    for c in scene.capsules:
        if c.is_spine or c.seg_id not in computed_r0:
            continue
        c.r0 = float((1.0 - blend) * c.r0 + blend * computed_r0[c.seg_id])
        c.r1 = float((1.0 - blend) * c.r1 + blend * computed_r1[c.seg_id])

    return scene

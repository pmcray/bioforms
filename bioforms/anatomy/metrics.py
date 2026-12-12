"""Quantitative morphological & 'Arachnid Reaction' trigger metrics.

Scores bioform geometry against structural cues known to elicit the human
arachnid/uncanny response and distinguish heptamorphoids from terrestrial flora:
1. Splayed radial limb count (peaking at 7 heptamerous / 8 arachnid appendages)
2. 7-fold angular periodicity + deliberate chiral symmetry breaking
3. Articulated joint acuity (multi-jointed hyper-acute limb bends > 35 deg)
4. Limb slenderness (high aspect ratio spidery legs vs. thick tree trunks)
5. Body-to-limb contrast (bulbous carapace vs. spindly splayed tarsi)
6. Micro-triggers: clustered ocelli (eyes) and sensory spines / setae
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict
import numpy as np

from .primitives import BioformScene


@dataclass
class MorphologyReport:
    name: str
    capsule_count: int
    spine_count: int
    ellipsoid_count: int
    joint_count: int
    ocelli_count: int
    limb_groups: int
    sharp_joint_count: int
    mean_joint_acuity_deg: float
    mean_limb_slenderness: float
    body_to_limb_contrast: float
    heptamerous_score: float
    arachnid_index: float  # Composite 0.0 (terrestrial plant) .. 1.0 (peak heptamorphoid arachnid)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)

    def summary(self) -> str:
        return (
            f"Bioform: {self.name}\n"
            f"  Geometry       : {self.capsule_count} capsules, {self.spine_count} spines/setae, "
            f"{self.ellipsoid_count} carapace bulbs, {self.joint_count} joints, {self.ocelli_count} ocelli\n"
            f"  Limb groups    : {self.limb_groups}\n"
            f"  Joint acuity   : {self.mean_joint_acuity_deg:.1f} deg mean ({self.sharp_joint_count} sharp bends >= 35 deg)\n"
            f"  Limb slender.  : {self.mean_limb_slenderness:.1f}x length/diameter\n"
            f"  Body/limb ratio: {self.body_to_limb_contrast:.2f}x carapace vs. limb radius\n"
            f"  Heptamerous 7x : {self.heptamerous_score:.2f} / 1.00\n"
            f"  Arachnid Index : {self.arachnid_index:.2f} / 1.00"
        )


def analyze_bioform(scene: BioformScene) -> MorphologyReport:
    """Compute anatomical statistics and the composite Arachnid / Uncanny Index."""
    main_caps = [c for c in scene.capsules if not c.is_spine]
    spines = [c for c in scene.capsules if c.is_spine]

    # Distinct non-zero limb groups
    limb_ids = sorted({c.limb_group for c in main_caps if c.limb_group > 0})
    n_limbs = len(limb_ids)

    # Joint bend acuity
    bends = [j.bend_angle_deg for j in scene.joints if j.bend_angle_deg > 1.0]
    sharp_joints = sum(1 for b in bends if b >= 35.0)
    mean_acuity = float(np.mean(bends)) if bends else 0.0

    # Limb slenderness: total length per limb group divided by mean limb diameter
    slenderness_vals = []
    limb_radii = []
    limb_azimuths = []

    bmin, bmax = scene.bounds()
    center_xz = 0.5 * (bmin[[0, 2]] + bmax[[0, 2]])

    for lid in limb_ids:
        segs = [c for c in main_caps if c.limb_group == lid]
        if not segs:
            continue
        tot_len = sum(c.length for c in segs)
        mean_r = float(np.mean([0.5 * (c.r0 + c.r1) for c in segs]))
        limb_radii.append(mean_r)
        if mean_r > 1e-6:
            slenderness_vals.append(tot_len / (2.0 * mean_r))
        # Azimuth of limb's distal tip relative to body center
        far_pt = max((c.end for c in segs), key=lambda p: float(np.hypot(p[0] - center_xz[0], p[2] - center_xz[1])))
        az = float(np.arctan2(far_pt[2] - center_xz[1], far_pt[0] - center_xz[0]))
        limb_azimuths.append(az)

    mean_slenderness = float(np.mean(slenderness_vals)) if slenderness_vals else 0.0

    # Body-to-limb contrast
    if scene.ellipsoids and limb_radii:
        body_r = max(float(np.mean(e.radii)) for e in scene.ellipsoids)
        contrast = body_r / max(float(np.mean(limb_radii)), 1e-4)
    else:
        contrast = 1.0

    # 7-fold heptamerous radial symmetry score via circular 7th harmonic |mean(exp(7i * theta))|
    if len(limb_azimuths) >= 5:
        thetas = np.array(limb_azimuths, dtype=np.float64)
        h7 = float(np.abs(np.mean(np.exp(1j * 7.0 * thetas))))
        # Bonus if limb count is 7 (pure heptamerous) or 8-9 (7 legs + 1-2 asymmetric chelicerae)
        count_match = 1.0 if n_limbs in (7, 8, 9) else max(0.0, 1.0 - abs(n_limbs - 7) * 0.22)
        hept_score = float(np.clip(0.55 * h7 + 0.45 * count_match, 0.0, 1.0))
    else:
        hept_score = 0.0

    # Composite Arachnid Index (weighted psychological & geometric triggers)
    s_limbs = float(np.clip(1.0 - abs(n_limbs - 7.5) / 6.5, 0.0, 1.0)) if n_limbs >= 4 else 0.0
    s_acuity = float(np.clip(sharp_joints / 12.0, 0.0, 1.0) * 0.6 + np.clip(mean_acuity / 65.0, 0.0, 1.0) * 0.4)
    s_slender = float(np.clip((mean_slenderness - 4.0) / 18.0, 0.0, 1.0))
    s_contrast = float(np.clip((contrast - 1.5) / 5.5, 0.0, 1.0))
    s_micro = float(np.clip(len(scene.ocelli) / 7.0, 0.0, 1.0) * 0.55 + np.clip(len(spines) / 28.0, 0.0, 1.0) * 0.45)

    arachnid_index = float(
        np.clip(
            0.22 * s_limbs
            + 0.22 * s_acuity
            + 0.16 * s_slender
            + 0.16 * s_contrast
            + 0.14 * s_micro
            + 0.10 * hept_score,
            0.0,
            1.0,
        )
    )

    return MorphologyReport(
        name=scene.name,
        capsule_count=len(main_caps),
        spine_count=len(spines),
        ellipsoid_count=len(scene.ellipsoids),
        joint_count=len(scene.joints),
        ocelli_count=len(scene.ocelli),
        limb_groups=n_limbs,
        sharp_joint_count=sharp_joints,
        mean_joint_acuity_deg=mean_acuity,
        mean_limb_slenderness=mean_slenderness,
        body_to_limb_contrast=contrast,
        heptamerous_score=hept_score,
        arachnid_index=arachnid_index,
    )

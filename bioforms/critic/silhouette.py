"""Tier 1: Fast CPU perceptual, silhouette, and 3D-posture Horror Critic.

Combines 2D rendered image analysis (silhouette isoperimetric spikiness,
negative-space leg splay, broken chiral asymmetry, specular ocelli glint,
high-frequency Turing dermal texture) with 3D anatomical posture checks
(grounded foot contact, anti-flagpole penalty, dermal pores, and joint webbing).
"""
from __future__ import annotations

from collections import defaultdict
from typing import Optional
import numpy as np

from ..anatomy.metrics import MorphologyReport, analyze_bioform
from ..anatomy.primitives import BioformScene
from .base import HorrorCritic, HorrorScore


class SilhouetteHorrorCritic(HorrorCritic):
    """Fast deterministic perceptual & geometric horror critic (zero GPU required)."""

    name = "silhouette_perceptual_v1"

    def score(
        self,
        scene: BioformScene,
        image: Optional[np.ndarray] = None,
        report: Optional[MorphologyReport] = None,
    ) -> HorrorScore:
        rep = report if report is not None else analyze_bioform(scene)

        # 1. 3D predatory posture & groundedness + anti-flagpole check
        flagpole_pen, grounded_score = self._evaluate_posture(scene)
        predatory_stance = float(
            np.clip(
                0.50 * grounded_score
                + 0.30 * min(rep.sharp_joint_count / 12.0, 1.0)
                + 0.20 * min(rep.mean_joint_acuity_deg / 65.0, 1.0),
                0.0,
                1.0,
            )
        )

        # 2. 3D visceral micro-detail (ocelli + dermal pores + joint webbing + spines + armor plates)
        s_ocelli = min(rep.ocelli_count / 10.0, 1.0)
        s_pores = min(len(scene.pores) / 8.0, 1.0)
        s_web = min(len(scene.membranes) / 6.0, 1.0)
        s_spines = min(rep.spine_count / 55.0, 1.0)
        s_plates = min(rep.ellipsoid_count / 6.0, 1.0)
        visceral_3d = 0.26 * s_ocelli + 0.22 * s_pores + 0.18 * s_web + 0.20 * s_spines + 0.14 * s_plates

        # 3. 2D perceptual silhouette & texture metrics (when rendered image is provided)
        if image is not None:
            spikiness, asym_score, img_detail, coverage_pen = self._evaluate_image(image)
        else:
            spikiness = float(np.clip(rep.mean_limb_slenderness / 40.0, 0.0, 1.0))
            asym_score = 0.72
            img_detail = 0.65
            coverage_pen = 0.0

        visceral_detail = float(np.clip(0.68 * visceral_3d + 0.32 * img_detail, 0.0, 1.0))
        arachnid_dread = float(np.clip(0.72 * rep.arachnid_index + 0.28 * rep.heptamerous_score, 0.0, 1.0))
        artifact_penalty = float(np.clip(flagpole_pen + coverage_pen, 0.0, 0.85))

        raw_total = (
            0.30 * arachnid_dread
            + 0.22 * spikiness
            + 0.18 * predatory_stance
            + 0.18 * visceral_detail
            + 0.12 * asym_score
        )
        total = float(np.clip(raw_total * (1.0 - 0.75 * artifact_penalty), 0.0, 1.0))

        notes = (
            f"spiky={spikiness:.2f}, asym={asym_score:.2f}, grounded={grounded_score:.2f}, "
            f"pores={len(scene.pores)}, webs={len(scene.membranes)}, pen={artifact_penalty:.2f}"
        )
        return HorrorScore(
            total=total,
            arachnid_dread=arachnid_dread,
            silhouette_spikiness=spikiness,
            uncanny_asymmetry=asym_score,
            predatory_stance=predatory_stance,
            visceral_detail=visceral_detail,
            artifact_penalty=artifact_penalty,
            critic_name=self.name,
            notes=notes,
        )

    def _evaluate_posture(self, scene: BioformScene) -> tuple[float, float]:
        """Return ``(flagpole_penalty, grounded_score)`` from 3D limb geometry."""
        groups = defaultdict(list)
        for c in scene.capsules:
            if not c.is_spine and c.limb_group > 0:
                groups[c.limb_group].append(c)

        if not groups:
            return 0.4, 0.2

        bmin, bmax = scene.bounds()
        ground_y = float(bmin[1])
        body_y = float(np.mean([e.pos[1] for e in scene.ellipsoids])) if scene.ellipsoids else ground_y + 1.0
        span = max(float(np.max(bmax - bmin)), 1.0)

        flagpole_hits = 0
        walking_limbs = 0
        planted_limbs = 0

        for segs in groups.values():
            tot_len = sum(s.length for s in segs)
            if tot_len < 1.6:
                continue  # Mandible / pedipalp
            walking_limbs += 1

            # Check for vertical flagpole segments towering way above the body
            for s in segs:
                if s.length > 0.65 and s.direction[1] > 0.86 and s.end[1] > body_y + 0.9:
                    flagpole_hits += 1
                    break

            # Check if limb tip approaches the substrate plane cleanly
            min_tip_y = min(min(s.start[1], s.end[1]) for s in segs)
            if (min_tip_y - ground_y) <= span * 0.14:
                planted_limbs += 1

        if walking_limbs == 0:
            return 0.25, 0.3

        flagpole_pen = min(0.55, 0.28 * flagpole_hits)
        grounded_score = float(planted_limbs / float(walking_limbs))
        return flagpole_pen, grounded_score

    def _evaluate_image(self, image: np.ndarray) -> tuple[float, float, float, float]:
        """Extract silhouette spikiness, uncanny asymmetry, micro-detail, and framing penalty from RGB image."""
        img = image.astype(np.float64) / 255.0
        luma = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
        h, w = luma.shape

        # Estimate smooth vertical studio backdrop from left/right 4-pixel borders
        border = 0.5 * (luma[:, :4].mean(axis=1) + luma[:, -4:].mean(axis=1))
        diff = np.abs(luma - border[:, None])

        # Creature + cast shadow foreground mask
        fg = diff > 0.055
        area = float(np.sum(fg))
        total_pix = float(h * w)
        coverage = area / total_pix

        if coverage < 0.03:
            return 0.0, 0.0, 0.0, 0.70

        # Penalty if clipped heavily against frame borders or overly tiny
        border_touch = float(
            np.mean(fg[0, :]) + np.mean(fg[-1, :]) + np.mean(fg[:, 0]) + np.mean(fg[:, -1])
        ) * 0.25
        coverage_pen = float(np.clip(border_touch * 1.4, 0.0, 0.35))
        if coverage < 0.08:
            coverage_pen += 0.20

        # Silhouette perimeter via 4-neighbor boundary transitions
        gx = np.abs(np.diff(fg.astype(np.int8), axis=1))
        gy = np.abs(np.diff(fg.astype(np.int8), axis=0))
        perimeter = float(np.sum(gx) + np.sum(gy))

        # Isoperimetric spikiness ratio: P^2 / (4 * pi * A).
        # Circle = 1.0; spidery splayed bioforms with setae & shadows = 12..55+
        iso = (perimeter * perimeter) / max(4.0 * np.pi * area, 1.0)
        spikiness = float(np.clip((np.log1p(iso) - 1.4) / 2.6, 0.0, 1.0))

        # Uncanny chiral asymmetry: mirror left-right around foreground horizontal centroid
        xs = np.nonzero(fg)[1]
        cx = int(np.clip(round(float(np.mean(xs))), 4, w - 5))
        half = min(cx, w - 1 - cx)
        left_patch = fg[:, cx - half : cx]
        right_patch = np.fliplr(fg[:, cx + 1 : cx + 1 + half])
        union = np.maximum(np.sum(left_patch | right_patch), 1)
        xor_asym = float(np.sum(left_patch ^ right_patch)) / float(union)
        # Sweet spot: ~0.22..0.48 feels organically alien & chiral (not rigid mirror, not noise)
        asym_score = float(np.exp(-((xor_asym - 0.34) / 0.26) ** 2))

        # Internal micro-detail: specular catchlights (eyes/wet chitin) + high-freq Turing gradient energy
        dlx = np.abs(np.diff(luma, axis=1, prepend=luma[:, :1]))
        dly = np.abs(np.diff(luma, axis=0, prepend=luma[:1, :]))
        grad_mag = np.sqrt(dlx * dlx + dly * dly)
        fg_grad = float(np.mean(grad_mag[fg])) if area > 0 else 0.0
        bright_glints = float(np.mean((luma[fg] > 0.62))) if area > 0 else 0.0
        img_detail = float(
            np.clip(0.65 * min(fg_grad / 0.055, 1.0) + 0.35 * min(bright_glints / 0.04, 1.0), 0.0, 1.0)
        )

        return spikiness, asym_score, img_detail, coverage_pen

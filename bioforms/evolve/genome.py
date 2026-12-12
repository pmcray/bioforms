"""Parametric heptamorphoid / arachnid genome that compiles directly to `.l` L-systems."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Tuple
import numpy as np

from ..anatomy.turing import TURING_PRESETS


_TURING_NAMES = tuple(TURING_PRESETS.keys())

# (min, max) bounds for continuous genome traits
_FLOAT_BOUNDS: Dict[str, Tuple[float, float]] = {
    "chiral_twist_deg": (0.0, 18.0),
    "limb_reach_asym": (0.04, 0.34),
    "raptorial_scale": (1.05, 1.65),
    "body_rx": (0.36, 0.72),
    "body_ry": (0.24, 0.48),
    "body_rz": (0.40, 0.78),
    "abdomen_width": (0.36, 0.76),
    "abdomen_arch_deg": (-12.0, 26.0),
    "coxa_pitch": (36.0, 68.0),
    "femur_len": (0.85, 1.75),
    "femur_lift": (-26.0, 6.0),
    "knee_drop": (62.0, 108.0),
    "tibia_len": (0.95, 1.95),
    "tarsus_len": (0.70, 1.55),
    "tarsus_bend": (18.0, 52.0),
    "leg_base_radius": (0.075, 0.145),
    "leg_taper": (0.14, 0.30),
    "spine_len": (0.14, 0.36),
    "ocelli_radius": (0.042, 0.082),
    "ocelli_spread": (0.16, 0.34),
    "mandible_len": (0.45, 1.15),
    "mandible_curve": (38.0, 88.0),
    "smooth_k": (0.042, 0.085),
    "rib_freq": (16.0, 30.0),
    "rib_amp": (0.010, 0.024),
}


@dataclass
class BioformGenome:
    """Heritable morphological genome compiling into an editable `.l` L-system."""

    n_limbs: int = 7
    chiral_twist_deg: float = 9.0
    limb_reach_asym: float = 0.18
    raptorial_leg: int = 0  # Index of elongated predatory scythe leg (-1 = none)
    raptorial_scale: float = 1.32

    body_rx: float = 0.54
    body_ry: float = 0.34
    body_rz: float = 0.60
    abdomen_plates: int = 5
    abdomen_width: float = 0.56
    abdomen_arch_deg: float = 14.0

    coxa_pitch: float = 50.0
    femur_len: float = 1.25
    femur_lift: float = -14.0
    knee_drop: float = 82.0
    tibia_len: float = 1.48
    tarsus_len: float = 1.18
    tarsus_bend: float = 34.0
    leg_base_radius: float = 0.11
    leg_taper: float = 0.18

    spine_count: int = 5
    spine_len: float = 0.24
    ocelli_count: int = 9
    ocelli_radius: float = 0.058
    ocelli_spread: float = 0.24
    mandible_len: float = 0.78
    mandible_curve: float = 64.0
    biolum_accents: bool = True

    turing_preset: str = "labyrinth_carapace"
    turing_seed: int = 7
    smooth_k: float = 0.062
    rib_freq: float = 22.0
    rib_amp: float = 0.016

    @classmethod
    def random(cls, rng: np.random.Generator, prefer_heptamerous: bool = True) -> "BioformGenome":
        kwargs: Dict[str, Any] = {}
        for k, (lo, hi) in _FLOAT_BOUNDS.items():
            kwargs[k] = float(rng.uniform(lo, hi))

        if prefer_heptamerous:
            n_limbs = int(rng.choice([6, 7, 7, 7, 7, 8]))
        else:
            n_limbs = int(rng.integers(5, 10))
        kwargs["n_limbs"] = n_limbs
        kwargs["raptorial_leg"] = int(rng.integers(-1, n_limbs))
        kwargs["abdomen_plates"] = int(rng.integers(3, 8))
        kwargs["spine_count"] = int(rng.integers(3, 8))
        kwargs["ocelli_count"] = int(rng.integers(5, 14))
        kwargs["biolum_accents"] = bool(rng.random() < 0.7)
        kwargs["turing_preset"] = str(rng.choice(_TURING_NAMES))
        kwargs["turing_seed"] = int(rng.integers(1, 999))
        return cls(**kwargs)

    def mutate(self, rng: np.random.Generator, rate: float = 0.35, strength: float = 0.22) -> "BioformGenome":
        d = asdict(self)
        for k, (lo, hi) in _FLOAT_BOUNDS.items():
            if rng.random() < rate:
                span = hi - lo
                d[k] = float(np.clip(d[k] + rng.normal(0.0, span * strength), lo, hi))

        if rng.random() < rate * 0.45:
            d["n_limbs"] = int(np.clip(d["n_limbs"] + int(rng.choice([-1, 0, 1])), 5, 10))
        if rng.random() < rate * 0.5:
            d["raptorial_leg"] = int(rng.integers(-1, d["n_limbs"]))
        if d["raptorial_leg"] >= d["n_limbs"]:
            d["raptorial_leg"] = d["n_limbs"] - 1
        if rng.random() < rate * 0.5:
            d["abdomen_plates"] = int(np.clip(d["abdomen_plates"] + int(rng.choice([-1, 1])), 3, 8))
        if rng.random() < rate * 0.5:
            d["spine_count"] = int(np.clip(d["spine_count"] + int(rng.choice([-1, 1])), 3, 8))
        if rng.random() < rate * 0.5:
            d["ocelli_count"] = int(np.clip(d["ocelli_count"] + int(rng.choice([-2, -1, 1, 2])), 4, 15))
        if rng.random() < rate * 0.35:
            d["turing_preset"] = str(rng.choice(_TURING_NAMES))
        if rng.random() < rate * 0.25:
            d["biolum_accents"] = not bool(d["biolum_accents"])

        return BioformGenome(**d)

    @classmethod
    def crossover(cls, a: "BioformGenome", b: "BioformGenome", rng: np.random.Generator) -> "BioformGenome":
        da = asdict(a)
        db = asdict(b)
        child: Dict[str, Any] = {}
        for k in da:
            if k in _FLOAT_BOUNDS and rng.random() < 0.5:
                # Blend continuous traits smoothly
                alpha = float(rng.uniform(0.2, 0.8))
                child[k] = alpha * da[k] + (1.0 - alpha) * db[k]
            else:
                child[k] = da[k] if rng.random() < 0.5 else db[k]
        if child["raptorial_leg"] >= child["n_limbs"]:
            child["raptorial_leg"] = child["n_limbs"] - 1
        return cls(**child)

    def feature_vector(self) -> np.ndarray:
        """Normalized morphological descriptor vector for evolutionary diversity preservation."""
        feats = [
            (self.n_limbs - 5.0) / 5.0,
            (self.abdomen_plates - 3.0) / 5.0,
            (self.ocelli_count - 4.0) / 11.0,
            1.0 if self.raptorial_leg >= 0 else 0.0,
            _TURING_NAMES.index(self.turing_preset) / max(len(_TURING_NAMES) - 1, 1)
            if self.turing_preset in _TURING_NAMES else 0.0,
        ]
        for k in ("chiral_twist_deg", "femur_len", "knee_drop", "tibia_len", "body_rx", "mandible_len", "spine_len"):
            lo, hi = _FLOAT_BOUNDS[k]
            feats.append((getattr(self, k) - lo) / (hi - lo))
        return np.array(feats, dtype=np.float64)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "BioformGenome":
        return cls(**d)

    def to_lsystem(self, name: str = "evolved_bioform") -> str:
        """Compile this genome into a standalone, editable `.l` L-system grammar."""
        n = int(self.n_limbs)
        step_ang = 360.0 / float(n)
        r0 = self.leg_base_radius
        r1 = r0 * 0.78
        r2 = r0 * 0.52
        r3 = max(r0 * self.leg_taper, 0.014)
        claw_r = max(r3 * 0.85, 0.012)

        # Build explicit radial leg calls so raptorial leg gets asymmetric scythe anatomy
        leg_tokens = []
        for k in range(n):
            if k == self.raptorial_leg:
                leg_tokens.append(f"R({k})")
            else:
                leg_tokens.append(f"K({k})")
        legs_str = "".join(leg_tokens)

        biolum_tail = "f(0.28)@M(5)@O(0.16,0.12,0.16)" if self.biolum_accents else ""
        biolum_tip = "@M(5)@J(0.032)" if self.biolum_accents else ""

        lines = [
            f"# Evolved Exotic Bioform: {name}",
            f"# Symmetry: {n}-fold | Turing surface: {self.turing_preset} | Raptorial limb: {self.raptorial_leg}",
            "",
            "default_iter = 3",
            "angle = 30.0",
            f"smooth_k = {self.smooth_k:.4f}",
            f"chitin_rib_freq = {self.rib_freq:.2f}",
            f"chitin_rib_amp = {self.rib_amp:.4f}",
            f"turing_preset = {self.turing_preset}",
            f"turing_seed = {self.turing_seed}",
            "",
            "axiom: f(1.45)B",
            "",
            # Cephalothorax + ocelli cluster + asymmetric curved serrated mandibles + shingled armored abdomen + radial legs
            (
                f"B -> @M(1)@O({self.body_rx:.3f},{self.body_ry:.3f},{self.body_rz:.3f})"
                f"[&(90)f({self.body_rz*0.92:.3f})@E({self.ocelli_count},{self.ocelli_radius:.3f},{self.ocelli_spread:.3f})]"
                f"[&(94)+(22)f({self.body_rx*0.78:.3f})@G({n+1})@K(0.3,16,1)@H({self.mandible_len:.3f},{r0*0.62:.3f},-{self.mandible_curve:.1f})]"
                f"[&(94)-(28)f({self.body_rx*0.78:.3f})@G({n+2})@K(2.2,18,1)@H({self.mandible_len*1.16:.3f},{r0*0.68:.3f},{self.mandible_curve*1.08:.1f})]"
                f"[&(102)|(180)f({self.body_rz*0.82:.3f})@M(2)@O({self.body_rx*0.42:.3f},{self.body_ry*0.58:.3f},{self.body_rx*0.42:.3f})"
                f"f(0.32)@M(1)@P({self.abdomen_plates},{self.abdomen_width:.3f},{self.abdomen_width*0.44:.3f},{self.abdomen_arch_deg:.1f}){biolum_tail}]"
                f"W"
            ),
            "",
            f"W -> {legs_str}",
            "",
            # Standard splayed inverted-knee articulated chitin leg
            (
                f"K(k) -> [/(k*{step_ang:.4f} + {self.chiral_twist_deg:.2f}*sin(k*1.37))@G(k+1)"
                f"@K(k*tau/{n},15,0)@M(0)"
                f"&({self.coxa_pitch:.1f} + 6*cos(k*1.7))"
                f"@C(0.40*(1+{self.limb_reach_asym:.3f}*sin(k*2.1)),{r0:.4f},{r1:.4f})@J({r0*1.05:.4f})"
                f"&({self.femur_lift:.1f})"
                f"@C({self.femur_len:.3f}*(1+{self.limb_reach_asym:.3f}*sin(k*2.1)),{r1:.4f},{r2:.4f})"
                f"@J({r1*1.12:.4f})@S({self.spine_count},{self.spine_len:.3f},62)"
                f"&({self.knee_drop:.1f})@K(k*tau/{n}+1.1,12,0)"
                f"@C({self.tibia_len:.3f}*(1+{self.limb_reach_asym:.3f}*sin(k*2.1)),{r2:.4f},{r3:.4f})"
                f"@J({r2*0.98:.4f})@S({max(self.spine_count-1,2)},{self.spine_len*0.82:.3f},66)"
                f"&({self.tarsus_bend:.1f})"
                f"@C({self.tarsus_len:.3f}*(1+{self.limb_reach_asym:.3f}*sin(k*2.1)),{r3:.4f},{claw_r:.4f})"
                f"@M(4)@H(0.36,{claw_r:.4f},38){biolum_tip}]"
            ),
            "",
            # Specialized elongated predatory raptorial forelimb with oversized sickle claw
            (
                f"R(k) -> [/(k*{step_ang:.4f} + {self.chiral_twist_deg:.2f}*sin(k*1.37))@G(k+1)"
                f"@K(k*tau/{n},20,0)@M(0)"
                f"&({max(self.coxa_pitch - 14.0, 22.0):.1f})"
                f"@C({0.46*self.raptorial_scale:.3f},{r0*1.18:.4f},{r1*1.15:.4f})@J({r0*1.25:.4f})"
                f"&({self.femur_lift - 8.0:.1f})"
                f"@C({self.femur_len*self.raptorial_scale:.3f},{r1*1.15:.4f},{r2*1.15:.4f})"
                f"@J({r1*1.28:.4f})@S({self.spine_count+2},{self.spine_len*1.35:.3f},54)"
                f"&({self.knee_drop + 12.0:.1f})@K(k*tau/{n}+0.7,18,0)"
                f"@C({self.tibia_len*self.raptorial_scale:.3f},{r2*1.12:.4f},{r3*1.25:.4f})"
                f"@J({r2*1.1:.4f})@S({self.spine_count},{self.spine_len*1.15:.3f},60)"
                f"@M(4)@H({0.78*self.raptorial_scale:.3f},{r3*1.3:.4f},72)]"
            ),
        ]
        return "\n".join(lines) + "\n"

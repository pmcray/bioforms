"""Multi-bauplan parametric alien genome compiling directly to editable `.l` L-systems.

Supports 4 distinct, cross-breedable exotic body plans:
- ``stalker``      : 7-fold chiral crouched arachnid predator with shingled armor & raptorial arm
- ``scolopendra``  : Sinuous segmented myriapod-arachnid horror with paired hooked walking legs
- ``ocellar_crown``: Pore-pitted multi-eyed dome with 7-9 curling barbed grasping tentacles
- ``weaver``       : Hyper-spindly heptamerous canopy weaver with bifurcating spiny tarsi
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Tuple
import numpy as np

from ..anatomy.turing import TURING_PRESETS


BAUPLANS: Tuple[str, ...] = ("stalker", "scolopendra", "ocellar_crown", "weaver")
_TURING_NAMES = tuple(TURING_PRESETS.keys())

# (min, max) bounds for continuous genome traits (tuned to prevent flagpole artifacts)
_FLOAT_BOUNDS: Dict[str, Tuple[float, float]] = {
    "chiral_twist_deg": (2.0, 18.0),
    "limb_reach_asym": (0.06, 0.32),
    "raptorial_scale": (1.05, 1.48),
    "body_rx": (0.38, 0.72),
    "body_ry": (0.24, 0.46),
    "body_rz": (0.42, 0.76),
    "abdomen_width": (0.38, 0.74),
    "abdomen_arch_deg": (-10.0, 22.0),
    "coxa_pitch": (48.0, 74.0),       # Always arches outward/crouched, never vertical flagpole
    "femur_len": (0.90, 1.65),
    "femur_lift": (-18.0, 8.0),
    "knee_drop": (66.0, 108.0),
    "tibia_len": (1.00, 1.85),
    "tarsus_len": (0.75, 1.45),
    "tarsus_bend": (20.0, 50.0),
    "leg_base_radius": (0.072, 0.135),
    "leg_taper": (0.14, 0.28),
    "spine_len": (0.15, 0.34),
    "ocelli_radius": (0.042, 0.078),
    "ocelli_spread": (0.16, 0.32),
    "pore_radius": (0.042, 0.085),
    "mandible_len": (0.50, 1.12),
    "mandible_curve": (42.0, 86.0),
    "smooth_k": (0.044, 0.080),
    "rib_freq": (18.0, 30.0),
    "rib_amp": (0.012, 0.024),
    "web_thickness": (0.012, 0.026),
}


@dataclass
class BioformGenome:
    """Heritable morphological genome compiling into an editable `.l` L-system."""

    bauplan: str = "stalker"
    n_limbs: int = 7
    chiral_twist_deg: float = 9.0
    limb_reach_asym: float = 0.18
    raptorial_leg: int = 0
    raptorial_scale: float = 1.26

    body_rx: float = 0.54
    body_ry: float = 0.34
    body_rz: float = 0.60
    abdomen_plates: int = 5
    abdomen_width: float = 0.56
    abdomen_arch_deg: float = 14.0

    coxa_pitch: float = 56.0
    femur_len: float = 1.25
    femur_lift: float = -10.0
    knee_drop: float = 82.0
    tibia_len: float = 1.45
    tarsus_len: float = 1.15
    tarsus_bend: float = 34.0
    leg_base_radius: float = 0.105
    leg_taper: float = 0.18

    spine_count: int = 5
    spine_len: float = 0.24
    ocelli_count: int = 9
    ocelli_radius: float = 0.056
    ocelli_spread: float = 0.24
    pore_count: int = 9
    pore_radius: float = 0.060
    mandible_len: float = 0.80
    mandible_curve: float = 64.0
    biolum_accents: bool = True
    auto_webbing: bool = True
    web_thickness: float = 0.017

    turing_preset: str = "trypo_pores"
    turing_seed: int = 7
    smooth_k: float = 0.058
    rib_freq: float = 22.0
    rib_amp: float = 0.016

    @classmethod
    def random(
        cls,
        rng: np.random.Generator,
        prefer_heptamerous: bool = True,
        bauplan: str | None = None,
    ) -> "BioformGenome":
        kwargs: Dict[str, Any] = {}
        for k, (lo, hi) in _FLOAT_BOUNDS.items():
            kwargs[k] = float(rng.uniform(lo, hi))

        bp = bauplan if bauplan in BAUPLANS else str(rng.choice(BAUPLANS))
        kwargs["bauplan"] = bp

        if prefer_heptamerous:
            n_limbs = int(rng.choice([7, 7, 7, 7, 6, 8]))
        else:
            n_limbs = int(rng.integers(5, 10))
        kwargs["n_limbs"] = n_limbs
        kwargs["raptorial_leg"] = int(rng.integers(-1, n_limbs))
        kwargs["abdomen_plates"] = int(rng.integers(4, 8))
        kwargs["spine_count"] = int(rng.integers(3, 8))
        kwargs["ocelli_count"] = int(rng.integers(6, 15))
        kwargs["pore_count"] = int(rng.integers(5, 14))
        kwargs["biolum_accents"] = bool(rng.random() < 0.65)
        kwargs["auto_webbing"] = bool(rng.random() < 0.80)
        kwargs["turing_preset"] = str(rng.choice(_TURING_NAMES))
        kwargs["turing_seed"] = int(rng.integers(1, 999))
        return cls(**kwargs)

    def mutate(self, rng: np.random.Generator, rate: float = 0.35, strength: float = 0.22) -> "BioformGenome":
        d = asdict(self)
        for k, (lo, hi) in _FLOAT_BOUNDS.items():
            if rng.random() < rate:
                span = hi - lo
                d[k] = float(np.clip(d[k] + rng.normal(0.0, span * strength), lo, hi))

        if rng.random() < rate * 0.22:
            d["bauplan"] = str(rng.choice(BAUPLANS))
        if rng.random() < rate * 0.40:
            d["n_limbs"] = int(np.clip(d["n_limbs"] + int(rng.choice([-1, 0, 1])), 5, 10))
        if rng.random() < rate * 0.45:
            d["raptorial_leg"] = int(rng.integers(-1, d["n_limbs"]))
        if d["raptorial_leg"] >= d["n_limbs"]:
            d["raptorial_leg"] = d["n_limbs"] - 1
        if rng.random() < rate * 0.50:
            d["abdomen_plates"] = int(np.clip(d["abdomen_plates"] + int(rng.choice([-1, 1])), 3, 8))
        if rng.random() < rate * 0.50:
            d["spine_count"] = int(np.clip(d["spine_count"] + int(rng.choice([-1, 1])), 3, 8))
        if rng.random() < rate * 0.50:
            d["ocelli_count"] = int(np.clip(d["ocelli_count"] + int(rng.choice([-2, -1, 1, 2])), 5, 16))
        if rng.random() < rate * 0.50:
            d["pore_count"] = int(np.clip(d["pore_count"] + int(rng.choice([-2, -1, 1, 2])), 4, 15))
        if rng.random() < rate * 0.35:
            d["turing_preset"] = str(rng.choice(_TURING_NAMES))
        if rng.random() < rate * 0.25:
            d["biolum_accents"] = not bool(d["biolum_accents"])
        if rng.random() < rate * 0.20:
            d["auto_webbing"] = not bool(d["auto_webbing"])

        return BioformGenome(**d)

    @classmethod
    def crossover(cls, a: "BioformGenome", b: "BioformGenome", rng: np.random.Generator) -> "BioformGenome":
        da = asdict(a)
        db = asdict(b)
        child: Dict[str, Any] = {}
        for k in da:
            if k in _FLOAT_BOUNDS and rng.random() < 0.5:
                alpha = float(rng.uniform(0.2, 0.8))
                child[k] = alpha * da[k] + (1.0 - alpha) * db[k]
            else:
                child[k] = da[k] if rng.random() < 0.5 else db[k]
        if child["raptorial_leg"] >= child["n_limbs"]:
            child["raptorial_leg"] = child["n_limbs"] - 1
        return cls(**child)

    def feature_vector(self) -> np.ndarray:
        """Normalized morphological descriptor vector for evolutionary diversity preservation."""
        bp_idx = BAUPLANS.index(self.bauplan) if self.bauplan in BAUPLANS else 0
        # One-hot bauplan encoding gives strong speciation separation across body plans
        bp_onehot = [1.4 if i == bp_idx else 0.0 for i in range(len(BAUPLANS))]
        feats = bp_onehot + [
            (self.n_limbs - 5.0) / 5.0,
            (self.abdomen_plates - 3.0) / 5.0,
            (self.ocelli_count - 5.0) / 11.0,
            (self.pore_count - 4.0) / 11.0,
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
        # Backward compatibility for older serialized genomes lacking new fields
        defaults = asdict(cls())
        defaults.update(d)
        return cls(**defaults)

    def _header_lines(self, name: str, default_iter: int, plant_feet: bool) -> list[str]:
        return [
            f"# Evolved Exotic Bioform: {name}",
            f"# Bauplan: {self.bauplan} | Symmetry: {self.n_limbs}-fold | Turing: {self.turing_preset}",
            "",
            f"default_iter = {default_iter}",
            "angle = 30.0",
            f"smooth_k = {self.smooth_k:.4f}",
            f"chitin_rib_freq = {self.rib_freq:.2f}",
            f"chitin_rib_amp = {self.rib_amp:.4f}",
            f"turing_preset = {self.turing_preset}",
            f"turing_seed = {self.turing_seed}",
            f"auto_webbing = {1 if self.auto_webbing else 0}",
            f"web_thickness = {self.web_thickness:.4f}",
            f"plant_feet = {1 if plant_feet else 0}",
            "",
        ]

    def to_lsystem(self, name: str = "evolved_bioform") -> str:
        if self.bauplan == "scolopendra":
            return self._compile_scolopendra(name)
        if self.bauplan == "ocellar_crown":
            return self._compile_ocellar_crown(name)
        if self.bauplan == "weaver":
            return self._compile_weaver(name)
        return self._compile_stalker(name)

    def _compile_stalker(self, name: str) -> str:
        n = int(self.n_limbs)
        step_ang = 360.0 / float(n)
        r0 = self.leg_base_radius
        r1 = r0 * 0.78
        r2 = r0 * 0.52
        r3 = max(r0 * self.leg_taper, 0.014)
        claw_r = max(r3 * 0.85, 0.012)

        leg_tokens = [f"R({k})" if k == self.raptorial_leg else f"K({k})" for k in range(n)]
        biolum_tail = "f(0.24)@M(5)@O(0.16,0.12,0.16)" if self.biolum_accents else ""
        biolum_tip = "@M(5)@J(0.026)" if self.biolum_accents else ""

        lines = self._header_lines(name, default_iter=3, plant_feet=True) + [
            "axiom: f(1.38)B",
            "",
            (
                f"B -> @M(1)@O({self.body_rx:.3f},{self.body_ry:.3f},{self.body_rz:.3f})"
                f"[f({self.body_ry*0.92:.3f})@T({self.pore_count},{self.pore_radius:.3f},{self.body_rx*0.58:.3f})]"
                f"[&(90)f({self.body_rz*0.92:.3f})@E({self.ocelli_count},{self.ocelli_radius:.3f},{self.ocelli_spread:.3f})]"
                f"[&(94)+(22)f({self.body_rx*0.76:.3f})@G({n+1})@K(0.3,16,1)@H({self.mandible_len:.3f},{r0*0.62:.3f},-{self.mandible_curve:.1f})]"
                f"[&(94)-(28)f({self.body_rx*0.76:.3f})@G({n+2})@K(2.2,18,1)@H({self.mandible_len*1.16:.3f},{r0*0.68:.3f},{self.mandible_curve*1.08:.1f})]"
                f"[&(102)|(180)f({self.body_rz*0.80:.3f})@M(2)@O({self.body_rx*0.42:.3f},{self.body_ry*0.56:.3f},{self.body_rx*0.42:.3f})"
                f"f(0.28)@M(1)@P({self.abdomen_plates},{self.abdomen_width:.3f},{self.abdomen_width*0.42:.3f},{self.abdomen_arch_deg:.1f}){biolum_tail}]"
                f"W"
            ),
            "",
            f"W -> {''.join(leg_tokens)}",
            "",
            (
                f"K(k) -> [/(k*{step_ang:.4f} + {self.chiral_twist_deg:.2f}*sin(k*1.37))@G(k+1)"
                f"@K(k*tau/{n},14,0)@M(0)"
                f"&({self.coxa_pitch:.1f} + 5*cos(k*1.7))"
                f"@C(0.38*(1+{self.limb_reach_asym:.3f}*sin(k*2.1)),{r0:.4f},{r1:.4f})@J({r0*1.05:.4f})"
                f"&({self.femur_lift:.1f})"
                f"@C({self.femur_len:.3f}*(1+{self.limb_reach_asym:.3f}*sin(k*2.1)),{r1:.4f},{r2:.4f})"
                f"@J({r1*1.12:.4f})@S({self.spine_count},{self.spine_len:.3f},62)"
                f"&({self.knee_drop:.1f})@K(k*tau/{n}+1.1,11,0)"
                f"@C({self.tibia_len:.3f}*(1+{self.limb_reach_asym:.3f}*sin(k*2.1)),{r2:.4f},{r3:.4f})"
                f"@J({r2*0.98:.4f})@S({max(self.spine_count-1,2)},{self.spine_len*0.82:.3f},66)"
                f"&({self.tarsus_bend:.1f})"
                f"@C({self.tarsus_len:.3f}*(1+{self.limb_reach_asym:.3f}*sin(k*2.1)),{r3:.4f},{claw_r:.4f})"
                f"@M(4)@H(0.36,{claw_r:.4f},38){biolum_tip}]"
            ),
            "",
            # Menacing crouched raptorial forelimb (arches forward/outward, never vertical flagpole!)
            (
                f"R(k) -> [/(k*{step_ang:.4f} + {self.chiral_twist_deg:.2f}*sin(k*1.37))@G(k+1)"
                f"@K(k*tau/{n},18,0)@M(0)"
                f"&({max(self.coxa_pitch - 6.0, 44.0):.1f})"
                f"@C({0.44*self.raptorial_scale:.3f},{r0*1.18:.4f},{r1*1.14:.4f})@J({r0*1.24:.4f})"
                f"&(-8.0)"
                f"@C({self.femur_len*self.raptorial_scale*0.92:.3f},{r1*1.14:.4f},{r2*1.12:.4f})"
                f"@J({r1*1.26:.4f})@S({self.spine_count+2},{self.spine_len*1.28:.3f},54)"
                f"&({min(self.knee_drop + 16.0, 114.0):.1f})@K(k*tau/{n}+0.7,16,0)"
                f"@C({self.tibia_len*self.raptorial_scale*0.88:.3f},{r2*1.10:.4f},{r3*1.22:.4f})"
                f"@J({r2*1.08:.4f})@S({self.spine_count},{self.spine_len*1.10:.3f},60)"
                f"@M(4)@H({0.78*self.raptorial_scale:.3f},{r3*1.28:.4f},72)]"
            ),
        ]
        return "\n".join(lines) + "\n"

    def _compile_scolopendra(self, name: str) -> str:
        n_segs = max(4, min(int(self.abdomen_plates) + 2, 8))
        r0 = self.leg_base_radius * 0.72
        r1 = r0 * 0.70
        r2 = max(r0 * 0.34, 0.018)
        curve_amp = 6.0 + self.chiral_twist_deg * 0.7
        biolum = "@M(5)@J(0.032)" if self.biolum_accents else ""

        lines = self._header_lines(name, default_iter=n_segs + 2, plant_feet=True) + [
            (
                f"axiom: f(0.85)&(90)@M(1)@O({self.body_rx*0.66:.3f},{self.body_ry*0.92:.3f},{self.body_ry*0.75:.3f})"
                f"[f({self.body_ry*0.86:.3f})@E({self.ocelli_count},{self.ocelli_radius*0.85:.3f},{self.ocelli_spread*0.72:.3f})]"
                f"[+(28)@G(1)@K(0.2,16,1)@H({self.mandible_len*0.88:.3f},{r0*0.88:.3f},-{self.mandible_curve:.1f})]"
                f"[-(32)@G(2)@K(1.8,18,1)@H({self.mandible_len*1.02:.3f},{r0*0.94:.3f},{self.mandible_curve*1.08:.1f})]S(0)"
            ),
            "",
            (
                f"S(n) : n < {n_segs} -> +({curve_amp:.1f}*sin(n*0.95))@M(1)@C(0.48,0.22,0.20)"
                f"@O({self.abdomen_width*0.60:.3f} - 0.014*n,0.26,{self.abdomen_width*0.36:.3f})"
                f"[^(-90)f({self.abdomen_width*0.32:.3f})@T(5,{self.pore_radius*0.72:.3f},0.16)]"
                f"@S({max(self.spine_count-1,3)},{self.spine_len*1.1:.3f},76)"
                f"[+(86)&(-28)@G(n+3)@K(n*0.85,16,0)@M(0)G(1.0 + 0.14*sin(n*1.3))]"
                f"[-(86)&(-28)@G(n+{n_segs+3})@K(n*0.85+3.14,16,0)@M(0)G(1.0 - 0.12*cos(n*1.1))]S(n+1)"
            ),
            (
                f"S(n) : n >= {n_segs} -> @M(1)@C(0.36,0.18,0.10)"
                f"[+(26)@M(4)@H(0.68,0.052,-52){biolum}][-(26)@M(4)@H(0.68,0.052,52){biolum}]"
            ),
            "",
            (
                f"G(s) -> @C({0.58*self.femur_len*0.62:.3f}*s,{r0:.4f},{r1:.4f})@J({r0*1.1:.4f})"
                f"&({min(self.knee_drop, 96.0):.1f})@C({0.72*self.tibia_len*0.68:.3f}*s,{r1:.4f},{r2:.4f})"
                f"@J({r1*0.92:.4f})@S({max(self.spine_count-2,2)},{self.spine_len*0.75:.3f},65)"
                f"&({self.tarsus_bend:.1f})@M(4)@H(0.46*s,{r2:.4f},38)"
            ),
        ]
        return "\n".join(lines) + "\n"

    def _compile_ocellar_crown(self, name: str) -> str:
        n = int(self.n_limbs)
        step_ang = 360.0 / float(n)
        r0 = self.leg_base_radius * 1.15
        biolum = "@M(5)@J(0.052)" if self.biolum_accents else ""
        buds = "".join(f"C({k})" for k in range(n))

        lines = self._header_lines(name, default_iter=7, plant_feet=True) + [
            (
                f"axiom: f(1.15)@M(1)@O({self.body_rx*1.25:.3f},{self.body_ry*1.45:.3f},{self.body_rz*1.22:.3f})"
                f"[f({self.body_ry*1.38:.3f})@E({self.ocelli_count},{self.ocelli_radius:.3f},{self.ocelli_spread*1.15:.3f})]"
                f"[/(30)&(54)f({self.body_rx*1.12:.3f})@T({self.pore_count},{self.pore_radius:.3f},0.22)]"
                f"[/(150)&(54)f({self.body_rx*1.12:.3f})@E(5,{self.ocelli_radius*0.82:.3f},0.16)]"
                f"[/(270)&(54)f({self.body_rx*1.12:.3f})@T({self.pore_count},{self.pore_radius:.3f},0.22)]"
                f"[&(105)f({self.body_rz*1.05:.3f})+(18)@H({self.mandible_len*0.82:.3f},0.056,-56)]"
                f"[&(105)f({self.body_rz*1.05:.3f})-(22)@H({self.mandible_len*0.90:.3f},0.058,62)]"
                f"{buds}"
            ),
            "",
            (
                f"C(k) -> [/(k*{step_ang:.4f} + {self.chiral_twist_deg:.2f}*sin(k*1.5))@G(k+1)"
                f"@K(k*tau/{n},14,0)@M(2)&({max(self.coxa_pitch, 54.0):.1f})"
                f"@C(0.48,{r0:.4f},{r0*0.82:.4f})@M(0)A(5,{r0*0.82:.4f})]"
            ),
            "",
            (
                f"A(m, r) : m > 1 -> @C({self.femur_len*0.44:.3f}, r, r*0.80)@J(r*1.05)"
                f"@S({self.spine_count}, r*2.8, 58)&(26)+({self.chiral_twist_deg*0.7:.1f})A(m-1, r*0.78)"
            ),
            f"A(m, r) : m <= 1 -> @M(4)@H(0.46, r, 54){biolum}",
        ]
        return "\n".join(lines) + "\n"

    def _compile_weaver(self, name: str) -> str:
        n = int(self.n_limbs)
        step_ang = 360.0 / float(n)
        r0 = self.leg_base_radius * 0.92
        buds = "".join(f"R({k})" for k in range(n))
        sac = f"[&(180)f(0.36)@M(5)@O(0.24,0.30,0.24)]" if self.biolum_accents else ""
        tip = "@M(5)@J(0.036)" if self.biolum_accents else ""

        lines = self._header_lines(name, default_iter=5, plant_feet=True) + [
            "axiom: f(1.75)H",
            "",
            (
                f"H -> @M(1)@O({self.body_rx*0.92:.3f},{self.body_ry*1.15:.3f},{self.body_rz*0.92:.3f})"
                f"[f({self.body_ry*1.05:.3f})@T({self.pore_count},{self.pore_radius:.3f},0.22)]"
                f"[&(90)f({self.body_rz*0.88:.3f})@E({self.ocelli_count},{self.ocelli_radius:.3f},{self.ocelli_spread:.3f})]"
                f"[&(98)+(20)f({self.body_rx*0.78:.3f})@H({self.mandible_len*0.78:.3f},0.052,-54)]"
                f"[&(98)-(24)f({self.body_rx*0.78:.3f})@H({self.mandible_len*0.86:.3f},0.055,58)]"
                f"{sac}{buds}"
            ),
            "",
            (
                f"R(k) -> [/(k*{step_ang:.4f} + {self.chiral_twist_deg:.2f}*sin(k*1.3))@G(k+1)"
                f"@K(k*tau/{n},13,0)@M(0)&({max(self.coxa_pitch - 6.0, 46.0):.1f})"
                f"@C({self.femur_len*0.82:.3f},{r0:.4f},{r0*0.72:.4f})@J({r0*0.95:.4f})"
                f"&({min(self.knee_drop, 86.0):.1f})T(3, 1.05)]"
            ),
            "",
            (
                f"T(d, s) : d > 1 -> @C({self.tibia_len*0.58:.3f}*s,0.062*s,0.040*s)@J(0.054*s)"
                f"@S({self.spine_count},{self.spine_len*0.85:.3f}*s,60)"
                f"[+(26)&(22)T(d-1, s*0.68)][-(28)&(26)T(d-1, s*0.64)]"
            ),
            f"T(d, s) : d <= 1 -> @M(4)@H(0.54*s,0.028*s,42){tip}",
        ]
        return "\n".join(lines) + "\n"

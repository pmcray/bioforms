"""Versioned 3D anatomical scene representation for exotic bioforms.

Designed as a clean, JSON-serializable interchange schema so ``cosmic_engine``
or external tools can import any bioform's articulated skeleton, carapace
volumes, ocelli clusters, and kinematic rig directly.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


SCHEMA_VERSION = "bioforms.scene/v1"

# Material IDs shared by Turtle, SDF evaluator, and Raymarcher
MAT_CHITIN = 0      # Segmented dark iridescent exoskeleton (legs/limbs)
MAT_CARAPACE = 1    # Armored cephalothorax / abdomen plates
MAT_MEMBRANE = 2    # Translucent / pale fleshy joint or wing membrane
MAT_OCELLUS = 3     # Glossy obsidian wet eyes
MAT_CLAW = 4        # Sharp dark keratin/chitin terminal spines & claws
MAT_BIOLUM = 5      # Bioluminescent veins / organ nodules
MAT_BARK = 6        # Botanical / prehistoric wood (for plant continuity)


@dataclass
class KinematicBinding:
    """Articulated joint animation metadata bound to a limb subtree."""

    phase: float = 0.0
    amplitude_deg: float = 12.0
    axis: int = 0  # 0=local_left (pitch), 1=local_up (yaw), 2=local_heading (roll)
    pivot_pos: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    pivot_axis: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0], dtype=np.float64))

    def copy(self) -> "KinematicBinding":
        return KinematicBinding(
            phase=self.phase,
            amplitude_deg=self.amplitude_deg,
            axis=self.axis,
            pivot_pos=self.pivot_pos.copy(),
            pivot_axis=self.pivot_axis.copy(),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "phase": float(self.phase),
            "amplitude_deg": float(self.amplitude_deg),
            "axis": int(self.axis),
            "pivot_pos": self.pivot_pos.tolist(),
            "pivot_axis": self.pivot_axis.tolist(),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "KinematicBinding":
        return cls(
            phase=float(d["phase"]),
            amplitude_deg=float(d["amplitude_deg"]),
            axis=int(d["axis"]),
            pivot_pos=np.array(d["pivot_pos"], dtype=np.float64),
            pivot_axis=np.array(d["pivot_axis"], dtype=np.float64),
        )


@dataclass
class TaperedCapsule:
    """A tapered, rounded skeletal/chitinous segment (``sdRoundCone`` primitive)."""

    seg_id: int
    parent_id: Optional[int]
    start: np.ndarray
    end: np.ndarray
    r0: float
    r1: float
    material: int = MAT_CHITIN
    branch_depth: int = 0
    limb_group: int = 0
    is_spine: bool = False
    kinematics: List[KinematicBinding] = field(default_factory=list)

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self.end - self.start))

    @property
    def direction(self) -> np.ndarray:
        v = self.end - self.start
        n = np.linalg.norm(v)
        return v / n if n > 1e-12 else np.array([0.0, 1.0, 0.0])

    def copy(self) -> "TaperedCapsule":
        return TaperedCapsule(
            seg_id=self.seg_id,
            parent_id=self.parent_id,
            start=self.start.copy(),
            end=self.end.copy(),
            r0=float(self.r0),
            r1=float(self.r1),
            material=self.material,
            branch_depth=self.branch_depth,
            limb_group=self.limb_group,
            is_spine=self.is_spine,
            kinematics=[k.copy() for k in self.kinematics],
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "seg_id": self.seg_id,
            "parent_id": self.parent_id,
            "start": self.start.tolist(),
            "end": self.end.tolist(),
            "r0": float(self.r0),
            "r1": float(self.r1),
            "material": int(self.material),
            "branch_depth": int(self.branch_depth),
            "limb_group": int(self.limb_group),
            "is_spine": bool(self.is_spine),
            "kinematics": [k.to_dict() for k in self.kinematics],
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TaperedCapsule":
        return cls(
            seg_id=int(d["seg_id"]),
            parent_id=d["parent_id"],
            start=np.array(d["start"], dtype=np.float64),
            end=np.array(d["end"], dtype=np.float64),
            r0=float(d["r0"]),
            r1=float(d["r1"]),
            material=int(d["material"]),
            branch_depth=int(d["branch_depth"]),
            limb_group=int(d["limb_group"]),
            is_spine=bool(d.get("is_spine", False)),
            kinematics=[KinematicBinding.from_dict(k) for k in d.get("kinematics", [])],
        )


@dataclass
class Ellipsoid:
    """Oriented 3D carapace, cephalothorax, abdomen, or organ bulb."""

    pos: np.ndarray
    radii: np.ndarray  # (rx, ry, rz) in local frame [left, heading, up]
    basis: np.ndarray  # 3x3 column matrix [left, heading, up]
    material: int = MAT_CARAPACE
    limb_group: int = 0
    kinematics: List[KinematicBinding] = field(default_factory=list)

    def copy(self) -> "Ellipsoid":
        return Ellipsoid(
            pos=self.pos.copy(),
            radii=self.radii.copy(),
            basis=self.basis.copy(),
            material=self.material,
            limb_group=self.limb_group,
            kinematics=[k.copy() for k in self.kinematics],
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pos": self.pos.tolist(),
            "radii": self.radii.tolist(),
            "basis": self.basis.tolist(),
            "material": int(self.material),
            "limb_group": int(self.limb_group),
            "kinematics": [k.to_dict() for k in self.kinematics],
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Ellipsoid":
        return cls(
            pos=np.array(d["pos"], dtype=np.float64),
            radii=np.array(d["radii"], dtype=np.float64),
            basis=np.array(d["basis"], dtype=np.float64),
            material=int(d["material"]),
            limb_group=int(d["limb_group"]),
            kinematics=[KinematicBinding.from_dict(k) for k in d.get("kinematics", [])],
        )


@dataclass
class JointNode:
    """Swollen articulated condyle or recorded inter-segment bend."""

    pos: np.ndarray
    radius: float
    material: int = MAT_CHITIN
    limb_group: int = 0
    bend_angle_deg: float = 0.0
    kinematics: List[KinematicBinding] = field(default_factory=list)

    def copy(self) -> "JointNode":
        return JointNode(
            pos=self.pos.copy(),
            radius=float(self.radius),
            material=self.material,
            limb_group=self.limb_group,
            bend_angle_deg=float(self.bend_angle_deg),
            kinematics=[k.copy() for k in self.kinematics],
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pos": self.pos.tolist(),
            "radius": float(self.radius),
            "material": int(self.material),
            "limb_group": int(self.limb_group),
            "bend_angle_deg": float(self.bend_angle_deg),
            "kinematics": [k.to_dict() for k in self.kinematics],
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "JointNode":
        return cls(
            pos=np.array(d["pos"], dtype=np.float64),
            radius=float(d["radius"]),
            material=int(d["material"]),
            limb_group=int(d["limb_group"]),
            bend_angle_deg=float(d.get("bend_angle_deg", 0.0)),
            kinematics=[KinematicBinding.from_dict(k) for k in d.get("kinematics", [])],
        )


@dataclass
class Ocellus:
    """Obsidian eye or sensory pit sitting on the organism's carapace."""

    pos: np.ndarray
    radius: float
    material: int = MAT_OCELLUS
    limb_group: int = 0
    kinematics: List[KinematicBinding] = field(default_factory=list)

    def copy(self) -> "Ocellus":
        return Ocellus(
            pos=self.pos.copy(),
            radius=float(self.radius),
            material=self.material,
            limb_group=self.limb_group,
            kinematics=[k.copy() for k in self.kinematics],
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pos": self.pos.tolist(),
            "radius": float(self.radius),
            "material": int(self.material),
            "limb_group": int(self.limb_group),
            "kinematics": [k.to_dict() for k in self.kinematics],
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Ocellus":
        return cls(
            pos=np.array(d["pos"], dtype=np.float64),
            radius=float(d["radius"]),
            material=int(d.get("material", MAT_OCELLUS)),
            limb_group=int(d.get("limb_group", 0)),
            kinematics=[KinematicBinding.from_dict(k) for k in d.get("kinematics", [])],
        )


@dataclass
class DermalPore:
    """Negative-SDF recessed cavity / trypophobic sensory pore carved into carapace."""

    pos: np.ndarray
    radius: float
    limb_group: int = 0
    kinematics: List[KinematicBinding] = field(default_factory=list)

    def copy(self) -> "DermalPore":
        return DermalPore(
            pos=self.pos.copy(),
            radius=float(self.radius),
            limb_group=self.limb_group,
            kinematics=[k.copy() for k in self.kinematics],
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pos": self.pos.tolist(),
            "radius": float(self.radius),
            "limb_group": int(self.limb_group),
            "kinematics": [k.to_dict() for k in self.kinematics],
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "DermalPore":
        return cls(
            pos=np.array(d["pos"], dtype=np.float64),
            radius=float(d["radius"]),
            limb_group=int(d.get("limb_group", 0)),
            kinematics=[KinematicBinding.from_dict(k) for k in d.get("kinematics", [])],
        )


@dataclass
class WebMembrane:
    """Thin translucent fleshy tendon/web stretched across an acute limb joint."""

    a: np.ndarray
    b: np.ndarray
    c: np.ndarray
    thickness: float = 0.018
    material: int = MAT_MEMBRANE
    limb_group: int = 0
    kinematics: List[KinematicBinding] = field(default_factory=list)

    def copy(self) -> "WebMembrane":
        return WebMembrane(
            a=self.a.copy(),
            b=self.b.copy(),
            c=self.c.copy(),
            thickness=float(self.thickness),
            material=self.material,
            limb_group=self.limb_group,
            kinematics=[k.copy() for k in self.kinematics],
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "a": self.a.tolist(),
            "b": self.b.tolist(),
            "c": self.c.tolist(),
            "thickness": float(self.thickness),
            "material": int(self.material),
            "limb_group": int(self.limb_group),
            "kinematics": [k.to_dict() for k in self.kinematics],
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "WebMembrane":
        return cls(
            a=np.array(d["a"], dtype=np.float64),
            b=np.array(d["b"], dtype=np.float64),
            c=np.array(d["c"], dtype=np.float64),
            thickness=float(d.get("thickness", 0.018)),
            material=int(d.get("material", MAT_MEMBRANE)),
            limb_group=int(d.get("limb_group", 0)),
            kinematics=[KinematicBinding.from_dict(k) for k in d.get("kinematics", [])],
        )


@dataclass
class BioformScene:
    """Complete articulated 3D representation of a generated bioform."""

    name: str = "unnamed_bioform"
    capsules: List[TaperedCapsule] = field(default_factory=list)
    ellipsoids: List[Ellipsoid] = field(default_factory=list)
    joints: List[JointNode] = field(default_factory=list)
    ocelli: List[Ocellus] = field(default_factory=list)
    pores: List[DermalPore] = field(default_factory=list)
    membranes: List[WebMembrane] = field(default_factory=list)
    polygons: List[List[List[float]]] = field(default_factory=list)
    smooth_k: float = 0.08
    chitin_rib_freq: float = 18.0
    chitin_rib_amp: float = 0.012
    turing_preset: str = "labyrinth_carapace"
    turing_seed: int = 7
    metadata: Dict[str, Any] = field(default_factory=dict)

    def copy(self) -> "BioformScene":
        return BioformScene(
            name=self.name,
            capsules=[c.copy() for c in self.capsules],
            ellipsoids=[e.copy() for e in self.ellipsoids],
            joints=[j.copy() for j in self.joints],
            ocelli=[o.copy() for o in self.ocelli],
            pores=[p.copy() for p in self.pores],
            membranes=[m.copy() for m in self.membranes],
            polygons=[[list(pt) for pt in poly] for poly in self.polygons],
            smooth_k=self.smooth_k,
            chitin_rib_freq=self.chitin_rib_freq,
            chitin_rib_amp=self.chitin_rib_amp,
            turing_preset=self.turing_preset,
            turing_seed=self.turing_seed,
            metadata=dict(self.metadata),
        )

    def bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        """Compute padded axis-aligned 3D bounding box ``(bmin, bmax)``."""
        mins: List[np.ndarray] = []
        maxs: List[np.ndarray] = []

        for c in self.capsules:
            r = max(c.r0, c.r1)
            mins.append(np.minimum(c.start, c.end) - r)
            maxs.append(np.maximum(c.start, c.end) + r)
        for e in self.ellipsoids:
            rmax = float(np.max(e.radii))
            mins.append(e.pos - rmax)
            maxs.append(e.pos + rmax)
        for j in self.joints:
            mins.append(j.pos - j.radius)
            maxs.append(j.pos + j.radius)
        for o in self.ocelli:
            mins.append(o.pos - o.radius)
            maxs.append(o.pos + o.radius)
        for m in self.membranes:
            pts = np.vstack([m.a, m.b, m.c])
            mins.append(np.min(pts, axis=0) - m.thickness)
            maxs.append(np.max(pts, axis=0) + m.thickness)

        if not mins:
            return np.array([-1.0, -1.0, -1.0]), np.array([1.0, 1.0, 1.0])

        return np.min(np.vstack(mins), axis=0), np.max(np.vstack(maxs), axis=0)

    def ground_to_y0(self) -> float:
        """Translate scene vertically so lowest point rests cleanly on ``y = 0``."""
        bmin, _ = self.bounds()
        dy = -float(bmin[1])
        if abs(dy) < 1e-9:
            return 0.0
        shift = np.array([0.0, dy, 0.0], dtype=np.float64)
        for c in self.capsules:
            c.start += shift
            c.end += shift
            for k in c.kinematics:
                k.pivot_pos += shift
        for e in self.ellipsoids:
            e.pos += shift
            for k in e.kinematics:
                k.pivot_pos += shift
        for j in self.joints:
            j.pos += shift
            for k in j.kinematics:
                k.pivot_pos += shift
        for o in self.ocelli:
            o.pos += shift
            for k in o.kinematics:
                k.pivot_pos += shift
        for p in self.pores:
            p.pos += shift
            for k in p.kinematics:
                k.pivot_pos += shift
        for m in self.membranes:
            m.a += shift
            m.b += shift
            m.c += shift
            for k in m.kinematics:
                k.pivot_pos += shift
        return dy

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": SCHEMA_VERSION,
            "name": self.name,
            "smooth_k": float(self.smooth_k),
            "chitin_rib_freq": float(self.chitin_rib_freq),
            "chitin_rib_amp": float(self.chitin_rib_amp),
            "turing_preset": str(self.turing_preset),
            "turing_seed": int(self.turing_seed),
            "metadata": self.metadata,
            "capsules": [c.to_dict() for c in self.capsules],
            "ellipsoids": [e.to_dict() for e in self.ellipsoids],
            "joints": [j.to_dict() for j in self.joints],
            "ocelli": [o.to_dict() for o in self.ocelli],
            "pores": [p.to_dict() for p in self.pores],
            "membranes": [m.to_dict() for m in self.membranes],
            "polygons": self.polygons,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "BioformScene":
        return cls(
            name=str(d.get("name", "unnamed_bioform")),
            smooth_k=float(d.get("smooth_k", 0.08)),
            chitin_rib_freq=float(d.get("chitin_rib_freq", 18.0)),
            chitin_rib_amp=float(d.get("chitin_rib_amp", 0.012)),
            turing_preset=str(d.get("turing_preset", "labyrinth_carapace")),
            turing_seed=int(d.get("turing_seed", 7)),
            metadata=dict(d.get("metadata", {})),
            capsules=[TaperedCapsule.from_dict(c) for c in d.get("capsules", [])],
            ellipsoids=[Ellipsoid.from_dict(e) for e in d.get("ellipsoids", [])],
            joints=[JointNode.from_dict(j) for j in d.get("joints", [])],
            ocelli=[Ocellus.from_dict(o) for o in d.get("ocelli", [])],
            pores=[DermalPore.from_dict(p) for p in d.get("pores", [])],
            membranes=[WebMembrane.from_dict(m) for m in d.get("membranes", [])],
            polygons=d.get("polygons", []),
        )

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> "BioformScene":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

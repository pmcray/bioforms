"""Environmental tropism forces including substrate-grasping attraction.

Unlike terrestrial plant-only simulators, ``substrate_attraction`` pulls
distal limbs downward toward a substrate plane (``substrate_y``) once they
extend past the central carapace—creating spider-like splayed stances that
plant onto floors or cavity walls.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class TropismConfig:
    gravity: float = 0.0               # Positive bends down (-Y), negative bends up (+Y)
    phototropism: float = 0.0          # Positive bends toward light_dir, negative away
    substrate_attraction: float = 0.0  # Pulls distal limb tips toward y = substrate_y
    substrate_y: float = 0.0
    substrate_min_radius: float = 0.6  # Radial distance from Y-axis before substrate pull engages
    light_dir: np.ndarray = None

    def __post_init__(self) -> None:
        if self.light_dir is None:
            self.light_dir = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        else:
            v = np.asarray(self.light_dir, dtype=np.float64)
            n = np.linalg.norm(v)
            self.light_dir = v / n if n > 1e-12 else np.array([0.0, 1.0, 0.0])


def _rodrigues(vec: np.ndarray, axis: np.ndarray, angle_rad: float) -> np.ndarray:
    c = np.cos(angle_rad)
    s = np.sin(angle_rad)
    return vec * c + np.cross(axis, vec) * s + axis * np.dot(axis, vec) * (1.0 - c)


def apply_tropism_to_heading(
    position: np.ndarray,
    heading: np.ndarray,
    left: np.ndarray,
    up: np.ndarray,
    config: TropismConfig,
    branch_depth: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bend the turtle's orthonormal ``(heading, left, up)`` frame under active tropisms."""
    force = np.zeros(3, dtype=np.float64)

    if abs(config.gravity) > 1e-9:
        force += np.array([0.0, -config.gravity, 0.0])

    if abs(config.phototropism) > 1e-9:
        force += config.light_dir * config.phototropism

    if abs(config.substrate_attraction) > 1e-9 and branch_depth > 0:
        radial_dist = float(np.hypot(position[0], position[2]))
        if radial_dist >= config.substrate_min_radius:
            dy = config.substrate_y - position[1]
            # Pull strongly toward substrate plane when above it; resist plunging below
            if dy < 0.0:
                force += np.array([0.0, -config.substrate_attraction, 0.0])
            else:
                force += np.array([0.0, config.substrate_attraction * 1.5, 0.0])

    f_mag = float(np.linalg.norm(force))
    if f_mag < 1e-9:
        return heading, left, up

    torque = np.cross(heading, force)
    t_mag = float(np.linalg.norm(torque))
    if t_mag < 1e-9:
        return heading, left, up

    axis = torque / t_mag
    # Clamp rotation step for stability (max 35 deg per segment)
    angle = float(np.clip(t_mag, 0.0, np.radians(35.0)))

    h2 = _rodrigues(heading, axis, angle)
    l2 = _rodrigues(left, axis, angle)
    u2 = _rodrigues(up, axis, angle)

    # Re-orthonormalize
    h2 /= np.linalg.norm(h2)
    l2 = l2 - np.dot(l2, h2) * h2
    l2 /= np.linalg.norm(l2)
    u2 = np.cross(h2, l2)
    u2 /= np.linalg.norm(u2)
    return h2, l2, u2

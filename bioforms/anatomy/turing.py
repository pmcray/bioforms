"""3D Gray-Scott Reaction-Diffusion (Turing morphogenesis) surface texture generator.

Generates deterministic, periodic 3D biochemical pattern volumes sampled at
3D surface hit points during SDF raymarching to drive both:
- Exotic chitin pigmentation / warning markings / bioluminescent veins
- Subtle tactile dermal bump/groove normal perturbation (e.g., labyrinthine
  carapace ridges or unsettling trypophobic pore clusters)
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Tuple
import numpy as np

try:
    from numba import njit, prange
    _HAS_NUMBA = True
except Exception:  # pragma: no cover
    _HAS_NUMBA = False


@dataclass(frozen=True)
class TuringPreset:
    name: str
    feed: float
    kill: float
    du: float
    dv: float
    steps: int
    scale: float
    bump_strength: float
    contrast: float
    description: str


TURING_PRESETS: Dict[str, TuringPreset] = {
    "labyrinth_carapace": TuringPreset(
        name="labyrinth_carapace",
        feed=0.037,
        kill=0.060,
        du=0.16,
        dv=0.08,
        steps=260,
        scale=1.65,
        bump_strength=0.18,
        contrast=1.35,
        description="Corrugated labyrinthine brain-coral carapace grooves",
    ),
    "trypo_pores": TuringPreset(
        name="trypo_pores",
        feed=0.026,
        kill=0.059,
        du=0.16,
        dv=0.08,
        steps=240,
        scale=2.20,
        bump_strength=0.26,
        contrast=1.50,
        description="Clustered dermal pits and recessed sensory pores",
    ),
    "venom_warning": TuringPreset(
        name="venom_warning",
        feed=0.042,
        kill=0.059,
        du=0.16,
        dv=0.08,
        steps=260,
        scale=1.35,
        bump_strength=0.12,
        contrast=1.65,
        description="High-contrast aposematic bands and mottled chitin veins",
    ),
    "leopard_chitin": TuringPreset(
        name="leopard_chitin",
        feed=0.030,
        kill=0.062,
        du=0.16,
        dv=0.08,
        steps=260,
        scale=1.85,
        bump_strength=0.15,
        contrast=1.40,
        description="Spotted iridescent rosettes across dark exoskeleton",
    ),
}


if _HAS_NUMBA:

    @njit(parallel=True, fastmath=True, cache=True)
    def _gray_scott_3d_numba(u: np.ndarray, v: np.ndarray, du: float, dv: float, feed: float, kill: float, steps: int):
        n = u.shape[0]
        u_next = np.empty_like(u)
        v_next = np.empty_like(v)

        for _ in range(steps):
            for i in prange(n):
                im = (i - 1) % n
                ip = (i + 1) % n
                for j in range(n):
                    jm = (j - 1) % n
                    jp = (j + 1) % n
                    for k in range(n):
                        km = (k - 1) % n
                        kp = (k + 1) % n
                        uc = u[i, j, k]
                        vc = v[i, j, k]
                        lap_u = (
                            u[im, j, k] + u[ip, j, k]
                            + u[i, jm, k] + u[i, jp, k]
                            + u[i, j, km] + u[i, j, kp]
                            - 6.0 * uc
                        )
                        lap_v = (
                            v[im, j, k] + v[ip, j, k]
                            + v[i, jm, k] + v[i, jp, k]
                            + v[i, j, km] + v[i, j, kp]
                            - 6.0 * vc
                        )
                        uvv = uc * vc * vc
                        un = uc + (du * lap_u - uvv + feed * (1.0 - uc))
                        vn = vc + (dv * lap_v + uvv - (feed + kill) * vc)
                        if un < 0.0:
                            un = 0.0
                        elif un > 1.0:
                            un = 1.0
                        if vn < 0.0:
                            vn = 0.0
                        elif vn > 1.0:
                            vn = 1.0
                        u_next[i, j, k] = un
                        v_next[i, j, k] = vn
            u, u_next = u_next, u
            v, v_next = v_next, v

        return v


def _gray_scott_3d_numpy(u: np.ndarray, v: np.ndarray, du: float, dv: float, feed: float, kill: float, steps: int):
    for _ in range(steps):
        lap_u = (
            np.roll(u, 1, 0) + np.roll(u, -1, 0)
            + np.roll(u, 1, 1) + np.roll(u, -1, 1)
            + np.roll(u, 1, 2) + np.roll(u, -1, 2)
            - 6.0 * u
        )
        lap_v = (
            np.roll(v, 1, 0) + np.roll(v, -1, 0)
            + np.roll(v, 1, 1) + np.roll(v, -1, 1)
            + np.roll(v, 1, 2) + np.roll(v, -1, 2)
            - 6.0 * v
        )
        uvv = u * v * v
        u = np.clip(u + du * lap_u - uvv + feed * (1.0 - u), 0.0, 1.0)
        v = np.clip(v + dv * lap_v + uvv - (feed + kill) * v, 0.0, 1.0)
    return v


@lru_cache(maxsize=16)
def generate_turing_volume(
    preset_name: str = "labyrinth_carapace",
    grid_size: int = 40,
    seed: int = 7,
) -> np.ndarray:
    """Generate a normalized periodic 3D Gray-Scott concentration field in ``[0, 1]``."""
    preset = TURING_PRESETS.get(preset_name, TURING_PRESETS["labyrinth_carapace"])
    rng = np.random.default_rng(seed)

    u = np.ones((grid_size, grid_size, grid_size), dtype=np.float64)
    v = np.zeros((grid_size, grid_size, grid_size), dtype=np.float64)

    # Seed multiple localized biochemical nucleation blobs
    n_blobs = max(grid_size // 2, 14)
    for _ in range(n_blobs):
        cx = int(rng.integers(0, grid_size))
        cy = int(rng.integers(0, grid_size))
        cz = int(rng.integers(0, grid_size))
        r = int(rng.integers(2, 4))
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                for dz in range(-r, r + 1):
                    if dx * dx + dy * dy + dz * dz <= r * r:
                        ix = (cx + dx) % grid_size
                        iy = (cy + dy) % grid_size
                        iz = (cz + dz) % grid_size
                        u[ix, iy, iz] = 0.50 + float(rng.uniform(-0.04, 0.04))
                        v[ix, iy, iz] = 0.25 + float(rng.uniform(-0.04, 0.04))

    if _HAS_NUMBA:
        field = _gray_scott_3d_numba(u, v, preset.du, preset.dv, preset.feed, preset.kill, preset.steps)
    else:
        field = _gray_scott_3d_numpy(u, v, preset.du, preset.dv, preset.feed, preset.kill, preset.steps)

    # Normalize robustly to [0, 1]
    lo, hi = float(np.percentile(field, 2)), float(np.percentile(field, 98))
    if hi - lo > 1e-6:
        normed = np.clip((field - lo) / (hi - lo), 0.0, 1.0)
    else:
        normed = np.zeros_like(field)
    return np.ascontiguousarray(normed, dtype=np.float64)


def sample_turing_and_grad(
    pts: np.ndarray,
    volume: np.ndarray,
    scale: float = 1.65,
) -> Tuple[np.ndarray, np.ndarray]:
    """Trilinearly sample a periodic 3D Turing volume and its spatial gradient at ``pts`` ``(N, 3)``."""
    n = volume.shape[0]
    coords = (pts * scale) % 1.0
    g = coords * n

    i0 = np.floor(g).astype(np.int32) % n
    f = g - np.floor(g)
    i1 = (i0 + 1) % n

    fx, fy, fz = f[:, 0], f[:, 1], f[:, 2]
    ix0, iy0, iz0 = i0[:, 0], i0[:, 1], i0[:, 2]
    ix1, iy1, iz1 = i1[:, 0], i1[:, 1], i1[:, 2]

    c000 = volume[ix0, iy0, iz0]
    c100 = volume[ix1, iy0, iz0]
    c010 = volume[ix0, iy1, iz0]
    c110 = volume[ix1, iy1, iz0]
    c001 = volume[ix0, iy0, iz1]
    c101 = volume[ix1, iy0, iz1]
    c011 = volume[ix0, iy1, iz1]
    c111 = volume[ix1, iy1, iz1]

    c00 = c000 * (1.0 - fx) + c100 * fx
    c10 = c010 * (1.0 - fx) + c110 * fx
    c01 = c001 * (1.0 - fx) + c101 * fx
    c11 = c011 * (1.0 - fx) + c111 * fx

    c0 = c00 * (1.0 - fy) + c10 * fy
    c1 = c01 * (1.0 - fy) + c11 * fy
    val = c0 * (1.0 - fz) + c1 * fz

    # Analytical trilinear gradient for bump mapping
    dc_dx = (
        ((c100 - c000) * (1.0 - fy) + (c110 - c010) * fy) * (1.0 - fz)
        + ((c101 - c001) * (1.0 - fy) + (c111 - c011) * fy) * fz
    )
    dc_dy = (c10 - c00) * (1.0 - fz) + (c11 - c01) * fz
    dc_dz = c1 - c0

    grad = np.stack([dc_dx, dc_dy, dc_dz], axis=1) * (scale * 0.5)
    return val, grad

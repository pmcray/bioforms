"""Deterministic 3D SDF raymarcher tuned for chitinous alien bioforms and arachnid silhouettes.

Features:
- Ray-AABB early culling + active-ray compaction for fast CPU execution
- Iridescent wet chitin shading, glossy obsidian ocelli catchlights, translucent
  membrane subsurface wrap, bioluminescent accents, and basalt ground shadows
- Soft penumbra shadows + multi-tap ambient occlusion + ACES filmic tone mapping
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import numpy as np
from PIL import Image

from ..anatomy.primitives import (
    BioformScene,
    MAT_BARK,
    MAT_BIOLUM,
    MAT_CARAPACE,
    MAT_CHITIN,
    MAT_CLAW,
    MAT_MEMBRANE,
    MAT_OCELLUS,
)
from ..anatomy.sdf import CompiledSDFScene, compile_sdf_scene, evaluate_sdf
from ..anatomy.kinematics import pose_scene


@dataclass
class CameraConfig:
    width: int = 512
    height: int = 512
    azimuth_deg: float = 32.0
    elevation_deg: float = 28.0
    fov_deg: float = 38.0
    distance_scale: float = 2.55
    ground_plane: bool = True
    max_steps: int = 72
    hit_eps: float = 0.0025


def _ray_aabb(
    ro: np.ndarray,
    rd: np.ndarray,
    bmin: np.ndarray,
    bmax: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized slab ray-AABB intersection returning ``(hit_mask, t_enter, t_exit)``."""
    inv_rd = np.where(np.abs(rd) > 1e-12, 1.0 / np.where(np.abs(rd) > 1e-12, rd, 1.0), 1e12)
    t0 = (bmin[None, :] - ro[None, :]) * inv_rd
    t1 = (bmax[None, :] - ro[None, :]) * inv_rd
    tmin = np.max(np.minimum(t0, t1), axis=1)
    tmax = np.min(np.maximum(t0, t1), axis=1)
    hit = (tmax >= np.maximum(tmin, 0.0)) & (tmax > 0.0)
    return hit, np.maximum(tmin, 0.0), tmax


def _estimate_normals(pts: np.ndarray, compiled: CompiledSDFScene, eps: float = 0.003) -> np.ndarray:
    """Tetrahedral 4-tap finite-difference SDF normal estimation."""
    k = np.array(
        [
            [1.0, -1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [-1.0, 1.0, -1.0],
            [1.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    grad = np.zeros_like(pts)
    for row in k:
        d, _ = evaluate_sdf(pts + row[None, :] * eps, compiled)
        grad += d[:, None] * row[None, :]
    norm = np.linalg.norm(grad, axis=1, keepdims=True)
    return grad / np.maximum(norm, 1e-12)


def _soft_shadow(
    pts: np.ndarray,
    light_dir: np.ndarray,
    compiled: CompiledSDFScene,
    t_max: float = 12.0,
    steps: int = 18,
    k_soft: float = 9.0,
) -> np.ndarray:
    n = pts.shape[0]
    res = np.ones(n, dtype=np.float64)
    t = np.full(n, 0.03, dtype=np.float64)
    active = np.ones(n, dtype=bool)

    for _ in range(steps):
        idx = np.nonzero(active)[0]
        if idx.size == 0:
            break
        p = pts[idx] + light_dir[None, :] * t[idx, None]
        d, _ = evaluate_sdf(p, compiled)
        hit = d < 0.002
        res[idx[hit]] = 0.0
        still = ~hit
        if np.any(still):
            s_idx = idx[still]
            s_d = d[still]
            res[s_idx] = np.minimum(res[s_idx], np.clip(k_soft * s_d / np.maximum(t[s_idx], 1e-4), 0.0, 1.0))
            t[s_idx] += np.clip(s_d, 0.02, 0.45)
            active[s_idx] = t[s_idx] < t_max
        active[idx[hit]] = False

    return np.clip(res, 0.0, 1.0)


def _ambient_occlusion(pts: np.ndarray, normals: np.ndarray, compiled: CompiledSDFScene) -> np.ndarray:
    ao = np.zeros(pts.shape[0], dtype=np.float64)
    sca = 1.0
    for step_d in (0.04, 0.11, 0.22, 0.38):
        d, _ = evaluate_sdf(pts + normals * step_d, compiled)
        ao += np.maximum(step_d - d, 0.0) * sca
        sca *= 0.62
    return np.clip(1.0 - 1.45 * ao, 0.08, 1.0)


def _aces_tonemap(rgb: np.ndarray) -> np.ndarray:
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    x = np.maximum(rgb, 0.0)
    mapped = (x * (a * x + b)) / (x * (c * x + d) + e)
    return np.clip(mapped, 0.0, 1.0)


def _shade_materials(
    pts: np.ndarray,
    normals: np.ndarray,
    view_dir: np.ndarray,
    mats: np.ndarray,
    shadow: np.ndarray,
    ao: np.ndarray,
    key_dir: np.ndarray,
    rim_dir: np.ndarray,
) -> np.ndarray:
    """Compute physically-inspired chitinous / arachnid material shading."""
    n = pts.shape[0]
    albedo = np.zeros((n, 3), dtype=np.float64)
    spec_power = np.full(n, 36.0, dtype=np.float64)
    spec_strength = np.full(n, 0.55, dtype=np.float64)
    irid_strength = np.zeros(n, dtype=np.float64)
    sss_strength = np.zeros(n, dtype=np.float64)
    emissive = np.zeros((n, 3), dtype=np.float64)

    # Spatial subtle organic mottle (deterministic trig micro-variation)
    mottle = 0.5 + 0.5 * np.sin(pts[:, 0] * 7.3 + np.cos(pts[:, 2] * 6.1) + pts[:, 1] * 5.2)

    # MAT_CHITIN (0): dark wet obsidian-umber with beetle-shell iridescence
    m0 = mats == MAT_CHITIN
    albedo[m0] = np.array([0.09, 0.075, 0.085]) + mottle[m0, None] * np.array([0.05, 0.03, 0.02])
    spec_power[m0] = 64.0
    spec_strength[m0] = 0.85
    irid_strength[m0] = 0.45

    # MAT_CARAPACE (1): deep armored maroon-charcoal plates
    m1 = mats == MAT_CARAPACE
    albedo[m1] = np.array([0.13, 0.06, 0.07]) + mottle[m1, None] * np.array([0.07, 0.04, 0.02])
    spec_power[m1] = 48.0
    spec_strength[m1] = 0.72
    irid_strength[m1] = 0.35

    # MAT_MEMBRANE (2): pale uncanny fleshy-amber translucent joints
    m2 = mats == MAT_MEMBRANE
    albedo[m2] = np.array([0.52, 0.38, 0.27]) + mottle[m2, None] * np.array([0.08, 0.05, 0.02])
    spec_power[m2] = 18.0
    spec_strength[m2] = 0.30
    sss_strength[m2] = 0.65

    # MAT_OCELLUS (3): pitch-black wet obsidian eyes with intense specular catchlight
    m3 = mats == MAT_OCELLUS
    albedo[m3] = np.array([0.012, 0.014, 0.018])
    spec_power[m3] = 220.0
    spec_strength[m3] = 2.40
    irid_strength[m3] = 0.25

    # MAT_CLAW (4): sharp dark keratin spines & terminal claws
    m4 = mats == MAT_CLAW
    albedo[m4] = np.array([0.045, 0.038, 0.035])
    spec_power[m4] = 90.0
    spec_strength[m4] = 0.90

    # MAT_BIOLUM (5): eerie deep-sea cyan-amber bioluminescence
    m5 = mats == MAT_BIOLUM
    albedo[m5] = np.array([0.08, 0.35, 0.32])
    emissive[m5] = np.array([0.22, 1.05, 0.85]) * (0.75 + 0.25 * mottle[m5, None])
    spec_power[m5] = 40.0
    spec_strength[m5] = 0.50

    # MAT_BARK (6): extinct prehistoric flora bark
    m6 = mats == MAT_BARK
    albedo[m6] = np.array([0.22, 0.17, 0.12]) + mottle[m6, None] * np.array([0.06, 0.07, 0.03])
    spec_power[m6] = 10.0
    spec_strength[m6] = 0.12

    ndotl = np.maximum(np.sum(normals * key_dir[None, :], axis=1), 0.0)
    ndotv = np.maximum(np.sum(normals * view_dir, axis=1), 0.0)
    fresnel = (1.0 - ndotv) ** 4

    # Key light (warm pale clinical spotlight)
    key_col = np.array([1.55, 1.44, 1.32])
    half_vec = key_dir[None, :] + view_dir
    half_vec /= np.maximum(np.linalg.norm(half_vec, axis=1, keepdims=True), 1e-12)
    ndoth = np.maximum(np.sum(normals * half_vec, axis=1), 0.0)
    spec = (ndoth ** spec_power) * spec_strength * (0.25 + 0.75 * shadow)

    # Cool rim backlight (silhouettes spidery legs dramatically!)
    rim_ndotl = np.maximum(np.sum(normals * rim_dir[None, :], axis=1), 0.0)
    rim_col = np.array([0.42, 0.62, 0.88])
    rim_term = (0.35 + 0.65 * fresnel) * (0.25 + 0.75 * rim_ndotl)

    # Subtle subsurface wrap for membranes
    wrap = np.maximum((np.sum(normals * key_dir[None, :], axis=1) + 0.55) / 1.55, 0.0)
    sss_col = np.array([0.85, 0.28, 0.14]) * (wrap * sss_strength)[:, None] * (0.4 + 0.6 * shadow[:, None])

    # Iridescent chitin Fresnel tint (shifts teal -> violet -> bronze at grazing angles)
    irid_phase = 2.6 * ndotv + 0.8 * mottle
    irid_rgb = np.stack(
        [
            0.35 + 0.35 * np.cos(irid_phase + 0.4),
            0.30 + 0.30 * np.cos(irid_phase + 2.2),
            0.40 + 0.35 * np.cos(irid_phase + 4.1),
        ],
        axis=1,
    )
    irid_term = irid_rgb * (irid_strength * (0.18 + 0.82 * fresnel))[:, None]

    # Ambient hemisphere fill
    hemi = 0.5 + 0.5 * normals[:, 1]
    amb_col = hemi[:, None] * np.array([0.16, 0.19, 0.24]) + (1.0 - hemi[:, None]) * np.array([0.07, 0.05, 0.05])

    color = (
        albedo * (amb_col * ao[:, None] + key_col[None, :] * (ndotl * (0.15 + 0.85 * shadow))[:, None])
        + key_col[None, :] * spec[:, None]
        + rim_col[None, :] * (rim_term * ao)[:, None] * 0.55
        + irid_term * (0.35 + 0.65 * ao[:, None])
        + sss_col
        + emissive
    )
    return color


def render_bioform(
    scene: BioformScene,
    camera: Optional[CameraConfig] = None,
    compiled: Optional[CompiledSDFScene] = None,
    ground_scene: bool = True,
) -> np.ndarray:
    """Render a ``BioformScene`` into an ``(H, W, 3)`` uint8 RGB image."""
    cam = camera or CameraConfig()
    work_scene = scene.copy()
    if ground_scene and cam.ground_plane:
        work_scene.ground_to_y0()

    sdf_scene = compiled if compiled is not None else compile_sdf_scene(work_scene)
    bmin, bmax = sdf_scene.bmin, sdf_scene.bmax
    center = 0.5 * (bmin + bmax)
    radius = float(0.5 * np.linalg.norm(bmax - bmin))
    radius = max(radius, 0.5)

    # Place camera on orbit sphere around bioform center
    az = np.radians(cam.azimuth_deg)
    el = np.radians(cam.elevation_deg)
    dist = radius * cam.distance_scale
    ro = center + dist * np.array([np.cos(el) * np.sin(az), np.sin(el), np.cos(el) * np.cos(az)], dtype=np.float64)
    if cam.ground_plane:
        ro[1] = max(ro[1], 0.25)

    target = center.copy()
    fwd = target - ro
    fwd /= np.linalg.norm(fwd)
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(fwd, world_up)
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    up /= np.linalg.norm(up)

    H, W = cam.height, cam.width
    aspect = W / float(H)
    tan_half = np.tan(np.radians(cam.fov_deg) * 0.5)

    u = (np.linspace(-1.0, 1.0, W, dtype=np.float64) * aspect * tan_half)[None, :]
    v = (np.linspace(1.0, -1.0, H, dtype=np.float64) * tan_half)[:, None]

    rd = fwd[None, None, :] + u[:, :, None] * right[None, None, :] + v[:, :, None] * up[None, None, :]
    rd = rd.reshape(-1, 3)
    rd /= np.linalg.norm(rd, axis=1, keepdims=True)
    n_pix = rd.shape[0]

    # Moody clinical studio backdrop gradient
    bg_grad = np.clip(0.5 * (rd[:, 1] + 0.35), 0.0, 1.0)[:, None]
    rgb = (1.0 - bg_grad) * np.array([0.025, 0.028, 0.038]) + bg_grad * np.array([0.08, 0.095, 0.125])

    key_dir = np.array([0.55, 0.78, 0.35], dtype=np.float64)
    key_dir /= np.linalg.norm(key_dir)
    rim_dir = np.array([-0.68, 0.42, -0.60], dtype=np.float64)
    rim_dir /= np.linalg.norm(rim_dir)

    # 1. Ground plane intersection (y = 0)
    t_ground = np.full(n_pix, np.inf, dtype=np.float64)
    if cam.ground_plane:
        g_mask = rd[:, 1] < -1e-4
        tg = -ro[1] / np.where(g_mask, rd[:, 1], -1.0)
        g_valid = g_mask & (tg > 0.0) & (tg < dist * 6.0)
        t_ground[g_valid] = tg[g_valid]

    # 2. Sphere-trace SDF strictly inside ray-AABB interval
    hit_box, t_enter, t_exit = _ray_aabb(ro, rd, bmin, bmax)
    cand_idx = np.nonzero(hit_box)[0]

    hit_bio = np.zeros(n_pix, dtype=bool)
    t_bio = np.full(n_pix, np.inf, dtype=np.float64)
    mat_bio = np.zeros(n_pix, dtype=np.int32)

    if cand_idx.size > 0:
        active = cand_idx.copy()
        t_curr = t_enter[active].copy()
        t_lim = np.minimum(t_exit[active], t_ground[active])

        for _ in range(cam.max_steps):
            if active.size == 0:
                break
            pts = ro[None, :] + rd[active] * t_curr[:, None]
            d, m = evaluate_sdf(pts, sdf_scene)

            found = d < cam.hit_eps
            if np.any(found):
                f_idx = active[found]
                hit_bio[f_idx] = True
                t_bio[f_idx] = t_curr[found]
                mat_bio[f_idx] = m[found]

            keep = (~found) & ((t_curr + np.maximum(d, cam.hit_eps)) < t_lim)
            if not np.any(keep):
                break
            active = active[keep]
            t_curr = t_curr[keep] + np.maximum(d[keep] * 0.92, cam.hit_eps)
            t_lim = t_lim[keep]

    # 3. Shade ground plane where not occluded by bioform
    if cam.ground_plane:
        g_pix = np.nonzero((t_ground < t_bio) & np.isfinite(t_ground))[0]
        if g_pix.size > 0:
            gp = ro[None, :] + rd[g_pix] * t_ground[g_pix, None]
            r_xz = np.hypot(gp[:, 0] - center[0], gp[:, 2] - center[2])
            fade = np.exp(-((r_xz / (radius * 2.8)) ** 2))
            # Organic multi-frequency dark basalt mineral grain (no regular grid artifacts)
            grain = (
                0.5
                + 0.25 * np.sin(gp[:, 0] * 5.7 + np.cos(gp[:, 2] * 4.3))
                + 0.15 * np.sin(gp[:, 0] * 13.1 - gp[:, 2] * 11.7)
                + 0.10 * np.cos((gp[:, 0] + gp[:, 2]) * 23.0)
            )
            g_albedo = np.array([0.072, 0.076, 0.086]) + grain[:, None] * 0.018
            g_sh = _soft_shadow(gp + np.array([0.0, 0.015, 0.0]), key_dir, sdf_scene, steps=16, k_soft=7.5)
            # Soft contact shadow under limbs close to ground
            d_near, _ = evaluate_sdf(gp + np.array([0.0, 0.06, 0.0]), sdf_scene)
            contact_ao = np.clip(d_near / 0.35, 0.12, 1.0)
            g_col = g_albedo * (0.28 + 0.72 * g_sh[:, None]) * (0.35 + 0.65 * contact_ao[:, None]) * 1.45
            rgb[g_pix] = rgb[g_pix] * (1.0 - fade[:, None]) + g_col * fade[:, None]

    # 4. Shade hit bioform pixels
    b_pix = np.nonzero(hit_bio)[0]
    if b_pix.size > 0:
        bp = ro[None, :] + rd[b_pix] * t_bio[b_pix, None]
        bn = _estimate_normals(bp, sdf_scene)
        b_view = -rd[b_pix]
        b_sh = _soft_shadow(bp + bn * 0.012, key_dir, sdf_scene, steps=16, k_soft=9.0)
        b_ao = _ambient_occlusion(bp, bn, sdf_scene)
        rgb[b_pix] = _shade_materials(bp, bn, b_view, mat_bio[b_pix], b_sh, b_ao, key_dir, rim_dir)

    # ACES tone mapping + sRGB gamma
    rgb = _aces_tonemap(rgb)
    rgb = np.power(np.clip(rgb, 0.0, 1.0), 1.0 / 2.2)
    return (rgb.reshape(H, W, 3) * 255.0 + 0.5).astype(np.uint8)


def save_png(image: np.ndarray, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image, mode="RGB").save(out)
    return out


def render_animation_mp4(
    scene: BioformScene,
    out_path: str | Path,
    frames: int = 36,
    fps: int = 18,
    mode: str = "metachronal",
    turntable_deg: float = 45.0,
    camera: Optional[CameraConfig] = None,
) -> Path:
    """Render a kinematic + subtle orbit MP4 animation of a bioform."""
    import imageio.v2 as imageio

    base_cam = camera or CameraConfig(width=384, height=384)
    base_scene = scene.copy()
    if base_cam.ground_plane:
        base_scene.ground_to_y0()

    # Keep consistent framing bounds from rest pose so the camera never jitters
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    rendered_frames = []
    for i in range(frames):
        t = i / float(max(frames, 1))
        posed = pose_scene(base_scene, t, mode=mode)
        cam_i = CameraConfig(
            width=base_cam.width,
            height=base_cam.height,
            azimuth_deg=base_cam.azimuth_deg + turntable_deg * t,
            elevation_deg=base_cam.elevation_deg,
            fov_deg=base_cam.fov_deg,
            distance_scale=base_cam.distance_scale,
            ground_plane=base_cam.ground_plane,
            max_steps=base_cam.max_steps,
            hit_eps=base_cam.hit_eps,
        )
        rendered_frames.append(render_bioform(posed, camera=cam_i, ground_scene=False))

    imageio.mimsave(str(out), rendered_frames, fps=fps)
    return out

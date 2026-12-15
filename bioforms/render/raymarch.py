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
from ..anatomy.turing import TURING_PRESETS, generate_turing_volume, sample_turing_and_grad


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
    lighting_preset: str = "predator_horror"  # "predator_horror" | "clinical"
    camera_preset: str = "stance"             # "stance" | "portrait" | "top_silhouette"
    backend: str = "auto"                     # "auto" | "torch" | "numpy"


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
    turing_preset_name: str = "labyrinth_carapace",
    turing_seed: int = 7,
) -> np.ndarray:
    """Compute chitinous / arachnid shading driven by a 3D Gray-Scott Turing volume."""
    n = pts.shape[0]
    albedo = np.zeros((n, 3), dtype=np.float64)
    spec_power = np.full(n, 36.0, dtype=np.float64)
    spec_strength = np.full(n, 0.55, dtype=np.float64)
    irid_strength = np.zeros(n, dtype=np.float64)
    sss_strength = np.zeros(n, dtype=np.float64)
    emissive = np.zeros((n, 3), dtype=np.float64)

    # Sample genuine 3D Gray-Scott reaction-diffusion volume + spatial gradient
    preset = TURING_PRESETS.get(turing_preset_name, TURING_PRESETS["labyrinth_carapace"])
    vol = generate_turing_volume(preset.name, grid_size=40, seed=turing_seed)
    t_val, t_grad = sample_turing_and_grad(pts, vol, scale=preset.scale)
    t_contrast = np.clip((t_val - 0.5) * preset.contrast + 0.5, 0.0, 1.0)

    # Project 3D Turing gradient onto tangent plane for tactile dermal grooves / pores
    # (Skip obsidian ocelli so eyes stay mirror-smooth!)
    bump_mask = (mats != MAT_OCELLUS) & (mats != MAT_CLAW)
    dot_gn = np.sum(t_grad * normals, axis=1, keepdims=True)
    surf_grad = t_grad - dot_gn * normals
    bump_w = np.where(mats == MAT_CARAPACE, preset.bump_strength * 1.45, preset.bump_strength * 0.75)
    bump_w = np.where(bump_mask, bump_w, 0.0)
    normals = normals - surf_grad * bump_w[:, None]
    normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)

    # Darken recessed Turing pores / grooves slightly to heighten trypophobic/armored relief
    pore_ao = np.where(bump_mask, 0.72 + 0.28 * t_contrast, 1.0)
    ao = ao * pore_ao

    # MAT_CHITIN (0): dark wet obsidian-umber with Turing-modulated iridescence & warning veins
    m0 = mats == MAT_CHITIN
    albedo[m0] = np.array([0.06, 0.05, 0.065]) + t_contrast[m0, None] * np.array([0.11, 0.075, 0.045])
    spec_power[m0] = 68.0
    spec_strength[m0] = 0.88
    irid_strength[m0] = 0.35 + 0.35 * t_contrast[m0]

    # MAT_CARAPACE (1): armored maroon-charcoal plates with stark Turing aposematic markings
    m1 = mats == MAT_CARAPACE
    if preset.name == "venom_warning":
        albedo[m1] = np.array([0.045, 0.032, 0.042]) + (t_contrast[m1, None] ** 1.4) * np.array([0.38, 0.14, 0.04])
    elif preset.name == "trypo_pores":
        # Pale bone-plum ridges surrounding dark sunken pores
        albedo[m1] = np.array([0.035, 0.022, 0.032]) + (t_contrast[m1, None] ** 0.85) * np.array([0.24, 0.14, 0.15])
    else:
        albedo[m1] = np.array([0.065, 0.032, 0.045]) + t_contrast[m1, None] * np.array([0.19, 0.095, 0.075])
    spec_power[m1] = 52.0
    spec_strength[m1] = 0.78
    irid_strength[m1] = 0.28 + 0.25 * t_contrast[m1]

    # MAT_MEMBRANE (2): pale uncanny fleshy-amber translucent joints with vascular Turing veins
    m2 = mats == MAT_MEMBRANE
    albedo[m2] = np.array([0.46, 0.31, 0.22]) + t_contrast[m2, None] * np.array([0.14, 0.08, 0.04])
    spec_power[m2] = 20.0
    spec_strength[m2] = 0.32
    sss_strength[m2] = 0.70

    # MAT_OCELLUS (3): pitch-black wet obsidian eyes with intense specular catchlight
    m3 = mats == MAT_OCELLUS
    albedo[m3] = np.array([0.010, 0.012, 0.016])
    spec_power[m3] = 240.0
    spec_strength[m3] = 2.60
    irid_strength[m3] = 0.22

    # MAT_CLAW (4): sharp dark keratin spines, mandibles & terminal claws
    m4 = mats == MAT_CLAW
    albedo[m4] = np.array([0.038, 0.032, 0.030])
    spec_power[m4] = 95.0
    spec_strength[m4] = 0.95

    # MAT_BIOLUM (5): eerie deep-sea cyan-emerald bioluminescence modulated by Turing veins
    m5 = mats == MAT_BIOLUM
    albedo[m5] = np.array([0.06, 0.32, 0.30])
    emissive[m5] = np.array([0.20, 1.10, 0.88]) * (0.55 + 0.55 * t_contrast[m5, None])
    spec_power[m5] = 42.0
    spec_strength[m5] = 0.52

    # MAT_BARK (6): extinct prehistoric flora bark
    m6 = mats == MAT_BARK
    albedo[m6] = np.array([0.19, 0.14, 0.10]) + t_contrast[m6, None] * np.array([0.10, 0.09, 0.04])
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
    irid_phase = 2.6 * ndotv + 1.1 * t_contrast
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
    fixed_frame_bounds: Optional[tuple[np.ndarray, np.ndarray]] = None,
) -> np.ndarray:
    """Render a ``BioformScene`` into an ``(H, W, 3)`` uint8 RGB image."""
    cam = camera or CameraConfig()

    if cam.backend == "torch":
        from .torch_raymarch import render_bioform_torch

        return render_bioform_torch(
            scene,
            camera=cam,
            compiled=compiled,
            ground_scene=ground_scene,
            fixed_frame_bounds=fixed_frame_bounds,
        )
    if cam.backend == "auto":
        from .torch_raymarch import render_bioform_torch, torch_cuda_available

        if torch_cuda_available():
            return render_bioform_torch(
                scene,
                camera=cam,
                compiled=compiled,
                ground_scene=ground_scene,
                fixed_frame_bounds=fixed_frame_bounds,
            )

    work_scene = scene.copy()
    if ground_scene and cam.ground_plane:
        work_scene.ground_to_y0()

    sdf_scene = compiled if compiled is not None else compile_sdf_scene(work_scene)
    bmin, bmax = sdf_scene.bmin, sdf_scene.bmax
    frame_bmin, frame_bmax = fixed_frame_bounds if fixed_frame_bounds is not None else (bmin, bmax)
    center = 0.5 * (frame_bmin + frame_bmax)
    radius = float(0.5 * np.linalg.norm(frame_bmax - frame_bmin))
    radius = max(radius, 0.5)

    # Place camera according to camera_preset ("stance", "portrait", or "top_silhouette")
    if cam.camera_preset == "portrait" and work_scene.ocelli:
        eye_center = np.mean(np.array([o.pos for o in work_scene.ocelli]), axis=0)
        body_center = work_scene.ellipsoids[0].pos if work_scene.ellipsoids else center
        face_dir = eye_center - body_center
        face_dir[1] *= 0.35
        fn = float(np.linalg.norm(face_dir))
        face_dir = face_dir / fn if fn > 1e-5 else np.array([0.0, 0.0, 1.0])
        target = eye_center * 0.72 + body_center * 0.28
        ro = target + face_dir * (radius * 0.92) + np.array([radius * 0.16, radius * 0.12, 0.0])
        if cam.ground_plane:
            ro[1] = max(ro[1], 0.28)
    elif cam.camera_preset == "top_silhouette":
        target = center.copy()
        ro = center + np.array([0.05, radius * cam.distance_scale * 1.15, 0.08], dtype=np.float64)
    else:
        az = np.radians(cam.azimuth_deg)
        el = np.radians(cam.elevation_deg)
        dist = radius * cam.distance_scale
        ro = center + dist * np.array([np.cos(el) * np.sin(az), np.sin(el), np.cos(el) * np.cos(az)], dtype=np.float64)
        if cam.ground_plane:
            ro[1] = max(ro[1], 0.25)
        target = center.copy()

    dist = float(np.linalg.norm(target - ro))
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

    # Backdrop & lighting tailored to preset
    bg_grad = np.clip(0.5 * (rd[:, 1] + 0.35), 0.0, 1.0)[:, None]
    if cam.lighting_preset == "predator_horror":
        rgb = (1.0 - bg_grad) * np.array([0.012, 0.014, 0.022]) + bg_grad * np.array([0.048, 0.060, 0.088])
        key_dir = np.array([0.62, 0.64, 0.45], dtype=np.float64)
        rim_dir = np.array([-0.74, 0.38, -0.56], dtype=np.float64)
    else:
        rgb = (1.0 - bg_grad) * np.array([0.025, 0.028, 0.038]) + bg_grad * np.array([0.08, 0.095, 0.125])
        key_dir = np.array([0.55, 0.78, 0.35], dtype=np.float64)
        rim_dir = np.array([-0.68, 0.42, -0.60], dtype=np.float64)
    key_dir /= np.linalg.norm(key_dir)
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
        # Subtle atmospheric depth fog in predator_horror mode
        if cam.lighting_preset == "predator_horror":
            fog = 1.0 - np.exp(-np.maximum(t_bio[b_pix] - dist * 0.65, 0.0) * 0.055)
            fog_col = np.array([0.022, 0.028, 0.042])
            bio_rgb = _shade_materials(
                bp,
                bn,
                b_view,
                mat_bio[b_pix],
                b_sh,
                b_ao,
                key_dir,
                rim_dir,
                turing_preset_name=work_scene.turing_preset,
                turing_seed=work_scene.turing_seed,
            )
            rgb[b_pix] = bio_rgb * (1.0 - fog[:, None]) + fog_col[None, :] * fog[:, None]
        else:
            rgb[b_pix] = _shade_materials(
                bp,
                bn,
                b_view,
                mat_bio[b_pix],
                b_sh,
                b_ao,
                key_dir,
                rim_dir,
                turing_preset_name=work_scene.turing_preset,
                turing_seed=work_scene.turing_seed,
            )

    # ACES tone mapping + sRGB gamma
    rgb = _aces_tonemap(rgb)
    rgb = np.power(np.clip(rgb, 0.0, 1.0), 1.0 / 2.2)
    return (rgb.reshape(H, W, 3) * 255.0 + 0.5).astype(np.uint8)


def save_png(image: np.ndarray, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image, mode="RGB").save(out)
    return out


def _encode_video(frames: list[np.ndarray], out: Path, fps: int) -> None:
    """Encode RGB uint8 frames to MP4 (PyAV -> OpenCV fallback) or animated GIF."""
    if out.suffix.lower() == ".gif":
        pil_frames = [Image.fromarray(f, mode="RGB") for f in frames]
        pil_frames[0].save(
            out,
            save_all=True,
            append_images=pil_frames[1:],
            duration=int(round(1000.0 / max(fps, 1))),
            loop=0,
        )
        return

    try:
        import av

        h, w, _ = frames[0].shape
        with av.open(str(out), mode="w") as container:
            codec_name = "libx264"
            try:
                stream = container.add_stream(codec_name, rate=fps)
            except Exception:
                stream = container.add_stream("mpeg4", rate=fps)
            stream.width = w
            stream.height = h
            stream.pix_fmt = "yuv420p"
            for rgb in frames:
                vf = av.VideoFrame.from_ndarray(rgb, format="rgb24")
                for packet in stream.encode(vf):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        return
    except Exception:
        pass

    import cv2

    h, w, _ = frames[0].shape
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    for rgb in frames:
        writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    writer.release()


def render_animation_mp4(
    scene: BioformScene,
    out_path: str | Path,
    frames: int = 36,
    fps: int = 18,
    mode: str = "metachronal",
    turntable_deg: float = 45.0,
    camera: Optional[CameraConfig] = None,
) -> Path:
    """Render a kinematic + subtle orbit MP4 (or GIF) animation of a bioform."""
    base_cam = camera or CameraConfig(width=384, height=384)
    base_scene = scene.copy()
    if base_cam.ground_plane:
        base_scene.ground_to_y0()

    # Lock camera framing bounds across the animation so the camera stays rock-steady
    base_bmin, base_bmax = base_scene.bounds()
    fixed_bounds = (base_bmin - 0.35, base_bmax + 0.35)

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
            lighting_preset=base_cam.lighting_preset,
            camera_preset=base_cam.camera_preset,
            backend=base_cam.backend,
        )
        rendered_frames.append(
            render_bioform(posed, camera=cam_i, ground_scene=False, fixed_frame_bounds=fixed_bounds)
        )

    _encode_video(rendered_frames, out, fps=fps)
    return out

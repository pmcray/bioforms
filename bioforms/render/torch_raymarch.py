"""PyTorch (CUDA / CPU) vectorized 3D SDF evaluator and raymarcher for Bioforms.

Designed for zero-friction GPU acceleration on Google Colab (T4 / L4 / A100) where
``torch`` is already present alongside the local VLM critic. Uses chunked float32
tensor evaluation so 512x512–1024x1024 renders stay well within T4 VRAM limits
even while a 4-bit 7B VLM is resident in GPU memory.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple
import numpy as np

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
from ..anatomy.sdf import CompiledSDFScene, compile_sdf_scene
from ..anatomy.turing import TURING_PRESETS, generate_turing_volume


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def torch_cuda_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


@dataclass
class TorchCompiledSDFScene:
    """Device-resident PyTorch tensors mirroring ``CompiledSDFScene``."""

    device: Any
    cap_a: Any
    cap_ba: Any
    cap_l2: Any
    cap_r0: Any
    cap_r1: Any
    cap_mat: Any

    sp_a: Any
    sp_ba: Any
    sp_l2: Any
    sp_r0: Any
    sp_r1: Any
    sp_mat: Any

    ell_pos: Any
    ell_radii: Any
    ell_inv_basis: Any
    ell_mat: Any

    jnt_pos: Any
    jnt_r: Any
    jnt_mat: Any

    oc_pos: Any
    oc_r: Any
    oc_mat: Any

    pore_pos: Any
    pore_r: Any

    mem_a: Any
    mem_b: Any
    mem_c: Any
    mem_t: Any
    mem_mat: Any

    smooth_k: float
    chitin_rib_freq: float
    chitin_rib_amp: float
    bmin: Any
    bmax: Any


def compile_sdf_scene_torch(compiled: CompiledSDFScene, device: Any = None) -> TorchCompiledSDFScene:
    """Upload a ``CompiledSDFScene`` to PyTorch tensors on ``device`` (CUDA if available by default)."""
    import torch

    if device is None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    def _f(arr: np.ndarray) -> Any:
        return torch.as_tensor(np.ascontiguousarray(arr, dtype=np.float32), dtype=torch.float32, device=dev)

    def _i(arr: np.ndarray) -> Any:
        return torch.as_tensor(np.ascontiguousarray(arr, dtype=np.int32), dtype=torch.int32, device=dev)

    return TorchCompiledSDFScene(
        device=dev,
        cap_a=_f(compiled.cap_a),
        cap_ba=_f(compiled.cap_ba),
        cap_l2=_f(compiled.cap_l2),
        cap_r0=_f(compiled.cap_r0),
        cap_r1=_f(compiled.cap_r1),
        cap_mat=_i(compiled.cap_mat),
        sp_a=_f(compiled.sp_a),
        sp_ba=_f(compiled.sp_ba),
        sp_l2=_f(compiled.sp_l2),
        sp_r0=_f(compiled.sp_r0),
        sp_r1=_f(compiled.sp_r1),
        sp_mat=_i(compiled.sp_mat),
        ell_pos=_f(compiled.ell_pos),
        ell_radii=_f(compiled.ell_radii),
        ell_inv_basis=_f(compiled.ell_inv_basis),
        ell_mat=_i(compiled.ell_mat),
        jnt_pos=_f(compiled.jnt_pos),
        jnt_r=_f(compiled.jnt_r),
        jnt_mat=_i(compiled.jnt_mat),
        oc_pos=_f(compiled.oc_pos),
        oc_r=_f(compiled.oc_r),
        oc_mat=_i(compiled.oc_mat),
        pore_pos=_f(compiled.pore_pos),
        pore_r=_f(compiled.pore_r),
        mem_a=_f(compiled.mem_a),
        mem_b=_f(compiled.mem_b),
        mem_c=_f(compiled.mem_c),
        mem_t=_f(compiled.mem_t),
        mem_mat=_i(compiled.mem_mat),
        smooth_k=float(compiled.smooth_k),
        chitin_rib_freq=float(compiled.chitin_rib_freq),
        chitin_rib_amp=float(compiled.chitin_rib_amp),
        bmin=_f(compiled.bmin),
        bmax=_f(compiled.bmax),
    )


def _ud_triangle_torch(p: Any, a: Any, b: Any, c: Any) -> Any:
    """Exact unsigned distance from ``p`` ``(N, 3)`` to triangles ``(M, 3)`` returning ``(N, M)``."""
    import torch

    ba = b - a  # (M, 3)
    cb = c - b
    ac = a - c
    nor = torch.linalg.cross(ba, ac, dim=-1)  # (M, 3)

    pa = p[:, None, :] - a[None, :, :]  # (N, M, 3)
    pb = p[:, None, :] - b[None, :, :]
    pc = p[:, None, :] - c[None, :, :]

    e1 = torch.linalg.cross(ba, nor, dim=-1)[None, :, :]
    e2 = torch.linalg.cross(cb, nor, dim=-1)[None, :, :]
    e3 = torch.linalg.cross(ac, nor, dim=-1)[None, :, :]

    s1 = torch.where((e1 * pa).sum(dim=-1) >= 0.0, 1.0, -1.0)
    s2 = torch.where((e2 * pb).sum(dim=-1) >= 0.0, 1.0, -1.0)
    s3 = torch.where((e3 * pc).sum(dim=-1) >= 0.0, 1.0, -1.0)
    inside = (s1 + s2 + s3) >= 2.0

    # Closest edge distances
    ba2 = (ba * ba).sum(dim=-1)[None, :] + 1e-12
    t1 = torch.clamp((ba[None, :, :] * pa).sum(dim=-1) / ba2, 0.0, 1.0)
    d1 = ((ba[None, :, :] * t1[:, :, None] - pa) ** 2).sum(dim=-1)

    cb2 = (cb * cb).sum(dim=-1)[None, :] + 1e-12
    t2 = torch.clamp((cb[None, :, :] * pb).sum(dim=-1) / cb2, 0.0, 1.0)
    d2 = ((cb[None, :, :] * t2[:, :, None] - pb) ** 2).sum(dim=-1)

    ac2 = (ac * ac).sum(dim=-1)[None, :] + 1e-12
    t3 = torch.clamp((ac[None, :, :] * pc).sum(dim=-1) / ac2, 0.0, 1.0)
    d3 = ((ac[None, :, :] * t3[:, :, None] - pc) ** 2).sum(dim=-1)

    d_edge = torch.minimum(torch.minimum(d1, d2), d3)

    nor2 = (nor * nor).sum(dim=-1)[None, :] + 1e-12
    nd = (nor[None, :, :] * pa).sum(dim=-1)
    d_plane = (nd * nd) / nor2

    return torch.sqrt(torch.where(inside, d_plane, d_edge) + 1e-12)


def _smin_torch(d_cur: Any, d_new: Any, k: float) -> Tuple[Any, Any]:
    import torch

    if k <= 1e-9:
        take = d_new < d_cur
        return torch.where(take, d_new, d_cur), take.to(d_cur.dtype)
    h = torch.clamp(0.5 + 0.5 * (d_new - d_cur) / k, 0.0, 1.0)
    d = d_new * (1.0 - h) + d_cur * h - k * h * (1.0 - h)
    return d, 1.0 - h


def evaluate_sdf_torch(
    pts: Any,
    tscene: TorchCompiledSDFScene,
    chunk_size: int = 8192,
) -> Tuple[Any, Any]:
    """Evaluate exact 7-layer Bioforms SDF on GPU/CPU PyTorch tensors ``pts: (N, 3)``."""
    import torch

    n_pts = pts.shape[0]
    dev = tscene.device
    out_d = torch.empty(n_pts, dtype=torch.float32, device=dev)
    out_m = torch.empty(n_pts, dtype=torch.int32, device=dev)

    smooth_k = tscene.smooth_k
    k_ell = smooth_k * 1.4
    k_lim = smooth_k * 0.45
    k_jnt = smooth_k * 0.6
    k_mem = smooth_k * 0.55
    k_pore = 0.024
    rib_freq = tscene.chitin_rib_freq
    rib_amp = tscene.chitin_rib_amp

    n_ell = tscene.ell_pos.shape[0]
    n_cap = tscene.cap_a.shape[0]
    n_jnt = tscene.jnt_pos.shape[0]
    n_mem = tscene.mem_a.shape[0]
    n_pore = tscene.pore_pos.shape[0]
    n_sp = tscene.sp_a.shape[0]
    n_oc = tscene.oc_pos.shape[0]

    for start in range(0, n_pts, chunk_size):
        end = min(start + chunk_size, n_pts)
        p = pts[start:end]
        m = p.shape[0]

        d_body = torch.full((m,), 1e6, dtype=torch.float32, device=dev)
        m_body = torch.zeros((m,), dtype=torch.int32, device=dev)

        # 1. Oriented carapace ellipsoids
        if n_ell > 0:
            rel = p[:, None, :] - tscene.ell_pos[None, :, :]  # (m, Ne, 3)
            local = torch.einsum("mij,nmj->nmi", tscene.ell_inv_basis, rel)
            inv_r = 1.0 / tscene.ell_radii[None, :, :]
            a = local * inv_r
            k0 = torch.sqrt((a * a).sum(dim=-1) + 1e-12)
            b = a * inv_r
            k1 = torch.sqrt((b * b).sum(dim=-1) + 1e-12)
            de = k0 * (k0 - 1.0) / k1  # (m, Ne)
            for j in range(n_ell):
                d_body, w = _smin_torch(d_body, de[:, j], k_ell)
                m_body = torch.where(w > 0.5, tscene.ell_mat[j], m_body)

        # 2. Main tapered chitinous capsules
        if n_cap > 0:
            d_limbs = torch.full((m,), 1e6, dtype=torch.float32, device=dev)
            m_limbs = torch.zeros((m,), dtype=torch.int32, device=dev)
            cap_batch = 64
            for c0 in range(0, n_cap, cap_batch):
                c1 = min(c0 + cap_batch, n_cap)
                pa = p[:, None, :] - tscene.cap_a[None, c0:c1, :]
                ba = tscene.cap_ba[None, c0:c1, :]
                l2 = tscene.cap_l2[None, c0:c1]
                t = torch.clamp((pa * ba).sum(dim=-1) / l2, 0.0, 1.0)
                diff = pa - ba * t[:, :, None]
                dist_ax = torch.sqrt((diff * diff).sum(dim=-1) + 1e-12)
                r0 = tscene.cap_r0[None, c0:c1]
                r1 = tscene.cap_r1[None, c0:c1]
                rad = r0 + (r1 - r0) * t
                if rib_amp > 0.0 and rib_freq > 0.0:
                    seg_len = torch.sqrt(l2)
                    rm = torch.clamp(rad * 1.4, max=0.12)
                    rad = rad + rib_amp * rm * torch.sin(t * seg_len * rib_freq)
                dc = dist_ax - rad  # (m, batch)
                mats_b = tscene.cap_mat[c0:c1]
                for j in range(c1 - c0):
                    d_limbs, w = _smin_torch(d_limbs, dc[:, j], k_lim)
                    m_limbs = torch.where(w > 0.5, mats_b[j], m_limbs)

            d_body, w = _smin_torch(d_body, d_limbs, smooth_k)
            m_body = torch.where(w > 0.5, m_limbs, m_body)

        # 3. Swollen joint condyles
        if n_jnt > 0:
            dj = torch.sqrt(((p[:, None, :] - tscene.jnt_pos[None, :, :]) ** 2).sum(dim=-1) + 1e-12) - tscene.jnt_r[None, :]
            d_jmin, j_idx = torch.min(dj, dim=1)
            m_jmin = tscene.jnt_mat[j_idx]
            d_body, w = _smin_torch(d_body, d_jmin, k_jnt)
            m_body = torch.where(w > 0.5, m_jmin, m_body)

        # 3b. Translucent webbed joint membranes
        if n_mem > 0:
            dm = _ud_triangle_torch(p, tscene.mem_a, tscene.mem_b, tscene.mem_c) - tscene.mem_t[None, :]
            for j in range(n_mem):
                d_body, w = _smin_torch(d_body, dm[:, j], k_mem)
                m_body = torch.where(w > 0.55, tscene.mem_mat[j], m_body)

        # 3c. Negative-SDF trypophobic dermal pores (smooth subtraction)
        if n_pore > 0:
            dp_all = torch.sqrt(((p[:, None, :] - tscene.pore_pos[None, :, :]) ** 2).sum(dim=-1) + 1e-12) - tscene.pore_r[None, :]
            mat_mem_t = torch.tensor(MAT_MEMBRANE, dtype=torch.int32, device=dev)
            for j in range(n_pore):
                dp = dp_all[:, j]
                h = torch.clamp(0.5 - 0.5 * (d_body + dp) / k_pore, 0.0, 1.0)
                d_sub = d_body * (1.0 - h) + (-dp) * h + k_pore * h * (1.0 - h)
                carved = (d_sub > d_body + 1e-4) & ((-dp) > d_body - 0.015)
                m_body = torch.where(carved, mat_mem_t, m_body)
                d_body = d_sub

        # 4. Crisp sensory spines / setae (hard union)
        if n_sp > 0:
            sp_batch = 64
            for s0 in range(0, n_sp, sp_batch):
                s1 = min(s0 + sp_batch, n_sp)
                pa = p[:, None, :] - tscene.sp_a[None, s0:s1, :]
                ba = tscene.sp_ba[None, s0:s1, :]
                l2 = tscene.sp_l2[None, s0:s1]
                t = torch.clamp((pa * ba).sum(dim=-1) / l2, 0.0, 1.0)
                diff = pa - ba * t[:, :, None]
                ds = torch.sqrt((diff * diff).sum(dim=-1) + 1e-12) - (
                    tscene.sp_r0[None, s0:s1] + (tscene.sp_r1[None, s0:s1] - tscene.sp_r0[None, s0:s1]) * t
                )
                d_smin, s_idx = torch.min(ds, dim=1)
                m_smin = tscene.sp_mat[s0:s1][s_idx]
                take = d_smin < d_body
                d_body = torch.where(take, d_smin, d_body)
                m_body = torch.where(take, m_smin, m_body)

        # 5. Glossy obsidian ocelli (hard union)
        if n_oc > 0:
            do = torch.sqrt(((p[:, None, :] - tscene.oc_pos[None, :, :]) ** 2).sum(dim=-1) + 1e-12) - tscene.oc_r[None, :]
            d_omin, o_idx = torch.min(do, dim=1)
            m_omin = tscene.oc_mat[o_idx]
            take = d_omin < d_body
            d_body = torch.where(take, d_omin, d_body)
            m_body = torch.where(take, m_omin, m_body)

        out_d[start:end] = d_body
        out_m[start:end] = m_body

    return out_d, out_m


def _sample_turing_and_grad_torch(pts: Any, volume: Any, scale: float) -> Tuple[Any, Any]:
    """Trilinearly sample a periodic 3D Turing volume on GPU/CPU with analytical spatial gradient."""
    import torch

    n = volume.shape[0]
    coords = torch.remainder(pts * scale, 1.0)
    g = coords * float(n)
    g_floor = torch.floor(g)
    i0 = torch.remainder(g_floor.to(torch.long), n)
    f = g - g_floor
    i1 = torch.remainder(i0 + 1, n)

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

    dc_dx = (
        ((c100 - c000) * (1.0 - fy) + (c110 - c010) * fy) * (1.0 - fz)
        + ((c101 - c001) * (1.0 - fy) + (c111 - c011) * fy) * fz
    )
    dc_dy = (c10 - c00) * (1.0 - fz) + (c11 - c01) * fz
    dc_dz = c1 - c0

    grad = torch.stack([dc_dx, dc_dy, dc_dz], dim=1) * (scale * 0.5)
    return val, grad


def _ray_aabb_torch(ro: Any, rd: Any, bmin: Any, bmax: Any) -> Tuple[Any, Any, Any]:
    import torch

    safe_rd = torch.where(torch.abs(rd) > 1e-8, rd, torch.ones_like(rd))
    inv_rd = torch.where(torch.abs(rd) > 1e-8, 1.0 / safe_rd, torch.full_like(rd, 1e12))
    t0 = (bmin[None, :] - ro[None, :]) * inv_rd
    t1 = (bmax[None, :] - ro[None, :]) * inv_rd
    tmin = torch.minimum(t0, t1).max(dim=1).values
    tmax = torch.maximum(t0, t1).min(dim=1).values
    t_enter = torch.clamp(tmin, min=0.0)
    hit = (tmax >= t_enter) & (tmax > 0.0)
    return hit, t_enter, tmax


def _estimate_normals_torch(pts: Any, tscene: TorchCompiledSDFScene, eps: float = 0.003) -> Any:
    import torch

    dev = tscene.device
    k = torch.tensor(
        [
            [1.0, -1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [-1.0, 1.0, -1.0],
            [1.0, 1.0, 1.0],
        ],
        dtype=torch.float32,
        device=dev,
    )
    grad = torch.zeros_like(pts)
    for idx in range(4):
        row = k[idx]
        d, _ = evaluate_sdf_torch(pts + row[None, :] * eps, tscene)
        grad = grad + d[:, None] * row[None, :]
    return grad / torch.clamp(torch.linalg.norm(grad, dim=1, keepdim=True), min=1e-8)


def _soft_shadow_torch(
    pts: Any,
    light_dir: Any,
    tscene: TorchCompiledSDFScene,
    t_max: float = 12.0,
    steps: int = 18,
    k_soft: float = 9.0,
) -> Any:
    import torch

    dev = tscene.device
    n = pts.shape[0]
    res = torch.ones(n, dtype=torch.float32, device=dev)
    t = torch.full((n,), 0.03, dtype=torch.float32, device=dev)
    active = torch.arange(n, dtype=torch.long, device=dev)

    for _ in range(steps):
        if active.numel() == 0:
            break
        p = pts[active] + light_dir[None, :] * t[active, None]
        d, _ = evaluate_sdf_torch(p, tscene)
        hit = d < 0.002
        if torch.any(hit):
            res[active[hit]] = 0.0
        still = ~hit
        if not torch.any(still):
            break
        s_idx = active[still]
        s_d = d[still]
        res[s_idx] = torch.minimum(res[s_idx], torch.clamp(k_soft * s_d / torch.clamp(t[s_idx], min=1e-4), 0.0, 1.0))
        t[s_idx] = t[s_idx] + torch.clamp(s_d, 0.02, 0.45)
        active = s_idx[t[s_idx] < t_max]

    return torch.clamp(res, 0.0, 1.0)


def _ambient_occlusion_torch(pts: Any, normals: Any, tscene: TorchCompiledSDFScene) -> Any:
    import torch

    ao = torch.zeros(pts.shape[0], dtype=torch.float32, device=tscene.device)
    sca = 1.0
    for step_d in (0.04, 0.11, 0.22, 0.38):
        d, _ = evaluate_sdf_torch(pts + normals * step_d, tscene)
        ao = ao + torch.clamp(step_d - d, min=0.0) * sca
        sca *= 0.62
    return torch.clamp(1.0 - 1.45 * ao, 0.08, 1.0)


def _aces_tonemap_torch(rgb: Any) -> Any:
    import torch

    x = torch.clamp(rgb, min=0.0)
    mapped = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)
    return torch.clamp(mapped, 0.0, 1.0)


def _shade_materials_torch(
    pts: Any,
    normals: Any,
    view_dir: Any,
    mats: Any,
    shadow: Any,
    ao: Any,
    key_dir: Any,
    rim_dir: Any,
    turing_preset_name: str,
    turing_seed: int,
) -> Any:
    import torch

    dev = pts.device
    n = pts.shape[0]
    albedo = torch.zeros((n, 3), dtype=torch.float32, device=dev)
    spec_power = torch.full((n,), 36.0, dtype=torch.float32, device=dev)
    spec_strength = torch.full((n,), 0.55, dtype=torch.float32, device=dev)
    irid_strength = torch.zeros((n,), dtype=torch.float32, device=dev)
    sss_strength = torch.zeros((n,), dtype=torch.float32, device=dev)
    emissive = torch.zeros((n, 3), dtype=torch.float32, device=dev)

    preset = TURING_PRESETS.get(turing_preset_name, TURING_PRESETS["labyrinth_carapace"])
    vol_np = generate_turing_volume(preset.name, grid_size=40, seed=turing_seed)
    vol = torch.as_tensor(vol_np, dtype=torch.float32, device=dev)
    t_val, t_grad = _sample_turing_and_grad_torch(pts, vol, scale=preset.scale)
    t_contrast = torch.clamp((t_val - 0.5) * preset.contrast + 0.5, 0.0, 1.0)

    bump_mask = (mats != MAT_OCELLUS) & (mats != MAT_CLAW)
    dot_gn = (t_grad * normals).sum(dim=1, keepdim=True)
    surf_grad = t_grad - dot_gn * normals
    bump_w = torch.where(
        mats == MAT_CARAPACE,
        torch.full_like(t_val, preset.bump_strength * 1.45),
        torch.full_like(t_val, preset.bump_strength * 0.75),
    )
    bump_w = torch.where(bump_mask, bump_w, torch.zeros_like(bump_w))
    normals = normals - surf_grad * bump_w[:, None]
    normals = normals / torch.clamp(torch.linalg.norm(normals, dim=1, keepdim=True), min=1e-8)

    pore_ao = torch.where(bump_mask, 0.72 + 0.28 * t_contrast, torch.ones_like(t_contrast))
    ao = ao * pore_ao

    def _c(vals: Tuple[float, float, float]) -> Any:
        return torch.tensor(vals, dtype=torch.float32, device=dev)

    m0 = mats == MAT_CHITIN
    if torch.any(m0):
        albedo[m0] = _c((0.06, 0.05, 0.065)) + t_contrast[m0, None] * _c((0.11, 0.075, 0.045))
        spec_power[m0] = 68.0
        spec_strength[m0] = 0.88
        irid_strength[m0] = 0.35 + 0.35 * t_contrast[m0]

    m1 = mats == MAT_CARAPACE
    if torch.any(m1):
        if preset.name == "venom_warning":
            albedo[m1] = _c((0.045, 0.032, 0.042)) + (t_contrast[m1, None] ** 1.4) * _c((0.38, 0.14, 0.04))
        elif preset.name == "trypo_pores":
            albedo[m1] = _c((0.035, 0.022, 0.032)) + (t_contrast[m1, None] ** 0.85) * _c((0.24, 0.14, 0.15))
        else:
            albedo[m1] = _c((0.065, 0.032, 0.045)) + t_contrast[m1, None] * _c((0.19, 0.095, 0.075))
        spec_power[m1] = 52.0
        spec_strength[m1] = 0.78
        irid_strength[m1] = 0.28 + 0.25 * t_contrast[m1]

    m2 = mats == MAT_MEMBRANE
    if torch.any(m2):
        albedo[m2] = _c((0.46, 0.31, 0.22)) + t_contrast[m2, None] * _c((0.14, 0.08, 0.04))
        spec_power[m2] = 20.0
        spec_strength[m2] = 0.32
        sss_strength[m2] = 0.70

    m3 = mats == MAT_OCELLUS
    if torch.any(m3):
        albedo[m3] = _c((0.010, 0.012, 0.016))
        spec_power[m3] = 240.0
        spec_strength[m3] = 2.60
        irid_strength[m3] = 0.22

    m4 = mats == MAT_CLAW
    if torch.any(m4):
        albedo[m4] = _c((0.038, 0.032, 0.030))
        spec_power[m4] = 95.0
        spec_strength[m4] = 0.95

    m5 = mats == MAT_BIOLUM
    if torch.any(m5):
        albedo[m5] = _c((0.06, 0.32, 0.30))
        emissive[m5] = _c((0.20, 1.10, 0.88)) * (0.55 + 0.55 * t_contrast[m5, None])
        spec_power[m5] = 42.0
        spec_strength[m5] = 0.52

    m6 = mats == MAT_BARK
    if torch.any(m6):
        albedo[m6] = _c((0.19, 0.14, 0.10)) + t_contrast[m6, None] * _c((0.10, 0.09, 0.04))
        spec_power[m6] = 10.0
        spec_strength[m6] = 0.12

    ndotl = torch.clamp((normals * key_dir[None, :]).sum(dim=1), min=0.0)
    ndotv = torch.clamp((normals * view_dir).sum(dim=1), min=0.0)
    fresnel = (1.0 - ndotv) ** 4

    key_col = _c((1.55, 1.44, 1.32))
    half_vec = key_dir[None, :] + view_dir
    half_vec = half_vec / torch.clamp(torch.linalg.norm(half_vec, dim=1, keepdim=True), min=1e-8)
    ndoth = torch.clamp((normals * half_vec).sum(dim=1), min=0.0)
    spec = (ndoth ** spec_power) * spec_strength * (0.25 + 0.75 * shadow)

    rim_ndotl = torch.clamp((normals * rim_dir[None, :]).sum(dim=1), min=0.0)
    rim_col = _c((0.42, 0.62, 0.88))
    rim_term = (0.35 + 0.65 * fresnel) * (0.25 + 0.75 * rim_ndotl)

    wrap = torch.clamp(((normals * key_dir[None, :]).sum(dim=1) + 0.55) / 1.55, min=0.0)
    sss_col = _c((0.85, 0.28, 0.14)) * (wrap * sss_strength)[:, None] * (0.4 + 0.6 * shadow[:, None])

    irid_phase = 2.6 * ndotv + 1.1 * t_contrast
    irid_rgb = torch.stack(
        [
            0.35 + 0.35 * torch.cos(irid_phase + 0.4),
            0.30 + 0.30 * torch.cos(irid_phase + 2.2),
            0.40 + 0.35 * torch.cos(irid_phase + 4.1),
        ],
        dim=1,
    )
    irid_term = irid_rgb * (irid_strength * (0.18 + 0.82 * fresnel))[:, None]

    hemi = 0.5 + 0.5 * normals[:, 1]
    amb_col = hemi[:, None] * _c((0.16, 0.19, 0.24)) + (1.0 - hemi[:, None]) * _c((0.07, 0.05, 0.05))

    return (
        albedo * (amb_col * ao[:, None] + key_col[None, :] * (ndotl * (0.15 + 0.85 * shadow))[:, None])
        + key_col[None, :] * spec[:, None]
        + rim_col[None, :] * (rim_term * ao)[:, None] * 0.55
        + irid_term * (0.35 + 0.65 * ao[:, None])
        + sss_col
        + emissive
    )


def render_bioform_torch(
    scene: BioformScene,
    camera: Any,
    compiled: Optional[CompiledSDFScene] = None,
    ground_scene: bool = True,
    fixed_frame_bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    device: Any = None,
) -> np.ndarray:
    """Render a ``BioformScene`` into an ``(H, W, 3)`` uint8 RGB image using PyTorch (CUDA or CPU)."""
    import torch

    work_scene = scene.copy()
    if ground_scene and camera.ground_plane:
        work_scene.ground_to_y0()

    sdf_np = compiled if compiled is not None else compile_sdf_scene(work_scene)
    tscene = compile_sdf_scene_torch(sdf_np, device=device)
    dev = tscene.device

    bmin_np, bmax_np = sdf_np.bmin, sdf_np.bmax
    frame_bmin, frame_bmax = fixed_frame_bounds if fixed_frame_bounds is not None else (bmin_np, bmax_np)
    center_np = 0.5 * (frame_bmin + frame_bmax)
    radius = max(float(0.5 * np.linalg.norm(frame_bmax - frame_bmin)), 0.5)

    # Identical camera placement logic to CPU raymarcher
    if camera.camera_preset == "portrait" and work_scene.ocelli:
        eye_center = np.mean(np.array([o.pos for o in work_scene.ocelli]), axis=0)
        body_center = work_scene.ellipsoids[0].pos if work_scene.ellipsoids else center_np
        face_dir = eye_center - body_center
        face_dir[1] *= 0.35
        fn = float(np.linalg.norm(face_dir))
        face_dir = face_dir / fn if fn > 1e-5 else np.array([0.0, 0.0, 1.0])
        target_np = eye_center * 0.72 + body_center * 0.28
        ro_np = target_np + face_dir * (radius * 0.92) + np.array([radius * 0.16, radius * 0.12, 0.0])
        if camera.ground_plane:
            ro_np[1] = max(ro_np[1], 0.28)
    elif camera.camera_preset == "top_silhouette":
        target_np = center_np.copy()
        ro_np = center_np + np.array([0.05, radius * camera.distance_scale * 1.15, 0.08], dtype=np.float64)
    else:
        az = np.radians(camera.azimuth_deg)
        el = np.radians(camera.elevation_deg)
        dist_cam = radius * camera.distance_scale
        ro_np = center_np + dist_cam * np.array(
            [np.cos(el) * np.sin(az), np.sin(el), np.cos(el) * np.cos(az)], dtype=np.float64
        )
        if camera.ground_plane:
            ro_np[1] = max(ro_np[1], 0.25)
        target_np = center_np.copy()

    dist = float(np.linalg.norm(target_np - ro_np))
    fwd_np = (target_np - ro_np) / max(dist, 1e-8)
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right_np = np.cross(fwd_np, world_up)
    if np.linalg.norm(right_np) < 1e-6:
        right_np = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    right_np /= np.linalg.norm(right_np)
    up_np = np.cross(right_np, fwd_np)
    up_np /= np.linalg.norm(up_np)

    H, W = int(camera.height), int(camera.width)
    aspect = W / float(H)
    tan_half = float(np.tan(np.radians(camera.fov_deg) * 0.5))

    with torch.inference_mode():
        ro = torch.tensor(ro_np, dtype=torch.float32, device=dev)
        center = torch.tensor(center_np, dtype=torch.float32, device=dev)
        fwd = torch.tensor(fwd_np, dtype=torch.float32, device=dev)
        right = torch.tensor(right_np, dtype=torch.float32, device=dev)
        up = torch.tensor(up_np, dtype=torch.float32, device=dev)

        u = (torch.linspace(-1.0, 1.0, W, dtype=torch.float32, device=dev) * (aspect * tan_half))[None, :]
        v = (torch.linspace(1.0, -1.0, H, dtype=torch.float32, device=dev) * tan_half)[:, None]

        rd = fwd[None, None, :] + u[:, :, None] * right[None, None, :] + v[:, :, None] * up[None, None, :]
        rd = rd.reshape(-1, 3)
        rd = rd / torch.clamp(torch.linalg.norm(rd, dim=1, keepdim=True), min=1e-8)
        n_pix = rd.shape[0]

        bg_grad = torch.clamp(0.5 * (rd[:, 1] + 0.35), 0.0, 1.0)[:, None]
        if camera.lighting_preset == "predator_horror":
            rgb = (1.0 - bg_grad) * torch.tensor((0.012, 0.014, 0.022), device=dev) + bg_grad * torch.tensor(
                (0.048, 0.060, 0.088), device=dev
            )
            key_dir = torch.tensor((0.62, 0.64, 0.45), dtype=torch.float32, device=dev)
            rim_dir = torch.tensor((-0.74, 0.38, -0.56), dtype=torch.float32, device=dev)
        else:
            rgb = (1.0 - bg_grad) * torch.tensor((0.025, 0.028, 0.038), device=dev) + bg_grad * torch.tensor(
                (0.08, 0.095, 0.125), device=dev
            )
            key_dir = torch.tensor((0.55, 0.78, 0.35), dtype=torch.float32, device=dev)
            rim_dir = torch.tensor((-0.68, 0.42, -0.60), dtype=torch.float32, device=dev)
        key_dir = key_dir / torch.linalg.norm(key_dir)
        rim_dir = rim_dir / torch.linalg.norm(rim_dir)

        # 1. Ground plane intersection (y = 0)
        t_ground = torch.full((n_pix,), float("inf"), dtype=torch.float32, device=dev)
        if camera.ground_plane:
            g_mask = rd[:, 1] < -1e-4
            safe_rdy = torch.where(g_mask, rd[:, 1], torch.full_like(rd[:, 1], -1.0))
            tg = -ro[1] / safe_rdy
            g_valid = g_mask & (tg > 0.0) & (tg < dist * 6.0)
            t_ground = torch.where(g_valid, tg, t_ground)

        # 2. Sphere-trace SDF strictly inside ray-AABB interval
        hit_box, t_enter, t_exit = _ray_aabb_torch(ro, rd, tscene.bmin, tscene.bmax)
        cand_idx = torch.nonzero(hit_box, as_tuple=False).squeeze(1)

        hit_bio = torch.zeros((n_pix,), dtype=torch.bool, device=dev)
        t_bio = torch.full((n_pix,), float("inf"), dtype=torch.float32, device=dev)
        mat_bio = torch.zeros((n_pix,), dtype=torch.int32, device=dev)

        if cand_idx.numel() > 0:
            active = cand_idx
            t_curr = t_enter[active].clone()
            t_lim = torch.minimum(t_exit[active], t_ground[active])

            for _ in range(camera.max_steps):
                if active.numel() == 0:
                    break
                pts = ro[None, :] + rd[active] * t_curr[:, None]
                d, m = evaluate_sdf_torch(pts, tscene)

                found = d < camera.hit_eps
                if torch.any(found):
                    f_idx = active[found]
                    hit_bio[f_idx] = True
                    t_bio[f_idx] = t_curr[found]
                    mat_bio[f_idx] = m[found]

                keep = (~found) & ((t_curr + torch.clamp(d, min=camera.hit_eps)) < t_lim)
                if not torch.any(keep):
                    break
                active = active[keep]
                t_curr = t_curr[keep] + torch.clamp(d[keep] * 0.92, min=camera.hit_eps)
                t_lim = t_lim[keep]

        # 3. Shade ground plane
        if camera.ground_plane:
            g_pix = torch.nonzero((t_ground < t_bio) & torch.isfinite(t_ground), as_tuple=False).squeeze(1)
            if g_pix.numel() > 0:
                gp = ro[None, :] + rd[g_pix] * t_ground[g_pix, None]
                r_xz = torch.hypot(gp[:, 0] - center[0], gp[:, 2] - center[2])
                fade = torch.exp(-((r_xz / (radius * 2.8)) ** 2))
                grain = (
                    0.5
                    + 0.25 * torch.sin(gp[:, 0] * 5.7 + torch.cos(gp[:, 2] * 4.3))
                    + 0.15 * torch.sin(gp[:, 0] * 13.1 - gp[:, 2] * 11.7)
                    + 0.10 * torch.cos((gp[:, 0] + gp[:, 2]) * 23.0)
                )
                g_albedo = torch.tensor((0.072, 0.076, 0.086), device=dev) + grain[:, None] * 0.018
                up_off_s = torch.tensor((0.0, 0.015, 0.0), device=dev)
                up_off_c = torch.tensor((0.0, 0.06, 0.0), device=dev)
                g_sh = _soft_shadow_torch(gp + up_off_s, key_dir, tscene, steps=16, k_soft=7.5)
                d_near, _ = evaluate_sdf_torch(gp + up_off_c, tscene)
                contact_ao = torch.clamp(d_near / 0.35, 0.12, 1.0)
                g_col = g_albedo * (0.28 + 0.72 * g_sh[:, None]) * (0.35 + 0.65 * contact_ao[:, None]) * 1.45
                rgb[g_pix] = rgb[g_pix] * (1.0 - fade[:, None]) + g_col * fade[:, None]

        # 4. Shade bioform hits
        b_pix = torch.nonzero(hit_bio, as_tuple=False).squeeze(1)
        if b_pix.numel() > 0:
            bp = ro[None, :] + rd[b_pix] * t_bio[b_pix, None]
            bn = _estimate_normals_torch(bp, tscene)
            b_view = -rd[b_pix]
            b_sh = _soft_shadow_torch(bp + bn * 0.012, key_dir, tscene, steps=16, k_soft=9.0)
            b_ao = _ambient_occlusion_torch(bp, bn, tscene)
            bio_rgb = _shade_materials_torch(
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
            if camera.lighting_preset == "predator_horror":
                fog = 1.0 - torch.exp(-torch.clamp(t_bio[b_pix] - dist * 0.65, min=0.0) * 0.055)
                fog_col = torch.tensor((0.022, 0.028, 0.042), device=dev)
                rgb[b_pix] = bio_rgb * (1.0 - fog[:, None]) + fog_col[None, :] * fog[:, None]
            else:
                rgb[b_pix] = bio_rgb

        rgb = _aces_tonemap_torch(rgb)
        rgb = torch.pow(torch.clamp(rgb, 0.0, 1.0), 1.0 / 2.2)
        img_u8 = (rgb.reshape(H, W, 3) * 255.0 + 0.5).to(torch.uint8).cpu().numpy()
        return img_u8

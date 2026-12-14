"""Vectorized 3D Signed Distance Field (SDF) skinning and Marching Cubes mesh extraction.

Turns articulated L-system skeletons (tapered capsules, bulbous joint condyles,
oriented carapace ellipsoids, spines/setae, and obsidian ocelli) into continuous,
watertight 3D organic/chitinous surfaces.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple
import math
import numpy as np
from skimage.measure import marching_cubes

try:
    from numba import njit, prange
    _HAS_NUMBA = True
except Exception:  # pragma: no cover
    _HAS_NUMBA = False

from .primitives import BioformScene, MAT_CARAPACE, MAT_CHITIN, MAT_MEMBRANE


@dataclass
class CompiledSDFScene:
    """Contiguous NumPy arrays for fast vectorized SDF queries and bounding culling."""

    # Primary skeletal capsules (smooth-blended with carapace & joints)
    cap_a: np.ndarray        # (Nc, 3)
    cap_ba: np.ndarray       # (Nc, 3) end - start
    cap_l2: np.ndarray       # (Nc,)   dot(ba, ba)
    cap_r0: np.ndarray       # (Nc,)
    cap_r1: np.ndarray       # (Nc,)
    cap_mat: np.ndarray      # (Nc,) int32
    cap_bmin: np.ndarray     # (Nc, 3)
    cap_bmax: np.ndarray     # (Nc, 3)

    # Sharp spines / setae (hard-unioned so needle tips stay razor-sharp)
    sp_a: np.ndarray         # (Ns, 3)
    sp_ba: np.ndarray        # (Ns, 3)
    sp_l2: np.ndarray        # (Ns,)
    sp_r0: np.ndarray        # (Ns,)
    sp_r1: np.ndarray        # (Ns,)
    sp_mat: np.ndarray       # (Ns,) int32

    # Oriented carapace / organ ellipsoids
    ell_pos: np.ndarray      # (Ne, 3)
    ell_radii: np.ndarray    # (Ne, 3)
    ell_inv_basis: np.ndarray  # (Ne, 3, 3)
    ell_mat: np.ndarray      # (Ne,) int32

    # Swollen joint condyles
    jnt_pos: np.ndarray      # (Nj, 3)
    jnt_r: np.ndarray        # (Nj,)
    jnt_mat: np.ndarray      # (Nj,) int32

    # Crisp obsidian ocelli (hard-unioned)
    oc_pos: np.ndarray       # (No, 3)
    oc_r: np.ndarray         # (No,)
    oc_mat: np.ndarray       # (No,) int32

    # Negative-SDF trypophobic dermal pores (smoothly subtracted from carapace)
    pore_pos: np.ndarray     # (Np, 3)
    pore_r: np.ndarray       # (Np,)

    # Translucent webbed joint tendons / membranes (thin triangle SDFs)
    mem_a: np.ndarray        # (Nm, 3)
    mem_b: np.ndarray        # (Nm, 3)
    mem_c: np.ndarray        # (Nm, 3)
    mem_t: np.ndarray        # (Nm,)
    mem_mat: np.ndarray      # (Nm,) int32

    smooth_k: float
    chitin_rib_freq: float
    chitin_rib_amp: float
    bmin: np.ndarray
    bmax: np.ndarray


def compile_sdf_scene(scene: BioformScene) -> CompiledSDFScene:
    """Pack a ``BioformScene`` into contiguous float32/float64 arrays for fast SDF evaluation."""
    main_caps = [c for c in scene.capsules if not c.is_spine]
    spine_caps = [c for c in scene.capsules if c.is_spine]

    def _pack_caps(caps):
        if not caps:
            return (
                np.zeros((0, 3), dtype=np.float64),
                np.zeros((0, 3), dtype=np.float64),
                np.zeros((0,), dtype=np.float64),
                np.zeros((0,), dtype=np.float64),
                np.zeros((0,), dtype=np.float64),
                np.zeros((0,), dtype=np.int32),
            )
        a = np.array([c.start for c in caps], dtype=np.float64)
        b = np.array([c.end for c in caps], dtype=np.float64)
        ba = b - a
        l2 = np.maximum(np.sum(ba * ba, axis=1), 1e-12)
        r0 = np.array([c.r0 for c in caps], dtype=np.float64)
        r1 = np.array([c.r1 for c in caps], dtype=np.float64)
        mat = np.array([c.material for c in caps], dtype=np.int32)
        return a, ba, l2, r0, r1, mat

    ca, cba, cl2, cr0, cr1, cmat = _pack_caps(main_caps)
    if len(main_caps):
        rmax = np.maximum(cr0, cr1)[:, None] + scene.smooth_k
        cbmin = np.minimum(ca, ca + cba) - rmax
        cbmax = np.maximum(ca, ca + cba) + rmax
    else:
        cbmin = np.zeros((0, 3), dtype=np.float64)
        cbmax = np.zeros((0, 3), dtype=np.float64)

    sa, sba, sl2, sr0, sr1, smat = _pack_caps(spine_caps)

    if scene.ellipsoids:
        epos = np.array([e.pos for e in scene.ellipsoids], dtype=np.float64)
        erad = np.maximum(np.array([e.radii for e in scene.ellipsoids], dtype=np.float64), 1e-4)
        einv = np.array([e.basis.T for e in scene.ellipsoids], dtype=np.float64)
        emat = np.array([e.material for e in scene.ellipsoids], dtype=np.int32)
    else:
        epos = np.zeros((0, 3), dtype=np.float64)
        erad = np.zeros((0, 3), dtype=np.float64)
        einv = np.zeros((0, 3, 3), dtype=np.float64)
        emat = np.zeros((0,), dtype=np.int32)

    if scene.joints:
        jpos = np.array([j.pos for j in scene.joints], dtype=np.float64)
        jr = np.array([j.radius for j in scene.joints], dtype=np.float64)
        jmat = np.array([j.material for j in scene.joints], dtype=np.int32)
    else:
        jpos = np.zeros((0, 3), dtype=np.float64)
        jr = np.zeros((0,), dtype=np.float64)
        jmat = np.zeros((0,), dtype=np.int32)

    if scene.ocelli:
        opos = np.array([o.pos for o in scene.ocelli], dtype=np.float64)
        orad = np.array([o.radius for o in scene.ocelli], dtype=np.float64)
        omat = np.array([o.material for o in scene.ocelli], dtype=np.int32)
    else:
        opos = np.zeros((0, 3), dtype=np.float64)
        orad = np.zeros((0,), dtype=np.float64)
        omat = np.zeros((0,), dtype=np.int32)

    if scene.pores:
        ppos = np.array([p.pos for p in scene.pores], dtype=np.float64)
        prad = np.array([p.radius for p in scene.pores], dtype=np.float64)
    else:
        ppos = np.zeros((0, 3), dtype=np.float64)
        prad = np.zeros((0,), dtype=np.float64)

    if scene.membranes:
        ma = np.array([m.a for m in scene.membranes], dtype=np.float64)
        mb = np.array([m.b for m in scene.membranes], dtype=np.float64)
        mc = np.array([m.c for m in scene.membranes], dtype=np.float64)
        mt = np.array([m.thickness for m in scene.membranes], dtype=np.float64)
        mmat = np.array([m.material for m in scene.membranes], dtype=np.int32)
    else:
        ma = np.zeros((0, 3), dtype=np.float64)
        mb = np.zeros((0, 3), dtype=np.float64)
        mc = np.zeros((0, 3), dtype=np.float64)
        mt = np.zeros((0,), dtype=np.float64)
        mmat = np.zeros((0,), dtype=np.int32)

    bmin, bmax = scene.bounds()
    pad = max(scene.smooth_k * 2.0, 0.15)
    return CompiledSDFScene(
        cap_a=ca,
        cap_ba=cba,
        cap_l2=cl2,
        cap_r0=cr0,
        cap_r1=cr1,
        cap_mat=cmat,
        cap_bmin=cbmin,
        cap_bmax=cbmax,
        sp_a=sa,
        sp_ba=sba,
        sp_l2=sl2,
        sp_r0=sr0,
        sp_r1=sr1,
        sp_mat=smat,
        ell_pos=epos,
        ell_radii=erad,
        ell_inv_basis=einv,
        ell_mat=emat,
        jnt_pos=jpos,
        jnt_r=jr,
        jnt_mat=jmat,
        oc_pos=opos,
        oc_r=orad,
        oc_mat=omat,
        pore_pos=ppos,
        pore_r=prad,
        mem_a=ma,
        mem_b=mb,
        mem_c=mc,
        mem_t=mt,
        mem_mat=mmat,
        smooth_k=float(scene.smooth_k),
        chitin_rib_freq=float(scene.chitin_rib_freq),
        chitin_rib_amp=float(scene.chitin_rib_amp),
        bmin=bmin - pad,
        bmax=bmax + pad,
    )


def _smin_poly(a: np.ndarray, b: np.ndarray, k: float) -> Tuple[np.ndarray, np.ndarray]:
    """Polynomial smooth minimum returning ``(d_smooth, blend_factor_h)``."""
    if k <= 1e-9:
        take_b = b < a
        return np.where(take_b, b, a), take_b.astype(np.float64)
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    d = b * (1.0 - h) + a * h - k * h * (1.0 - h)
    # h near 0 means b dominates; h near 1 means a dominates
    return d, 1.0 - h


def _sd_tapered_capsule_batch(
    pts: np.ndarray,
    a: np.ndarray,
    ba: np.ndarray,
    l2: np.ndarray,
    r0: np.ndarray,
    r1: np.ndarray,
    rib_freq: float = 0.0,
    rib_amp: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate exact tapered capsule distances for N points against M capsules.

    Returns ``(dists, t_along)`` both of shape ``(N, M)``.
    """
    # pa: (N, M, 3)
    pa = pts[:, None, :] - a[None, :, :]
    t = np.clip(np.sum(pa * ba[None, :, :], axis=2) / l2[None, :], 0.0, 1.0)
    proj = pa - ba[None, :, :] * t[:, :, None]
    dist_axis = np.sqrt(np.sum(proj * proj, axis=2) + 1e-18)
    rad = r0[None, :] + (r1[None, :] - r0[None, :]) * t
    if rib_amp > 0.0 and rib_freq > 0.0:
        seg_len = np.sqrt(l2)[None, :]
        # Subtle transverse exoskeletal segmentation ridges along each chitinous limb
        rib = rib_amp * np.minimum(rad * 1.4, 0.12) * np.sin(t * seg_len * rib_freq)
        rad = rad + rib
    return dist_axis - rad, t


def _sd_ellipsoid_batch(
    pts: np.ndarray,
    pos: np.ndarray,
    radii: np.ndarray,
    inv_basis: np.ndarray,
) -> np.ndarray:
    """Inigo Quilez's bounded oriented ellipsoid SDF for N points vs M ellipsoids."""
    rel = pts[:, None, :] - pos[None, :, :]  # (N, M, 3)
    # Rotate into local frame: local[n, m] = inv_basis[m] @ rel[n, m]
    local = np.einsum("mij,nmj->nmi", inv_basis, rel)
    k0 = np.sqrt(np.sum((local / radii[None, :, :]) ** 2, axis=2) + 1e-18)
    k1 = np.sqrt(np.sum((local / (radii[None, :, :] ** 2)) ** 2, axis=2) + 1e-18)
    return k0 * (k0 - 1.0) / k1


if _HAS_NUMBA:

    @njit(fastmath=True, cache=True)
    def _ud_triangle(px, py, pz, ax, ay, az, bx, by, bz, cx, cy, cz):
        bax = bx - ax; bay = by - ay; baz = bz - az
        pax = px - ax; pay = py - ay; paz = pz - az
        cbx = cx - bx; cby = cy - by; cbz = cz - bz
        pbx = px - bx; pby = py - by; pbz = pz - bz
        acx = ax - cx; acy = ay - cy; acz = az - cz
        pcx = px - cx; pcy = py - cy; pcz = pz - cz
        nx = bay * acz - baz * acy
        ny = baz * acx - bax * acz
        nz = bax * acy - bay * acx

        # Edge plane signs
        e1x = bay * nz - baz * ny; e1y = baz * nx - bax * nz; e1z = bax * ny - bay * nx
        e2x = cby * nz - cbz * ny; e2y = cbz * nx - cbx * nz; e2z = cbx * ny - cby * nx
        e3x = acy * nz - acz * ny; e3y = acz * nx - acx * nz; e3z = acx * ny - acy * nx

        s = (
            (1.0 if (e1x * pax + e1y * pay + e1z * paz) >= 0.0 else -1.0)
            + (1.0 if (e2x * pbx + e2y * pby + e2z * pbz) >= 0.0 else -1.0)
            + (1.0 if (e3x * pcx + e3y * pcy + e3z * pcz) >= 0.0 else -1.0)
        )
        if s < 2.0:
            # Closest point on edges
            t1 = (bax * pax + bay * pay + baz * paz) / (bax * bax + bay * bay + baz * baz + 1e-18)
            t1 = 0.0 if t1 < 0.0 else (1.0 if t1 > 1.0 else t1)
            d1x = bax * t1 - pax; d1y = bay * t1 - pay; d1z = baz * t1 - paz
            d1 = d1x * d1x + d1y * d1y + d1z * d1z

            t2 = (cbx * pbx + cby * pby + cbz * pbz) / (cbx * cbx + cby * cby + cbz * cbz + 1e-18)
            t2 = 0.0 if t2 < 0.0 else (1.0 if t2 > 1.0 else t2)
            d2x = cbx * t2 - pbx; d2y = cby * t2 - pby; d2z = cbz * t2 - pbz
            d2 = d2x * d2x + d2y * d2y + d2z * d2z

            t3 = (acx * pcx + acy * pcy + acz * pcz) / (acx * acx + acy * acy + acz * acz + 1e-18)
            t3 = 0.0 if t3 < 0.0 else (1.0 if t3 > 1.0 else t3)
            d3x = acx * t3 - pcx; d3y = acy * t3 - pcy; d3z = acz * t3 - pcz
            d3 = d3x * d3x + d3y * d3y + d3z * d3z

            dm = d1 if d1 < d2 else d2
            if d3 < dm:
                dm = d3
            return math.sqrt(dm + 1e-18)
        else:
            nd = nx * pax + ny * pay + nz * paz
            return math.sqrt((nd * nd) / (nx * nx + ny * ny + nz * nz + 1e-18) + 1e-18)

    @njit(parallel=True, fastmath=True, cache=True)
    def _eval_sdf_numba(
        pts,
        cap_a, cap_ba, cap_l2, cap_r0, cap_r1, cap_mat,
        sp_a, sp_ba, sp_l2, sp_r0, sp_r1, sp_mat,
        ell_pos, ell_rad, ell_inv, ell_mat,
        jnt_pos, jnt_r, jnt_mat,
        oc_pos, oc_r, oc_mat,
        pore_pos, pore_r,
        mem_a, mem_b, mem_c, mem_t, mem_mat,
        smooth_k, rib_freq, rib_amp,
    ):
        n_pts = pts.shape[0]
        n_ell = ell_pos.shape[0]
        n_cap = cap_a.shape[0]
        n_jnt = jnt_pos.shape[0]
        n_sp = sp_a.shape[0]
        n_oc = oc_pos.shape[0]
        n_pore = pore_pos.shape[0]
        n_mem = mem_a.shape[0]

        out_d = np.empty(n_pts, dtype=np.float64)
        out_m = np.empty(n_pts, dtype=np.int32)

        k_ell = smooth_k * 1.4
        k_lim = smooth_k * 0.45
        k_jnt = smooth_k * 0.6
        k_mem = smooth_k * 0.55
        k_pore = 0.024

        for i in prange(n_pts):
            px = pts[i, 0]
            py = pts[i, 1]
            pz = pts[i, 2]

            d_body = 1e6
            m_body = 0

            # 1. Oriented carapace ellipsoids
            for j in range(n_ell):
                rx = px - ell_pos[j, 0]
                ry = py - ell_pos[j, 1]
                rz = pz - ell_pos[j, 2]
                lx = ell_inv[j, 0, 0] * rx + ell_inv[j, 0, 1] * ry + ell_inv[j, 0, 2] * rz
                ly = ell_inv[j, 1, 0] * rx + ell_inv[j, 1, 1] * ry + ell_inv[j, 1, 2] * rz
                lz = ell_inv[j, 2, 0] * rx + ell_inv[j, 2, 1] * ry + ell_inv[j, 2, 2] * rz
                ax = lx / ell_rad[j, 0]
                ay = ly / ell_rad[j, 1]
                az = lz / ell_rad[j, 2]
                k0 = math.sqrt(ax * ax + ay * ay + az * az + 1e-18)
                bx = ax / ell_rad[j, 0]
                by = ay / ell_rad[j, 1]
                bz = az / ell_rad[j, 2]
                k1 = math.sqrt(bx * bx + by * by + bz * bz + 1e-18)
                de = k0 * (k0 - 1.0) / k1

                if k_ell > 1e-9:
                    h = 0.5 + 0.5 * (de - d_body) / k_ell
                    if h < 0.0:
                        h = 0.0
                    elif h > 1.0:
                        h = 1.0
                    d_body = de * (1.0 - h) + d_body * h - k_ell * h * (1.0 - h)
                    if (1.0 - h) > 0.5:
                        m_body = ell_mat[j]
                else:
                    if de < d_body:
                        d_body = de
                        m_body = ell_mat[j]

            # 2. Main tapered chitinous capsules
            if n_cap > 0:
                d_limbs = 1e6
                m_limbs = 0
                for j in range(n_cap):
                    pax = px - cap_a[j, 0]
                    pay = py - cap_a[j, 1]
                    paz = pz - cap_a[j, 2]
                    bax = cap_ba[j, 0]
                    bay = cap_ba[j, 1]
                    baz = cap_ba[j, 2]
                    t = (pax * bax + pay * bay + paz * baz) / cap_l2[j]
                    if t < 0.0:
                        t = 0.0
                    elif t > 1.0:
                        t = 1.0
                    dx = pax - bax * t
                    dy = pay - bay * t
                    dz = paz - baz * t
                    dist_ax = math.sqrt(dx * dx + dy * dy + dz * dz + 1e-18)
                    rad = cap_r0[j] + (cap_r1[j] - cap_r0[j]) * t
                    if rib_amp > 0.0 and rib_freq > 0.0:
                        seg_len = math.sqrt(cap_l2[j])
                        rm = rad * 1.4
                        if rm > 0.12:
                            rm = 0.12
                        rad = rad + rib_amp * rm * math.sin(t * seg_len * rib_freq)
                    dc = dist_ax - rad

                    if k_lim > 1e-9:
                        h = 0.5 + 0.5 * (dc - d_limbs) / k_lim
                        if h < 0.0:
                            h = 0.0
                        elif h > 1.0:
                            h = 1.0
                        d_limbs = dc * (1.0 - h) + d_limbs * h - k_lim * h * (1.0 - h)
                        if (1.0 - h) > 0.5:
                            m_limbs = cap_mat[j]
                    else:
                        if dc < d_limbs:
                            d_limbs = dc
                            m_limbs = cap_mat[j]

                if smooth_k > 1e-9:
                    h = 0.5 + 0.5 * (d_limbs - d_body) / smooth_k
                    if h < 0.0:
                        h = 0.0
                    elif h > 1.0:
                        h = 1.0
                    d_body = d_limbs * (1.0 - h) + d_body * h - smooth_k * h * (1.0 - h)
                    if (1.0 - h) > 0.5:
                        m_body = m_limbs
                else:
                    if d_limbs < d_body:
                        d_body = d_limbs
                        m_body = m_limbs

            # 3. Swollen joint condyles
            if n_jnt > 0:
                d_jmin = 1e6
                m_jmin = 0
                for j in range(n_jnt):
                    dx = px - jnt_pos[j, 0]
                    dy = py - jnt_pos[j, 1]
                    dz = pz - jnt_pos[j, 2]
                    dj = math.sqrt(dx * dx + dy * dy + dz * dz + 1e-18) - jnt_r[j]
                    if dj < d_jmin:
                        d_jmin = dj
                        m_jmin = jnt_mat[j]
                if k_jnt > 1e-9:
                    h = 0.5 + 0.5 * (d_jmin - d_body) / k_jnt
                    if h < 0.0:
                        h = 0.0
                    elif h > 1.0:
                        h = 1.0
                    d_body = d_jmin * (1.0 - h) + d_body * h - k_jnt * h * (1.0 - h)
                    if (1.0 - h) > 0.5:
                        m_body = m_jmin
                else:
                    if d_jmin < d_body:
                        d_body = d_jmin
                        m_body = m_jmin

            # 3b. Translucent webbed joint membranes (smooth union)
            for j in range(n_mem):
                dm = _ud_triangle(
                    px, py, pz,
                    mem_a[j, 0], mem_a[j, 1], mem_a[j, 2],
                    mem_b[j, 0], mem_b[j, 1], mem_b[j, 2],
                    mem_c[j, 0], mem_c[j, 1], mem_c[j, 2],
                ) - mem_t[j]
                if k_mem > 1e-9:
                    h = 0.5 + 0.5 * (dm - d_body) / k_mem
                    if h < 0.0:
                        h = 0.0
                    elif h > 1.0:
                        h = 1.0
                    d_body = dm * (1.0 - h) + d_body * h - k_mem * h * (1.0 - h)
                    if (1.0 - h) > 0.55:
                        m_body = mem_mat[j]
                else:
                    if dm < d_body:
                        d_body = dm
                        m_body = mem_mat[j]

            # 3c. Negative-SDF trypophobic dermal pores (smooth subtraction from carapace)
            for j in range(n_pore):
                dx = px - pore_pos[j, 0]
                dy = py - pore_pos[j, 1]
                dz = pz - pore_pos[j, 2]
                dp = math.sqrt(dx * dx + dy * dy + dz * dz + 1e-18) - pore_r[j]
                # Smooth subtraction: smax(d_body, -dp, k_pore)
                h = 0.5 - 0.5 * (d_body + dp) / k_pore
                if h < 0.0:
                    h = 0.0
                elif h > 1.0:
                    h = 1.0
                d_sub = d_body * (1.0 - h) + (-dp) * h + k_pore * h * (1.0 - h)
                if d_sub > d_body + 1e-4 and (-dp) > d_body - 0.015:
                    m_body = 2  # MAT_MEMBRANE recessed cavity interior
                d_body = d_sub

            # 4. Crisp spines / setae (hard union)
            for j in range(n_sp):
                pax = px - sp_a[j, 0]
                pay = py - sp_a[j, 1]
                paz = pz - sp_a[j, 2]
                bax = sp_ba[j, 0]
                bay = sp_ba[j, 1]
                baz = sp_ba[j, 2]
                t = (pax * bax + pay * bay + paz * baz) / sp_l2[j]
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
                dx = pax - bax * t
                dy = pay - bay * t
                dz = paz - baz * t
                ds = math.sqrt(dx * dx + dy * dy + dz * dz + 1e-18) - (sp_r0[j] + (sp_r1[j] - sp_r0[j]) * t)
                if ds < d_body:
                    d_body = ds
                    m_body = sp_mat[j]

            # 5. Glossy obsidian ocelli (hard union)
            for j in range(n_oc):
                dx = px - oc_pos[j, 0]
                dy = py - oc_pos[j, 1]
                dz = pz - oc_pos[j, 2]
                do = math.sqrt(dx * dx + dy * dy + dz * dz + 1e-18) - oc_r[j]
                if do < d_body:
                    d_body = do
                    m_body = oc_mat[j]

            out_d[i] = d_body
            out_m[i] = m_body

        return out_d, out_m


def evaluate_sdf(
    pts: np.ndarray,
    compiled: CompiledSDFScene,
    chunk_size: int = 4096,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate signed distance and closest material ID for an array of 3D points ``(N, 3)``."""
    pts = np.ascontiguousarray(pts, dtype=np.float64)
    if _HAS_NUMBA:
        return _eval_sdf_numba(
            pts,
            compiled.cap_a, compiled.cap_ba, compiled.cap_l2, compiled.cap_r0, compiled.cap_r1, compiled.cap_mat,
            compiled.sp_a, compiled.sp_ba, compiled.sp_l2, compiled.sp_r0, compiled.sp_r1, compiled.sp_mat,
            compiled.ell_pos, compiled.ell_radii, compiled.ell_inv_basis, compiled.ell_mat,
            compiled.jnt_pos, compiled.jnt_r, compiled.jnt_mat,
            compiled.oc_pos, compiled.oc_r, compiled.oc_mat,
            compiled.pore_pos, compiled.pore_r,
            compiled.mem_a, compiled.mem_b, compiled.mem_c, compiled.mem_t, compiled.mem_mat,
            compiled.smooth_k, compiled.chitin_rib_freq, compiled.chitin_rib_amp,
        )
    n_pts = pts.shape[0]
    out_d = np.full(n_pts, 1e6, dtype=np.float64)
    out_m = np.zeros(n_pts, dtype=np.int32)

    k = compiled.smooth_k

    for start in range(0, n_pts, chunk_size):
        end = min(start + chunk_size, n_pts)
        p = pts[start:end]
        m = p.shape[0]

        d_body = np.full(m, 1e6, dtype=np.float64)
        mat_body = np.full(m, MAT_CHITIN, dtype=np.int32)

        # 1. Oriented carapace / organ ellipsoids (smoothly fused together)
        if compiled.ell_pos.shape[0] > 0:
            de = _sd_ellipsoid_batch(p, compiled.ell_pos, compiled.ell_radii, compiled.ell_inv_basis)
            # Subtle dorsal chitin plate ridging along local Y
            for idx in range(de.shape[1]):
                d_new, w = _smin_poly(d_body, de[:, idx], k * 1.4)
                mat_body = np.where(w > 0.5, compiled.ell_mat[idx], mat_body)
                d_body = d_new

        # 2. Main articulated limb capsules (chunked over capsules to cap memory)
        n_caps = compiled.cap_a.shape[0]
        if n_caps > 0:
            cap_batch = 64
            d_limbs = np.full(m, 1e6, dtype=np.float64)
            mat_limbs = np.full(m, MAT_CHITIN, dtype=np.int32)
            for c0 in range(0, n_caps, cap_batch):
                c1 = min(c0 + cap_batch, n_caps)
                dc, _ = _sd_tapered_capsule_batch(
                    p,
                    compiled.cap_a[c0:c1],
                    compiled.cap_ba[c0:c1],
                    compiled.cap_l2[c0:c1],
                    compiled.cap_r0[c0:c1],
                    compiled.cap_r1[c0:c1],
                    rib_freq=compiled.chitin_rib_freq,
                    rib_amp=compiled.chitin_rib_amp,
                )
                min_idx = np.argmin(dc, axis=1)
                d_min = dc[np.arange(m), min_idx]
                m_min = compiled.cap_mat[c0:c1][min_idx]
                # Smooth blend within limb batches for organic knee/segment transitions
                d_new, w = _smin_poly(d_limbs, d_min, k * 0.45)
                mat_limbs = np.where(w > 0.5, m_min, mat_limbs)
                d_limbs = d_new

            d_body, w = _smin_poly(d_body, d_limbs, k)
            mat_body = np.where(w > 0.5, mat_limbs, mat_body)

        # 3. Swollen articulated joint condyles
        n_jnt = compiled.jnt_pos.shape[0]
        if n_jnt > 0:
            dj = np.sqrt(np.sum((p[:, None, :] - compiled.jnt_pos[None, :, :]) ** 2, axis=2) + 1e-18) - compiled.jnt_r[None, :]
            j_idx = np.argmin(dj, axis=1)
            d_jmin = dj[np.arange(m), j_idx]
            m_jmin = compiled.jnt_mat[j_idx]
            d_body, w = _smin_poly(d_body, d_jmin, k * 0.6)
            mat_body = np.where(w > 0.5, m_jmin, mat_body)

        # 4. Crisp sensory spines / setae (hard union so tips stay needle-sharp)
        n_sp = compiled.sp_a.shape[0]
        if n_sp > 0:
            sp_batch = 64
            for s0 in range(0, n_sp, sp_batch):
                s1 = min(s0 + sp_batch, n_sp)
                ds, _ = _sd_tapered_capsule_batch(
                    p,
                    compiled.sp_a[s0:s1],
                    compiled.sp_ba[s0:s1],
                    compiled.sp_l2[s0:s1],
                    compiled.sp_r0[s0:s1],
                    compiled.sp_r1[s0:s1],
                )
                s_idx = np.argmin(ds, axis=1)
                d_smin = ds[np.arange(m), s_idx]
                m_smin = compiled.sp_mat[s0:s1][s_idx]
                take = d_smin < d_body
                d_body = np.where(take, d_smin, d_body)
                mat_body = np.where(take, m_smin, mat_body)

        # 5. Glossy obsidian ocelli (hard union for crisp eye-socket rims)
        n_oc = compiled.oc_pos.shape[0]
        if n_oc > 0:
            do = np.sqrt(np.sum((p[:, None, :] - compiled.oc_pos[None, :, :]) ** 2, axis=2) + 1e-18) - compiled.oc_r[None, :]
            o_idx = np.argmin(do, axis=1)
            d_omin = do[np.arange(m), o_idx]
            m_omin = compiled.oc_mat[o_idx]
            take = d_omin < d_body
            d_body = np.where(take, d_omin, d_body)
            mat_body = np.where(take, m_omin, mat_body)

        out_d[start:end] = d_body
        out_m[start:end] = mat_body

    return out_d, out_m


def extract_mesh(
    scene: BioformScene,
    resolution: int = 96,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract a watertight triangle mesh ``(verts, faces, normals)`` via Marching Cubes."""
    compiled = compile_sdf_scene(scene)
    bmin = compiled.bmin
    bmax = compiled.bmax
    extent = np.maximum(bmax - bmin, 1e-3)
    max_ext = float(np.max(extent))
    step = max_ext / float(max(resolution - 1, 8))

    nx = max(int(np.ceil(extent[0] / step)) + 1, 8)
    ny = max(int(np.ceil(extent[1] / step)) + 1, 8)
    nz = max(int(np.ceil(extent[2] / step)) + 1, 8)

    xs = np.linspace(bmin[0], bmax[0], nx)
    ys = np.linspace(bmin[1], bmax[1], ny)
    zs = np.linspace(bmin[2], bmax[2], nz)

    dx = xs[1] - xs[0]
    dy = ys[1] - ys[0]
    dz = zs[1] - zs[0]

    grid_x, grid_y, grid_z = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([grid_x.ravel(), grid_y.ravel(), grid_z.ravel()], axis=1)

    sdf_vals, _ = evaluate_sdf(pts, compiled)
    vol = sdf_vals.reshape((nx, ny, nz))

    if vol.min() >= 0.0 or vol.max() <= 0.0:
        raise ValueError("Bioform SDF does not cross zero within bounding volume; increase resolution or radii.")

    verts_idx, faces, normals, _ = marching_cubes(vol, level=0.0, spacing=(dx, dy, dz))
    verts = verts_idx + bmin[None, :]
    return verts.astype(np.float64), faces.astype(np.int32), normals.astype(np.float64)

"""Watertight Marching Cubes OBJ/PLY and lightweight capsule-mesh exporters."""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple
import numpy as np

from ..anatomy.primitives import BioformScene
from ..anatomy.sdf import extract_mesh


def export_sdf_obj(scene: BioformScene, path: str | Path, resolution: int = 84) -> Tuple[int, int]:
    """Export a watertight Marching Cubes triangle mesh of the SDF bioform to OBJ."""
    verts, faces, normals = extract_mesh(scene, resolution=resolution)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    with out.open("w", encoding="utf-8") as f:
        f.write(f"# Bioforms Watertight SDF Mesh: {scene.name}\n")
        f.write(f"# Vertices: {len(verts)}, Faces: {len(faces)}\n\n")
        for v in verts:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for n in normals:
            f.write(f"vn {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}\n")
        for tri in faces:
            a, b, c = int(tri[0]) + 1, int(tri[1]) + 1, int(tri[2]) + 1
            f.write(f"f {a}//{a} {b}//{b} {c}//{c}\n")

    return len(verts), len(faces)


def export_sdf_ply(scene: BioformScene, path: str | Path, resolution: int = 84) -> Tuple[int, int]:
    """Export a watertight Marching Cubes triangle mesh of the SDF bioform to ASCII PLY."""
    verts, faces, normals = extract_mesh(scene, resolution=resolution)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    with out.open("w", encoding="utf-8") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(verts)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property float nx\nproperty float ny\nproperty float nz\n")
        f.write(f"element face {len(faces)}\n")
        f.write("property list uchar int vertex_indices\n")
        f.write("end_header\n")
        for v, n in zip(verts, normals):
            f.write(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f} {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}\n")
        for tri in faces:
            f.write(f"3 {int(tri[0])} {int(tri[1])} {int(tri[2])}\n")

    return len(verts), len(faces)


def _tapered_frustum(
    start: np.ndarray,
    end: np.ndarray,
    r0: float,
    r1: float,
    sides: int = 8,
) -> Tuple[List[np.ndarray], List[Tuple[int, int, int]]]:
    axis = end - start
    length = float(np.linalg.norm(axis))
    if length < 1e-9:
        return [], []
    d = axis / length
    ref = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(d, ref)
    u /= np.linalg.norm(u)
    v = np.cross(d, u)

    verts: List[np.ndarray] = []
    for k in range(sides):
        ang = 2.0 * np.pi * k / sides
        radial = np.cos(ang) * u + np.sin(ang) * v
        verts.append(start + radial * r0)
        verts.append(end + radial * r1)

    faces: List[Tuple[int, int, int]] = []
    for k in range(sides):
        i0 = 2 * k
        i1 = 2 * k + 1
        j0 = 2 * ((k + 1) % sides)
        j1 = 2 * ((k + 1) % sides) + 1
        faces.append((i0, j0, i1))
        faces.append((j0, j1, i1))
    return verts, faces


def export_capsule_obj(scene: BioformScene, path: str | Path, sides: int = 8) -> Tuple[int, int]:
    """Fast analytical tapered-tube OBJ export (useful for instant wireframe/mesh inspection)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    all_verts: List[np.ndarray] = []
    all_faces: List[Tuple[int, int, int]] = []

    offset = 0
    for cap in scene.capsules:
        vs, fs = _tapered_frustum(cap.start, cap.end, cap.r0, cap.r1, sides=sides)
        all_verts.extend(vs)
        all_faces.extend((a + offset, b + offset, c + offset) for a, b, c in fs)
        offset += len(vs)

    with out.open("w", encoding="utf-8") as f:
        f.write(f"# Bioforms Tapered Capsule Mesh: {scene.name}\n")
        for v in all_verts:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for a, b, c in all_faces:
            f.write(f"f {a + 1} {b + 1} {c + 1}\n")

    return len(all_verts), len(all_faces)

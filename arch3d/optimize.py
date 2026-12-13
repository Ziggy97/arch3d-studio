"""Post-procesado CPU puro y compresión de modelos 3D Gaussian Splatting.

Funciones clave:
- Lectura y escritura binaria rápida de archivos `.ply` estándar 3DGS (SH0 y SH3).
- Limpieza de "floaters" arquitectónicos (splats semitransparentes flotando en
  el aire, blobs gigantes que tapan pasillos y puntos aislados lejanos).
- Auto-centrado y orientación opcional (OpenCV <-> OpenGL).
- Conversión y compresión directa `.ply` -> `.splat` (32 bytes/splat, ~7x-10x
  más ligero que `.ply` y ordenado por importancia para carga instantánea web).
"""

from __future__ import annotations

import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree

SH_C0 = 0.28209479177387814


@dataclass
class SplatCloud:
    """Representación en memoria de una nube de 3D Gaussian Splats."""

    xyz: np.ndarray          # (N, 3) float32
    f_dc: np.ndarray         # (N, 3) float32 (coeficiente SH grado 0)
    opacity: np.ndarray      # (N,)   float32 (en espacio logit)
    scale: np.ndarray        # (N, 3) float32 (en espacio log)
    rot: np.ndarray          # (N, 4) float32 (cuaternión w, x, y, z)
    f_rest: Optional[np.ndarray] = None  # (N, K) float32 opcional (SH grados 1..3)

    @property
    def count(self) -> int:
        return int(self.xyz.shape[0])

    def subset(self, mask_or_indices: np.ndarray) -> "SplatCloud":
        return SplatCloud(
            xyz=self.xyz[mask_or_indices],
            f_dc=self.f_dc[mask_or_indices],
            opacity=self.opacity[mask_or_indices],
            scale=self.scale[mask_or_indices],
            rot=self.rot[mask_or_indices],
            f_rest=self.f_rest[mask_or_indices] if self.f_rest is not None else None,
        )


@dataclass
class OptimizeReport:
    input_path: str
    input_size_mb: float
    original_splats: int
    final_splats: int
    removed_low_opacity: int
    removed_giant_blobs: int
    removed_outliers: int
    removed_budget_cap: int
    bbox_min: List[float]
    bbox_max: List[float]
    bbox_extent: List[float]
    output_ply: Optional[str]
    output_ply_mb: Optional[float]
    output_splat: Optional[str]
    output_splat_mb: Optional[float]


_PLY_TYPE_MAP = {
    "float": "<f4",
    "float32": "<f4",
    "double": "<f8",
    "float64": "<f8",
    "uchar": "u1",
    "uint8": "u1",
    "char": "i1",
    "int8": "i1",
    "ushort": "<u2",
    "uint16": "<u2",
    "short": "<i2",
    "int16": "<i2",
    "uint": "<u4",
    "uint32": "<u4",
    "int": "<i4",
    "int32": "<i4",
}


def sigmoid(x: np.ndarray) -> np.ndarray:
    x_clipped = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clipped))


def logit(p: np.ndarray) -> np.ndarray:
    p_clipped = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p_clipped / (1.0 - p_clipped))


def read_gsplat_ply(path: str | Path) -> SplatCloud:
    """Lee un archivo `.ply` binario little-endian de 3D Gaussian Splatting."""
    file_path = Path(path)
    with file_path.open("rb") as f:
        header_lines: List[str] = []
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"Encabezado PLY incompleto en {file_path}")
            decoded = line.decode("ascii", errors="strict").strip()
            header_lines.append(decoded)
            if decoded == "end_header":
                break

        fmt = None
        vertex_count = 0
        in_vertex = False
        properties: List[Tuple[str, str]] = []

        for line in header_lines:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "format":
                fmt = parts[1]
            elif parts[0] == "element":
                if parts[1] == "vertex":
                    vertex_count = int(parts[2])
                    in_vertex = True
                else:
                    in_vertex = False
            elif parts[0] == "property" and in_vertex:
                if parts[1] == "list":
                    raise ValueError("Propiedades tipo list en vertex no son soportadas para 3DGS.")
                dtype_str = _PLY_TYPE_MAP.get(parts[1])
                if not dtype_str:
                    raise ValueError(f"Tipo PLY no soportado: {parts[1]}")
                properties.append((parts[2], dtype_str))

        if fmt != "binary_little_endian":
            raise ValueError(
                f"Solo se soporta PLY binary_little_endian (recibido: {fmt})."
            )

        dtype = np.dtype(properties)
        data = np.fromfile(f, dtype=dtype, count=vertex_count)

    names = set(data.dtype.names or ())
    if not {"x", "y", "z"}.issubset(names):
        raise ValueError("El archivo PLY no contiene coordenadas x, y, z.")

    xyz = np.stack([data["x"], data["y"], data["z"]], axis=1).astype(np.float32)

    if {"f_dc_0", "f_dc_1", "f_dc_2"}.issubset(names):
        f_dc = np.stack([data["f_dc_0"], data["f_dc_1"], data["f_dc_2"]], axis=1).astype(np.float32)
    elif {"red", "green", "blue"}.issubset(names):
        rgb = np.stack([data["red"], data["green"], data["blue"]], axis=1).astype(np.float32)
        if rgb.max() > 1.5:
            rgb /= 255.0
        f_dc = ((rgb - 0.5) / SH_C0).astype(np.float32)
    else:
        f_dc = np.zeros((vertex_count, 3), dtype=np.float32)

    if "opacity" in names:
        opacity = data["opacity"].astype(np.float32)
    else:
        opacity = np.full(vertex_count, 3.0, dtype=np.float32)

    if {"scale_0", "scale_1", "scale_2"}.issubset(names):
        scale = np.stack([data["scale_0"], data["scale_1"], data["scale_2"]], axis=1).astype(np.float32)
    else:
        scale = np.full((vertex_count, 3), -4.2, dtype=np.float32)

    if {"rot_0", "rot_1", "rot_2", "rot_3"}.issubset(names):
        rot = np.stack(
            [data["rot_0"], data["rot_1"], data["rot_2"], data["rot_3"]], axis=1
        ).astype(np.float32)
    else:
        rot = np.zeros((vertex_count, 4), dtype=np.float32)
        rot[:, 0] = 1.0

    # Extraer f_rest_* si existen
    f_rest_names = sorted(
        (n for n in names if n.startswith("f_rest_")),
        key=lambda s: int(s.split("_")[-1]),
    )
    f_rest = (
        np.stack([data[n] for n in f_rest_names], axis=1).astype(np.float32)
        if f_rest_names
        else None
    )

    return SplatCloud(
        xyz=xyz,
        f_dc=f_dc,
        opacity=opacity,
        scale=scale,
        rot=rot,
        f_rest=f_rest,
    )


def write_gsplat_ply(
    cloud: SplatCloud,
    path: str | Path,
    keep_sh_rest: bool = False,
) -> Path:
    """Escribe un archivo `.ply` binario estándar de 3D Gaussian Splatting."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = cloud.count

    fields: List[Tuple[str, str]] = [
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("nx", "<f4"),
        ("ny", "<f4"),
        ("nz", "<f4"),
        ("f_dc_0", "<f4"),
        ("f_dc_1", "<f4"),
        ("f_dc_2", "<f4"),
    ]
    n_rest = cloud.f_rest.shape[1] if (keep_sh_rest and cloud.f_rest is not None) else 0
    for i in range(n_rest):
        fields.append((f"f_rest_{i}", "<f4"))
    fields.extend(
        [
            ("opacity", "<f4"),
            ("scale_0", "<f4"),
            ("scale_1", "<f4"),
            ("scale_2", "<f4"),
            ("rot_0", "<f4"),
            ("rot_1", "<f4"),
            ("rot_2", "<f4"),
            ("rot_3", "<f4"),
        ]
    )

    arr = np.zeros(n, dtype=np.dtype(fields))
    arr["x"] = cloud.xyz[:, 0]
    arr["y"] = cloud.xyz[:, 1]
    arr["z"] = cloud.xyz[:, 2]
    arr["f_dc_0"] = cloud.f_dc[:, 0]
    arr["f_dc_1"] = cloud.f_dc[:, 1]
    arr["f_dc_2"] = cloud.f_dc[:, 2]
    if n_rest > 0 and cloud.f_rest is not None:
        for i in range(n_rest):
            arr[f"f_rest_{i}"] = cloud.f_rest[:, i]
    arr["opacity"] = cloud.opacity
    arr["scale_0"] = cloud.scale[:, 0]
    arr["scale_1"] = cloud.scale[:, 1]
    arr["scale_2"] = cloud.scale[:, 2]

    # Normalizar cuaterniones para evitar artefactos en visores
    rot_norm = np.linalg.norm(cloud.rot, axis=1, keepdims=True)
    rot_safe = np.where(rot_norm > 1e-8, cloud.rot / np.maximum(rot_norm, 1e-8), np.array([1, 0, 0, 0], dtype=np.float32))
    arr["rot_0"] = rot_safe[:, 0]
    arr["rot_1"] = rot_safe[:, 1]
    arr["rot_2"] = rot_safe[:, 2]
    arr["rot_3"] = rot_safe[:, 3]

    header_lines = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {n}",
    ]
    for name, _ in fields:
        header_lines.append(f"property float {name}")
    header_lines.append("end_header\n")
    header_bytes = "\n".join(header_lines).encode("ascii")

    with out_path.open("wb") as f:
        f.write(header_bytes)
        arr.tofile(f)

    return out_path


def write_splat_format(cloud: SplatCloud, path: str | Path) -> Path:
    """Exporta al formato web compacto `.splat` (32 bytes/splat, ~8x más ligero).

    Compatible con el visor incluido en Arch3D Studio, SparkJS, SuperSplat y antimatter15.
    Ordena los splats por importancia visual (volumen * opacidad) para streaming fluido.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = cloud.count

    scales = np.exp(np.clip(cloud.scale, -12.0, 6.0)).astype(np.float32)
    alpha = sigmoid(cloud.opacity).astype(np.float32)

    # Ordenar de mayor a menor importancia visual
    importance = (scales[:, 0] * scales[:, 1] * scales[:, 2] * alpha)
    order = np.argsort(-importance)

    pos = cloud.xyz[order].astype(np.float32)
    sc = scales[order]
    rgb = np.clip((0.5 + SH_C0 * cloud.f_dc[order]) * 255.0, 0.0, 255.0).astype(np.uint8)
    a_u8 = np.clip(alpha[order] * 255.0, 0.0, 255.0).astype(np.uint8)
    rgba = np.concatenate([rgb, a_u8[:, None]], axis=1)

    rot = cloud.rot[order].astype(np.float32)
    rot_norm = np.linalg.norm(rot, axis=1, keepdims=True)
    rot = np.where(rot_norm > 1e-8, rot / np.maximum(rot_norm, 1e-8), np.array([1, 0, 0, 0], dtype=np.float32))
    rot_u8 = np.clip(np.round(rot * 128.0 + 128.0), 0.0, 255.0).astype(np.uint8)

    splat_dtype = np.dtype(
        [
            ("pos", "<f4", (3,)),
            ("scale", "<f4", (3,)),
            ("rgba", "u1", (4,)),
            ("rot", "u1", (4,)),
        ]
    )
    buf = np.empty(n, dtype=splat_dtype)
    buf["pos"] = pos
    buf["scale"] = sc
    buf["rgba"] = rgba
    buf["rot"] = rot_u8

    with out_path.open("wb") as f:
        buf.tofile(f)

    return out_path


def read_splat_format(path: str | Path) -> SplatCloud:
    """Lee un archivo compacto `.splat` (32 bytes/splat) de vuelta a SplatCloud."""
    file_path = Path(path)
    splat_dtype = np.dtype(
        [
            ("pos", "<f4", (3,)),
            ("scale", "<f4", (3,)),
            ("rgba", "u1", (4,)),
            ("rot", "u1", (4,)),
        ]
    )
    raw = np.fromfile(file_path, dtype=splat_dtype)
    xyz = raw["pos"].astype(np.float32)
    scale = np.log(np.maximum(raw["scale"].astype(np.float32), 1e-6))
    rgb = raw["rgba"][:, :3].astype(np.float32) / 255.0
    f_dc = ((rgb - 0.5) / SH_C0).astype(np.float32)
    alpha = np.clip(raw["rgba"][:, 3].astype(np.float32) / 255.0, 1e-5, 1.0 - 1e-5)
    opacity = logit(alpha).astype(np.float32)
    rot = (raw["rot"].astype(np.float32) - 128.0) / 128.0
    return SplatCloud(xyz=xyz, f_dc=f_dc, opacity=opacity, scale=scale, rot=rot)


def prune_and_optimize_splats(
    cloud: SplatCloud,
    min_opacity: float = 0.03,
    max_scale_quantile: float = 0.995,
    outlier_std_ratio: float = 3.5,
    max_splats: Optional[int] = None,
    center_scene: bool = False,
    flip_y_up: bool = False,
) -> Tuple[SplatCloud, Dict[str, int]]:
    """Limpia floaters arquitectónicos, blobs gigantes y ruido aislado.

    Args:
        cloud: SplatCloud original.
        min_opacity: Descarta splats con opacidad sigmoid < min_opacity.
        max_scale_quantile: Descarta blobs excesivamente grandes por encima de este percentil
            (1.0 desactiva el filtro).
        outlier_std_ratio: Descarta puntos aislados muy alejados de sus k-vecinos (0 desactiva).
        max_splats: Límite opcional de splats (conserva los más importantes visualmente).
        center_scene: Centra la mediana de la nube en el origen.
        flip_y_up: Rota 180° alrededor del eje X (convierte OpenCV Y-down -> OpenGL Y-up).
    """
    n_orig = cloud.count
    cur = cloud
    stats = {
        "removed_low_opacity": 0,
        "removed_giant_blobs": 0,
        "removed_outliers": 0,
        "removed_budget_cap": 0,
    }

    if n_orig == 0:
        return cur, stats

    # 1. Filtrar valores NaN/Inf y baja opacidad
    finite_mask = (
        np.isfinite(cur.xyz).all(axis=1)
        & np.isfinite(cur.scale).all(axis=1)
        & np.isfinite(cur.opacity)
        & np.isfinite(cur.f_dc).all(axis=1)
    )
    alpha = sigmoid(cur.opacity)
    keep_opacity = finite_mask & (alpha >= min_opacity)
    stats["removed_low_opacity"] = int(cur.count - np.count_nonzero(keep_opacity))
    cur = cur.subset(keep_opacity)

    if cur.count == 0:
        return cur, stats

    # 2. Filtrar "blobs gigantes" (splats enormes semitransparentes que ensucian habitaciones)
    if 0.0 < max_scale_quantile < 1.0 and cur.count > 100:
        max_axis_scale = np.exp(np.clip(cur.scale.max(axis=1), -12.0, 8.0))
        scale_limit = float(np.quantile(max_axis_scale, max_scale_quantile))
        # Doble protección: solo eliminar si además supera 3x la mediana
        median_scale = float(np.median(max_axis_scale))
        effective_limit = max(scale_limit, median_scale * 8.0)
        keep_scale = max_axis_scale <= effective_limit
        stats["removed_giant_blobs"] = int(cur.count - np.count_nonzero(keep_scale))
        cur = cur.subset(keep_scale)

    # 3. Filtro de floaters aislados (k-NN local) y clústeres lejanos (distancia radial global)
    if outlier_std_ratio > 0.0 and cur.count > 64:
        k = min(8, cur.count - 1)
        tree = cKDTree(cur.xyz)
        dists, _ = tree.query(cur.xyz, k=k + 1, workers=-1)
        mean_nn = dists[:, 1:].mean(axis=1)
        med = float(np.median(mean_nn))
        mad = float(np.median(np.abs(mean_nn - med))) * 1.4826 + 1e-6
        keep_nn = mean_nn <= (med + outlier_std_ratio * mad)

        # Filtro radial robusto: elimina clústeres de floaters/cielo muy lejos del edificio
        center_med = np.median(cur.xyz, axis=0)
        radii = np.linalg.norm(cur.xyz - center_med, axis=1)
        r_med = float(np.median(radii))
        r_mad = float(np.median(np.abs(radii - r_med))) * 1.4826 + 1e-6
        r_limit = r_med + max(outlier_std_ratio * 2.5, 8.0) * r_mad
        keep_radial = radii <= r_limit

        keep_spatial = keep_nn & keep_radial
        # Seguridad: nunca descartar más del 25% por filtro espacial
        if np.count_nonzero(keep_spatial) >= int(cur.count * 0.75):
            stats["removed_outliers"] = int(cur.count - np.count_nonzero(keep_spatial))
            cur = cur.subset(keep_spatial)

    # 4. Límite de presupuesto de splats para web/móvil
    if max_splats is not None and max_splats > 0 and cur.count > max_splats:
        sc = np.exp(np.clip(cur.scale, -12.0, 5.0))
        vol = np.cbrt(sc[:, 0] * sc[:, 1] * sc[:, 2])
        score = sigmoid(cur.opacity) * vol
        top_idx = np.argpartition(-score, max_splats)[:max_splats]
        stats["removed_budget_cap"] = int(cur.count - len(top_idx))
        cur = cur.subset(top_idx)

    # 5. Transformaciones opcionales de coordenadas
    if flip_y_up:
        xyz = cur.xyz.copy()
        xyz[:, 1] = -xyz[:, 1]
        xyz[:, 2] = -xyz[:, 2]
        # Rotación de cuaternión por q_x(180°) = (0, 1, 0, 0): (w,x,y,z) -> (-x, w, -z, y)
        rot = cur.rot.copy()
        new_rot = np.stack([-rot[:, 1], rot[:, 0], -rot[:, 3], rot[:, 2]], axis=1)
        cur = SplatCloud(
            xyz=xyz,
            f_dc=cur.f_dc,
            opacity=cur.opacity,
            scale=cur.scale,
            rot=new_rot,
            f_rest=cur.f_rest,
        )

    if center_scene and cur.count > 0:
        center = np.median(cur.xyz, axis=0)
        cur = SplatCloud(
            xyz=(cur.xyz - center).astype(np.float32),
            f_dc=cur.f_dc,
            opacity=cur.opacity,
            scale=cur.scale,
            rot=cur.rot,
            f_rest=cur.f_rest,
        )

    return cur, stats


def optimize_splat_file(
    input_path: str | Path,
    output_dir: str | Path,
    output_name: str = "espacio_3d",
    min_opacity: float = 0.03,
    max_scale_quantile: float = 0.995,
    outlier_std_ratio: float = 3.5,
    max_splats: Optional[int] = None,
    center_scene: bool = False,
    flip_y_up: bool = False,
    export_ply: bool = True,
    export_splat: bool = True,
    keep_sh_rest: bool = False,
) -> OptimizeReport:
    """Optimiza un `.ply` o `.splat` y guarda versiones limpias y comprimidas para web."""
    src = Path(input_path).expanduser().resolve()
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    in_mb = src.stat().st_size / (1024 * 1024)
    cloud = read_splat_format(src) if src.suffix.lower() == ".splat" else read_gsplat_ply(src)
    orig_count = cloud.count

    cleaned, stats = prune_and_optimize_splats(
        cloud,
        min_opacity=min_opacity,
        max_scale_quantile=max_scale_quantile,
        outlier_std_ratio=outlier_std_ratio,
        max_splats=max_splats,
        center_scene=center_scene,
        flip_y_up=flip_y_up,
    )

    out_ply: Optional[Path] = None
    out_ply_mb: Optional[float] = None
    if export_ply:
        out_ply = write_gsplat_ply(
            cleaned, out_dir / f"{output_name}.ply", keep_sh_rest=keep_sh_rest
        )
        out_ply_mb = round(out_ply.stat().st_size / (1024 * 1024), 2)

    out_splat: Optional[Path] = None
    out_splat_mb: Optional[float] = None
    if export_splat:
        out_splat = write_splat_format(cleaned, out_dir / f"{output_name}.splat")
        out_splat_mb = round(out_splat.stat().st_size / (1024 * 1024), 2)

    if cleaned.count > 0:
        bmin = np.quantile(cleaned.xyz, 0.02, axis=0)
        bmax = np.quantile(cleaned.xyz, 0.98, axis=0)
        extent = bmax - bmin
    else:
        bmin = bmax = extent = np.zeros(3)

    return OptimizeReport(
        input_path=str(src),
        input_size_mb=round(in_mb, 2),
        original_splats=orig_count,
        final_splats=cleaned.count,
        removed_low_opacity=stats["removed_low_opacity"],
        removed_giant_blobs=stats["removed_giant_blobs"],
        removed_outliers=stats["removed_outliers"],
        removed_budget_cap=stats["removed_budget_cap"],
        bbox_min=[round(float(v), 3) for v in bmin],
        bbox_max=[round(float(v), 3) for v in bmax],
        bbox_extent=[round(float(v), 3) for v in extent],
        output_ply=str(out_ply) if out_ply else None,
        output_ply_mb=out_ply_mb,
        output_splat=str(out_splat) if out_splat else None,
        output_splat_mb=out_splat_mb,
    )

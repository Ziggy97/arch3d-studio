"""Generador de escena arquitectónica 3D Gaussian Splatting de demostración.

Construye un Pabellón Modernista (inspirado en concreto expuesto, travertino,
pérgola de cedro, espejo de agua, muros de cristal y vegetación) como splats
3D reales en formato `.ply` y `.splat`, útil para probar el visor 3D, la regla
métrica y el optimizador al instante sin necesitar GPU.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from .optimize import SH_C0, SplatCloud, logit, write_gsplat_ply, write_splat_format


def _sample_box_surface(
    rng: np.random.Generator,
    center: Tuple[float, float, float],
    size: Tuple[float, float, float],
    color_rgb: Tuple[float, float, float],
    count: int,
    splat_size: float = 0.045,
    opacity: float = 0.96,
    color_jitter: float = 0.03,
    stripe_axis: int = -1,
    stripe_freq: float = 3.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Muestrea Gaussian Splats orientados sobre las 6 caras de un volumen prismático."""
    cx, cy, cz = center
    sx, sy, sz = size
    areas = np.array([sy * sz, sy * sz, sx * sz, sx * sz, sx * sy, sx * sy], dtype=np.float64)
    probs = areas / areas.sum()
    faces = rng.choice(6, size=count, p=probs)

    u = rng.uniform(-0.5, 0.5, size=count)
    v = rng.uniform(-0.5, 0.5, size=count)

    pts = np.zeros((count, 3), dtype=np.float32)
    scales = np.full((count, 3), splat_size, dtype=np.float32)
    flat = splat_size * 0.25

    # Cara 0 (+X) y 1 (-X)
    m = faces == 0
    pts[m] = np.stack([np.full(m.sum(), cx + sx / 2), cy + u[m] * sy, cz + v[m] * sz], axis=1)
    scales[m, 0] = flat
    m = faces == 1
    pts[m] = np.stack([np.full(m.sum(), cx - sx / 2), cy + u[m] * sy, cz + v[m] * sz], axis=1)
    scales[m, 0] = flat

    # Cara 2 (+Y) y 3 (-Y)
    m = faces == 2
    pts[m] = np.stack([cx + u[m] * sx, np.full(m.sum(), cy + sy / 2), cz + v[m] * sz], axis=1)
    scales[m, 1] = flat
    m = faces == 3
    pts[m] = np.stack([cx + u[m] * sx, np.full(m.sum(), cy - sy / 2), cz + v[m] * sz], axis=1)
    scales[m, 1] = flat

    # Cara 4 (+Z) y 5 (-Z)
    m = faces == 4
    pts[m] = np.stack([cx + u[m] * sx, cy + v[m] * sy, np.full(m.sum(), cz + sz / 2)], axis=1)
    scales[m, 2] = flat
    m = faces == 5
    pts[m] = np.stack([cx + u[m] * sx, cy + v[m] * sy, np.full(m.sum(), cz - sz / 2)], axis=1)
    scales[m, 2] = flat

    # Iluminación arquitectónica direccional suave según normal de cara
    face_shade = np.array([0.92, 0.78, 1.06, 0.65, 0.96, 0.80], dtype=np.float32)[faces]
    base = np.array(color_rgb, dtype=np.float32)[None, :] * face_shade[:, None]
    noise = rng.normal(0.0, color_jitter, size=(count, 3)).astype(np.float32)

    if stripe_axis in (0, 1, 2):
        # Juntas arquitectónicas sutiles (piedra travertino / concreto cimbrado)
        coord = pts[:, stripe_axis]
        joint = (np.abs(np.sin(coord * np.pi * stripe_freq)) < 0.06).astype(np.float32)
        base *= (1.0 - 0.14 * joint[:, None])

    rgb = np.clip(base + noise, 0.02, 0.99)
    op = np.full(count, opacity, dtype=np.float32)
    return pts, scales, rgb, op


def generate_pavilion_cloud(seed: int = 42, density: float = 1.0) -> SplatCloud:
    """Genera un Pabellón Arquitectónico Modernista en sistema OpenGL (Y-up, metros reales).

    Dimensiones de referencia reales (útiles para probar la herramienta de medición):
    - Plataforma total: 10.0 m x 7.0 m
    - Altura libre de columnas / losa: 3.20 m
    - Espejo de agua: 4.20 m x 2.60 m
    """
    rng = np.random.default_rng(seed)
    all_pts: List[np.ndarray] = []
    all_scales: List[np.ndarray] = []
    all_rgb: List[np.ndarray] = []
    all_op: List[np.ndarray] = []

    def add(pts, scales, rgb, op):
        all_pts.append(pts)
        all_scales.append(scales)
        all_rgb.append(rgb)
        all_op.append(op)

    def n(base_count: int) -> int:
        return max(80, int(round(base_count * density)))

    # 1. Plataforma base de piedra travertino (10.0m x 0.28m x 7.0m)
    add(*_sample_box_surface(rng, (0.0, -0.14, 0.0), (10.0, 0.28, 7.0), (0.83, 0.78, 0.70), n(8500), 0.068, 0.98, 0.025, stripe_axis=0, stripe_freq=1.0))

    # 2. Escalones de acceso frontales (3 peldaños)
    for step_i in range(3):
        depth = 0.36
        y_c = -0.22 + step_i * 0.09
        z_c = 3.68 + (2 - step_i) * depth
        add(*_sample_box_surface(rng, (-1.8, y_c, z_c), (3.8, 0.10, depth), (0.78, 0.74, 0.67), n(450), 0.045, 0.97, 0.02))

    # 3. Espejo de agua arquitectónico (derecha frontal: 4.2m x 2.6m)
    add(*_sample_box_surface(rng, (2.3, 0.02, 1.6), (4.2, 0.04, 2.6), (0.14, 0.48, 0.56), n(3200), 0.065, 0.90, 0.035))
    # Borde perimetral de basalto oscuro del estanque
    add(*_sample_box_surface(rng, (2.3, 0.05, 0.25), (4.4, 0.10, 0.14), (0.22, 0.23, 0.25), n(400), 0.04, 0.98, 0.015))
    add(*_sample_box_surface(rng, (2.3, 0.05, 2.95), (4.4, 0.10, 0.14), (0.22, 0.23, 0.25), n(400), 0.04, 0.98, 0.015))
    add(*_sample_box_surface(rng, (0.15, 0.05, 1.60), (0.14, 0.10, 2.80), (0.22, 0.23, 0.25), n(350), 0.04, 0.98, 0.015))
    add(*_sample_box_surface(rng, (4.45, 0.05, 1.60), (0.14, 0.10, 2.80), (0.22, 0.23, 0.25), n(350), 0.04, 0.98, 0.015))

    # 4. Muro principal de concreto arquitectónico aparente (fondo, altura 3.20m)
    add(*_sample_box_surface(rng, (-0.4, 1.60, -2.6), (8.4, 3.20, 0.34), (0.64, 0.64, 0.62), n(7500), 0.062, 0.98, 0.028, stripe_axis=1, stripe_freq=1.25))

    # 5. Muro lateral izquierdo de madera de cedro acanalada (calidez arquitectónica)
    add(*_sample_box_surface(rng, (-4.4, 1.60, -0.4), (0.30, 3.20, 4.7), (0.62, 0.40, 0.24), n(4200), 0.056, 0.98, 0.032, stripe_axis=2, stripe_freq=4.0))

    # 6. Muro divisorio interior de mármol verde / ónix cálido (estilo Barcelona Pavilion)
    add(*_sample_box_surface(rng, (-0.9, 1.55, 0.3), (2.7, 3.10, 0.18), (0.76, 0.62, 0.43), n(2600), 0.052, 0.98, 0.04))

    # 7. Losa de cubierta en voladizo (concreto blanco pulido, y = 3.20m a 3.48m)
    add(*_sample_box_surface(rng, (-0.3, 3.34, -0.35), (9.4, 0.28, 5.6), (0.89, 0.88, 0.85), n(7800), 0.068, 0.98, 0.02))

    # 8. Pérgola de vigas de madera de cedro sobre el espejo de agua
    for i in range(9):
        x_beam = 0.6 + i * 0.45
        add(*_sample_box_surface(rng, (x_beam, 3.24, 1.5), (0.10, 0.16, 2.8), (0.58, 0.36, 0.20), n(220), 0.038, 0.96, 0.025))

    # 9. Columnas estructurales metálicas (acero oscuro mate, altura 3.20m)
    for col_x, col_z in [(-4.1, 2.2), (-0.8, 2.2), (2.4, 2.2), (4.1, -2.1), (4.1, 0.3)]:
        add(*_sample_box_surface(rng, (col_x, 1.60, col_z), (0.16, 3.20, 0.16), (0.18, 0.20, 0.23), n(340), 0.032, 0.98, 0.015))

    # 10. Cancel de cristal templado semitransparente con marco negro
    add(*_sample_box_surface(rng, (2.2, 1.60, -0.6), (3.4, 3.10, 0.04), (0.64, 0.80, 0.88), n(1800), 0.055, 0.24, 0.02))
    # Parteluces del cancel
    for mx in (0.52, 1.65, 2.75, 3.88):
        add(*_sample_box_surface(rng, (mx, 1.60, -0.6), (0.06, 3.16, 0.08), (0.14, 0.15, 0.17), n(140), 0.025, 0.98, 0.01))

    # 11. Tira de iluminación cálida indirecta bajo la losa (cove lighting)
    add(*_sample_box_surface(rng, (-0.4, 3.14, -2.35), (7.6, 0.06, 0.08), (1.00, 0.84, 0.54), n(500), 0.045, 0.92, 0.02))

    # 12. Banca arquitectónica flotante + mesa baja interior
    add(*_sample_box_surface(rng, (-2.6, 0.46, -1.6), (2.4, 0.12, 0.65), (0.56, 0.35, 0.19), n(700), 0.038, 0.98, 0.025))
    add(*_sample_box_surface(rng, (-3.5, 0.22, -1.6), (0.12, 0.44, 0.58), (0.20, 0.20, 0.22), n(160), 0.032, 0.98, 0.01))
    add(*_sample_box_surface(rng, (-1.7, 0.22, -1.6), (0.12, 0.44, 0.58), (0.20, 0.20, 0.22), n(160), 0.032, 0.98, 0.01))

    # 13. Jardineras con vegetación arquitectónica (olivos / arbustos orgánicos)
    add(*_sample_box_surface(rng, (-4.1, 0.25, 2.85), (1.2, 0.50, 1.0), (0.42, 0.41, 0.39), n(450), 0.042, 0.98, 0.02))
    foliage_centers = [(-4.1, 1.25, 2.85, 0.62), (4.4, 1.15, -2.4, 0.72), (4.5, 0.68, -1.3, 0.42)]
    for fx, fy, fz, rad in foliage_centers:
        cnt = n(950)
        dirs = rng.normal(0.0, 1.0, size=(cnt, 3)).astype(np.float32)
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-6
        radii = (rng.uniform(0.15, 1.0, size=(cnt, 1)) ** 0.55) * rad
        pts = np.array([fx, fy, fz], dtype=np.float32) + dirs * radii * np.array([1.0, 1.15, 1.0], dtype=np.float32)
        scales = rng.uniform(0.035, 0.068, size=(cnt, 3)).astype(np.float32)
        shade = 0.65 + 0.45 * np.clip((pts[:, 1] - (fy - rad)) / (2.0 * rad), 0.0, 1.0)
        rgb = np.stack([0.24 * shade, 0.42 * shade, 0.22 * shade], axis=1) + rng.normal(0.0, 0.035, size=(cnt, 3))
        add(pts, scales, np.clip(rgb, 0.04, 0.95).astype(np.float32), np.full(cnt, 0.88, dtype=np.float32))
    # Tronco del árbol principal
    add(*_sample_box_surface(rng, (-4.1, 0.72, 2.85), (0.12, 0.65, 0.12), (0.36, 0.26, 0.18), n(180), 0.03, 0.98, 0.02))

    xyz = np.concatenate(all_pts, axis=0)
    scales_lin = np.concatenate(all_scales, axis=0)
    rgb = np.concatenate(all_rgb, axis=0)
    op_lin = np.concatenate(all_op, axis=0)

    count = xyz.shape[0]
    f_dc = ((rgb - 0.5) / SH_C0).astype(np.float32)
    scale_log = np.log(np.maximum(scales_lin, 1e-4)).astype(np.float32)
    opacity_logit = logit(op_lin).astype(np.float32)
    rot = np.zeros((count, 4), dtype=np.float32)
    rot[:, 0] = 1.0

    return SplatCloud(
        xyz=xyz,
        f_dc=f_dc,
        opacity=opacity_logit,
        scale=scale_log,
        rot=rot,
    )


def export_demo_pavilion(output_dir: str | Path, density: float = 1.0) -> Dict[str, object]:
    """Genera y guarda el Pabellón Modernista en `.ply` y `.splat`."""
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    cloud = generate_pavilion_cloud(density=density)
    ply_path = write_gsplat_ply(cloud, out / "pabellon_demo.ply")
    splat_path = write_splat_format(cloud, out / "pabellon_demo.splat")
    return {
        "splats": cloud.count,
        "ply_path": str(ply_path),
        "ply_mb": round(ply_path.stat().st_size / (1024 * 1024), 2),
        "splat_path": str(splat_path),
        "splat_mb": round(splat_path.stat().st_size / (1024 * 1024), 2),
    }

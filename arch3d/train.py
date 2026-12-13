"""Entrenamiento multi-backend de 3D Gaussian Splatting y malla densa texturizada.

Soporta tres motores:
1. `gsplat` (recomendado en Google Colab T4/L4/A100 y PC NVIDIA CUDA):
   Usa MCMC densification + Bilateral Grid (corrige cambios de exposición entre
   ventanas e interiores arquitectónicos) y exporta `.ply` estándar.
2. `brush` (sin CUDA — funciona en Mac Apple Silicon, AMD, Intel, Windows, Linux):
   Usa el binario precompilado de ArthurBrussee/brush v0.3.0 (WebGPU/Vulkan + Burn).
3. `mesh` (opcional): reconstrucción densa MVS (pycolmap PatchMatch) + malla
   Screened Poisson (Open3D) exportada a `.glb` / `.obj` para Blender/SketchUp/CAD.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional


PRESETS: Dict[str, Dict[str, object]] = {
    "fast": {
        "description": "Vista previa rápida (~2-4 min en Colab T4)",
        "max_steps": 7000,
        "strategy": "default",
        "cap_max": 400_000,
        "use_bilateral_grid": False,
        "data_factor": 1,
    },
    "balanced": {
        "description": "Equilibrado para arquitectura (~6-8 min en Colab T4)",
        "max_steps": 15000,
        "strategy": "mcmc",
        "cap_max": 750_000,
        "use_bilateral_grid": True,
        "data_factor": 1,
    },
    "arch_hq": {
        "description": "Alta calidad arquitectónica (~12-16 min en Colab T4)",
        "max_steps": 30000,
        "strategy": "mcmc",
        "cap_max": 1_200_000,
        "use_bilateral_grid": True,
        "data_factor": 1,
        "pose_opt": False,
        "test_every": 8,
    },
    "sparse_arch": {
        "description": "Fotos dispersas / wide-baseline con VGGT/DUSt3R (~4-6 min en T4, refina poses)",
        "max_steps": 10000,
        "strategy": "mcmc",
        "cap_max": 550_000,
        "use_bilateral_grid": True,
        "data_factor": 1,
        "pose_opt": True,
        "test_every": 9999,
    },
}

BRUSH_RELEASE_VERSION = "v0.3.0"
BRUSH_RELEASE_ASSETS = {
    ("Linux", "x86_64"): f"https://github.com/ArthurBrussee/brush/releases/download/{BRUSH_RELEASE_VERSION}/brush-app-x86_64-unknown-linux-gnu.tar.xz",
    ("Darwin", "arm64"): f"https://github.com/ArthurBrussee/brush/releases/download/{BRUSH_RELEASE_VERSION}/brush-app-aarch64-apple-darwin.tar.xz",
    ("Windows", "AMD64"): f"https://github.com/ArthurBrussee/brush/releases/download/{BRUSH_RELEASE_VERSION}/brush-app-x86_64-pc-windows-msvc.zip",
}


@dataclass
class TrainReport:
    backend: str
    preset: str
    max_steps: int
    dataset_dir: str
    output_dir: str
    ply_path: str
    command: List[str]


def detect_best_backend() -> str:
    """Detecta automáticamente el mejor motor disponible en la máquina actual."""
    try:
        import torch  # type: ignore
        import gsplat  # noqa: F401  # type: ignore

        if torch.cuda.is_available():
            return "gsplat"
    except ImportError:
        pass

    if shutil.which("brush") or shutil.which("brush_app"):
        return "brush"

    return "gsplat"


def _find_or_clone_gsplat_trainer(cache_root: Path) -> Path:
    """Ubica `examples/simple_trainer.py` de nerfstudio-project/gsplat."""
    env_override = os.environ.get("ARCH3D_GSPLAT_REPO")
    candidates = []
    if env_override:
        candidates.append(Path(env_override) / "examples" / "simple_trainer.py")
    candidates.extend(
        [
            cache_root / "gsplat_repo" / "examples" / "simple_trainer.py",
            Path("/opt/gsplat/examples/simple_trainer.py"),
            Path("/content/gsplat/examples/simple_trainer.py"),
        ]
    )
    for cand in candidates:
        if cand.exists():
            return cand

    repo_dir = cache_root / "gsplat_repo"
    repo_dir.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "git",
            "clone",
            "--depth",
            "1",
            "https://github.com/nerfstudio-project/gsplat.git",
            str(repo_dir),
        ],
        check=True,
    )
    trainer = repo_dir / "examples" / "simple_trainer.py"
    if not trainer.exists():
        raise FileNotFoundError(f"No se encontró simple_trainer.py en {repo_dir}")
    return trainer


def _ensure_brush_binary(cache_root: Path) -> Path:
    """Encuentra o descarga el binario portable de Brush v0.3.0 (sin CUDA)."""
    for name in ("brush", "brush_app", "brush_app.exe"):
        found = shutil.which(name)
        if found:
            return Path(found)

    brush_dir = cache_root / f"brush-{BRUSH_RELEASE_VERSION}"
    for existing in brush_dir.rglob("brush*"):
        if existing.is_file() and os.access(existing, os.X_OK) and not existing.name.endswith((".tar.xz", ".zip")):
            return existing

    sys_key = (platform.system(), platform.machine())
    url = BRUSH_RELEASE_ASSETS.get(sys_key)
    if not url:
        raise RuntimeError(
            f"No hay binario precompilado automático de Brush para {sys_key}. "
            "Descárgalo manualmente desde https://github.com/ArthurBrussee/brush/releases"
        )

    brush_dir.mkdir(parents=True, exist_ok=True)
    archive_path = brush_dir / Path(url).name
    urllib.request.urlretrieve(url, archive_path)

    if archive_path.suffix == ".zip":
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(brush_dir)
    else:
        with tarfile.open(archive_path, "r:*") as tf:
            tf.extractall(brush_dir)

    for cand in brush_dir.rglob("*"):
        if cand.is_file() and cand.stem in ("brush", "brush_app"):
            cand.chmod(0o755)
            return cand

    raise RuntimeError(f"No se encontró el ejecutable dentro de {archive_path}")


def _find_latest_ply(search_dir: Path) -> Optional[Path]:
    plys = sorted(search_dir.rglob("*.ply"), key=lambda p: p.stat().st_mtime, reverse=True)
    return plys[0] if plys else None


def train_gsplat(
    dataset_dir: str | Path,
    output_dir: str | Path,
    preset: str = "balanced",
    max_steps: Optional[int] = None,
    strategy: Optional[str] = None,
    cap_max: Optional[int] = None,
    use_bilateral_grid: Optional[bool] = None,
    data_factor: Optional[int] = None,
    antialiased: bool = True,
    pose_opt: Optional[bool] = None,
    pose_opt_lr: float = 1e-4,
    test_every: Optional[int] = None,
) -> TrainReport:
    """Entrena 3D Gaussian Splatting usando `nerfstudio-project/gsplat`."""
    if preset not in PRESETS:
        raise ValueError(f"Preset desconocido '{preset}'. Usa: {', '.join(PRESETS)}")

    cfg = dict(PRESETS[preset])
    steps = int(max_steps if max_steps is not None else cfg["max_steps"])
    strat = str(strategy if strategy is not None else cfg["strategy"])
    max_cap = int(cap_max if cap_max is not None else cfg["cap_max"])
    bilateral = bool(
        use_bilateral_grid if use_bilateral_grid is not None else cfg["use_bilateral_grid"]
    )
    factor = int(data_factor if data_factor is not None else cfg["data_factor"])
    do_pose_opt = bool(pose_opt if pose_opt is not None else cfg.get("pose_opt", False))
    holdout = int(test_every if test_every is not None else cfg.get("test_every", 8))

    ds_dir = Path(dataset_dir).expanduser().resolve()
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cache_root = Path.home() / ".cache" / "arch3d-studio"
    trainer_script = _find_or_clone_gsplat_trainer(cache_root)

    cmd = [
        sys.executable,
        str(trainer_script),
        strat,
        "--data_dir",
        str(ds_dir),
        "--data_factor",
        str(factor),
        "--result_dir",
        str(out_dir),
        "--max_steps",
        str(steps),
        "--test_every",
        str(holdout),
        "--save_ply",
        "--ply_steps",
        str(steps),
        "--eval_steps",
        str(steps),
        "--save_steps",
        str(steps),
        "--disable_viewer",
        "--disable_video",
    ]
    if strat == "mcmc":
        cmd.extend(["--strategy.cap-max", str(max_cap)])
    if bilateral:
        cmd.append("--use_bilateral_grid")
    if antialiased:
        cmd.append("--antialiased")
    if do_pose_opt:
        cmd.extend(["--pose_opt", "--pose_opt_lr", str(pose_opt_lr)])

    subprocess.run(cmd, check=True)

    ply = _find_latest_ply(out_dir / "ply") or _find_latest_ply(out_dir)
    if ply is None:
        raise RuntimeError(
            f"El entrenamiento terminó pero no se encontró ningún archivo .ply en {out_dir}"
        )

    final_ply = out_dir / "model_raw.ply"
    if ply.resolve() != final_ply.resolve():
        shutil.copy2(ply, final_ply)

    report = TrainReport(
        backend="gsplat",
        preset=preset,
        max_steps=steps,
        dataset_dir=str(ds_dir),
        output_dir=str(out_dir),
        ply_path=str(final_ply),
        command=cmd,
    )
    (out_dir / "train_report.json").write_text(
        json.dumps(asdict(report), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def train_brush(
    dataset_dir: str | Path,
    output_dir: str | Path,
    preset: str = "balanced",
    max_steps: Optional[int] = None,
    cap_max: Optional[int] = None,
    max_resolution: int = 1600,
    with_viewer: bool = False,
) -> TrainReport:
    """Entrena 3D Gaussian Splatting sin CUDA usando Brush v0.3.0 (WebGPU/Vulkan)."""
    if preset not in PRESETS:
        raise ValueError(f"Preset desconocido '{preset}'. Usa: {', '.join(PRESETS)}")

    cfg = dict(PRESETS[preset])
    steps = int(max_steps if max_steps is not None else cfg["max_steps"])
    max_cap = int(cap_max if cap_max is not None else cfg["cap_max"])

    ds_dir = Path(dataset_dir).expanduser().resolve()
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cache_root = Path.home() / ".cache" / "arch3d-studio"
    brush_bin = _ensure_brush_binary(cache_root)

    cmd = [
        str(brush_bin),
        str(ds_dir),
        "--total-steps",
        str(steps),
        "--max-splats",
        str(max_cap),
        "--max-resolution",
        str(max_resolution),
        "--export-every",
        str(steps),
        "--export-path",
        str(out_dir),
        "--export-name",
        "model_raw.ply",
    ]
    if with_viewer:
        cmd.append("--with-viewer")

    subprocess.run(cmd, check=True)

    ply = out_dir / "model_raw.ply"
    if not ply.exists():
        ply = _find_latest_ply(out_dir)
    if ply is None:
        raise RuntimeError(f"Brush no generó archivo .ply en {out_dir}")

    report = TrainReport(
        backend="brush",
        preset=preset,
        max_steps=steps,
        dataset_dir=str(ds_dir),
        output_dir=str(out_dir),
        ply_path=str(ply),
        command=cmd,
    )
    (out_dir / "train_report.json").write_text(
        json.dumps(asdict(report), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def export_dense_mesh(
    dataset_dir: str | Path,
    output_dir: str | Path,
    poisson_depth: int = 9,
    trim_quantile: float = 0.05,
) -> Dict[str, str]:
    """Reconstruye una malla 3D texturizada (vértices coloreados) vía MVS + Poisson.

    Requiere `pycolmap-cuda12` (para PatchMatch Stereo en GPU) y `open3d`.
    Exporta `.ply`, `.obj` y `.glb` (si `trimesh` está instalado).
    """
    import pycolmap  # type: ignore
    import open3d as o3d  # type: ignore
    import numpy as np

    ds_dir = Path(dataset_dir).expanduser().resolve()
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    dense_ply = out_dir / "dense_pointcloud.ply"
    pycolmap.patch_match_stereo(ds_dir)
    pycolmap.stereo_fusion(dense_ply, ds_dir)

    pcd = o3d.io.read_point_cloud(str(dense_ply))
    if len(pcd.points) == 0:
        raise RuntimeError("La fusión estéreo densa no generó puntos 3D.")

    # Limpieza estadística de ruido
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    if not pcd.has_normals():
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30)
        )
        pcd.orient_normals_consistent_tangent_plane(30)

    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=poisson_depth
    )
    densities = np.asarray(densities)
    if len(densities) > 0 and trim_quantile > 0.0:
        mask = densities < np.quantile(densities, trim_quantile)
        mesh.remove_vertices_by_mask(mask)

    mesh.compute_vertex_normals()

    outputs: Dict[str, str] = {"dense_pointcloud": str(dense_ply)}
    ply_mesh = out_dir / "architecture_mesh.ply"
    obj_mesh = out_dir / "architecture_mesh.obj"
    o3d.io.write_triangle_mesh(str(ply_mesh), mesh)
    o3d.io.write_triangle_mesh(str(obj_mesh), mesh)
    outputs["mesh_ply"] = str(ply_mesh)
    outputs["mesh_obj"] = str(obj_mesh)

    try:
        import trimesh  # type: ignore

        tm = trimesh.load(str(ply_mesh))
        glb_mesh = out_dir / "architecture_mesh.glb"
        tm.export(str(glb_mesh))
        outputs["mesh_glb"] = str(glb_mesh)
    except ImportError:
        pass

    return outputs

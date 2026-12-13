"""Motor Structure-from-Motion (SfM) para espacios arquitectónicos con pycolmap 4.x.

Resuelve las posiciones 3D de todas las cámaras, genera la nube dispersa inicial,
nivela automáticamente la escena respecto a la vertical de gravedad (para que pisos
y muros salgan derechos) y corrige la distorsión óptica (undistort) generando el
dataset COLMAP estándar listo para gsplat y Brush.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class SfmReport:
    backend: str
    matcher: str
    mapper: str
    total_images: int
    registered_images: int
    registration_ratio: float
    num_points3d: int
    mean_reprojection_error: float
    gravity_aligned: bool
    undistorted_dir: str
    sparse_dir: str
    warnings: List[str]


def _rotation_matrix_align_vectors(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    """Calcula la matriz de rotación 3x3 (Rodrigues) que lleva v_from hacia v_to."""
    a = v_from / (np.linalg.norm(v_from) + 1e-12)
    b = v_to / (np.linalg.norm(v_to) + 1e-12)
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 0.999999:
        return np.eye(3, dtype=np.float64)
    if dot < -0.999999:
        # 180 grados alrededor de un eje ortogonal
        ortho = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
        axis = np.cross(a, ortho)
        axis /= np.linalg.norm(axis)
        return -np.eye(3, dtype=np.float64) + 2.0 * np.outer(axis, axis)
    v = np.cross(a, b)
    s = np.linalg.norm(v)
    kmat = np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + kmat + (kmat @ kmat) * ((1.0 - dot) / (s * s))


def estimate_gravity_alignment(
    camera_rotations_c2w: np.ndarray,
    points3d: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Estima rotación + traslación para alinear el suelo horizontalmente.

    En convención COLMAP/OpenCV el eje +Y de la cámara apunta hacia ABAJO
    (dirección de la gravedad cuando la cámara se sostiene nivelada).
    Esta función promedia los vectores +Y de todas las cámaras en coordenadas
    del mundo para alinear el eje vertical del espacio arquitectónico con [0, 1, 0],
    y centra la nube de puntos cerca del origen.

    Returns:
        (R_align (3,3), t_align (3,)) tales que p_new = R_align @ p_old + t_align.
    """
    if len(camera_rotations_c2w) == 0:
        return np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)

    # Vector +Y local (abajo) transformado a mundo para cada cámara
    down_vectors = camera_rotations_c2w[:, :, 1]
    median_down = np.median(down_vectors, axis=0)
    norm = np.linalg.norm(median_down)
    if norm < 1e-6:
        return np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)

    target_down = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    r_align = _rotation_matrix_align_vectors(median_down / norm, target_down)

    if points3d is not None and len(points3d) > 0:
        rotated_pts = (r_align @ points3d.T).T
        # Centrado robusto usando mediana (evita que outliers lejanos desplacen la escena)
        center = np.median(rotated_pts, axis=0)
        t_align = -center
    else:
        t_align = np.zeros(3, dtype=np.float64)

    return r_align, t_align


def _align_pycolmap_reconstruction(reconstruction) -> bool:
    """Aplica la nivelación automática por gravedad a un pycolmap.Reconstruction."""
    import pycolmap  # type: ignore

    c2w_rots = []
    for image in reconstruction.images.values():
        if hasattr(image, "has_pose") and not image.has_pose:
            continue
        cam_from_world = image.cam_from_world
        # En pycolmap 3.12+/4.x puede ser método o propiedad
        if callable(cam_from_world):
            cam_from_world = cam_from_world()
        rot_cw = cam_from_world.rotation.matrix()
        c2w_rots.append(rot_cw.T)

    if len(c2w_rots) < 3:
        return False

    pts = (
        np.array([p.xyz for p in reconstruction.points3D.values()], dtype=np.float64)
        if len(reconstruction.points3D) > 0
        else None
    )
    r_align, t_align = estimate_gravity_alignment(np.stack(c2w_rots, axis=0), pts)
    sim3 = pycolmap.Sim3d(
        scale=1.0,
        rotation=pycolmap.Rotation3d(r_align),
        translation=t_align,
    )
    reconstruction.transform(sim3)
    return True


def _run_pycolmap_sfm(
    images_dir: Path,
    workspace: Path,
    matcher: str,
    mapper: str,
    camera_model: str,
    single_camera: bool,
    max_num_features: int,
    align_gravity: bool,
) -> SfmReport:
    import pycolmap  # type: ignore

    sfm_dir = workspace / "colmap"
    sfm_dir.mkdir(parents=True, exist_ok=True)
    db_path = sfm_dir / "database.db"
    if db_path.exists():
        db_path.unlink()

    sparse_root = sfm_dir / "sparse"
    if sparse_root.exists():
        shutil.rmtree(sparse_root)
    sparse_root.mkdir(parents=True, exist_ok=True)

    image_files = sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    total_images = len(image_files)
    if total_images < 3:
        raise RuntimeError(f"Se necesitan al menos 3 imágenes para SfM; solo hay {total_images}.")

    # Resolver matcher automático
    if matcher == "auto":
        matcher = "sequential" if total_images > 140 else "exhaustive"

    # 1. Extracción de características SIFT (GPU automática si pycolmap-cuda12 está instalado)
    camera_mode = (
        pycolmap.CameraMode.SINGLE if single_camera else pycolmap.CameraMode.AUTO
    )
    extract_kwargs = {
        "database_path": db_path,
        "image_path": images_dir,
        "camera_mode": camera_mode,
        "camera_model": camera_model,
    }
    try:
        extract_opts = pycolmap.FeatureExtractionOptions()
        if hasattr(extract_opts, "sift"):
            extract_opts.sift.max_num_features = max_num_features
        if hasattr(extract_opts, "max_image_size"):
            extract_opts.max_image_size = 2400
        extract_kwargs["extraction_options"] = extract_opts
    except Exception:
        pass

    pycolmap.extract_features(**extract_kwargs)

    # 2. Emparejamiento de características
    if matcher == "sequential":
        try:
            pairing_opts = pycolmap.SequentialPairingOptions()
            pairing_opts.overlap = 14
            pairing_opts.quadratic_overlap = True
            pycolmap.match_sequential(db_path, pairing_options=pairing_opts)
        except Exception:
            pycolmap.match_sequential(db_path)
    else:
        pycolmap.match_exhaustive(db_path)

    # 3. Reconstrucción SfM (Global GLOMAP en COLMAP 4.x o Incremental clásico)
    used_mapper = mapper
    maps = {}
    if mapper == "global" and hasattr(pycolmap, "global_mapping"):
        try:
            maps = pycolmap.global_mapping(db_path, images_dir, sparse_root)
        except Exception:
            used_mapper = "incremental"
            maps = {}

    if not maps:
        used_mapper = "incremental"
        maps = pycolmap.incremental_mapping(db_path, images_dir, sparse_root)

    if not maps:
        raise RuntimeError(
            "COLMAP no pudo reconstruir las cámaras. Revisa que las fotos tengan "
            "suficiente traslape (70-80%), buena iluminación y textura visible."
        )

    # Seleccionar el sub-modelo más grande
    best_idx = max(maps.keys(), key=lambda k: maps[k].num_reg_images())
    rec = maps[best_idx]

    # 4. Auto-nivelación arquitectónica (gravedad + centrado)
    gravity_aligned = False
    if align_gravity:
        try:
            gravity_aligned = _align_pycolmap_reconstruction(rec)
        except Exception:
            gravity_aligned = False

    best_sparse_dir = sparse_root / "0"
    best_sparse_dir.mkdir(parents=True, exist_ok=True)
    rec.write(best_sparse_dir)

    # 5. Undistortion a cámara PINHOLE (formato exacto requerido por gsplat y Brush)
    undistorted_dir = workspace / "dataset"
    if undistorted_dir.exists():
        shutil.rmtree(undistorted_dir)
    undistorted_dir.mkdir(parents=True, exist_ok=True)

    pycolmap.undistort_images(
        output_path=undistorted_dir,
        input_path=best_sparse_dir,
        image_path=images_dir,
    )

    # Compatibilidad: asegurar que exista undistorted_dir/sparse/0/
    undist_sparse_0 = undistorted_dir / "sparse" / "0"
    undist_sparse_root = undistorted_dir / "sparse"
    if not undist_sparse_0.exists() and (undist_sparse_root / "cameras.bin").exists():
        undist_sparse_0.mkdir(parents=True, exist_ok=True)
        for fname in ("cameras.bin", "images.bin", "points3D.bin"):
            src_f = undist_sparse_root / fname
            if src_f.exists():
                shutil.move(str(src_f), str(undist_sparse_0 / fname))

    reg_images = int(rec.num_reg_images())
    ratio = reg_images / float(total_images) if total_images > 0 else 0.0
    num_pts = int(rec.num_points3D())
    try:
        reproj_err = float(rec.compute_mean_reprojection_error())
    except Exception:
        reproj_err = 0.0

    warnings: List[str] = []
    if ratio < 0.70:
        warnings.append(
            f"Solo se registraron {reg_images}/{total_images} imágenes ({ratio*100:.0f}%). "
            "En interiores con paredes lisas blancas, graba más despacio o coloca referencias visuales temporales."
        )
    if num_pts < 2000:
        warnings.append(
            f"Nube inicial dispersa pequeña ({num_pts} puntos 3D). El entrenamiento funcionará, pero más fotos darán bordes arquitectónicos más definidos."
        )

    return SfmReport(
        backend="pycolmap",
        matcher=matcher,
        mapper=used_mapper,
        total_images=total_images,
        registered_images=reg_images,
        registration_ratio=round(ratio, 4),
        num_points3d=num_pts,
        mean_reprojection_error=round(reproj_err, 4),
        gravity_aligned=gravity_aligned,
        undistorted_dir=str(undistorted_dir),
        sparse_dir=str(undist_sparse_0 if undist_sparse_0.exists() else undist_sparse_root),
        warnings=warnings,
    )


def _run_colmap_cli_sfm(
    images_dir: Path,
    workspace: Path,
    matcher: str,
    camera_model: str,
    single_camera: bool,
) -> SfmReport:
    colmap = shutil.which("colmap")
    if not colmap:
        raise RuntimeError(
            "No se encontró ni `pycolmap` ni el binario `colmap`. "
            "En Google Colab instala: pip install pycolmap-cuda12\n"
            "En CPU/Mac/Windows instala: pip install pycolmap"
        )

    sfm_dir = workspace / "colmap"
    sfm_dir.mkdir(parents=True, exist_ok=True)
    db_path = sfm_dir / "database.db"
    if db_path.exists():
        db_path.unlink()
    sparse_root = sfm_dir / "sparse"
    if sparse_root.exists():
        shutil.rmtree(sparse_root)
    sparse_root.mkdir(parents=True, exist_ok=True)

    image_files = sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    total_images = len(image_files)
    if matcher == "auto":
        matcher = "sequential" if total_images > 140 else "exhaustive"

    subprocess.run(
        [
            colmap,
            "feature_extractor",
            "--database_path",
            str(db_path),
            "--image_path",
            str(images_dir),
            "--ImageReader.camera_model",
            camera_model,
            "--ImageReader.single_camera",
            "1" if single_camera else "0",
        ],
        check=True,
    )

    match_cmd = "sequential_matcher" if matcher == "sequential" else "exhaustive_matcher"
    subprocess.run([colmap, match_cmd, "--database_path", str(db_path)], check=True)

    subprocess.run(
        [
            colmap,
            "mapper",
            "--database_path",
            str(db_path),
            "--image_path",
            str(images_dir),
            "--output_path",
            str(sparse_root),
        ],
        check=True,
    )

    sparse_0 = sparse_root / "0"
    if not sparse_0.exists():
        raise RuntimeError("COLMAP CLI no generó ningún modelo en sparse/0.")

    undistorted_dir = workspace / "dataset"
    if undistorted_dir.exists():
        shutil.rmtree(undistorted_dir)
    undistorted_dir.mkdir(parents=True, exist_ok=True)

    subprocess.run(
        [
            colmap,
            "image_undistorter",
            "--image_path",
            str(images_dir),
            "--input_path",
            str(sparse_0),
            "--output_path",
            str(undistorted_dir),
            "--output_type",
            "COLMAP",
        ],
        check=True,
    )

    undist_sparse_0 = undistorted_dir / "sparse" / "0"
    undist_sparse_root = undistorted_dir / "sparse"
    if not undist_sparse_0.exists() and (undist_sparse_root / "cameras.bin").exists():
        undist_sparse_0.mkdir(parents=True, exist_ok=True)
        for fname in ("cameras.bin", "images.bin", "points3D.bin"):
            src_f = undist_sparse_root / fname
            if src_f.exists():
                shutil.move(str(src_f), str(undist_sparse_0 / fname))

    return SfmReport(
        backend="colmap-cli",
        matcher=matcher,
        mapper="incremental",
        total_images=total_images,
        registered_images=total_images,
        registration_ratio=1.0,
        num_points3d=0,
        mean_reprojection_error=0.0,
        gravity_aligned=False,
        undistorted_dir=str(undistorted_dir),
        sparse_dir=str(undist_sparse_0 if undist_sparse_0.exists() else undist_sparse_root),
        warnings=["Usando fallback colmap CLI; instala pycolmap para auto-nivelación de gravedad y métricas exactas."],
    )


def run_sfm(
    workspace_dir: str | Path,
    images_dir: Optional[str | Path] = None,
    matcher: str = "auto",
    mapper: str = "incremental",
    camera_model: str = "OPENCV",
    single_camera: bool = True,
    max_num_features: int = 8192,
    align_gravity: bool = True,
) -> SfmReport:
    """Ejecuta Structure-from-Motion y genera `<workspace_dir>/dataset/` undistorted."""
    workspace = Path(workspace_dir).expanduser().resolve()
    imgs = Path(images_dir).expanduser().resolve() if images_dir else (workspace / "images")
    if not imgs.exists():
        raise FileNotFoundError(f"No existe la carpeta de imágenes: {imgs}")

    try:
        import pycolmap  # noqa: F401

        report = _run_pycolmap_sfm(
            images_dir=imgs,
            workspace=workspace,
            matcher=matcher,
            mapper=mapper,
            camera_model=camera_model,
            single_camera=single_camera,
            max_num_features=max_num_features,
            align_gravity=align_gravity,
        )
    except ImportError:
        report = _run_colmap_cli_sfm(
            images_dir=imgs,
            workspace=workspace,
            matcher=matcher,
            camera_model=camera_model,
            single_camera=single_camera,
        )

    (workspace / "sfm_report.json").write_text(
        json.dumps(asdict(report), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report

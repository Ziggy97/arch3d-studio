"""Estimación de cámaras y geometría 3D SIN COLMAP (Pose-Free / Sparse-View).

Diseñado específicamente para conjuntos de 10 a 60 fotos con poco traslape
(*wide baselines*) donde SfM clásico (COLMAP/SIFT) registra pocas cámaras.

Motores soportados:
1. `vggt` (Recomendado — Meta AI / Oxford, CVPR 2025 Best Paper):
   Procesa todas las fotos en una sola pasada *feed-forward* (~1-4 s en T4) con
   Alternating Attention, predice extrínsecos OpenCV (w2c), intrínsecos y mapas
   de profundidad con confianza. Compatible con `float16` en Colab T4 y `bfloat16`
   en L4/A100.
2. `dust3r` (Alternativa — Naver Labs, CVPR 2024 Oral):
   Regresión de pointmaps por pares + alineación global (`PointCloudOptimizer`).

Ambos motores:
- Aplican auto-nivelación horizontal respecto a la gravedad de las cámaras.
- Reescalan intrínsecos exactos a la resolución original de cada fotografía.
- Exportan formato COLMAP binario (`cameras.bin`, `images.bin`, `points3D.bin`)
  en Python puro (sin conflictos de versión con `pycolmap` / `pyceres`), listo
  para entrenar `gsplat` (con `--pose_opt`) o `Brush`, además de `transforms.json`
  y `sparse_pc.ply` para Nerfstudio.
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps
from scipy.spatial.transform import Rotation

from .sfm import estimate_gravity_alignment

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
COLMAP_PINHOLE_MODEL_ID = 1


@dataclass
class PoseFreeReport:
    engine: str
    total_images: int
    registered_images: int
    num_points3d: int
    gravity_aligned: bool
    dataset_dir: str
    sparse_dir: str
    transforms_json: str
    sparse_ply: str
    warnings: List[str]


def rescale_vggt_intrinsics(
    intrinsic_3x3: np.ndarray,
    original_coord: np.ndarray,
    vggt_size: int = 518,
) -> Tuple[int, int, float, float, float, float]:
    """Reescala intrínsecos desde el espacio cuadrado padded (518x518) a la foto original.

    Args:
        intrinsic_3x3: Matriz K (3, 3) predicha por VGGT en resolución `vggt_size x vggt_size`.
        original_coord: Vector `[x1, y1, x2, y2, orig_w, orig_h]` devuelto por
            `load_and_preprocess_images_square(..., target_size=vggt_size)`.
        vggt_size: Tamaño cuadrado usado en VGGT (por defecto 518).

    Returns:
        `(orig_w, orig_h, fx, fy, cx, cy)` en píxeles de la imagen original.
    """
    x1, y1, _x2, _y2, orig_w, orig_h = [float(v) for v in original_coord]
    resize_ratio = max(orig_w, orig_h) / float(vggt_size)
    fx = float(intrinsic_3x3[0, 0]) * resize_ratio
    fy = float(intrinsic_3x3[1, 1]) * resize_ratio
    # Desplazar punto principal desde el lienzo padded hacia el origen (0,0) de la foto real
    cx = (float(intrinsic_3x3[0, 2]) - x1) * resize_ratio
    cy = (float(intrinsic_3x3[1, 2]) - y1) * resize_ratio
    # Protección: asegurar que cx/cy permanezcan dentro del rango razonable de la foto
    if not (0.1 * orig_w <= cx <= 0.9 * orig_w):
        cx = orig_w * 0.5
    if not (0.1 * orig_h <= cy <= 0.9 * orig_h):
        cy = orig_h * 0.5
    return int(round(orig_w)), int(round(orig_h)), fx, fy, cx, cy


def write_ply_xyz_rgb(path: Path, xyz: np.ndarray, rgb_u8: np.ndarray) -> Path:
    """Guarda nube de puntos inicial XYZ+RGB en formato PLY binario."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(xyz)
    dtype = np.dtype(
        [
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ]
    )
    arr = np.empty(n, dtype=dtype)
    arr["x"], arr["y"], arr["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    arr["red"], arr["green"], arr["blue"] = rgb_u8[:, 0], rgb_u8[:, 1], rgb_u8[:, 2]
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    with path.open("wb") as f:
        f.write(header)
        arr.tofile(f)
    return path


def write_colmap_binary(
    sparse_dir: Path,
    cameras: List[Tuple[int, int, int, float, float, float, float]],
    images: List[Tuple[int, np.ndarray, np.ndarray, int, str]],
    points_xyz: np.ndarray,
    points_rgb: np.ndarray,
) -> None:
    """Escribe `cameras.bin`, `images.bin` y `points3D.bin` en formato binario oficial COLMAP.

    Args:
        sparse_dir: Carpeta destino (normalmente `<dataset>/sparse/0`).
        cameras: Lista de `(camera_id, width, height, fx, fy, cx, cy)` (modelo PINHOLE=1).
        images: Lista de `(image_id, R_w2c (3,3), t_w2c (3,), camera_id, filename)`.
        points_xyz: Array `(M, 3)` de coordenadas 3D en mundo.
        points_rgb: Array `(M, 3)` uint8 de colores RGB.
    """
    sparse_dir.mkdir(parents=True, exist_ok=True)

    # 1. cameras.bin
    with (sparse_dir / "cameras.bin").open("wb") as f:
        f.write(struct.pack("<Q", len(cameras)))
        for cam_id, w, h, fx, fy, cx, cy in cameras:
            f.write(
                struct.pack(
                    "<IiQQ4d",
                    int(cam_id),
                    COLMAP_PINHOLE_MODEL_ID,
                    int(w),
                    int(h),
                    float(fx),
                    float(fy),
                    float(cx),
                    float(cy),
                )
            )

    # 2. images.bin
    with (sparse_dir / "images.bin").open("wb") as f:
        f.write(struct.pack("<Q", len(images)))
        for img_id, r_wc, t_wc, cam_id, name in images:
            qx, qy, qz, qw = Rotation.from_matrix(r_wc).as_quat()
            f.write(
                struct.pack(
                    "<I4d3dI",
                    int(img_id),
                    float(qw),
                    float(qx),
                    float(qy),
                    float(qz),
                    float(t_wc[0]),
                    float(t_wc[1]),
                    float(t_wc[2]),
                    int(cam_id),
                )
            )
            f.write(name.encode("utf-8") + b"\x00")
            f.write(struct.pack("<Q", 0))  # num_points2D = 0

    # 3. points3D.bin
    n_pts = len(points_xyz)
    with (sparse_dir / "points3D.bin").open("wb") as f:
        f.write(struct.pack("<Q", n_pts))
        for idx in range(n_pts):
            p = points_xyz[idx]
            c = points_rgb[idx]
            f.write(
                struct.pack(
                    "<Q3d3BdQ",
                    idx + 1,
                    float(p[0]),
                    float(p[1]),
                    float(p[2]),
                    int(c[0]),
                    int(c[1]),
                    int(c[2]),
                    0.0,  # error
                    0,    # track_length = 0
                )
            )


def read_colmap_binary_summary(sparse_dir: Path) -> Dict[str, object]:
    """Lee un resumen verificado de `cameras.bin`, `images.bin` y `points3D.bin`."""
    cameras = []
    with (sparse_dir / "cameras.bin").open("rb") as f:
        (n_cam,) = struct.unpack("<Q", f.read(8))
        for _ in range(n_cam):
            cam_id, model_id, w, h, fx, fy, cx, cy = struct.unpack("<IiQQ4d", f.read(56))
            cameras.append(
                {
                    "id": cam_id,
                    "model_id": model_id,
                    "width": w,
                    "height": h,
                    "params": [fx, fy, cx, cy],
                }
            )

    images = []
    with (sparse_dir / "images.bin").open("rb") as f:
        (n_img,) = struct.unpack("<Q", f.read(8))
        for _ in range(n_img):
            img_id, qw, qx, qy, qz, tx, ty, tz, cam_id = struct.unpack("<I4d3dI", f.read(64))
            name_bytes = bytearray()
            while True:
                ch = f.read(1)
                if not ch or ch == b"\x00":
                    break
                name_bytes.extend(ch)
            (n_pts2d,) = struct.unpack("<Q", f.read(8))
            if n_pts2d > 0:
                f.seek(n_pts2d * 24, os.SEEK_CUR)
            images.append(
                {
                    "id": img_id,
                    "qvec": [qw, qx, qy, qz],
                    "tvec": [tx, ty, tz],
                    "camera_id": cam_id,
                    "name": name_bytes.decode("utf-8"),
                }
            )

    with (sparse_dir / "points3D.bin").open("rb") as f:
        (n_pts,) = struct.unpack("<Q", f.read(8))

    return {
        "num_cameras": len(cameras),
        "num_images": len(images),
        "num_points3d": n_pts,
        "cameras": cameras,
        "images": images,
    }


def _export_pose_free_dataset(
    engine: str,
    workspace: Path,
    image_paths: List[Path],
    w2c_list: np.ndarray,            # (N, 4, 4) OpenCV world-to-camera
    intrinsics_orig: List[Tuple[int, int, float, float, float, float]],
    pts_xyz: np.ndarray,             # (M, 3) float32
    pts_rgb: np.ndarray,             # (M, 3) uint8
    align_gravity: bool = True,
    max_points: int = 100_000,
) -> PoseFreeReport:
    """Alinea gravedad, submuestrea puntos y exporta COLMAP binario + Nerfstudio."""
    dataset_dir = workspace / "dataset"
    images_out = dataset_dir / "images"
    sparse_out = dataset_dir / "sparse" / "0"
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)
    images_out.mkdir(parents=True, exist_ok=True)
    sparse_out.mkdir(parents=True, exist_ok=True)

    # Submuestreo uniforme si la nube densa excede max_points
    if len(pts_xyz) > max_points:
        rng = np.random.default_rng(42)
        keep_idx = rng.choice(len(pts_xyz), size=max_points, replace=False)
        pts_xyz = pts_xyz[keep_idx]
        pts_rgb = pts_rgb[keep_idx]

    c2w_mats = np.linalg.inv(w2c_list.astype(np.float64))

    gravity_aligned = False
    if align_gravity and len(c2w_mats) >= 2:
        r_align, t_align = estimate_gravity_alignment(c2w_mats[:, :3, :3], pts_xyz)
        t_world = np.eye(4, dtype=np.float64)
        t_world[:3, :3] = r_align
        t_world[:3, 3] = t_align
        c2w_mats = np.einsum("ij,njk->nik", t_world, c2w_mats)
        w2c_list = np.linalg.inv(c2w_mats)
        pts_xyz = ((r_align @ pts_xyz.T).T + t_align).astype(np.float32)
        gravity_aligned = True

    cv_to_gl = np.diag([1.0, -1.0, -1.0, 1.0])
    colmap_cams = []
    colmap_imgs = []
    ns_frames = []

    for i, src_path in enumerate(image_paths):
        out_name = f"frame_{i + 1:04d}.jpg"
        dst_img = images_out / out_name
        with Image.open(src_path) as im:
            ImageOps.exif_transpose(im).convert("RGB").save(dst_img, quality=95, subsampling=0)

        w, h, fx, fy, cx, cy = intrinsics_orig[i]
        cam_id = i + 1
        img_id = i + 1
        colmap_cams.append((cam_id, w, h, fx, fy, cx, cy))
        colmap_imgs.append((img_id, w2c_list[i, :3, :3], w2c_list[i, :3, 3], cam_id, out_name))

        c2w_gl = c2w_mats[i] @ cv_to_gl
        ns_frames.append(
            {
                "file_path": f"images/{out_name}",
                "w": w,
                "h": h,
                "fl_x": fx,
                "fl_y": fy,
                "cx": cx,
                "cy": cy,
                "k1": 0.0,
                "k2": 0.0,
                "p1": 0.0,
                "p2": 0.0,
                "transform_matrix": c2w_gl.tolist(),
            }
        )

    write_colmap_binary(sparse_out, colmap_cams, colmap_imgs, pts_xyz, pts_rgb)
    ply_path = write_ply_xyz_rgb(dataset_dir / "sparse_pc.ply", pts_xyz, pts_rgb)
    transforms_path = dataset_dir / "transforms.json"
    transforms_path.write_text(
        json.dumps(
            {
                "camera_model": "OPENCV",
                "ply_file_path": "sparse_pc.ply",
                "frames": ns_frames,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    warnings: List[str] = []
    if len(image_paths) < 12:
        warnings.append(
            f"Solo hay {len(image_paths)} fotos: el modelo 3DGS funcionará mejor con --pose_opt activado y menos pasos (~6,000-8,000)."
        )

    report = PoseFreeReport(
        engine=engine,
        total_images=len(image_paths),
        registered_images=len(image_paths),
        num_points3d=int(len(pts_xyz)),
        gravity_aligned=gravity_aligned,
        dataset_dir=str(dataset_dir),
        sparse_dir=str(sparse_out),
        transforms_json=str(transforms_path),
        sparse_ply=str(ply_path),
        warnings=warnings,
    )
    (workspace / "sfm_report.json").write_text(
        json.dumps(asdict(report), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def _ensure_repo_on_syspath(repo_url: str, folder_name: str, env_var: str, recursive: bool = False) -> Path:
    """Ubica o clona el repositorio auxiliar (VGGT o DUSt3R) y lo agrega a sys.path."""
    candidates = []
    if os.environ.get(env_var):
        candidates.append(Path(os.environ[env_var]))
    candidates.extend(
        [
            Path("/content") / folder_name,
            Path.home() / ".cache" / "arch3d-studio" / folder_name,
        ]
    )
    repo_dir = None
    for cand in candidates:
        if cand.exists():
            repo_dir = cand
            break
    if repo_dir is None:
        repo_dir = Path.home() / ".cache" / "arch3d-studio" / folder_name
        repo_dir.parent.mkdir(parents=True, exist_ok=True)
        cmd = ["git", "clone", "--depth", "1"]
        if recursive:
            cmd.append("--recursive")
        cmd.extend([repo_url, str(repo_dir)])
        subprocess.run(cmd, check=True)

    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    return repo_dir


def run_vggt_pose_free(
    workspace_dir: str | Path,
    images_dir: Optional[str | Path] = None,
    conf_percentile: float = 35.0,
    max_points: int = 100_000,
    align_gravity: bool = True,
) -> PoseFreeReport:
    """Estima poses de cámara y nube 3D densa con VGGT-1B (CVPR 2025 Best Paper) sin COLMAP."""
    import torch  # type: ignore

    ws = Path(workspace_dir).expanduser().resolve()
    imgs_dir = Path(images_dir).expanduser().resolve() if images_dir else (ws / "images")
    image_paths = sorted(
        p for p in imgs_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if len(image_paths) < 2:
        raise RuntimeError(f"Se necesitan al menos 2 imágenes en {imgs_dir}")

    _ensure_repo_on_syspath("https://github.com/facebookresearch/vggt.git", "vggt", "ARCH3D_VGGT_REPO")

    from vggt.models.vggt import VGGT  # type: ignore
    from vggt.utils.geometry import unproject_depth_map_to_point_map  # type: ignore
    from vggt.utils.load_fn import load_and_preprocess_images_square  # type: ignore
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri  # type: ignore

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = (
        torch.bfloat16
        if (device == "cuda" and torch.cuda.get_device_capability()[0] >= 8)
        else (torch.float16 if device == "cuda" else torch.float32)
    )

    vggt_res = 518
    model = VGGT()
    ckpt_url = "https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt"
    model.load_state_dict(torch.hub.load_state_dict_from_url(ckpt_url, map_location="cpu"))
    model.eval().to(device)

    images_t, original_coords_t = load_and_preprocess_images_square(
        [str(p) for p in image_paths], target_size=vggt_res
    )
    images_t = images_t.to(device)
    original_coords = original_coords_t.cpu().numpy()

    with torch.no_grad():
        if device == "cuda":
            with torch.amp.autocast("cuda", dtype=dtype):
                aggregated_tokens, ps_idx = model.aggregator(images_t[None])
                pose_enc = model.camera_head(aggregated_tokens)[-1]
                extrinsic, intrinsic = pose_encoding_to_extri_intri(pose_enc, images_t.shape[-2:])
                depth_map, depth_conf = model.depth_head(aggregated_tokens, images_t[None], ps_idx)
        else:
            aggregated_tokens, ps_idx = model.aggregator(images_t[None])
            pose_enc = model.camera_head(aggregated_tokens)[-1]
            extrinsic, intrinsic = pose_encoding_to_extri_intri(pose_enc, images_t.shape[-2:])
            depth_map, depth_conf = model.depth_head(aggregated_tokens, images_t[None], ps_idx)

    ext_np = extrinsic.squeeze(0).float().cpu().numpy()      # (N, 3, 4) OpenCV camera-from-world
    int_np = intrinsic.squeeze(0).float().cpu().numpy()      # (N, 3, 3) en 518x518
    depth_np = depth_map.squeeze(0).float().cpu().numpy()    # (N, H, W, 1)
    conf_np = depth_conf.squeeze(0).float().cpu().numpy()    # (N, H, W)
    if conf_np.ndim == 4:
        conf_np = conf_np[..., 0]

    pts_world = unproject_depth_map_to_point_map(depth_np, ext_np, int_np)  # (N, H, W, 3)
    rgb_imgs = (images_t.float().cpu().numpy().transpose(0, 2, 3, 1) * 255.0).clip(0, 255).astype(np.uint8)

    # Enmascarar estrictamente el padding negro del cuadrado + baja confianza
    n_imgs, h_v, w_v, _ = pts_world.shape
    ys, xs = np.mgrid[0:h_v, 0:w_v]
    valid_mask = np.zeros((n_imgs, h_v, w_v), dtype=bool)
    intrinsics_orig = []
    for i in range(n_imgs):
        x1, y1, x2, y2, _ow, _oh = original_coords[i]
        in_photo = (xs >= x1 + 1) & (xs < x2 - 1) & (ys >= y1 + 1) & (ys < y2 - 1)
        valid_mask[i] = in_photo & np.isfinite(pts_world[i]).all(axis=-1)
        intrinsics_orig.append(rescale_vggt_intrinsics(int_np[i], original_coords[i], vggt_size=vggt_res))

    valid_confs = conf_np[valid_mask]
    conf_thr = float(np.percentile(valid_confs, conf_percentile)) if len(valid_confs) > 0 else 0.0
    final_mask = valid_mask & (conf_np >= conf_thr)

    pts_xyz = pts_world[final_mask].astype(np.float32)
    pts_rgb = rgb_imgs[final_mask]

    w2c_4x4 = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], n_imgs, axis=0)
    w2c_4x4[:, :3, :4] = ext_np

    # Liberar memoria GPU antes de pasar a gsplat
    del model, images_t, aggregated_tokens
    if device == "cuda":
        torch.cuda.empty_cache()

    return _export_pose_free_dataset(
        engine="vggt",
        workspace=ws,
        image_paths=image_paths,
        w2c_list=w2c_4x4,
        intrinsics_orig=intrinsics_orig,
        pts_xyz=pts_xyz,
        pts_rgb=pts_rgb,
        align_gravity=align_gravity,
        max_points=max_points,
    )


def run_dust3r_pose_free(
    workspace_dir: str | Path,
    images_dir: Optional[str | Path] = None,
    scene_graph: str = "complete",
    niter: int = 300,
    min_conf_thr: float = 1.5,
    max_points: int = 100_000,
    align_gravity: bool = True,
) -> PoseFreeReport:
    """Estima poses de cámara y nube 3D con DUSt3R (Naver Labs) sin COLMAP."""
    import torch  # type: ignore

    ws = Path(workspace_dir).expanduser().resolve()
    imgs_dir = Path(images_dir).expanduser().resolve() if images_dir else (ws / "images")
    image_paths = sorted(
        p for p in imgs_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if len(image_paths) < 2:
        raise RuntimeError(f"Se necesitan al menos 2 imágenes en {imgs_dir}")

    _ensure_repo_on_syspath(
        "https://github.com/naver/dust3r.git", "dust3r", "ARCH3D_DUST3R_REPO", recursive=True
    )

    from dust3r.cloud_opt import GlobalAlignerMode, global_aligner  # type: ignore
    from dust3r.image_pairs import make_pairs  # type: ignore
    from dust3r.inference import inference  # type: ignore
    from dust3r.model import AsymmetricCroCo3DStereo  # type: ignore
    from dust3r.utils.image import load_images  # type: ignore

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AsymmetricCroCo3DStereo.from_pretrained("naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt").to(device)
    images = load_images([str(p) for p in image_paths], size=512)
    pairs = make_pairs(images, scene_graph=scene_graph, prefilter=None, symmetrize=True)
    output = inference(pairs, model, device, batch_size=1)

    scene = global_aligner(output, device=device, mode=GlobalAlignerMode.PointCloudOptimizer)
    scene.compute_global_alignment(init="mst", niter=niter, schedule="cosine", lr=0.01)
    scene.min_conf_thr = min_conf_thr

    poses_c2w = scene.get_im_poses().detach().cpu().numpy().astype(np.float64)
    focals = scene.get_focals().detach().cpu().numpy()
    pp = scene.get_principal_points().detach().cpu().numpy()
    imgs_norm = scene.imgs
    pts3d_list = [p.detach().cpu().numpy() for p in scene.get_pts3d()]
    masks_list = [m.detach().cpu().numpy() for m in scene.get_masks()]

    intrinsics_orig = []
    for i, src_path in enumerate(image_paths):
        with Image.open(src_path) as im:
            w_orig, h_orig = ImageOps.exif_transpose(im).size
        h_d, w_d = imgs_norm[i].shape[:2]
        sx, sy = w_orig / float(w_d), h_orig / float(h_d)
        f_d = float(np.squeeze(focals[i]))
        intrinsics_orig.append((w_orig, h_orig, f_d * sx, f_d * sy, float(pp[i, 0]) * sx, float(pp[i, 1]) * sy))

    pts_xyz = np.concatenate([p[m] for p, m in zip(pts3d_list, masks_list)], axis=0).astype(np.float32)
    pts_rgb = np.concatenate(
        [np.clip(im[m] * 255.0, 0, 255).astype(np.uint8) for im, m in zip(imgs_norm, masks_list)],
        axis=0,
    )
    w2c_4x4 = np.linalg.inv(poses_c2w)

    del model, scene, output
    if device == "cuda":
        torch.cuda.empty_cache()

    return _export_pose_free_dataset(
        engine="dust3r",
        workspace=ws,
        image_paths=image_paths,
        w2c_list=w2c_4x4,
        intrinsics_orig=intrinsics_orig,
        pts_xyz=pts_xyz,
        pts_rgb=pts_rgb,
        align_gravity=align_gravity,
        max_points=max_points,
    )

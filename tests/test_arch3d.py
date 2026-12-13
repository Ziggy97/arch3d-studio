"""Pruebas automatizadas del pipeline Arch3D Studio (CPU, CLI, PLY/SPLAT y Notebook Colab)."""

from __future__ import annotations

import ast
import json
import zipfile
from pathlib import Path

import numpy as np
from click.testing import CliRunner
from PIL import Image, ImageDraw, ImageFilter

from arch3d.cli import main as cli_main
from arch3d.demo_scene import export_demo_pavilion, generate_pavilion_cloud
from arch3d.ingest import compute_sharpness, ingest_media
from arch3d.optimize import (
    SplatCloud,
    optimize_splat_file,
    prune_and_optimize_splats,
    read_gsplat_ply,
    read_splat_format,
    sigmoid,
    write_gsplat_ply,
    write_splat_format,
)
from arch3d.server import pack_web_tour
from arch3d.sfm import estimate_gravity_alignment

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_sharp_arch_photo(seed: int, size=(800, 600)) -> Image.Image:
    rng = np.random.default_rng(seed)
    img = Image.new("RGB", size, (220, 215, 205))
    draw = ImageDraw.Draw(img)
    # Dibujar líneas arquitectónicas nítidas (columnas, marcos, retícula)
    for x in range(20, size[0], 45):
        c = int(rng.integers(40, 140))
        draw.rectangle([x, 40, x + 16, size[1] - 40], fill=(c, c + 10, c + 20))
    for y in range(60, size[1], 70):
        draw.line([(0, y), (size[0], y)], fill=(35, 35, 40), width=4)
    return img


def test_ingest_blur_and_duplicate_rejection(tmp_path: Path) -> None:
    raw_dir = tmp_path / "fotos"
    raw_dir.mkdir()

    # 18 fotos arquitectónicas nítidas distintas
    for i in range(18):
        img = _make_sharp_arch_photo(seed=100 + i)
        img.save(raw_dir / f"img_{i:02d}.jpg", quality=95)

    # 2 fotos extremadamente borrosas que deben ser descartadas
    blurry = _make_sharp_arch_photo(seed=500).filter(ImageFilter.GaussianBlur(radius=14))
    blurry.save(raw_dir / "img_18_blur.jpg", quality=95)
    blurry.save(raw_dir / "img_19_blur.jpg", quality=95)

    # 1 duplicado exacto consecutivo de img_17
    _make_sharp_arch_photo(seed=117).save(raw_dir / "img_17_dup.jpg", quality=95)

    assert compute_sharpness(_make_sharp_arch_photo(1)) > compute_sharpness(blurry) * 5

    ws = tmp_path / "ws"
    report = ingest_media(raw_dir, ws, max_size=640, min_sharpness_ratio=0.25, dedup_hamming=3)

    assert report.kept_frames == 18
    assert report.dropped_blur == 2
    assert report.dropped_duplicate == 1
    assert max(report.output_resolution) == 640
    assert (ws / "ingest_report.json").exists()
    assert len(list((ws / "images").glob("frame_*.jpg"))) == 18


def test_ingest_zip_archive(tmp_path: Path) -> None:
    zip_path = tmp_path / "captura.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for i in range(6):
            p = tmp_path / f"p_{i}.jpg"
            _make_sharp_arch_photo(seed=200 + i, size=(500, 400)).save(p)
            zf.write(p, arcname=f"escena/p_{i}.jpg")

    ws = tmp_path / "ws_zip"
    report = ingest_media(zip_path, ws, max_size=400, min_sharpness_ratio=0.0, dedup_hamming=0)
    assert report.source_type == "zip"
    assert report.kept_frames == 6
    assert report.output_resolution == (400, 320)


def test_gravity_alignment_upright() -> None:
    # Simular 12 cámaras inclinadas 35 grados alrededor del eje Z
    theta = np.deg2rad(35.0)
    rz = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    c2w = np.stack([rz for _ in range(12)], axis=0)
    pts = np.array([[10.0, 5.0, -3.0], [12.0, 6.0, -1.0], [8.0, 4.0, -5.0]])

    r_align, t_align = estimate_gravity_alignment(c2w, pts)
    aligned_down = r_align @ rz[:, 1]
    np.testing.assert_allclose(aligned_down, np.array([0.0, 1.0, 0.0]), atol=1e-6)

    transformed = (r_align @ pts.T).T + t_align
    np.testing.assert_allclose(np.median(transformed, axis=0), np.zeros(3), atol=1e-6)


def test_demo_pavilion_ply_splat_roundtrip_and_pruning(tmp_path: Path) -> None:
    cloud = generate_pavilion_cloud(seed=7, density=0.15)
    assert cloud.count > 2000

    ply_path = write_gsplat_ply(cloud, tmp_path / "test.ply")
    splat_path = write_splat_format(cloud, tmp_path / "test.splat")

    # .splat (32 bytes/splat) debe ser ~2x+ más compacto que .ply SH0 (68 bytes/splat)
    assert splat_path.stat().st_size < ply_path.stat().st_size * 0.55

    re_ply = read_gsplat_ply(ply_path)
    assert re_ply.count == cloud.count
    np.testing.assert_allclose(re_ply.xyz, cloud.xyz, atol=1e-5)

    re_splat = read_splat_format(splat_path)
    assert re_splat.count == cloud.count
    assert np.all(np.isfinite(re_splat.xyz))

    # Inyectar floaters artificiales (baja opacidad, blob gigante y outlier lejano)
    n_bad = 60
    bad_xyz = np.vstack(
        [
            np.zeros((20, 3), dtype=np.float32),
            np.zeros((20, 3), dtype=np.float32),
            np.full((20, 3), 250.0, dtype=np.float32),  # outliers a 250m
        ]
    )
    bad_fdc = np.zeros((n_bad, 3), dtype=np.float32)
    bad_op = np.concatenate(
        [
            np.full(20, -8.0, dtype=np.float32),  # opacidad ~0.0003
            np.full(20, 3.0, dtype=np.float32),
            np.full(20, 3.0, dtype=np.float32),
        ]
    )
    bad_sc = np.vstack(
        [
            np.full((20, 3), -3.0, dtype=np.float32),
            np.full((20, 3), 4.0, dtype=np.float32),   # blobs gigantes exp(4) = 54m
            np.full((20, 3), -3.0, dtype=np.float32),
        ]
    )
    bad_rot = np.tile(np.array([1, 0, 0, 0], dtype=np.float32), (n_bad, 1))

    noisy = SplatCloud(
        xyz=np.vstack([cloud.xyz, bad_xyz]),
        f_dc=np.vstack([cloud.f_dc, bad_fdc]),
        opacity=np.concatenate([cloud.opacity, bad_op]),
        scale=np.vstack([cloud.scale, bad_sc]),
        rot=np.vstack([cloud.rot, bad_rot]),
    )
    cleaned, stats = prune_and_optimize_splats(noisy, min_opacity=0.03, outlier_std_ratio=3.5)
    assert stats["removed_low_opacity"] >= 20
    assert stats["removed_giant_blobs"] >= 20
    assert stats["removed_outliers"] >= 20
    assert float(np.max(np.abs(cleaned.xyz))) < 50.0
    assert float(np.min(sigmoid(cleaned.opacity))) >= 0.03


def test_pack_web_tour_and_cli_smoke(tmp_path: Path) -> None:
    runner = CliRunner()

    res_guide = runner.invoke(cli_main, ["guide"])
    assert res_guide.exit_code == 0
    assert "GUÍA DE CAPTURA" in res_guide.output

    demo_dir = tmp_path / "demo"
    res_demo = runner.invoke(cli_main, ["demo", "-o", str(demo_dir), "--density", "0.1"])
    assert res_demo.exit_code == 0
    ply_file = demo_dir / "pabellon_demo.ply"
    assert ply_file.exists()

    opt_dir = tmp_path / "opt"
    res_opt = runner.invoke(
        cli_main,
        ["optimize", str(ply_file), "-o", str(opt_dir), "--name", "casa", "--center"],
    )
    assert res_opt.exit_code == 0
    splat_file = opt_dir / "casa.splat"
    assert splat_file.exists()

    tour_dir = tmp_path / "tour"
    res_pack = runner.invoke(
        cli_main,
        ["pack", str(splat_file), "-o", str(tour_dir), "--title", "Casa Test"],
    )
    assert res_pack.exit_code == 0
    html = (tour_dir / "index.html").read_text(encoding="utf-8")
    assert 'const DEFAULT_AUTO_MODEL = "./casa.splat";' in html
    assert "<title>Casa Test — Arch3D Studio</title>" in html
    assert (tour_dir / "casa.splat").exists()
    assert (tour_dir / "abrir_recorrido.py").exists()


def test_colab_notebook_valid_json_and_python_syntax() -> None:
    nb_path = REPO_ROOT / "colab" / "Arch3D_Studio_Colab.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 7

    full_text = ""
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code":
            code = "".join(cell["source"])
            full_text += code + "\n"
            # Verificar que cada celda de Colab sea Python sintácticamente válido
            ast.parse(code, filename=f"colab_cell_{idx}.py")

    assert "VGGT" in full_text
    assert "--pose_opt" in full_text
    assert "DUSt3R" in full_text


def test_vggt_intrinsic_rescaling_landscape_and_portrait() -> None:
    from arch3d.pose_free import rescale_vggt_intrinsics

    # Foto horizontal 1600x1200 -> max_dim=1600, pad top=200 -> y1=200*(518/1600)=64.75
    k_518 = np.array([[420.0, 0.0, 259.0], [0.0, 420.0, 259.0], [0.0, 0.0, 1.0]])
    scale = 518.0 / 1600.0
    orig_coord = np.array([0.0, 200.0 * scale, 518.0, 1400.0 * scale, 1600.0, 1200.0])
    w, h, fx, fy, cx, cy = rescale_vggt_intrinsics(k_518, orig_coord, vggt_size=518)
    assert (w, h) == (1600, 1200)
    assert np.isclose(fx, 420.0 * (1600.0 / 518.0), atol=1e-3)
    assert np.isclose(cx, 800.0, atol=1e-2)
    assert np.isclose(cy, 600.0, atol=1e-2)

    # Foto vertical 1200x1600 -> pad left=200 -> x1=200*(518/1600)=64.75
    orig_port = np.array([200.0 * scale, 0.0, 1400.0 * scale, 518.0, 1200.0, 1600.0])
    w2, h2, fx2, fy2, cx2, cy2 = rescale_vggt_intrinsics(k_518, orig_port, vggt_size=518)
    assert (w2, h2) == (1200, 1600)
    assert np.isclose(cx2, 600.0, atol=1e-2)
    assert np.isclose(cy2, 800.0, atol=1e-2)


def test_pose_free_colmap_binary_and_nerfstudio_export(tmp_path: Path) -> None:
    from arch3d.pose_free import _export_pose_free_dataset, read_colmap_binary_summary

    raw_imgs = []
    for i in range(4):
        p = tmp_path / f"raw_{i}.jpg"
        _make_sharp_arch_photo(seed=300 + i, size=(640, 480)).save(p)
        raw_imgs.append(p)

    # 4 poses sintéticas (OpenCV world-to-camera) desplazadas en círculo
    w2c = np.repeat(np.eye(4, dtype=np.float64)[None], 4, axis=0)
    for i in range(4):
        w2c[i, 0, 3] = float(i - 1.5)
        w2c[i, 2, 3] = 4.0

    intr = [(640, 480, 520.0, 520.0, 320.0, 240.0) for _ in range(4)]
    rng = np.random.default_rng(12)
    pts_xyz = rng.normal(0.0, 1.0, size=(350, 3)).astype(np.float32)
    pts_rgb = rng.integers(0, 255, size=(350, 3), dtype=np.uint8)

    ws = tmp_path / "ws_pf"
    rep = _export_pose_free_dataset(
        engine="vggt",
        workspace=ws,
        image_paths=raw_imgs,
        w2c_list=w2c,
        intrinsics_orig=intr,
        pts_xyz=pts_xyz,
        pts_rgb=pts_rgb,
        align_gravity=True,
        max_points=200,
    )
    assert rep.registered_images == 4
    assert rep.num_points3d == 200
    assert Path(rep.transforms_json).exists()
    assert Path(rep.sparse_ply).exists()

    summary = read_colmap_binary_summary(Path(rep.sparse_dir))
    assert summary["num_cameras"] == 4
    assert summary["num_images"] == 4
    assert summary["num_points3d"] == 200
    assert summary["cameras"][0]["width"] == 640
    assert summary["images"][0]["name"] == "frame_0001.jpg"

    ns = json.loads(Path(rep.transforms_json).read_text(encoding="utf-8"))
    assert len(ns["frames"]) == 4
    assert ns["ply_file_path"] == "sparse_pc.ply"

    # Verificar CLI pose-free --help
    runner = CliRunner()
    res = runner.invoke(cli_main, ["pose-free", "--help"])
    assert res.exit_code == 0
    assert "VGGT" in res.output


"""Ingesta inteligente de fotos y video arquitectónico.

Extrae los fotogramas más nítidos de un video recorrido (usando varianza del
Laplaciano por ventanas temporales para descartar motion blur), normaliza la
orientación EXIF, filtra duplicados perceptuales y redimensiona de forma óptima
para entrenar 3D Gaussian Splatting en GPUs de 12-15 GB VRAM (como Google Colab T4).
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import tempfile
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".mts"}


@dataclass
class FrameStat:
    source: str
    output_name: str
    width: int
    height: int
    sharpness: float
    kept: bool
    reason: str = "ok"


@dataclass
class IngestReport:
    source_type: str
    source_path: str
    output_images_dir: str
    total_candidates: int
    kept_frames: int
    dropped_blur: int
    dropped_duplicate: int
    mean_sharpness: float
    min_sharpness: float
    max_sharpness: float
    output_resolution: Tuple[int, int]
    recommended_matcher: str
    warnings: List[str]
    frames: List[FrameStat]


def compute_sharpness(image: Image.Image) -> float:
    """Calcula nitidez con la varianza del Laplaciano 2D (puro NumPy/Pillow).

    Reduce a una escala fija de máx. 640px para que la métrica sea comparable
    entre fotos de distintas resoluciones y muy rápida en CPU.
    """
    gray = image.convert("L")
    max_side = max(gray.size)
    if max_side > 640:
        scale = 640.0 / max_side
        gray = gray.resize(
            (max(8, int(gray.width * scale)), max(8, int(gray.height * scale))),
            Image.Resampling.BILINEAR,
        )
    arr = np.asarray(gray, dtype=np.float32)
    if arr.shape[0] < 3 or arr.shape[1] < 3:
        return 0.0
    laplacian = (
        -4.0 * arr[1:-1, 1:-1]
        + arr[:-2, 1:-1]
        + arr[2:, 1:-1]
        + arr[1:-1, :-2]
        + arr[1:-1, 2:]
    )
    return float(np.var(laplacian))


def compute_dhash(image: Image.Image, hash_size: int = 8) -> np.ndarray:
    """Calcula un difference-hash perceptual de 64 bits para detectar duplicados."""
    small = image.convert("L").resize(
        (hash_size + 1, hash_size), Image.Resampling.BILINEAR
    )
    arr = np.asarray(small, dtype=np.float32)
    return (arr[:, 1:] > arr[:, :-1]).reshape(-1)


def hamming_distance(h1: np.ndarray, h2: np.ndarray) -> int:
    return int(np.count_nonzero(h1 != h2))


def resize_longest_side(image: Image.Image, max_size: int) -> Image.Image:
    """Redimensiona preservando relación de aspecto si excede max_size."""
    if max_size <= 0:
        return image
    w, h = image.size
    longest = max(w, h)
    if longest <= max_size:
        return image
    scale = max_size / float(longest)
    new_w = max(2, int(round(w * scale)) // 2 * 2)
    new_h = max(2, int(round(h * scale)) // 2 * 2)
    return image.resize((new_w, new_h), Image.Resampling.LANCZOS)


def _probe_video_duration_and_fps(video_path: Path) -> Tuple[float, float]:
    """Obtiene duración (seg) y fps usando ffprobe o fallback a OpenCV."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        cmd = [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=r_frame_rate,duration:format=duration",
            "-of",
            "json",
            str(video_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode == 0 and res.stdout.strip():
            data = json.loads(res.stdout)
            duration = 0.0
            fps = 30.0
            streams = data.get("streams") or []
            if streams:
                s0 = streams[0]
                if s0.get("duration") not in (None, "N/A"):
                    duration = float(s0["duration"])
                rate = s0.get("r_frame_rate", "30/1")
                if "/" in rate:
                    num, den = rate.split("/", 1)
                    if float(den) > 0:
                        fps = float(num) / float(den)
            fmt = data.get("format") or {}
            if duration <= 0.0 and fmt.get("duration") not in (None, "N/A"):
                duration = float(fmt["duration"])
            if duration > 0.0:
                return duration, fps

    try:
        import cv2  # type: ignore

        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
        cap.release()
        if frames > 0 and fps > 0:
            return float(frames / fps), float(fps)
    except ImportError:
        pass

    return 0.0, 30.0


def _extract_raw_video_candidates(
    video_path: Path,
    temp_dir: Path,
    target_frames: int,
    oversample: int = 3,
    max_size: int = 1600,
) -> List[Path]:
    """Extrae fotogramas candidatos del video usando FFmpeg o OpenCV."""
    desired_candidates = max(target_frames * oversample, target_frames + 10)
    duration, src_fps = _probe_video_duration_and_fps(video_path)
    ffmpeg = shutil.which("ffmpeg")

    if ffmpeg:
        if duration > 0.0:
            extract_fps = min(src_fps, max(0.5, desired_candidates / duration))
        else:
            extract_fps = 2.0

        vf_parts = [f"fps={extract_fps:.4f}"]
        if max_size > 0:
            vf_parts.append(
                f"scale='if(gt(iw,ih),min(iw,{max_size}),-2)':'if(gt(iw,ih),-2,min(ih,{max_size}))'"
            )
        out_pattern = str(temp_dir / "cand_%05d.jpg")
        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video_path),
            "-vf",
            ",".join(vf_parts),
            "-qscale:v",
            "2",
            out_pattern,
        ]
        subprocess.run(cmd, check=True)
        candidates = sorted(temp_dir.glob("cand_*.jpg"))
        if candidates:
            return candidates

    # Fallback con OpenCV si FFmpeg no está en PATH
    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Para procesar video se requiere FFmpeg (recomendado) o opencv-python. "
            "Instala FFmpeg o ejecuta: pip install opencv-python-headless"
        ) from exc

    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, total // desired_candidates) if total > 0 else 5
    candidates: List[Path] = []
    idx = 0
    saved = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            saved += 1
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = resize_longest_side(Image.fromarray(rgb), max_size)
            out_file = temp_dir / f"cand_{saved:05d}.jpg"
            img.save(out_file, quality=95, subsampling=0)
            candidates.append(out_file)
        idx += 1
    cap.release()
    return candidates


def _collect_image_files(input_path: Path, temp_extract_dir: Optional[Path]) -> Tuple[str, List[Path]]:
    """Recopila lista ordenada de fotos desde una carpeta o archivo .zip."""
    if input_path.is_file() and input_path.suffix.lower() == ".zip":
        if temp_extract_dir is None:
            raise ValueError("temp_extract_dir es requerido para archivos .zip")
        with zipfile.ZipFile(input_path, "r") as zf:
            zf.extractall(temp_extract_dir)
        files = sorted(
            p
            for p in temp_extract_dir.rglob("*")
            if p.is_file()
            and not p.name.startswith("._")
            and "__MACOSX" not in p.parts
            and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        return "zip", files

    if input_path.is_dir():
        files = sorted(
            p
            for p in input_path.rglob("*")
            if p.is_file()
            and not p.name.startswith(".")
            and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        return "photos", files

    raise ValueError(f"Entrada no soportada: {input_path}")


def _select_sharpest_by_windows(
    candidates: List[Path], target_frames: int
) -> List[Tuple[Path, float]]:
    """Divide la secuencia temporal en N ventanas y elige el frame más nítido de cada una."""
    scored: List[Tuple[Path, float]] = []
    for path in candidates:
        with Image.open(path) as img:
            score = compute_sharpness(img)
        scored.append((path, score))

    if len(scored) <= target_frames:
        return scored

    selected: List[Tuple[Path, float]] = []
    n = len(scored)
    for w_idx in range(target_frames):
        start = int(math.floor(w_idx * n / target_frames))
        end = int(math.floor((w_idx + 1) * n / target_frames))
        end = max(end, start + 1)
        window = scored[start:end]
        best = max(window, key=lambda item: item[1])
        selected.append(best)
    return selected


def ingest_media(
    input_path: str | Path,
    workspace_dir: str | Path,
    target_frames: int = 120,
    max_size: int = 1600,
    min_sharpness_ratio: float = 0.25,
    dedup_hamming: int = 3,
    video_oversample: int = 3,
    jpeg_quality: int = 95,
) -> IngestReport:
    """Ingesta fotos, .zip o video y genera `<workspace_dir>/images/` listo para SfM/3DGS.

    Args:
        input_path: Ruta a carpeta de fotos, archivo `.zip` o video `.mp4/.mov/...`.
        workspace_dir: Carpeta de salida del proyecto.
        target_frames: Número objetivo de fotogramas si la entrada es video.
        max_size: Lado máximo en píxeles (1600 recomendado para Colab T4 15GB VRAM).
        min_sharpness_ratio: Descarta fotos cuya nitidez sea menor a `ratio * mediana`
            (0.0 desactiva el filtro de desenfoque).
        dedup_hamming: Distancia de Hamming dHash mínima entre frames consecutivos
            (0 desactiva la deduplicación).
        video_oversample: Factor de sobremuestreo temporal para escoger el frame más nítido.
        jpeg_quality: Calidad JPEG de salida (95 sin submuestreo cromático).
    """
    src = Path(input_path).expanduser().resolve()
    workspace = Path(workspace_dir).expanduser().resolve()
    images_dir = workspace / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    # Limpia imágenes previas si se re-ejecuta sobre el mismo workspace
    for old_img in images_dir.glob("*"):
        if old_img.is_file():
            old_img.unlink()

    warnings: List[str] = []
    frame_stats: List[FrameStat] = []

    with tempfile.TemporaryDirectory(prefix="arch3d_ingest_") as tmp:
        tmp_path = Path(tmp)
        is_video = src.is_file() and src.suffix.lower() in VIDEO_EXTENSIONS

        if is_video:
            source_type = "video"
            raw_candidates = _extract_raw_video_candidates(
                src,
                tmp_path,
                target_frames=target_frames,
                oversample=video_oversample,
                max_size=max_size,
            )
            if not raw_candidates:
                raise RuntimeError(f"No se pudieron extraer frames del video: {src}")
            window_picks = _select_sharpest_by_windows(raw_candidates, target_frames)
            candidates_with_scores: List[Tuple[Path, float]] = window_picks
            total_candidates = len(raw_candidates)
        else:
            source_type, image_files = _collect_image_files(src, tmp_path / "unzipped")
            if not image_files:
                raise RuntimeError(f"No se encontraron imágenes válidas en: {src}")
            candidates_with_scores = []
            for p in image_files:
                with Image.open(p) as im:
                    im_t = ImageOps.exif_transpose(im)
                    score = compute_sharpness(im_t)
                candidates_with_scores.append((p, score))
            total_candidates = len(image_files)

        all_scores = np.array([s for _, s in candidates_with_scores], dtype=np.float64)
        median_sharpness = float(np.median(all_scores)) if len(all_scores) else 0.0
        blur_threshold = median_sharpness * max(0.0, min_sharpness_ratio)

        kept_count = 0
        dropped_blur = 0
        dropped_duplicate = 0
        prev_hash: Optional[np.ndarray] = None
        kept_scores: List[float] = []
        last_res: Tuple[int, int] = (0, 0)

        for path, score in candidates_with_scores:
            if blur_threshold > 0.0 and score < blur_threshold and len(candidates_with_scores) > 15:
                dropped_blur += 1
                frame_stats.append(
                    FrameStat(
                        source=path.name,
                        output_name="",
                        width=0,
                        height=0,
                        sharpness=round(score, 2),
                        kept=False,
                        reason="blur",
                    )
                )
                continue

            with Image.open(path) as raw_img:
                img = ImageOps.exif_transpose(raw_img).convert("RGB")
                img = resize_longest_side(img, max_size)
                cur_hash = compute_dhash(img)

                if dedup_hamming > 0 and prev_hash is not None:
                    if hamming_distance(prev_hash, cur_hash) < dedup_hamming:
                        dropped_duplicate += 1
                        frame_stats.append(
                            FrameStat(
                                source=path.name,
                                output_name="",
                                width=img.width,
                                height=img.height,
                                sharpness=round(score, 2),
                                kept=False,
                                reason="duplicate",
                            )
                        )
                        continue

                kept_count += 1
                out_name = f"frame_{kept_count:04d}.jpg"
                out_path = images_dir / out_name
                img.save(out_path, format="JPEG", quality=jpeg_quality, subsampling=0)
                prev_hash = cur_hash
                last_res = (img.width, img.height)
                kept_scores.append(score)
                frame_stats.append(
                    FrameStat(
                        source=path.name,
                        output_name=out_name,
                        width=img.width,
                        height=img.height,
                        sharpness=round(score, 2),
                        kept=True,
                        reason="ok",
                    )
                )

    if kept_count < 15:
        warnings.append(
            f"Solo quedaron {kept_count} imágenes útiles. Para espacios arquitectónicos se recomiendan entre 40 y 150 fotos con 70-80% de traslape."
        )
    elif kept_count > 300:
        warnings.append(
            f"Hay {kept_count} imágenes. En Google Colab T4 gratis conviene mantenerlo entre 60 y 180 imágenes para evitar tiempos largos o falta de RAM."
        )

    if dropped_blur > max(5, int(0.25 * max(1, len(candidates_with_scores)))):
        warnings.append(
            f"Se descartaron {dropped_blur} fotos borrosas. Graba caminando más lento y evita giros bruscos de cámara."
        )

    recommended_matcher = (
        "sequential" if (source_type == "video" or kept_count > 160) else "exhaustive"
    )

    report = IngestReport(
        source_type=source_type,
        source_path=str(src),
        output_images_dir=str(images_dir),
        total_candidates=total_candidates,
        kept_frames=kept_count,
        dropped_blur=dropped_blur,
        dropped_duplicate=dropped_duplicate,
        mean_sharpness=round(float(np.mean(kept_scores)), 2) if kept_scores else 0.0,
        min_sharpness=round(float(np.min(kept_scores)), 2) if kept_scores else 0.0,
        max_sharpness=round(float(np.max(kept_scores)), 2) if kept_scores else 0.0,
        output_resolution=last_res,
        recommended_matcher=recommended_matcher,
        warnings=warnings,
        frames=frame_stats,
    )

    report_path = workspace / "ingest_report.json"
    report_path.write_text(
        json.dumps(asdict(report), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report

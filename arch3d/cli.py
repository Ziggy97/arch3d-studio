"""Interfaz de línea de comandos (CLI) de Arch3D Studio."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import click
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from . import __version__
from .capture_guide import CAPTURE_GUIDE_ES
from .demo_scene import export_demo_pavilion
from .ingest import ingest_media
from .optimize import optimize_splat_file
from .pose_free import run_dust3r_pose_free, run_vggt_pose_free
from .server import pack_web_tour, serve_viewer
from .sfm import run_sfm
from .train import PRESETS, detect_best_backend, export_dense_mesh, train_brush, train_gsplat

console = Console()


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(__version__, prog_name="arch3d")
def main() -> None:
    """Arch3D Studio — Genera espacios arquitectónicos 3D fotorrealistas desde fotos o video."""


@main.command("guide")
def cmd_guide() -> None:
    """Muestra la guía rápida de cómo grabar fotos/video arquitectónico para 3DGS."""
    console.print(CAPTURE_GUIDE_ES)


@main.command("demo")
@click.option("-o", "--output", default="./demo_pabellon", help="Carpeta de salida para el pabellón demo.")
@click.option("--density", default=1.0, type=float, help="Factor de densidad de splats (0.5 a 2.0).")
def cmd_demo(output: str, density: float) -> None:
    """Genera un Pabellón Arquitectónico Modernista 3DGS real (.ply y .splat) en CPU."""
    with console.status("[bold cyan]Generando Pabellón Arquitectónico 3D Gaussian Splatting..."):
        res = export_demo_pavilion(output, density=density)

    table = Table(title="Pabellón Demo Generado")
    table.add_column("Propiedad", style="cyan")
    table.add_column("Valor", style="white")
    table.add_row("Splats 3D", f"{res['splats']:,}")
    table.add_row("Archivo .ply", f"{res['ply_path']} ({res['ply_mb']} MB)")
    table.add_row("Archivo .splat (web)", f"{res['splat_path']} ({res['splat_mb']} MB)")
    console.print(table)
    console.print(f"\n[green]Tip:[/green] Ábrelo con: [bold]arch3d view {res['splat_path']}[/bold]")


@main.command("ingest")
@click.argument("input_path", type=click.Path(exists=True))
@click.option("-w", "--workspace", default="./proyecto_3d", help="Carpeta de trabajo del proyecto.")
@click.option("--frames", default=120, type=int, help="Frames objetivo si la entrada es video.")
@click.option("--max-size", default=1600, type=int, help="Resolución máxima del lado largo (px).")
@click.option("--blur-ratio", default=0.25, type=float, help="Umbral anti-blur relativo a la mediana (0 desactiva).")
@click.option("--dedup", default=3, type=int, help="Distancia dHash mínima entre frames consecutivos (0 desactiva).")
def cmd_ingest(
    input_path: str,
    workspace: str,
    frames: int,
    max_size: int,
    blur_ratio: float,
    dedup: int,
) -> None:
    """Extrae y filtra los fotogramas más nítidos de un video, carpeta de fotos o .zip."""
    with console.status("[bold cyan]Analizando nitidez y preparando imágenes arquitectónicas..."):
        report = ingest_media(
            input_path=input_path,
            workspace_dir=workspace,
            target_frames=frames,
            max_size=max_size,
            min_sharpness_ratio=blur_ratio,
            dedup_hamming=dedup,
        )

    table = Table(title="Resumen de Ingesta Arquitectónica")
    table.add_column("Métrica", style="cyan")
    table.add_column("Valor", style="white")
    table.add_row("Fuente", f"{report.source_type} ({report.total_candidates} candidatos)")
    table.add_row("Imágenes útiles guardadas", str(report.kept_frames))
    table.add_row("Descartadas por borrosas", str(report.dropped_blur))
    table.add_row("Descartadas por duplicadas", str(report.dropped_duplicate))
    table.add_row("Resolución de salida", f"{report.output_resolution[0]} x {report.output_resolution[1]} px")
    table.add_row("Nitidez promedio (Laplaciano)", f"{report.mean_sharpness:.1f}")
    table.add_row("Matcher SfM recomendado", report.recommended_matcher)
    table.add_row("Carpeta de imágenes", report.output_images_dir)
    console.print(table)

    for w in report.warnings:
        console.print(f"[yellow]⚠ {w}[/yellow]")


@main.command("sfm")
@click.option("-w", "--workspace", required=True, help="Carpeta de trabajo que contiene `images/`.")
@click.option("--matcher", type=click.Choice(["auto", "sequential", "exhaustive"]), default="auto")
@click.option("--mapper", type=click.Choice(["incremental", "global"]), default="incremental")
@click.option("--camera-model", default="OPENCV", help="Modelo de cámara COLMAP (OPENCV, SIMPLE_RADIAL, PINHOLE).")
@click.option("--multi-camera", is_flag=True, help="Activar si mezclaste fotos de varios celulares/lentes.")
@click.option("--max-features", default=8192, type=int, help="Máximo de puntos SIFT por imagen.")
@click.option("--no-align", is_flag=True, help="Desactivar nivelación automática por gravedad.")
def cmd_sfm(
    workspace: str,
    matcher: str,
    mapper: str,
    camera_model: str,
    multi_camera: bool,
    max_features: int,
    no_align: bool,
) -> None:
    """Calcula poses 3D de cámaras y nube dispersa (Structure-from-Motion con COLMAP/pycolmap)."""
    with console.status("[bold cyan]Resolviendo geometría 3D de cámaras (SfM)..."):
        report = run_sfm(
            workspace_dir=workspace,
            matcher=matcher,
            mapper=mapper,
            camera_model=camera_model,
            single_camera=not multi_camera,
            max_num_features=max_features,
            align_gravity=not no_align,
        )

    table = Table(title="Resumen de Reconstrucción de Cámaras (SfM)")
    table.add_column("Métrica", style="cyan")
    table.add_column("Valor", style="white")
    table.add_row("Motor", f"{report.backend} ({report.mapper} / {report.matcher})")
    table.add_row(
        "Cámaras registradas",
        f"{report.registered_images}/{report.total_images} ({report.registration_ratio * 100:.1f}%)",
    )
    table.add_row("Puntos 3D iniciales", f"{report.num_points3d:,}")
    table.add_row("Error de reproyección", f"{report.mean_reprojection_error:.3f} px")
    table.add_row("Auto-nivelación de suelo", "Sí" if report.gravity_aligned else "No")
    table.add_row("Dataset listo para 3DGS", report.undistorted_dir)
    console.print(table)

    for w in report.warnings:
        console.print(f"[yellow]⚠ {w}[/yellow]")


@main.command("pose-free")
@click.option("-w", "--workspace", required=True, help="Carpeta de trabajo que contiene `images/`.")
@click.option("--engine", type=click.Choice(["vggt", "dust3r"]), default="vggt", help="Motor sin COLMAP (VGGT recomendado para 10-60 fotos dispersas).")
@click.option("--conf-percentile", default=35.0, type=float, help="Percentil de confianza mínima en VGGT (mayor = nube más limpia).")
@click.option("--max-points", default=100_000, type=int, help="Máximo de puntos 3D iniciales para 3DGS.")
@click.option("--scene-graph", default="complete", type=click.Choice(["complete", "swin-5", "oneref"]), help="Grafo de pares para DUSt3R.")
@click.option("--no-align", is_flag=True, help="Desactivar auto-nivelación horizontal por gravedad.")
def cmd_pose_free(
    workspace: str,
    engine: str,
    conf_percentile: float,
    max_points: int,
    scene_graph: str,
    no_align: bool,
) -> None:
    """Estima poses de cámara y nube 3D SIN COLMAP (VGGT / DUSt3R) para fotos dispersas."""
    with console.status(f"[bold cyan]Estimando cámaras y geometría 3D sin COLMAP ({engine.upper()})..."):
        if engine == "dust3r":
            report = run_dust3r_pose_free(
                workspace_dir=workspace,
                scene_graph=scene_graph,
                max_points=max_points,
                align_gravity=not no_align,
            )
        else:
            report = run_vggt_pose_free(
                workspace_dir=workspace,
                conf_percentile=conf_percentile,
                max_points=max_points,
                align_gravity=not no_align,
            )

    table = Table(title=f"Reconstrucción Sin COLMAP ({report.engine.upper()})")
    table.add_column("Métrica", style="cyan")
    table.add_column("Valor", style="white")
    table.add_row("Cámaras estimadas", f"{report.registered_images}/{report.total_images} (100%)")
    table.add_row("Puntos 3D iniciales", f"{report.num_points3d:,}")
    table.add_row("Auto-nivelación de suelo", "Sí" if report.gravity_aligned else "No")
    table.add_row("Dataset COLMAP binario", report.sparse_dir)
    table.add_row("Dataset Nerfstudio", report.transforms_json)
    console.print(table)
    console.print("[green]Tip:[/green] Entrena con [bold]arch3d train -w " + workspace + " --preset sparse_arch[/bold] (activa --pose_opt automáticamente).")


@main.command("train")
@click.option("-w", "--workspace", required=True, help="Carpeta de trabajo con `dataset/` (o ruta directa al dataset).")
@click.option("--backend", type=click.Choice(["auto", "gsplat", "brush"]), default="auto")
@click.option("--preset", type=click.Choice(list(PRESETS.keys())), default="balanced")
@click.option("--steps", default=None, type=int, help="Sobrescribir número de pasos de entrenamiento.")
@click.option("--max-splats", default=None, type=int, help="Límite máximo de splats.")
@click.option("--pose-opt/--no-pose-opt", default=None, help="Refinar poses de cámara durante 3DGS (ideal tras VGGT/DUSt3R).")
@click.option("--also-mesh", is_flag=True, help="Además reconstruir malla 3D densa (.obj/.glb) con MVS+Poisson.")
def cmd_train(
    workspace: str,
    backend: str,
    preset: str,
    steps: Optional[int],
    max_splats: Optional[int],
    pose_opt: Optional[bool],
    also_mesh: bool,
) -> None:
    """Entrena el modelo 3D Gaussian Splatting (gsplat CUDA o Brush sin CUDA)."""
    ws = Path(workspace).expanduser().resolve()
    dataset_dir = ws / "dataset" if (ws / "dataset").exists() else ws
    out_dir = ws / "trained"

    chosen = detect_best_backend() if backend == "auto" else backend
    console.print(
        Panel(
            f"Motor: [bold]{chosen}[/bold] | Preset: [bold]{preset}[/bold] ({PRESETS[preset]['description']})\n"
            f"Dataset: {dataset_dir}",
            title="Entrenamiento 3D Gaussian Splatting",
            border_style="cyan",
        )
    )

    if chosen == "brush":
        report = train_brush(
            dataset_dir=dataset_dir,
            output_dir=out_dir,
            preset=preset,
            max_steps=steps,
            cap_max=max_splats,
        )
    else:
        report = train_gsplat(
            dataset_dir=dataset_dir,
            output_dir=out_dir,
            preset=preset,
            max_steps=steps,
            cap_max=max_splats,
            pose_opt=pose_opt,
        )

    console.print(f"[green]✓ Modelo entrenado guardado en:[/green] {report.ply_path}")

    if also_mesh:
        console.print("[cyan]Generando malla 3D densa texturizada (MVS + Poisson)...[/cyan]")
        mesh_outputs = export_dense_mesh(dataset_dir, ws / "mesh")
        console.print("[green]✓ Malla exportada:[/green]", json.dumps(mesh_outputs, indent=2))


@main.command("optimize")
@click.argument("model_path", type=click.Path(exists=True))
@click.option("-o", "--output-dir", default="./export_web", help="Carpeta de salida.")
@click.option("--name", default="espacio_3d", help="Nombre base de los archivos de salida.")
@click.option("--min-opacity", default=0.03, type=float, help="Opacidad mínima (elimina floaters transparentes).")
@click.option("--max-splats", default=None, type=int, help="Límite máximo de splats para web/móvil.")
@click.option("--center", is_flag=True, help="Centrar el espacio en el origen.")
@click.option("--flip-y-up", is_flag=True, help="Voltear 180° (OpenCV Y-down -> OpenGL Y-up).")
@click.option("--keep-sh", is_flag=True, help="Conservar armónicos esféricos completos en el .ply.")
def cmd_optimize(
    model_path: str,
    output_dir: str,
    name: str,
    min_opacity: float,
    max_splats: Optional[int],
    center: bool,
    flip_y_up: bool,
    keep_sh: bool,
) -> None:
    """Limpia floaters y comprime un `.ply` a `.splat` (~8x más ligero para el navegador)."""
    with console.status("[bold cyan]Limpiando floaters y comprimiendo modelo 3D..."):
        rep = optimize_splat_file(
            input_path=model_path,
            output_dir=output_dir,
            output_name=name,
            min_opacity=min_opacity,
            max_splats=max_splats,
            center_scene=center,
            flip_y_up=flip_y_up,
            keep_sh_rest=keep_sh,
        )

    table = Table(title="Optimización de Modelo 3DGS")
    table.add_column("Métrica", style="cyan")
    table.add_column("Valor", style="white")
    table.add_row("Splats originales", f"{rep.original_splats:,} ({rep.input_size_mb} MB)")
    table.add_row("Splats finales limpios", f"{rep.final_splats:,}")
    table.add_row("Eliminados (baja opacidad)", f"{rep.removed_low_opacity:,}")
    table.add_row("Eliminados (blobs gigantes)", f"{rep.removed_giant_blobs:,}")
    table.add_row("Eliminados (ruido aislado)", f"{rep.removed_outliers:,}")
    table.add_row("Dimensiones aprox. (X,Y,Z)", f"{rep.bbox_extent}")
    if rep.output_ply:
        table.add_row("PLY limpio", f"{rep.output_ply} ({rep.output_ply_mb} MB)")
    if rep.output_splat:
        table.add_row("SPLAT web", f"{rep.output_splat} ({rep.output_splat_mb} MB)")
    console.print(table)


@main.command("view")
@click.argument("model_path", required=False, type=click.Path(exists=True))
@click.option("-p", "--port", default=8080, type=int, help="Puerto HTTP local.")
@click.option("--engine", type=click.Choice(["offline", "spark"]), default="offline", help="Motor de visor.")
@click.option("--no-browser", is_flag=True, help="No abrir el navegador automáticamente.")
def cmd_view(model_path: Optional[str], port: int, engine: str, no_browser: bool) -> None:
    """Lanza el visor arquitectónico 3D interactivo en el navegador."""
    serve_viewer(
        model_path=model_path,
        port=port,
        engine=engine,
        open_browser=not no_browser,
    )


@main.command("pack")
@click.argument("model_path", type=click.Path(exists=True))
@click.option("-o", "--output", default="./recorrido_web", help="Carpeta de salida del recorrido empaquetado.")
@click.option("--title", default="Recorrido Arquitectónico 3D", help="Título del proyecto web.")
def cmd_pack(model_path: str, output: str, title: str) -> None:
    """Empaqueta el modelo + visor en una carpeta lista para compartir o subir a Netlify."""
    res = pack_web_tour(model_path, output, title=title)
    console.print(
        Panel(
            f"[green]✓ Recorrido web empaquetado en:[/green] {res['tour_dir']}\n"
            f"• Visor principal: {res['index_html']}\n"
            f"• Modelo 3D: {res['model_file']}\n"
            f"• Lanzador 1-clic: {res['launcher']}",
            title="Paquete Web Listo",
            border_style="green",
        )
    )


@main.command("pipeline")
@click.argument("input_path", type=click.Path(exists=True))
@click.option("-w", "--workspace", default="./proyecto_arch3d", help="Carpeta de salida del proyecto.")
@click.option("--frames", default=120, type=int, help="Frames a extraer si la entrada es video.")
@click.option("--max-size", default=1600, type=int, help="Resolución máxima de imágenes (px).")
@click.option("--sfm-engine", type=click.Choice(["auto", "colmap", "vggt", "dust3r"]), default="auto", help="Motor de cámaras: auto elige VGGT si <= 50 fotos.")
@click.option("--preset", type=click.Choice(list(PRESETS.keys())), default="balanced")
@click.option("--backend", type=click.Choice(["auto", "gsplat", "brush"]), default="auto")
@click.option("--also-mesh", is_flag=True, help="Generar también malla 3D texturizada (.obj/.glb).")
@click.option("--pack-tour", is_flag=True, default=True, help="Empaquetar carpeta web final.")
def cmd_pipeline(
    input_path: str,
    workspace: str,
    frames: int,
    max_size: int,
    sfm_engine: str,
    preset: str,
    backend: str,
    also_mesh: bool,
    pack_tour: bool,
) -> None:
    """Ejecuta TODO el flujo en un solo comando: Fotos/Video -> SfM/VGGT -> 3DGS -> Web Tour."""
    ws = Path(workspace).expanduser().resolve()
    console.rule("[bold cyan]1/4 — Ingesta y filtro anti-desenfoque[/bold cyan]")
    ing = ingest_media(input_path, ws, target_frames=frames, max_size=max_size)
    console.print(f"✓ {ing.kept_frames} imágenes nítidas listas ({ing.output_resolution[0]}x{ing.output_resolution[1]}).")

    chosen_sfm = sfm_engine
    if chosen_sfm == "auto":
        chosen_sfm = "vggt" if ing.kept_frames <= 50 else "colmap"

    console.rule(f"[bold cyan]2/4 — Reconstrucción de cámaras 3D ({chosen_sfm.upper()})[/bold cyan]")
    used_pose_free = chosen_sfm in ("vggt", "dust3r")
    if chosen_sfm == "vggt":
        pf = run_vggt_pose_free(ws)
        dataset_dir = pf.dataset_dir
        console.print(f"✓ VGGT estimó {pf.registered_images}/{pf.total_images} cámaras ({pf.num_points3d:,} puntos 3D).")
    elif chosen_sfm == "dust3r":
        pf = run_dust3r_pose_free(ws)
        dataset_dir = pf.dataset_dir
        console.print(f"✓ DUSt3R estimó {pf.registered_images}/{pf.total_images} cámaras ({pf.num_points3d:,} puntos 3D).")
    else:
        sfm = run_sfm(ws, matcher=ing.recommended_matcher)
        dataset_dir = sfm.undistorted_dir
        console.print(f"✓ COLMAP alineó {sfm.registered_images}/{sfm.total_images} cámaras ({sfm.num_points3d:,} puntos 3D).")

    console.rule("[bold cyan]3/4 — Entrenamiento 3D Gaussian Splatting[/bold cyan]")
    chosen = detect_best_backend() if backend == "auto" else backend
    eff_preset = "sparse_arch" if (used_pose_free and preset == "balanced") else preset
    if chosen == "brush":
        tr = train_brush(dataset_dir, ws / "trained", preset=eff_preset)
    else:
        tr = train_gsplat(
            dataset_dir,
            ws / "trained",
            preset=eff_preset,
            pose_opt=True if used_pose_free else None,
            test_every=9999 if used_pose_free else None,
        )
    console.print(f"✓ Modelo 3DGS entrenado: {tr.ply_path}")

    if also_mesh:
        console.print("[cyan]Exportando malla densa texturizada...[/cyan]")
        export_dense_mesh(dataset_dir, ws / "mesh")

    console.rule("[bold cyan]4/4 — Limpieza de floaters, compresión web y empaquetado[/bold cyan]")
    opt = optimize_splat_file(
        tr.ply_path,
        ws / "export",
        output_name="espacio_3d",
        center_scene=True,
        flip_y_up=True,
    )
    console.print(f"✓ Optimizado: {opt.final_splats:,} splats ({opt.output_splat_mb} MB .splat)")

    if pack_tour and opt.output_splat:
        tour = pack_web_tour(opt.output_splat, ws / "recorrido_web", title=ws.name)
        console.print(f"\n[bold green]¡LISTO![/bold green] Recorrido web en: {tour['tour_dir']}")
        console.print(f"Ábrelo ahora con: [bold]arch3d view {opt.output_splat}[/bold]")


if __name__ == "__main__":
    main()

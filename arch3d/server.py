"""Servidor local del visor arquitectónico 3D y empaquetador de recorridos web.

Permite:
1. `serve_viewer(...)`: levanta un servidor HTTP local sin dependencias externas
   que sirve el visor interactivo y precarga cualquier archivo `.ply`, `.splat`,
   `.spz`, `.ksplat`, `.glb` o `.obj`.
2. `pack_web_tour(...)`: empaqueta el modelo 3D + visor + lanzador local en una
   carpeta autocontenida lista para compartir o subir gratis a Netlify/GitHub Pages.
"""

from __future__ import annotations

import functools
import http.server
import mimetypes
import shutil
import socketserver
import webbrowser
from pathlib import Path
from typing import Dict, Optional
from urllib.parse import quote


def get_viewer_dir() -> Path:
    """Encuentra la carpeta `viewer/` dentro del repositorio o paquete."""
    candidates = [
        Path(__file__).resolve().parent.parent / "viewer",
        Path.cwd() / "viewer",
    ]
    for c in candidates:
        if (c / "index.html").exists():
            return c
    raise FileNotFoundError(
        "No se encontró `viewer/index.html`. Ejecuta el comando dentro del proyecto arch3d-studio."
    )


class _Arch3DHandler(http.server.SimpleHTTPRequestHandler):
    """Sirve el visor desde `viewer_dir` y el modelo local bajo `/model/`."""

    def __init__(self, *args, viewer_dir: Path, model_path: Optional[Path] = None, **kwargs):
        self._viewer_dir = viewer_dir
        self._model_path = model_path
        super().__init__(*args, directory=str(viewer_dir), **kwargs)

    def end_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "credentialless")
        super().end_headers()

    def translate_path(self, path: str) -> str:
        clean = path.split("?", 1)[0].split("#", 1)[0]
        if self._model_path is not None and clean.startswith("/model/"):
            return str(self._model_path)
        return super().translate_path(path)

    def guess_type(self, path: str) -> str:
        ext = Path(path).suffix.lower()
        if ext in {".ply", ".splat", ".spz", ".ksplat", ".sog"}:
            return "application/octet-stream"
        if ext == ".glb":
            return "model/gltf-binary"
        if ext == ".wasm":
            return "application/wasm"
        return super().guess_type(path)


def serve_viewer(
    model_path: Optional[str | Path] = None,
    port: int = 8080,
    host: str = "127.0.0.1",
    engine: str = "offline",
    open_browser: bool = True,
) -> None:
    """Inicia servidor HTTP local para explorar el espacio arquitectónico 3D."""
    viewer_dir = get_viewer_dir()
    resolved_model = Path(model_path).expanduser().resolve() if model_path else None
    if resolved_model is not None and not resolved_model.exists():
        raise FileNotFoundError(f"No se encontró el modelo 3D: {resolved_model}")

    entry = "spark-viewer.html" if engine == "spark" else "index.html"
    if not (viewer_dir / entry).exists():
        entry = "index.html"

    handler = functools.partial(
        _Arch3DHandler,
        viewer_dir=viewer_dir,
        model_path=resolved_model,
    )

    class _ReusableTCPServer(socketserver.TCPServer):
        allow_reuse_address = True

    with _ReusableTCPServer((host, port), handler) as httpd:
        url = f"http://{host}:{port}/{entry}"
        if resolved_model is not None:
            url += f"?model=/model/{quote(resolved_model.name)}"
        print(f"\n[Arch3D Studio] Visor 3D activo en: {url}")
        if resolved_model:
            print(f"[Arch3D Studio] Modelo precargado: {resolved_model.name}")
        print("Presiona Ctrl+C para detener el servidor.\n")
        if open_browser:
            try:
                webbrowser.open(url)
            except Exception:
                pass
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nServidor detenido.")


def pack_web_tour(
    model_path: str | Path,
    output_dir: str | Path,
    title: str = "Recorrido Arquitectónico 3D",
) -> Dict[str, str]:
    """Empaqueta un recorrido 3D listo para entregar o publicar en la web."""
    src = Path(model_path).expanduser().resolve()
    if not src.exists():
        raise FileNotFoundError(f"No existe el archivo de modelo: {src}")

    viewer_dir = get_viewer_dir()
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    model_dest = out / src.name
    shutil.copy2(src, model_dest)

    # Copiar visor autocontenido e inyectar precarga por defecto
    index_src = viewer_dir / "index.html"
    html = index_src.read_text(encoding="utf-8")
    html = html.replace(
        'const DEFAULT_AUTO_MODEL = "";',
        f'const DEFAULT_AUTO_MODEL = "./{src.name}";',
    )
    html = html.replace(
        "<title>Arch3D Studio — Visor Arquitectónico 3D Gaussian Splatting</title>",
        f"<title>{title} — Arch3D Studio</title>",
    )
    index_dest = out / "index.html"
    index_dest.write_text(html, encoding="utf-8")

    spark_src = viewer_dir / "spark-viewer.html"
    if spark_src.exists():
        spark_html = spark_src.read_text(encoding="utf-8").replace(
            'const DEFAULT_AUTO_MODEL = "";',
            f'const DEFAULT_AUTO_MODEL = "./{src.name}";',
        )
        (out / "spark-viewer.html").write_text(spark_html, encoding="utf-8")

    # Script helper 1-clic para abrir en cualquier PC con Python instalado
    launcher = out / "abrir_recorrido.py"
    launcher.write_text(
        "#!/usr/bin/env python3\n"
        "import http.server, socketserver, webbrowser\n"
        "PORT = 8080\n"
        "class H(http.server.SimpleHTTPRequestHandler):\n"
        "    def end_headers(self):\n"
        "        self.send_header('Access-Control-Allow-Origin', '*')\n"
        "        super().end_headers()\n"
        "with socketserver.TCPServer(('127.0.0.1', PORT), H) as s:\n"
        "    url = f'http://127.0.0.1:{PORT}/index.html'\n"
        "    print('Abriendo recorrido arquitectónico en:', url)\n"
        "    webbrowser.open(url)\n"
        "    s.serve_forever()\n",
        encoding="utf-8",
    )
    launcher.chmod(0o755)

    readme = out / "LEEME.txt"
    readme.write_text(
        f"{title}\n"
        f"{'=' * len(title)}\n\n"
        f"Modelo incluido: {src.name}\n\n"
        "Cómo ver el recorrido 3D en tu computadora:\n"
        "  1. Ejecuta: python3 abrir_recorrido.py\n"
        "     (o sube toda esta carpeta gratis a https://app.netlify.com/drop)\n"
        "  2. Controles:\n"
        "     - Modo Órbita: clic izquierdo rotar, clic derecho mover, rueda zoom\n"
        "     - Modo Caminata (FPS): teclas WASD + ratón + Q/E subir/bajar + Shift correr\n"
        "     - Regla 3D: mide distancias reales tras calibrar un muro o puerta conocida\n",
        encoding="utf-8",
    )

    return {
        "tour_dir": str(out),
        "index_html": str(index_dest),
        "model_file": str(model_dest),
        "launcher": str(launcher),
    }

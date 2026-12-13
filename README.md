# Arch3D Studio

[![Abrir en Google Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ziggy97/arch3d-studio/blob/main/colab/Arch3D_Studio_Colab.ipynb)

**Reconstrucción arquitectónica 3D fotorrealista a partir de fotos o video** usando **3D Gaussian Splatting (3DGS)** y **mallas densas (`.glb` / `.obj`)**, pensado para correr **gratis en Google Colab (GPU T4)** o en tu propia computadora (con o sin GPU NVIDIA) y recorrerse en cualquier navegador.

---

## Qué incluye este proyecto

| Componente | Ruta | Para qué sirve |
|---|---|---|
| **Notebook 1-clic Google Colab (GRATIS)** | `colab/Arch3D_Studio_Colab.ipynb` | Sube tu video `.mp4` o `.zip` de fotos a Colab con GPU T4 gratis y genera `.splat`, `.ply` y opcionalmente malla `.glb`/`.obj`. |
| **Visor Arquitectónico 3D (100% Offline)** | `viewer/index.html` | Motor WebGL2 nativo sin dependencias externas: caminata WASD en 1ª persona, modo Órbita, regla láser 3D + calibración en metros, nivelación de horizonte, lentes 24/35/50 mm, tour guiado y exportación `.splat`. |
| **Visor Avanzado Spark 2.4 + Three.js** | `viewer/spark-viewer.html` | Soporta formatos extra (`.spz`, `.ksplat`, `.sog`, `.ply` comprimido con LoD automático) y mallas `.glb`/`.gltf`. |
| **Paquete Python + CLI (`arch3d`)** | `arch3d/` | Pipeline automatizado completo: extracción de frames sin blur, SfM (`pycolmap` 4.x con auto-nivelación de gravedad), entrenamiento (`gsplat` CUDA / `Brush` sin CUDA / MVS+Poisson), limpieza de floaters, compresión `.splat` y empaquetado web. |

---

## Opción 1 (Recomendada si no tienes GPU potente): Google Colab GRATIS

1. Graba un video lento caminando por el espacio (1–2 min en 1080p/4K) **o usa tus fotos dispersas (10–60 fotos con poco traslape / *wide-baseline*)**.
2. Haz clic aquí para abrir el notebook directo en Colab: [**Abrir Arch3D Studio en Google Colab**](https://colab.research.google.com/github/Ziggy97/arch3d-studio/blob/main/colab/Arch3D_Studio_Colab.ipynb)
3. Ve a **Entorno de ejecución → Cambiar tipo de entorno de ejecución → GPU T4**.
4. En la **Celda 4** el modo `Auto` selecciona **VGGT (Sin COLMAP, CVPR 2025 Best Paper)** automáticamente cuando tienes `<= 50` fotos dispersas (o puedes elegir **DUSt3R** o **COLMAP** manualmente), y la **Celda 5** activa `--pose_opt` para refinar las poses durante el entrenamiento 3DGS.
5. Descarga `espacio_arquitectonico.splat` (~10–25 MB) y arrástralo directamente dentro de `viewer/index.html`.

---

## Opción 2: Programa local en Python (`arch3d`)

### Instalación ligera (CPU — para preparar fotos, limpiar floaters, comprimir y abrir el visor)
```bash
cd arch3d-studio
pip install -e .
```

### Comandos principales
```bash
# 1. Ver guía rápida de cómo fotografiar interiores y fachadas
arch3d guide

# 2. Generar un Pabellón Modernista 3DGS de prueba al instante (CPU)
arch3d demo -o ./demo_pabellon
arch3d view ./demo_pabellon/pabellon_demo.splat

# 3. Extraer frames más nítidos de un video o carpeta de fotos (filtra blur + duplicados)
arch3d ingest ./mi_recorrido.mp4 -w ./mi_casa --frames 120 --max-size 1600

# 4a. Resolver cámaras 3D con COLMAP (video o 60+ fotos con mucho traslape)
arch3d sfm -w ./mi_casa

# 4b. O resolver cámaras SIN COLMAP con VGGT / DUSt3R (10-60 fotos dispersas / wide-baseline!)
arch3d pose-free -w ./mi_casa --engine vggt

# 5. Entrenar 3D Gaussian Splatting (usa --preset sparse_arch tras VGGT/DUSt3R para activar --pose_opt)
arch3d train -w ./mi_casa --preset sparse_arch --backend auto

# 6. Limpiar floaters y comprimir .ply -> .splat (~8x más ligero para web)
arch3d optimize ./mi_casa/trained/model_raw.ply -o ./mi_casa/export --center --flip-y-up

# 7. Empaquetar recorrido web listo para enviar a un cliente o subir a Netlify Drop
arch3d pack ./mi_casa/export/espacio_3d.splat -o ./recorrido_cliente --title "Casa Patio 3D"

# O todo en un solo comando (elige VGGT automáticamente si <= 50 fotos, si no COLMAP):
arch3d pipeline ./mis_26_fotos -w ./mi_casa
```

---

## Consejos clave para arquitectura (interiores y fachadas)

- **Lente fija y sin zoom**: mantén 1x o gran angular 0.5x constante en todo el recorrido.
- **Desplazamiento real (paralaje)**: camina en arcos suaves; nunca gires quieto en un mismo punto como panorámica.
- **Paredes blancas lisas**: coloca referencias temporales (sillas, cuadros, plantas, luz cálida) para que SfM encuentre puntos de anclaje.
- **Control de exposición**: activa `CORREGIR_EXPOSICION` (`--use_bilateral_grid`) al entrenar escenas con ventanas muy luminosas junto a sombras interiores.
- **Medición real en metros**: una vez abierto el modelo en `viewer/index.html`, activa **Medir 3D**, mide un elemento conocido (ej. altura de puerta `2.10 m`), escribe `2.10` en **Calibrar** y todas tus mediciones posteriores quedarán en metros reales.

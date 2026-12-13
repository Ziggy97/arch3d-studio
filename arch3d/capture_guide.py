"""Guía práctica de captura fotográfica arquitectónica para 3D Gaussian Splatting."""

CAPTURE_GUIDE_ES = """
================================================================================
   GUÍA DE CAPTURA ARQUITECTÓNICA PARA 3D GAUSSIAN SPLATTING (ARCH3D STUDIO)
================================================================================

1. QUÉ USAR PARA GRABAR (¡Tu celular basta!)
   • Video 4K o 1080p a 30/60 fps con el lente gran angular (0.5x o 1x) FIJO.
   • O 60 a 150 fotos en modo manual/bloqueo de exposición (AE/AF Lock).
   • DESACTIVA el HDR automático agresivo, filtros nocturnos y zoom variable.

2. CÓMO RECORRER UN INTERIOR (Cuarto, departamento, lobby, galería)
   • Camina LENTO (como si llevaras un vaso lleno de agua).
   • Haz 2 órbitas completas pegado a las paredes mirando hacia el centro:
     - Pasada 1: altura del pecho (~1.3 m), cámara recta.
     - Pasada 2: altura de los ojos (~1.7 m), inclinando un poco hacia piso/techo.
   • Al girar en esquinas, haz un arco amplio — NUNCA gires sobre tu propio eje
     como si tomaras una panorámica (sin desplazamiento lateral no hay paralaje 3D).
   • Asegura 70%–80% de traslape entre fotos consecutivas.

3. CÓMO RECORRER UN EXTERIOR / FACHADA / PATIO
   • Haz 2 a 3 anillos completos alrededor del edificio a distintas alturas/distancias.
   • Mejor luz: día ligeramente nublado o sombra pareja (evita sombras duras que
     se mueven y contraluces directos al sol).
   • Evita personas o autos cruzando frente a la cámara.

4. TRUCOS PRO PARA PAREDES LISAS BLANCAS Y CRISTALES
   • Las paredes 100% blancas sin textura dificultan que COLMAP alinee cámaras.
     Truco: coloca temporalmente cuadros, sillas, plantas o pequeñas notas de
     referencia en paredes muy vacías, o enciende luces cálidas que creen textura.
   • Los espejos y vidrios reflejan al fotógrafo: encuadra en ángulo oblicuo (30°-45°).

5. FLUJO RECOMENDADO SIN GPU PROPIA (100% GRATIS)
   1) Sube tu video `.mp4` o carpeta `.zip` de fotos a Google Drive.
   2) Abre `colab/Arch3D_Studio_Colab.ipynb` en Google Colab con GPU T4 (Gratis).
   3) Ejecuta las celdas (toma ~8-15 min en total).
   4) Descarga `espacio_3d.splat` (~10-20 MB) y ábrelo en `viewer/index.html`
      o corre `arch3d view espacio_3d.splat` en tu computadora.
================================================================================
"""

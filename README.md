# About You — The Unfillable Gap (9:16 120fps GPU Reel)

A GPU-accelerated **1080×1920 (9:16), 120fps** procedural music-video Reel rendered on an **NVIDIA RTX 3050 Laptop GPU (4GB VRAM)** using **ModernGL / OpenGL shaders** and **FFmpeg `h264_nvenc`** hardware encoding.

## Key Features

- **100% GPU Rendering & NVENC Streaming** (`gpu_render.py`): Renders HDR twilight galaxy/nebula sky, multi-depth parallax mist, 220 opening sparkles, 11 diagonal shooting stars, 3D perspective chasm grid, 42 floating wireframe dimensional polyhedra, solid black shadow silhouettes, crimson red string with traveling spark, separable HDR bloom, 35mm film grain, and GPU-blurred Alight Motion–style kinetic typography directly on the RTX 3050, piping raw RGB24 frames straight into `h264_nvenc` (`-preset p5 -rc vbr -cq 19 -pix_fmt yuv420p`) within ~1.2 GB VRAM.
- **Continuous 60s Camera & Red-Light Tracking Shot**: Starts behind the girl's shoulder (`0:00–0:08` drone orbit), pulls smoothly across the dimensional chasm (`0:10–0:44`), and sweeps back behind her shoulder at `0:45` to track the glowing red spark across the gap to the guy silhouette on the opposite cliff (`0:45–0:59`).
- **Multi-Font Alight Motion Lyrics**: Pre-rasterizes variable-weight open-source `.ttf` fonts from `fonts/` (`Playfair Display`, `Cormorant Garamond Italic`, `Montserrat`, `Plus Jakarta Sans`, `Bebas Neue`) with per-line positions, tilts, glows/shadows, and eased `In / In-Between / Out` keyframes.

## Usage

```bash
pip install moderngl numpy scipy pillow
npm install
python gpu_render.py --preview        # Render 9 keyframe PNGs
python gpu_render.py --test-seconds 5 # Benchmark 5s @ 120fps + GPU/CPU telemetry
python gpu_render.py                  # Render all 7,200 frames -> output/about_you_reel.mp4
```

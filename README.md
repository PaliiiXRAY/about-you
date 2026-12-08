# About You — GPU 120 FPS Interstellar Music Edit Renderer

GPU-accelerated 60-second (`1080x1920`, `9:16`, `120 fps` — `7,200` frames) procedural music-video renderer built with **ModernGL** shaders and **FFmpeg NVENC (`h264_nvenc`)** targeting an NVIDIA RTX 3050 4GB Laptop GPU, synced to The 1975 — *About You* (`audio/reel_60s.wav` & `audio/analysis_60s.json`).

## Visual Highlights

- **Interstellar / Gargantua Black-Hole Backdrop**: Full-screen GLSL shader (`bh_prog`) rendering an event horizon shadow, razor-thin photon ring, upper & lower gravitational lensing arches, tilted Doppler-beamed accretion disk, and concentric warped outer light bands behind the chasm.
- **Warped Orbital Star Trails & Stargazing Sky**: Curved time-lapse star-trail arcs (`64` orbital trails), drifting neon/amber dust motes, deep nebula haze, and diagonal shooting stars.
- **Shadow Silhouettes & Red String**: Pure black shadow silhouettes (girl on the left cliff ledge, guy across on the right ledge) linked by a swaying glowing red thread and traveling warm spark across the gap.
- **Uninterrupted Camera Motion**: Smooth continuous drift, pull-back, and arc motion across the entire 60 seconds, culminating in the `0:45–0:59` drone tracking shot from behind the girl's shoulder across the red-light path to the wide two-cliff reveal.
- **Cohesive Alight Motion Typography**: Consistent two-font pairing (`Plus Jakarta Sans` geometric sans + `Cormorant Garamond Italic` accent) with smooth `In / In-Between / Out` eased motion inside safe `9:16` margins.

## Render Command

```powershell
python -u gpu_render.py
```

Outputs `output/about_you_reel.mp4` (`1080x1920`, `120 fps`, `h264_nvenc` `yuv420p`, `48 kHz` AAC stereo). Pass `--preview` to render keyframe PNG stills for rapid layout verification.

# About You — GPU 120 FPS Interstellar Red-String Story Renderer

GPU-accelerated 60-second (`1080x1920`, `9:16`, `120 fps` — `7,200` frames) procedural music-video renderer built with **ModernGL** shaders and **FFmpeg NVENC (`h264_nvenc`)** targeting an NVIDIA RTX 3050 4GB Laptop GPU, synced to The 1975 — *About You* (`audio/reel_60s.wav` & `audio/analysis_60s.json`).

## Narrative & Visual Highlights

- **Continuous Red-String Storyline (`0:43–1:00`)**:
  - `0:00–0:43`: Spoiler-free cosmic exploration anchored around the standing girl silhouette on the left cliff as the red string extends mysteriously toward the cosmos—keeping the opposite side hidden.
  - `0:43–0:44.3`: Starts directly behind her low shoulder, then glides smoothly forward along the glowing red thread (`don't let go`).
  - `0:44.3–0:46.8`: Follows the gravitationally bent red string in a smooth ~180° orbital turn **around** a 3D ray-lensed Gargantua black hole (`bh_prog`), letting the black hole and accretion arches dominate the screen without piercing the event horizon.
  - `0:46.8–0:50.65`: Emerges on the other side with the opposite hill brow concealing the waiting figure until the camera rises over the crest—revealing the stationary boy silhouette right as *“Do you think I have forgotten”* (`50.65s`) hits.
  - `0:51–1:00`: Arcs behind the girl to show both silhouettes connected across the universe before pulling slowly backwards into the cosmic vista.
- **True 3D Ray-Lensed Black Hole (`bh_prog`)**: World-space event horizon shadow (`gl_FragDepth`), razor-fine photon ring, tilted swirling Doppler-beamed accretion disk, and warped upper/lower gravitational lensing arches seamlessly coherent across 360° camera motion.
- **Cohesive Alight Motion Typography**: Consistent two-font pairing (`Plus Jakarta Sans` + `Cormorant Garamond Italic`) with smooth `In / In-Between / Out` eased motion inside safe `9:16` margins.

## Render Command

```powershell
python -u gpu_render.py
```

Outputs `output/about_you_reel.mp4` (`1080x1920`, `120 fps`, `h264_nvenc` `yuv420p`, `48 kHz` AAC stereo). Pass `--preview` to render keyframe PNG stills for rapid storyboard inspection.

# About You — The Unfillable Gap (9:16 Reel)

A procedural **1080×1920 (9:16), 60fps** Three.js / WebGL music-video Reel featuring solid black shadow silhouettes separated by a wide, quiet twilight gap, synced to beat-matched audio and timed lower-third lyric captions.

## Project Structure

- `renderer/index.html` & `renderer/scene.js` — Three.js / WebGL twilight gradient shader, volumetric mist ribbons, solid black shadow silhouettes (seated girl on left cliff, standing guy on right cliff), 60-second camera pull-back choreography, filmic bloom/halation/grain post-processing, and vocal-synced lower-third lyric captions.
- `audio/build_reel_60s.py` — Creates a beat-matched 60.0s WAV cut (`audio/reel_60s.wav`) and 60fps DSP envelope/vocal-profile JSON (`audio/analysis_60s.json`).
- `audio/synth_track.py` — Standalone procedural dreamy shoegaze synthesizer & DSP analyzer (`audio/track.wav`, `audio/analysis.json`).
- `render_video.py` — Deterministic Playwright + headless Chromium frame stepper piping frames into `ffmpeg-static` to produce `output/about_you_reel.mp4`.
- `output/about_you_reel.mp4` — Final 1080×1920 @ 60fps H.264/AAC Reel (`60.00s`).

## Re-rendering Locally

```bash
npm install
python render_video.py --preview   # Render 6 keyframe PNGs
python render_video.py             # Render all 3,600 frames and mux MP4
```

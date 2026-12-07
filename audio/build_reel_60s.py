"""
Create a seamless, beat-matched 60.0s edit (reel_60s.wav) from the user's
uploaded audio track (uploaded_full.wav) and compute 60fps DSP envelopes
plus vocal-band energy markers for exact lyric & visual alignment.

Segment 1 (0:00.00 - 0:20.19): track 43.90s -> 64.09s (Verse 1 opening)
  -> 180ms equal-power crossfade centered on downbeats 64.09s <-> 183.75s
Segment 2 (0:20.19 - 1:00.00): track 183.75s -> 223.56s (Bridge -> Final Refrain)
"""

import json
import os
import wave
import numpy as np
from scipy import signal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUDIO_DIR = os.path.join(ROOT, "audio")
SRC_WAV = os.path.join(AUDIO_DIR, "uploaded_full.wav")
OUT_WAV = os.path.join(AUDIO_DIR, "reel_60s.wav")
OUT_JSON = os.path.join(AUDIO_DIR, "analysis_60s.json")

SR = 48000
DURATION = 60.0
FPS = 60
N_FRAMES = int(DURATION * FPS)  # 3600


def butter_lowpass(x: np.ndarray, cutoff: float, order: int = 2) -> np.ndarray:
    sos = signal.butter(order, np.clip(cutoff / (0.5 * SR), 1e-4, 0.99), btype="low", output="sos")
    return signal.sosfilt(sos, x, axis=0)


def butter_highpass(x: np.ndarray, cutoff: float, order: int = 2) -> np.ndarray:
    sos = signal.butter(order, np.clip(cutoff / (0.5 * SR), 1e-4, 0.99), btype="high", output="sos")
    return signal.sosfilt(sos, x, axis=0)


def butter_bandpass(x: np.ndarray, lo: float, hi: float, order: int = 2) -> np.ndarray:
    sos = signal.butter(
        order,
        [np.clip(lo / (0.5 * SR), 1e-4, 0.98), np.clip(hi / (0.5 * SR), 2e-4, 0.99)],
        btype="band",
        output="sos",
    )
    return signal.sosfilt(sos, x, axis=0)


def main():
    with wave.open(SRC_WAV, "rb") as wf:
        assert wf.getframerate() == SR
        assert wf.getnchannels() == 2
        raw = wf.readframes(wf.getnframes())
    src = np.frombuffer(raw, dtype="<i2").reshape(-1, 2).astype(np.float64) / 32768.0

    # Segment 1: 43.90s -> 64.09s (+ 0.09s tail for crossfade)
    xfade_s = 0.18
    xfade_n = int(xfade_s * SR)
    half_x = xfade_n // 2

    s1_start = int(43.90 * SR)
    s1_cut = int(64.09 * SR)
    seg1 = src[s1_start : s1_cut + half_x].copy()

    # Segment 2: 183.75s (- 0.09s lead-in for crossfade) -> enough to reach 60.0s total
    target_total = int(DURATION * SR)
    s2_cut = int(183.75 * SR)
    s2_start = s2_cut - half_x
    needed_seg2 = target_total - (len(seg1) - xfade_n)
    seg2 = src[s2_start : s2_start + needed_seg2].copy()

    # Equal-power crossfade over xfade_n samples
    theta = np.linspace(0.0, 0.5 * np.pi, xfade_n)[:, None]
    fade_out_x = np.cos(theta)
    fade_in_x = np.sin(theta)

    out = np.zeros((target_total, 2), dtype=np.float64)
    pre_len = len(seg1) - xfade_n
    out[:pre_len] = seg1[:pre_len]
    out[pre_len : pre_len + xfade_n] = seg1[pre_len:] * fade_out_x + seg2[:xfade_n] * fade_in_x
    out[pre_len + xfade_n :] = seg2[xfade_n:]

    # Smooth intro fade-in (0.35s) and outro fade-out (2.0s)
    fi_n = int(0.35 * SR)
    out[:fi_n] *= np.linspace(0.0, 1.0, fi_n)[:, None] ** 1.4
    fo_n = int(2.0 * SR)
    out[-fo_n:] *= np.linspace(1.0, 0.0, fo_n)[:, None] ** 1.6

    # Save 60s WAV
    pcm = np.clip(out * 32767.0, -32768.0, 32767.0).astype("<i2")
    with wave.open(OUT_WAV, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())

    # DSP Analysis for 3600 frames
    mono = 0.5 * (out[:, 0] + out[:, 1])
    sub_band = butter_lowpass(mono, 130.0)
    mid_band = butter_bandpass(mono, 250.0, 3200.0)
    high_band = butter_highpass(mono, 3500.0)

    hop = SR // FPS  # 800 samples/frame
    frames = []
    for f in range(N_FRAMES):
        a = f * hop
        b = min(target_total, a + hop)
        rms = float(np.sqrt(np.mean(mono[a:b] ** 2) + 1e-12))
        sub = float(np.sqrt(np.mean(sub_band[a:b] ** 2) + 1e-12))
        mid = float(np.sqrt(np.mean(mid_band[a:b] ** 2) + 1e-12))
        high = float(np.sqrt(np.mean(high_band[a:b] ** 2) + 1e-12))
        frames.append({"t": round(f / FPS, 4), "rms": rms, "sub": sub, "mid": mid, "high": high})

    for k in ["rms", "sub", "mid", "high"]:
        mx = max(d[k] for d in frames) + 1e-9
        for d in frames:
            d[f"{k}_norm"] = round(d[k] / mx, 4)
            d[k] = round(d[k], 5)

    # Detect low-end kick peaks across the 60s track for subtle breathing modulation
    low_env = np.array([d["sub_norm"] for d in frames])
    kicks, _ = signal.find_peaks(np.maximum(0, np.diff(low_env, prepend=low_env[0])), height=0.12, distance=24)
    kick_times = [round(float(k / FPS), 3) for k in kicks]

    analysis = {
        "duration_s": DURATION,
        "sample_rate": SR,
        "fps": FPS,
        "n_frames": N_FRAMES,
        "splice_time_s": round(pre_len / SR, 3),
        "kick_times": kick_times,
        "frames": frames,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(analysis, f)

    print(f"Saved {OUT_WAV} (60.00s, splice at {analysis['splice_time_s']}s)")
    print(f"Saved {OUT_JSON} ({N_FRAMES} frames, {len(kick_times)} kick peaks)")

    # Print vocal band energy every 0.5s so we verify exact lyric phrasing!
    print("\n--- 60s Vocal Band Profile ---")
    for t_s in np.arange(0.0, 60.0, 0.5):
        a = int(t_s * SR)
        b = int((t_s + 0.5) * SR)
        v = float(np.sqrt(np.mean(mid_band[a:b] ** 2)))
        print(f"{t_s:5.1f}s  {v:.4f}  {'#' * int(v * 140)}")


if __name__ == "__main__":
    main()

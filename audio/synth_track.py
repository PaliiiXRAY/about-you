"""
Synthesize a 18.0s dreamy shoegaze track ("About You" inspired mood, ~87.27 BPM)
with soft atmospheric intro pads (0-5.5s), rising tension (5.5-11.0s),
and a massive reverb-washed drum/bass/wall-of-sound drop at 11.000s.

Also analyzes the rendered WAV for exact RMS envelopes, frequency-band energy,
and beat/snare/drop transient timestamps, saving audio/analysis.json.
"""

import json
import os
import wave
import numpy as np
from scipy import signal

SR = 48000
DURATION = 18.0
N_SAMPLES = int(SR * DURATION)

BEAT = 0.6875  # 87.2727 BPM -> 4 beats = 2.75s, 4 bars = 11.000s
BAR = BEAT * 4.0  # 2.75s


def midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def soft_clip(x: np.ndarray, drive: float = 1.0) -> np.ndarray:
    return np.tanh(x * drive) / np.tanh(drive) if drive > 0 else x


def butter_lowpass(x: np.ndarray, cutoff: float, order: int = 2) -> np.ndarray:
    nyq = 0.5 * SR
    norm = np.clip(cutoff / nyq, 1e-4, 0.99)
    sos = signal.butter(order, norm, btype="low", output="sos")
    return signal.sosfilt(sos, x, axis=0)


def butter_highpass(x: np.ndarray, cutoff: float, order: int = 2) -> np.ndarray:
    nyq = 0.5 * SR
    norm = np.clip(cutoff / nyq, 1e-4, 0.99)
    sos = signal.butter(order, norm, btype="high", output="sos")
    return signal.sosfilt(sos, x, axis=0)


def butter_bandpass(x: np.ndarray, low: float, high: float, order: int = 2) -> np.ndarray:
    nyq = 0.5 * SR
    lo = np.clip(low / nyq, 1e-4, 0.98)
    hi = np.clip(high / nyq, lo + 1e-4, 0.99)
    sos = signal.butter(order, [lo, hi], btype="band", output="sos")
    return signal.sosfilt(sos, x, axis=0)


def stereo_chorus(stereo: np.ndarray, rate: float = 0.38, depth_ms: float = 5.5, mix: float = 0.45) -> np.ndarray:
    """Smooth stereo BBD-style chorus using modulated fractional delay."""
    n = stereo.shape[0]
    t = np.arange(n, dtype=np.float64) / SR
    base_delay = 0.012 * SR
    depth_samp = (depth_ms * 0.001) * SR

    idx = np.arange(n, dtype=np.float64)
    d_l = base_delay + depth_samp * np.sin(2.0 * np.pi * rate * t)
    d_r = base_delay + depth_samp * np.sin(2.0 * np.pi * rate * t + np.pi * 0.65)

    pos_l = np.clip(idx - d_l, 0, n - 1.001)
    pos_r = np.clip(idx - d_r, 0, n - 1.001)

    i_l = np.floor(pos_l).astype(np.int64)
    f_l = pos_l - i_l
    wet_l = stereo[i_l, 0] * (1.0 - f_l) + stereo[i_l + 1, 0] * f_l

    i_r = np.floor(pos_r).astype(np.int64)
    f_r = pos_r - i_r
    wet_r = stereo[i_r, 1] * (1.0 - f_r) + stereo[i_r + 1, 1] * f_r

    out = np.empty_like(stereo)
    out[:, 0] = stereo[:, 0] * (1.0 - mix) + wet_l * mix
    out[:, 1] = stereo[:, 1] * (1.0 - mix) + wet_r * mix
    return out


def convolve_hall_reverb(
    stereo: np.ndarray,
    rt60: float = 3.2,
    predelay_ms: float = 28.0,
    damp_hz: float = 4200.0,
    wet: float = 0.45,
) -> np.ndarray:
    """Rich algorithmic stereo hall impulse response via FFT convolution."""
    ir_len = int(SR * min(rt60 * 1.35, 5.0))
    rng = np.random.default_rng(42)
    t = np.arange(ir_len, dtype=np.float64) / SR

    # Exponential decay scaled so -60 dB occurs at rt60
    decay = np.exp(-6.907755 * t / rt60)
    # Build early reflections + dense late tail
    ir_l = rng.standard_normal(ir_len) * decay
    ir_r = rng.standard_normal(ir_len) * decay

    # Smooth onset ramp (first 15 ms) so reverb blooms instead of clicking
    ramp = min(int(0.015 * SR), ir_len)
    ir_l[:ramp] *= np.linspace(0.0, 1.0, ramp)
    ir_r[:ramp] *= np.linspace(0.0, 1.0, ramp)

    # Subtle early reflections
    for delay_ms, amp_l, amp_r in [
        (11.0, 0.55, 0.35),
        (19.5, 0.30, 0.52),
        (31.0, 0.40, 0.25),
        (47.0, 0.22, 0.38),
    ]:
        idx = int(delay_ms * 0.001 * SR)
        if idx < ir_len:
            ir_l[idx] += amp_l
            ir_r[idx] += amp_r

    # Damping low-pass for dark shoegaze wash
    ir_l = butter_lowpass(ir_l, damp_hz, order=2)
    ir_r = butter_lowpass(ir_r, damp_hz, order=2)
    ir_l = butter_highpass(ir_l, 90.0, order=1)
    ir_r = butter_highpass(ir_r, 90.0, order=1)

    # Normalize IR energy
    norm = np.sqrt(np.sum(ir_l ** 2) + 1e-12)
    ir_l /= norm
    ir_r /= norm

    wet_l = signal.fftconvolve(stereo[:, 0], ir_l, mode="full")[: stereo.shape[0]]
    wet_r = signal.fftconvolve(stereo[:, 1], ir_r, mode="full")[: stereo.shape[0]]

    predelay_samp = int(predelay_ms * 0.001 * SR)
    if predelay_samp > 0:
        wet_l = np.concatenate([np.zeros(predelay_samp), wet_l[:-predelay_samp]])
        wet_r = np.concatenate([np.zeros(predelay_samp), wet_r[:-predelay_samp]])

    out = np.empty_like(stereo)
    out[:, 0] = stereo[:, 0] * (1.0 - wet * 0.5) + wet_l * wet
    out[:, 1] = stereo[:, 1] * (1.0 - wet * 0.5) + wet_r * wet
    return out


def synth_supersaw_note(
    freq: float,
    start_s: float,
    dur_s: float,
    attack_s: float = 0.25,
    release_s: float = 0.85,
    detune_cents: float = 14.0,
    n_voices: int = 7,
    rng: np.random.Generator = None,
) -> np.ndarray:
    """Stereo warm detuned saw/triangle pad voice."""
    if rng is None:
        rng = np.random.default_rng(1)
    i0 = max(0, int(start_s * SR))
    total_dur = dur_s + release_s
    n = int(total_dur * SR)
    if i0 >= N_SAMPLES:
        return np.zeros((N_SAMPLES, 2))
    n = min(n, N_SAMPLES - i0)

    t = np.arange(n, dtype=np.float64) / SR
    env = np.ones(n, dtype=np.float64)
    att_n = max(1, int(attack_s * SR))
    rel_n = max(1, int(release_s * SR))
    hold_n = int(dur_s * SR)

    if att_n < n:
        env[:att_n] = 0.5 - 0.5 * np.cos(np.pi * np.arange(att_n) / att_n)
    if hold_n < n:
        rel_len = min(rel_n, n - hold_n)
        env[hold_n : hold_n + rel_len] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(rel_len) / rel_len)
        if hold_n + rel_len < n:
            env[hold_n + rel_len :] = 0.0

    # Gentle LFO pitch drift (tape warble)
    drift = 1.0 + 0.0018 * np.sin(2.0 * np.pi * 0.42 * t + rng.uniform(0, 6.28))

    out = np.zeros((n, 2), dtype=np.float64)
    offsets = np.linspace(-detune_cents, detune_cents, n_voices)
    pans = np.linspace(-0.75, 0.75, n_voices)

    for v in range(n_voices):
        f = freq * (2.0 ** (offsets[v] / 1200.0)) * drift
        phase = np.cumsum(f / SR) + rng.uniform(0, 1.0)
        # Softened saw via harmonic blend (anti-aliased additive up to 10 harmonics)
        wave_v = np.zeros(n, dtype=np.float64)
        for h in range(1, 10):
            if freq * h < SR * 0.42:
                wave_v += ((-1.0) ** (h + 1)) * np.sin(2.0 * np.pi * h * phase) / (h ** 1.08)
        pan_l = np.cos((pans[v] + 1.0) * np.pi * 0.25)
        pan_r = np.sin((pans[v] + 1.0) * np.pi * 0.25)
        out[:, 0] += wave_v * pan_l
        out[:, 1] += wave_v * pan_r

    out /= np.sqrt(n_voices)
    out[:, 0] *= env
    out[:, 1] *= env

    buf = np.zeros((N_SAMPLES, 2), dtype=np.float64)
    buf[i0 : i0 + n] = out
    return buf


def synth_kick(t_hit: float, punch: float = 1.0, sub_tail: float = 0.42) -> np.ndarray:
    i0 = int(t_hit * SR)
    n = min(int(sub_tail * SR), N_SAMPLES - i0)
    if n <= 0 or i0 < 0:
        return np.zeros((N_SAMPLES, 2))
    t = np.arange(n, dtype=np.float64) / SR
    # Pitch envelope 145 Hz -> 46 Hz
    f = 46.0 + 102.0 * np.exp(-t / 0.028)
    phase = 2.0 * np.pi * np.cumsum(f / SR)
    body = np.sin(phase) * np.exp(-t / 0.16)
    click = np.sin(2.0 * np.pi * 1900.0 * t) * np.exp(-t / 0.004) * 0.28
    k = soft_clip((body + click) * punch, drive=1.45) * 0.9
    buf = np.zeros((N_SAMPLES, 2), dtype=np.float64)
    buf[i0 : i0 + n, 0] = k
    buf[i0 : i0 + n, 1] = k
    return buf


def synth_snare(t_hit: float, amp: float = 1.0, seed: int = 10) -> np.ndarray:
    i0 = int(t_hit * SR)
    n = min(int(0.45 * SR), N_SAMPLES - i0)
    if n <= 0 or i0 < 0:
        return np.zeros((N_SAMPLES, 2))
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64) / SR
    # Drum shell resonance (~185 Hz dropping to 130 Hz)
    f = 132.0 + 75.0 * np.exp(-t / 0.022)
    shell = np.sin(2.0 * np.pi * np.cumsum(f / SR)) * np.exp(-t / 0.085) * 0.55
    # Snare wires (filtered stereo noise burst)
    noise_l = rng.standard_normal(n)
    noise_r = rng.standard_normal(n)
    wires_l = butter_bandpass(noise_l, 750.0, 8800.0, order=2) * np.exp(-t / 0.125) * 0.85
    wires_r = butter_bandpass(noise_r, 750.0, 8800.0, order=2) * np.exp(-t / 0.125) * 0.85
    snap = np.sin(2.0 * np.pi * 340.0 * t) * np.exp(-t / 0.015) * 0.25

    buf = np.zeros((N_SAMPLES, 2), dtype=np.float64)
    buf[i0 : i0 + n, 0] = soft_clip((shell + wires_l + snap) * amp, 1.35)
    buf[i0 : i0 + n, 1] = soft_clip((shell + wires_r + snap) * amp, 1.35)
    return buf


def synth_crash(t_hit: float, amp: float = 0.65, seed: int = 77) -> np.ndarray:
    i0 = int(t_hit * SR)
    n = min(int(3.2 * SR), N_SAMPLES - i0)
    if n <= 0 or i0 < 0:
        return np.zeros((N_SAMPLES, 2))
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64) / SR
    noise_l = rng.standard_normal(n)
    noise_r = rng.standard_normal(n)
    # Metallic shimmer partials + highpass noise
    metal = (
        np.sin(2.0 * np.pi * 3140.0 * t) * 0.12
        + np.sin(2.0 * np.pi * 4670.0 * t) * 0.10
        + np.sin(2.0 * np.pi * 6290.0 * t) * 0.09
    ) * np.exp(-t / 0.65)
    shimmer_l = butter_highpass(noise_l, 4200.0, order=2) * np.exp(-t / 1.15)
    shimmer_r = butter_highpass(noise_r, 4200.0, order=2) * np.exp(-t / 1.15)
    att = np.minimum(1.0, t / 0.008)
    buf = np.zeros((N_SAMPLES, 2), dtype=np.float64)
    buf[i0 : i0 + n, 0] = (shimmer_l + metal) * att * amp
    buf[i0 : i0 + n, 1] = (shimmer_r + metal) * att * amp
    return buf


def synth_hat(t_hit: float, amp: float = 0.22, open_dur: float = 0.09, seed: int = 99) -> np.ndarray:
    i0 = int(t_hit * SR)
    n = min(int(open_dur * 3.5 * SR), N_SAMPLES - i0)
    if n <= 0 or i0 < 0:
        return np.zeros((N_SAMPLES, 2))
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64) / SR
    nl = butter_highpass(rng.standard_normal(n), 6800.0, order=2) * np.exp(-t / open_dur)
    nr = butter_highpass(rng.standard_normal(n), 6800.0, order=2) * np.exp(-t / open_dur)
    buf = np.zeros((N_SAMPLES, 2), dtype=np.float64)
    buf[i0 : i0 + n, 0] = nl * amp
    buf[i0 : i0 + n, 1] = nr * amp
    return buf


def synth_bass_note(freq: float, start_s: float, dur_s: float, amp: float = 0.55) -> np.ndarray:
    i0 = max(0, int(start_s * SR))
    rel = 0.14
    n = min(int((dur_s + rel) * SR), N_SAMPLES - i0)
    if n <= 0:
        return np.zeros((N_SAMPLES, 2))
    t = np.arange(n, dtype=np.float64) / SR
    env = np.minimum(1.0, t / 0.012) * np.exp(-np.maximum(0.0, t - dur_s) / 0.05)
    # Warm P-bass / analog sub blend
    w = (
        np.sin(2.0 * np.pi * freq * t) * 0.72
        + np.sin(2.0 * np.pi * 2.0 * freq * t) * 0.32 * np.exp(-t / 0.55)
        + np.sin(2.0 * np.pi * 3.0 * freq * t) * 0.12 * np.exp(-t / 0.25)
    )
    w = soft_clip(w, 1.5) * env * amp
    buf = np.zeros((N_SAMPLES, 2), dtype=np.float64)
    buf[i0 : i0 + n, 0] = w
    buf[i0 : i0 + n, 1] = w
    return buf


def build_track() -> tuple[np.ndarray, dict]:
    rng = np.random.default_rng(2026)
    t_all = np.arange(N_SAMPLES, dtype=np.float64) / SR

    # Chord progression in D major (dreamy, nostalgic 1975/shoegaze voicing)
    # Dmaj9: D3, A3, E4, F#4, C#5
    # Aadd9/C#: C#3, A3, E4, B4
    # Bm9: B2, F#3, C#4, D4, A4
    # Gmaj9: G2, D3, A3, B3, F#4
    chords = [
        # (start_s, dur_s, midi_notes, bass_midi)
        (0.000, 2.750, [50, 57, 64, 66, 73], 38),       # Bar 1: Dmaj9
        (2.750, 2.750, [49, 57, 64, 71], 37),           # Bar 2: Aadd9/C#
        (5.500, 2.750, [47, 54, 61, 62, 69], 35),       # Bar 3: Bm9 (pull-back begins!)
        (8.250, 2.750, [43, 50, 57, 59, 66], 31),       # Bar 4: Gmaj9 (rising tension!)
        (11.000, 2.750, [50, 57, 62, 66, 69, 73], 38),  # Bar 5: Dmaj9 (THE DROP!)
        (13.750, 2.750, [49, 57, 61, 64, 71], 37),      # Bar 6: Aadd9/C#
        (16.500, 1.500, [47, 54, 61, 62, 69], 35),      # Outro tail: Bm9 fade
    ]

    # 1. Lush Pad Bus (always present, filter opens dramatically across 5.5-11.0s)
    pad_bus = np.zeros((N_SAMPLES, 2), dtype=np.float64)
    for start_s, dur_s, notes, _ in chords:
        for m in notes:
            pad_bus += synth_supersaw_note(
                midi_to_hz(m),
                start_s,
                dur_s,
                attack_s=0.45 if start_s < 11.0 else 0.08,
                release_s=0.95,
                detune_cents=16.0,
                n_voices=7,
                rng=rng,
            ) * 0.14

    # Time-varying low-pass sweep on the pad (warm/intimate -> bright/wide)
    pad_warm = butter_lowpass(pad_bus, 950.0, order=2)
    pad_bright = butter_lowpass(pad_bus, 5800.0, order=2)
    # Blend factor: 0.12 in intro -> rises 5.5-11.0s -> 1.0 at drop
    open_curve = np.clip((t_all - 5.2) / 5.8, 0.0, 1.0) ** 1.4
    open_curve[t_all >= 11.0] = 1.0
    pad_bus = pad_warm * (1.0 - open_curve[:, None]) + pad_bright * open_curve[:, None]
    pad_bus = stereo_chorus(pad_bus, rate=0.35, depth_ms=6.0, mix=0.55)

    # 2. Wall-of-Sound Shoegaze Glide Guitar / Fuzz Chords (enters subtly 7.5-11s, explodes at 11.0s)
    wall_bus = np.zeros((N_SAMPLES, 2), dtype=np.float64)
    for start_s, dur_s, notes, _ in chords[2:]:
        # Power fifths + octave + major7 shimmer
        for m in notes[:4]:
            wall_bus += synth_supersaw_note(
                midi_to_hz(m + 12),
                start_s,
                dur_s,
                attack_s=0.05 if start_s >= 11.0 else 0.35,
                release_s=0.7,
                detune_cents=24.0,
                n_voices=9,
                rng=rng,
            ) * 0.11
    wall_bus = soft_clip(wall_bus, drive=2.6)
    wall_bus = butter_bandpass(wall_bus, 260.0, 6200.0, order=2)
    wall_env = np.where(t_all < 7.0, 0.0, np.clip((t_all - 7.0) / 4.0, 0.0, 1.0) ** 2.0 * 0.32)
    wall_env = np.where(t_all >= 11.0, 1.0, wall_env)
    wall_bus *= wall_env[:, None]

    # 3. Dreamy High Lead / Bell Shimmer Melody
    lead_bus = np.zeros((N_SAMPLES, 2), dtype=np.float64)
    lead_notes = [
        # Soft intro sparse bells
        (0.6875, 1.8, 81, 0.08),   # A5
        (3.4375, 1.8, 76, 0.08),   # E5
        # Tension rising line (0:06 - 0:11)
        (6.1875, 1.2, 78, 0.11),   # F#5
        (7.5625, 0.9, 81, 0.13),   # A5
        (8.9375, 1.1, 83, 0.15),   # B5
        (10.3125, 0.65, 85, 0.17), # C#6
        # Drop soaring hook (0:11+)
        (11.000, 1.35, 86, 0.24),  # D6
        (12.375, 1.35, 85, 0.22),  # C#6
        (13.750, 1.35, 81, 0.23),  # A5
        (15.125, 1.35, 78, 0.20),  # F#5
        (16.500, 1.40, 76, 0.14),  # E5
    ]
    for st, dur, m, amp in lead_notes:
        lead_bus += synth_supersaw_note(
            midi_to_hz(m),
            st,
            dur,
            attack_s=0.06,
            release_s=0.85,
            detune_cents=10.0,
            n_voices=5,
            rng=rng,
        ) * amp
    lead_bus = stereo_chorus(lead_bus, rate=0.52, depth_ms=4.5, mix=0.6)

    # 4. Reverse-Reverb Tension Riser into 11.000s Drop!
    riser_bus = np.zeros((N_SAMPLES, 2), dtype=np.float64)
    # Build filtered noise + pitched shimmer from 6.5s -> 11.000s
    r_start = int(6.5 * SR)
    r_end = int(11.000 * SR)
    r_len = r_end - r_start
    t_r = np.linspace(0.0, 1.0, r_len)
    r_noise = np.column_stack([rng.standard_normal(r_len), rng.standard_normal(r_len)])
    r_noise = butter_bandpass(r_noise, 400.0, 5200.0, order=2)
    r_curve = (t_r ** 3.2) * 0.42
    riser_bus[r_start:r_end] += r_noise * r_curve[:, None]
    # Add reversed snare swell right before 11.000s
    rev_snare = synth_snare(0.0, amp=0.9, seed=33)[: int(0.85 * SR)]
    rev_snare = convolve_hall_reverb(rev_snare, rt60=1.6, predelay_ms=0, wet=0.8)[::-1]
    riser_bus[r_end - len(rev_snare) : r_end] += rev_snare * 0.65

    # 5. Bass Line (enters softly at 5.5s, slams in full at 11.0s)
    bass_bus = np.zeros((N_SAMPLES, 2), dtype=np.float64)
    # Tension eighth-note pulse 5.5s - 10.65s
    step = BEAT * 0.5
    t_b = 5.500
    while t_b < 10.65:
        root_midi = 35 if t_b < 8.25 else 31  # B1 -> G1
        prog = (t_b - 5.5) / 5.5
        bass_bus += synth_bass_note(midi_to_hz(root_midi), t_b, step * 0.78, amp=0.14 + 0.20 * prog)
        t_b += step
    # Full Drop Driving Eighth-Note Shoegaze Bass 11.000s - 16.500s
    t_b = 11.000
    while t_b < 16.45:
        root_midi = 38 if t_b < 13.75 else 37  # D2 -> C#2
        bass_bus += synth_bass_note(midi_to_hz(root_midi), t_b, step * 0.85, amp=0.58)
        t_b += step

    # 6. Drums (subtle muffled heartbeat in pull-back 6.875s-10.3125s, HUGE reverb-washed kit from 11.000s)
    drum_dry = np.zeros((N_SAMPLES, 2), dtype=np.float64)
    drum_reverb_send = np.zeros((N_SAMPLES, 2), dtype=np.float64)

    # Muffled pre-drop kicks
    for idx, t_k in enumerate([6.875, 8.250, 9.625, 10.3125]):
        k = synth_kick(t_k, punch=0.45 + 0.1 * idx, sub_tail=0.35)
        drum_dry += butter_lowpass(k, 220.0, order=2)

    # Full Drop Beat Events (Bars 5 & 6: 11.000s - 16.500s)
    kick_times = []
    snare_times = []
    for bar_idx in range(2):
        bar_t = 11.000 + bar_idx * BAR
        # Kick pattern: beat 1, beat 2.5, beat 3, beat 4.5 (driving indie/shoegaze groove)
        for off in [0.0, 1.5 * BEAT, 2.0 * BEAT, 3.5 * BEAT]:
            tk = bar_t + off
            kick_times.append(round(tk, 4))
            drum_dry += synth_kick(tk, punch=1.05)

        # Big Snare on beats 2 and 4
        for off in [1.0 * BEAT, 3.0 * BEAT]:
            ts = bar_t + off
            snare_times.append(round(ts, 4))
            sn = synth_snare(ts, amp=0.95, seed=int(ts * 100))
            drum_dry += sn * 0.55
            drum_reverb_send += sn * 0.95

        # Eighth-note shimmering hi-hats
        for eighth in range(8):
            th = bar_t + eighth * 0.5 * BEAT
            drum_reverb_send += synth_hat(th, amp=0.18 if eighth % 2 == 0 else 0.11, open_dur=0.075, seed=eighth + bar_idx * 10)

    # Extra snare fill hit at 16.156s & final downbeat crash at 16.500s
    drum_reverb_send += synth_crash(11.000, amp=0.72, seed=101)
    drum_reverb_send += synth_crash(13.750, amp=0.52, seed=102)
    drum_reverb_send += synth_crash(16.500, amp=0.40, seed=103)

    # Reverb bus for melodic + drum reverb send
    melodic_mix = pad_bus * 0.95 + wall_bus * 0.85 + lead_bus * 0.95 + riser_bus * 0.90
    melodic_wet = convolve_hall_reverb(melodic_mix, rt60=3.6, predelay_ms=26.0, damp_hz=3900.0, wet=0.56)
    drum_wet = convolve_hall_reverb(drum_reverb_send, rt60=2.5, predelay_ms=32.0, damp_hz=4800.0, wet=0.82)

    # Subtle wind/tape air floor for intimate opening
    air_noise = np.column_stack([rng.standard_normal(N_SAMPLES), rng.standard_normal(N_SAMPLES)])
    air_noise = butter_bandpass(air_noise, 240.0, 1400.0, order=1) * 0.014

    # Combine all buses
    master = melodic_wet + bass_bus * 0.85 + drum_dry * 0.92 + drum_wet * 0.88 + air_noise

    # Gentle sidechain ducking on melodic_wet from drop kicks so kick & bass punch through!
    sc_env = np.ones(N_SAMPLES, dtype=np.float64)
    for tk in kick_times:
        i0 = int(tk * SR)
        sc_len = min(int(0.28 * SR), N_SAMPLES - i0)
        if sc_len > 0:
            ts = np.arange(sc_len, dtype=np.float64) / SR
            duck = 1.0 - 0.34 * np.exp(-ts / 0.085)
            sc_env[i0 : i0 + sc_len] *= duck
    master = (
        melodic_wet * sc_env[:, None]
        + bass_bus * 0.85
        + drum_dry * 0.92
        + drum_wet * 0.88
        + air_noise
    )

    # Smooth fade-in (0.15s) and outro fade-out (16.5s -> 18.0s)
    fade_in = int(0.15 * SR)
    master[:fade_in] *= np.linspace(0.0, 1.0, fade_in)[:, None]
    fade_out_start = int(16.4 * SR)
    fade_out_len = N_SAMPLES - fade_out_start
    master[fade_out_start:] *= np.linspace(1.0, 0.0, fade_out_len)[:, None] ** 1.6

    # Tape-warm master limiting / normalization (-0.8 dBFS)
    master = soft_clip(master, drive=1.18)
    peak = np.max(np.abs(master)) + 1e-9
    master = master * (0.91 / peak)

    # --- DSP Audio Analysis (verified directly from rendered master waveform) ---
    mono = 0.5 * (master[:, 0] + master[:, 1])
    sub_band = butter_lowpass(mono, 130.0, order=2)
    mid_band = butter_bandpass(mono, 200.0, 3200.0, order=2)
    high_band = butter_highpass(mono, 3500.0, order=2)

    fps = 60
    n_frames = int(DURATION * fps)
    hop = SR // fps  # 800 samples per video frame

    frames_data = []
    for f in range(n_frames):
        a = f * hop
        b = min(N_SAMPLES, a + hop)
        seg = mono[a:b]
        rms = float(np.sqrt(np.mean(seg ** 2) + 1e-12))
        sub = float(np.sqrt(np.mean(sub_band[a:b] ** 2) + 1e-12))
        mid = float(np.sqrt(np.mean(mid_band[a:b] ** 2) + 1e-12))
        high = float(np.sqrt(np.mean(high_band[a:b] ** 2) + 1e-12))
        frames_data.append(
            {
                "t": round(f / fps, 4),
                "rms": round(rms, 5),
                "sub": round(sub, 5),
                "mid": round(mid, 5),
                "high": round(high, 5),
            }
        )

    # Normalize frame curves to [0, 1] for easy shader/camera modulation
    for key in ["rms", "sub", "mid", "high"]:
        mx = max(d[key] for d in frames_data) + 1e-9
        for d in frames_data:
            d[f"{key}_norm"] = round(d[key] / mx, 4)

    # Spectral flux / transient onset detection on 10ms hop
    onset_hop = SR // 100
    energies = np.array(
        [
            np.sqrt(np.mean(mono[i : i + onset_hop] ** 2) + 1e-12)
            for i in range(0, N_SAMPLES - onset_hop, onset_hop)
        ]
    )
    diff = np.maximum(0.0, np.diff(energies, prepend=energies[0]))
    peaks, props = signal.find_peaks(diff, height=0.025, distance=18)
    detected_transients = [round(float(p * onset_hop / SR), 3) for p in peaks]

    analysis = {
        "title": "About You (Procedural Shoegaze Cue)",
        "duration_s": DURATION,
        "sample_rate": SR,
        "bpm": round(60.0 / BEAT, 2),
        "beat_s": BEAT,
        "fps": fps,
        "n_frames": n_frames,
        "sections": {
            "intro_end_s": 5.5,
            "pullback_start_s": 5.5,
            "drop_s": 11.0,
            "outro_start_s": 16.5,
        },
        "events": {
            "drop_s": 11.0,
            "kick_times": kick_times,
            "snare_times": snare_times,
            "detected_transients": detected_transients,
        },
        "frames": frames_data,
    }
    return master, analysis


def save_wav(path: str, stereo: np.ndarray) -> None:
    pcm = np.clip(stereo * 32767.0, -32768.0, 32767.0).astype("<i2")
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())


if __name__ == "__main__":
    out_dir = os.path.dirname(os.path.abspath(__file__))
    wav_path = os.path.join(out_dir, "track.wav")
    json_path = os.path.join(out_dir, "analysis.json")

    stereo, analysis = build_track()
    save_wav(wav_path, stereo)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(analysis, f, indent=2)

    print(f"Saved {wav_path} ({DURATION}s, {SR}Hz)")
    print(f"Saved {json_path} ({analysis['n_frames']} frames)")
    print("Drop timestamp:", analysis["events"]["drop_s"])
    print("Kick times:", analysis["events"]["kick_times"])
    print("Snare times:", analysis["events"]["snare_times"])
    print("Detected DSP transients:", analysis["events"]["detected_transients"])

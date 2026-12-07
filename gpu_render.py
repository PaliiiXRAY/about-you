"""
GPU-Accelerated 1080x1920 (9:16), 120fps Procedural Video Renderer
targeting NVIDIA GeForce RTX 3050 Laptop GPU (4GB VRAM) via ModernGL + h264_nvenc.

Pipeline:
  1. Verifies NVIDIA OpenGL context & ffmpeg h264_nvenc availability (with libx264 fallback).
  2. Pre-rasterizes typography cues once into small GPU textures (< 25 MB VRAM total).
  3. Renders cosmic twilight sky/galaxy nebula, parallax mist, starfield, solid black
     shadow silhouettes, animated hair/coat, and the glowing red string completely on GPU.
  4. Runs GPU separable HDR bloom, warm film halation, ACES tonemap, 35mm grain, vignette,
     and Alight Motion-style GPU blur/glow/tracking lyric compositing.
  5. Streams raw RGB24 frames directly into FFmpeg h264_nvenc alongside audio/reel_60s.wav.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import threading
import time
import numpy as np
import moderngl
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(ROOT, "output")
AUDIO_WAV = os.path.join(ROOT, "audio", "reel_60s.wav")
ANALYSIS_JSON = os.path.join(ROOT, "audio", "analysis_60s.json")
FFMPEG_BIN = os.path.join(ROOT, "node_modules", "ffmpeg-static", "ffmpeg.exe")

WIDTH = 1080
HEIGHT = 1920
FPS = 120
DURATION = 60.0
TOTAL_FRAMES = int(DURATION * FPS)  # 7200

FONT_DIR = os.path.join(ROOT, "fonts")

def resolve_font(filename: str, fallback: str, size: int, weight: int = None) -> ImageFont.FreeTypeFont:
    p = os.path.join(FONT_DIR, filename)
    path = p if os.path.exists(p) else fallback
    font = ImageFont.truetype(path, size)
    if weight is not None:
        try:
            font.set_variation_by_axes([weight])
        except Exception:
            pass
    return font

FONT_SERIF = r"C:\Windows\Fonts\georgia.ttf"
FONT_SERIF_ITALIC = r"C:\Windows\Fonts\georgiai.ttf"
FONT_SANS_LIGHT = r"C:\Windows\Fonts\segoeuil.ttf"
FONT_SANS = r"C:\Windows\Fonts\segoeui.ttf"


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def smoothstep(e0: float, e1: float, x: float) -> float:
    t = clamp((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def ease_out_quart(t: float) -> float:
    t = clamp(t, 0.0, 1.0)
    return 1.0 - (1.0 - t) ** 4


def ease_out_back(t: float, overshoot: float = 1.65) -> float:
    t = clamp(t, 0.0, 1.0)
    c3 = overshoot + 1.0
    return 1.0 + c3 * ((t - 1.0) ** 3) + overshoot * ((t - 1.0) ** 2)


def ease_in_cubic(t: float) -> float:
    t = clamp(t, 0.0, 1.0)
    return t * t * t


def mat4_perspective(fov_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fov_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def mat4_look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray = None) -> np.ndarray:
    if up is None:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    f = target - eye
    f /= np.linalg.norm(f) + 1e-8
    s = np.cross(f, up)
    s /= np.linalg.norm(s) + 1e-8
    u = np.cross(s, f)
    m = np.eye(4, dtype=np.float32)
    m[0, :3] = s
    m[1, :3] = u
    m[2, :3] = -f
    m[0, 3] = -float(np.dot(s, eye))
    m[1, 3] = -float(np.dot(u, eye))
    m[2, 3] = float(np.dot(f, eye))
    return m


def mat4_trs(pos=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0)) -> np.ndarray:
    rx, ry, rz = rot
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)

    mx = np.array([[1, 0, 0, 0], [0, cx, -sx, 0], [0, sx, cx, 0], [0, 0, 0, 1]], dtype=np.float32)
    my = np.array([[cy, 0, sy, 0], [0, 1, 0, 0], [-sy, 0, cy, 0], [0, 0, 0, 1]], dtype=np.float32)
    mz = np.array([[cz, -sz, 0, 0], [sz, cz, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float32)
    ms = np.diag([scale[0], scale[1], scale[2], 1.0]).astype(np.float32)
    mt = np.eye(4, dtype=np.float32)
    mt[:3, 3] = pos
    return mt @ (mz @ my @ mx) @ ms


def eval_timed_spline(keyframes: list[tuple[float, np.ndarray]], t: float) -> np.ndarray:
    if t <= keyframes[0][0]:
        return keyframes[0][1].copy()
    if t >= keyframes[-1][0]:
        return keyframes[-1][1].copy()

    i = 0
    while i < len(keyframes) - 2 and t > keyframes[i + 1][0]:
        i += 1

    k0 = keyframes[max(0, i - 1)][1]
    k1 = keyframes[i][1]
    k2 = keyframes[i + 1][1]
    k3 = keyframes[min(len(keyframes) - 1, i + 2)][1]

    dt = max(1e-5, keyframes[i + 1][0] - keyframes[i][0])
    u = clamp((t - keyframes[i][0]) / dt, 0.0, 1.0)
    u2 = u * u
    u3 = u2 * u
    return 0.5 * (
        2.0 * k1
        + (-k0 + k2) * u
        + (2.0 * k0 - 5.0 * k1 + 4.0 * k2 - k3) * u2
        + (-k0 + 3.0 * k1 - 3.0 * k2 + k3) * u3
    )


# --- 3D Mesh Builders (Uploaded Once to GPU VBOs) ---
def build_box(w: float, h: float, d: float) -> tuple[np.ndarray, np.ndarray]:
    hx, hy, hz = w * 0.5, h * 0.5, d * 0.5
    verts = np.array([
        [-hx, -hy,  hz], [ hx, -hy,  hz], [ hx,  hy,  hz], [-hx,  hy,  hz],
        [-hx, -hy, -hz], [-hx,  hy, -hz], [ hx,  hy, -hz], [ hx, -hy, -hz],
        [-hx,  hy, -hz], [-hx,  hy,  hz], [ hx,  hy,  hz], [ hx,  hy, -hz],
        [-hx, -hy, -hz], [ hx, -hy, -hz], [ hx, -hy,  hz], [-hx, -hy,  hz],
        [ hx, -hy, -hz], [ hx,  hy, -hz], [ hx,  hy,  hz], [ hx, -hy,  hz],
        [-hx, -hy, -hz], [-hx, -hy,  hz], [-hx,  hy,  hz], [-hx,  hy, -hz],
    ], dtype=np.float32)
    idx = []
    for f in range(6):
        b = f * 4
        idx.extend([b, b + 1, b + 2, b, b + 2, b + 3])
    return verts, np.array(idx, dtype=np.uint32)


def build_uv_sphere(radius: float, seg_u: int = 16, seg_v: int = 14) -> tuple[np.ndarray, np.ndarray]:
    verts = []
    idx = []
    for iv in range(seg_v + 1):
        phi = math.pi * iv / seg_v
        y = radius * math.cos(phi)
        r = radius * math.sin(phi)
        for iu in range(seg_u + 1):
            theta = 2.0 * math.pi * iu / seg_u
            verts.append([r * math.cos(theta), y, r * math.sin(theta)])
    stride = seg_u + 1
    for iv in range(seg_v):
        for iu in range(seg_u):
            a = iv * stride + iu
            b = a + stride
            idx.extend([a, b, a + 1, b, b + 1, a + 1])
    return np.array(verts, dtype=np.float32), np.array(idx, dtype=np.uint32)


def build_capsule(radius: float, length: float, seg_u: int = 12, seg_h: int = 5) -> tuple[np.ndarray, np.ndarray]:
    verts = []
    idx = []
    half = length * 0.5
    rings = []
    for i in range(seg_h + 1):
        phi = (math.pi * 0.5) * i / seg_h
        rings.append((half + radius * math.cos(phi), radius * math.sin(phi)))
    for i in range(seg_h + 1):
        phi = (math.pi * 0.5) * i / seg_h
        rings.append((-half - radius * math.sin(phi), radius * math.cos(phi)))
    for y, r in rings:
        for iu in range(seg_u + 1):
            theta = 2.0 * math.pi * iu / seg_u
            verts.append([r * math.cos(theta), y, r * math.sin(theta)])
    stride = seg_u + 1
    for ir in range(len(rings) - 1):
        for iu in range(seg_u):
            a = ir * stride + iu
            b = a + stride
            idx.extend([a, b, a + 1, b, b + 1, a + 1])
    return np.array(verts, dtype=np.float32), np.array(idx, dtype=np.uint32)


def build_cylinder(r_top: float, r_bot: float, height: float, seg_u: int = 12) -> tuple[np.ndarray, np.ndarray]:
    verts = []
    idx = []
    hy = height * 0.5
    for y, r in [(hy, r_top), (-hy, r_bot)]:
        for iu in range(seg_u + 1):
            theta = 2.0 * math.pi * iu / seg_u
            verts.append([r * math.cos(theta), y, r * math.sin(theta)])
    stride = seg_u + 1
    for iu in range(seg_u):
        a = iu
        b = a + stride
        idx.extend([a, b, a + 1, b, b + 1, a + 1])
    # Caps
    top_c = len(verts)
    verts.append([0.0, hy, 0.0])
    bot_c = len(verts)
    verts.append([0.0, -hy, 0.0])
    for iu in range(seg_u):
        idx.extend([top_c, iu, iu + 1, bot_c, stride + iu + 1, stride + iu])
    return np.array(verts, dtype=np.float32), np.array(idx, dtype=np.uint32)


def transform_mesh(verts: np.ndarray, idx: np.ndarray, m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hom = np.concatenate([verts, np.ones((len(verts), 1), dtype=np.float32)], axis=1)
    out = (hom @ m.T)[:, :3].astype(np.float32)
    return out, idx


def merge_meshes(parts: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    all_v = []
    all_i = []
    offset = 0
    for v, i in parts:
        all_v.append(v)
        all_i.append(i + offset)
        offset += len(v)
    return np.concatenate(all_v, axis=0), np.concatenate(all_i, axis=0)


# --- Pre-rasterized Crisp Typography Textures for GPU Compositing ---
def render_text_texture(
    ctx: moderngl.Context,
    text: str,
    font: ImageFont.FreeTypeFont,
    color_rgba: tuple[int, int, int, int],
    box_w: int = 1000,
    box_h: int = 160,
    letter_spacing: int = 0,
) -> tuple[moderngl.Texture, int, int]:
    img = Image.new("RGBA", (box_w, box_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    if letter_spacing == 0:
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        x = (box_w - tw) * 0.5 - bbox[0]
        y = (box_h - th) * 0.5 - bbox[1]
        draw.text((x, y), text, font=font, fill=color_rgba)
    else:
        widths = []
        for ch in text:
            bb = draw.textbbox((0, 0), ch, font=font)
            widths.append(max(4, bb[2] - bb[0]))
        total_w = sum(widths) + letter_spacing * max(0, len(text) - 1)
        bb_all = draw.textbbox((0, 0), text, font=font)
        th = bb_all[3] - bb_all[1]
        cx = (box_w - total_w) * 0.5
        cy = (box_h - th) * 0.5 - bb_all[1]
        for ch, w in zip(text, widths):
            draw.text((cx, cy), ch, font=font, fill=color_rgba)
            cx += w + letter_spacing

    raw = np.array(img, dtype=np.uint8).tobytes()
    tex = ctx.texture((box_w, box_h), 4, raw)
    tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
    tex.repeat_x = False
    tex.repeat_y = False
    return tex, box_w, box_h


# --- Check FFmpeg NVENC & Fallback ---
def select_video_encoder() -> tuple[str, list[str]]:
    if not os.path.exists(FFMPEG_BIN):
        raise FileNotFoundError(f"ffmpeg-static missing: {FFMPEG_BIN}")
    res = subprocess.run([FFMPEG_BIN, "-encoders"], capture_output=True, text=True)
    if "h264_nvenc" in res.stdout:
        # Test a 256x256 NVENC encode (above NVENC minimum dimensions) to verify runtime support
        test = subprocess.run(
            [
                FFMPEG_BIN, "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", "256x256", "-r", "120", "-i", "-",
                "-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "19",
                "-pix_fmt", "yuv420p", "-f", "null", "-",
            ],
            input=b"\x00" * (256 * 256 * 3 * 6),
            capture_output=True,
        )
        if test.returncode == 0:
            return "h264_nvenc", [
                "-c:v", "h264_nvenc",
                "-preset", "p5",
                "-rc", "vbr",
                "-cq", "19",
                "-b:v", "0",
                "-pix_fmt", "yuv420p",
            ]
        print("WARNING: h264_nvenc listed but runtime test failed; falling back to libx264", flush=True)
    return "libx264", [
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "16",
        "-pix_fmt", "yuv420p",
    ]


# --- System GPU / CPU Monitor Thread ---
class PerfMonitor:
    def __init__(self, pid: int):
        self.pid = pid
        self.stop_event = threading.Event()
        self.gpu_utils = []
        self.enc_utils = []
        self.vram_used = []
        self.cpu_pcts = []
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=2.0)

    @staticmethod
    def _get_sys_times():
        import ctypes
        from ctypes import wintypes
        idle = wintypes.FILETIME()
        kernel = wintypes.FILETIME()
        user = wintypes.FILETIME()
        ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user))
        def to_int(ft): return (ft.dwHighDateTime << 32) | ft.dwLowDateTime
        return to_int(idle), to_int(kernel) + to_int(user)

    def _run(self):
        prev_idle, prev_total = self._get_sys_times()
        while not self.stop_event.is_set():
            try:
                out = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=utilization.gpu,utilization.encoder,memory.used",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=1.5,
                ).strip().splitlines()[0]
                g, e, m = [int(x.strip()) for x in out.split(",")]
                self.gpu_utils.append(g)
                self.enc_utils.append(e)
                self.vram_used.append(m)
            except Exception:
                pass
            self.stop_event.wait(0.65)
            try:
                cur_idle, cur_total = self._get_sys_times()
                dt = cur_total - prev_total
                di = cur_idle - prev_idle
                if dt > 0:
                    self.cpu_pcts.append(100.0 * (dt - di) / dt)
                prev_idle, prev_total = cur_idle, cur_total
            except Exception:
                pass

    def summary(self) -> str:
        def avg(xs): return f"{sum(xs)/len(xs):.1f}" if xs else "n/a"
        def mx(xs): return f"{max(xs):.1f}" if xs else "n/a"
        return (
            f"GPU Util avg/peak: {avg(self.gpu_utils)}% / {mx(self.gpu_utils)}% | "
            f"NVENC Util avg/peak: {avg(self.enc_utils)}% / {mx(self.enc_utils)}% | "
            f"VRAM peak: {mx(self.vram_used)} / 4096 MiB | "
            f"Total CPU avg/peak: {avg(self.cpu_pcts)}% / {mx(self.cpu_pcts)}%"
        )


# --- Continuous 60s Camera Spline (0:00 -> 0:60, with 0:45-0:59 Red-Light Tracking Shot) ---
CAM_POS_KEYS = [
    (0.0,  np.array([-11.55, 1.46,  4.75], dtype=np.float32)),  # Tight behind girl's shoulder/hair
    (4.5,  np.array([-10.05, 1.72,  6.55], dtype=np.float32)),  # Drone orbit sweeping around her side
    (8.5,  np.array([ -7.50, 1.94, 10.20], dtype=np.float32)),  # Arcing past front-right into void
    (15.0, np.array([ -5.10, 2.28, 18.00], dtype=np.float32)),  # Continuous rising pull-back
    (24.0, np.array([ -2.35, 2.60, 27.60], dtype=np.float32)),  # High sweeping twilight pan
    (34.0, np.array([  0.85, 2.22, 35.40], dtype=np.float32)),  # Evolving rightward drift & descent
    (40.5, np.array([ -4.85, 1.90, 20.80], dtype=np.float32)),  # Swooping back inward toward girl
    (45.0, np.array([-10.65, 1.38,  4.65], dtype=np.float32)),  # Tight behind girl's shoulder for tracking shot
    (48.3, np.array([ -3.90, 1.52,  8.30], dtype=np.float32)),  # Following red spark across chasm center
    (51.6, np.array([  4.25, 1.68, 13.80], dtype=np.float32)),  # Approaching guy on right cliff
    (54.5, np.array([  6.40, 1.94, 24.50], dtype=np.float32)),  # Sweeping outward past guy
    (57.6, np.array([  0.00, 2.30, 53.80], dtype=np.float32)),  # Full wide reveal showing both silhouettes
    (60.0, np.array([  0.00, 2.42, 57.20], dtype=np.float32)),  # Continuous gentle pull-out into fade
]

CAM_LOOK_KEYS = [
    (0.0,  np.array([-8.92, 0.72, 0.15], dtype=np.float32)),
    (4.5,  np.array([-8.78, 0.66, 0.12], dtype=np.float32)),
    (8.5,  np.array([-8.05, 0.56, 0.05], dtype=np.float32)),
    (15.0, np.array([-4.95, 0.42, 0.00], dtype=np.float32)),
    (24.0, np.array([-2.25, 0.28, 0.00], dtype=np.float32)),
    (34.0, np.array([-0.45, 0.22, 0.00], dtype=np.float32)),
    (40.5, np.array([-6.10, 0.48, 0.10], dtype=np.float32)),
    (45.0, np.array([-8.40, 0.65, 0.16], dtype=np.float32)),
    (48.3, np.array([-1.90, 0.40, 0.16], dtype=np.float32)),
    (51.6, np.array([ 5.60, 0.72, 0.16], dtype=np.float32)),
    (54.5, np.array([ 3.10, 0.52, 0.16], dtype=np.float32)),
    (57.6, np.array([ 0.00, 0.18, 0.00], dtype=np.float32)),
    (60.0, np.array([ 0.00, 0.16, 0.00], dtype=np.float32)),
]

# Glow / shadow styling presets so consecutive lines never share the same look
STYLE_PRESETS = {
    "soft_rose_glow":        {"glow_col": (0.95, 0.50, 0.72), "glow_a": 0.42, "shadow": 0.55},
    "crisp_editorial_shadow": {"glow_col": (0.12, 0.10, 0.22), "glow_a": 0.14, "shadow": 0.88},
    "lavender_dream_halo":   {"glow_col": (0.70, 0.62, 1.00), "glow_a": 0.44, "shadow": 0.45},
    "crimson_echo_tint":     {"glow_col": (0.98, 0.34, 0.46), "glow_a": 0.48, "shadow": 0.62},
    "amber_dust_glow":       {"glow_col": (1.00, 0.80, 0.64), "glow_a": 0.38, "shadow": 0.50},
}

# Lyric Cues synced to audio/reel_60s.wav — distinct zones, fonts, glows, and Alight Motion presets
LYRIC_CUES = [
    {
        "start": 0.35, "end": 8.40, "in_d": 0.65, "out_d": 0.65,
        "main": "I know a place...", "main_font": ("PlayfairDisplay.ttf", FONT_SERIF, 46, 400, 1),
        "accent": "", "cx": 355.0, "cy": 385.0, "rot_deg": -1.6,
        "motion": "zoom_punch_overshoot", "style": "soft_rose_glow",
    },
    {
        "start": 9.80, "end": 18.80, "in_d": 0.60, "out_d": 0.70,
        "main": "It\u2019s somewhere I go when I need to", "main_font": ("Montserrat.ttf", FONT_SANS_LIGHT, 28, 300, 2),
        "accent": "remember your face", "acc_font": ("CormorantGaramond-Italic.ttf", FONT_SERIF_ITALIC, 48, 400, 1),
        "acc_start": 14.3, "acc_d": 0.65, "acc_dy": 52.0,
        "cx": 615.0, "cy": 1525.0, "rot_deg": 1.3,
        "motion": "whip_right", "style": "crisp_editorial_shadow",
    },
    {
        "start": 20.15, "end": 26.20, "in_d": 0.55, "out_d": 0.55,
        "main": "And there was something \u2019bout you", "main_font": ("PlusJakartaSans.ttf", FONT_SANS, 32, 500, 1),
        "accent": "that now I can\u2019t remember", "acc_font": ("PlayfairDisplay-Italic.ttf", FONT_SERIF_ITALIC, 42, 400, 1),
        "acc_start": 22.8, "acc_d": 0.55, "acc_dy": 52.0,
        "cx": 595.0, "cy": 410.0, "rot_deg": -1.1,
        "motion": "tracking_swell", "style": "lavender_dream_halo",
    },
    {
        "start": 26.40, "end": 31.65, "in_d": 0.48, "out_d": 0.50,
        "main": "It\u2019s the same damn thing that made my heart", "main_font": ("PlayfairDisplay.ttf", FONT_SERIF, 32, 600, 1),
        "accent": "SURRENDER", "acc_font": ("BebasNeue-Regular.ttf", FONT_SANS, 58, None, 6),
        "acc_start": 28.9, "acc_d": 0.45, "acc_dy": 58.0,
        "cx": 420.0, "cy": 1535.0, "rot_deg": 1.8,
        "motion": "tilt_drop_pop", "style": "crimson_echo_tint",
    },
    {
        "start": 31.85, "end": 34.45, "in_d": 0.36, "out_d": 0.36,
        "main": "AND I MISS YOU ON A TRAIN", "main_font": ("BebasNeue-Regular.ttf", FONT_SANS, 54, None, 5),
        "accent": "", "cx": 410.0, "cy": 355.0, "rot_deg": -2.1,
        "motion": "whip_left", "style": "crisp_editorial_shadow",
    },
    {
        "start": 34.55, "end": 37.05, "in_d": 0.38, "out_d": 0.38,
        "main": "I miss you in the morning", "main_font": ("CormorantGaramond-Italic.ttf", FONT_SERIF_ITALIC, 48, 500, 1),
        "accent": "", "cx": 640.0, "cy": 1565.0, "rot_deg": 1.4,
        "motion": "zoom_punch_overshoot", "style": "amber_dust_glow",
    },
    {
        "start": 37.15, "end": 40.55, "in_d": 0.42, "out_d": 0.42,
        "main": "I NEVER KNOW WHAT TO THINK ABOUT", "main_font": ("Montserrat.ttf", FONT_SANS_LIGHT, 27, 300, 4),
        "accent": "", "cx": 540.0, "cy": 425.0, "rot_deg": 0.0,
        "motion": "whip_right", "style": "lavender_dream_halo",
    },
    {
        "start": 40.70, "end": 45.25, "in_d": 0.48, "out_d": 0.48,
        "main": "I think about you", "main_font": ("PlayfairDisplay.ttf", FONT_SERIF, 45, 500, 1),
        "accent": "DON\u2019T LET GO", "acc_font": ("PlusJakartaSans.ttf", FONT_SANS, 25, 700, 7),
        "acc_start": 43.8, "acc_d": 0.42, "acc_dy": 52.0,
        "cx": 425.0, "cy": 1545.0, "rot_deg": -1.4,
        "motion": "tracking_swell", "style": "soft_rose_glow",
    },
    {
        "start": 45.40, "end": 50.45, "in_d": 0.46, "out_d": 0.48,
        "main": "ABOUT YOU", "main_font": ("BebasNeue-Regular.ttf", FONT_SANS, 62, None, 8),
        "accent": "don\u2019t let go", "acc_font": ("CormorantGaramond-Italic.ttf", FONT_SERIF_ITALIC, 38, 400, 2),
        "acc_start": 48.7, "acc_d": 0.42, "acc_dy": 52.0,
        "cx": 675.0, "cy": 365.0, "rot_deg": 1.9,
        "motion": "tilt_drop_pop", "style": "crimson_echo_tint",
    },
    {
        "start": 50.65, "end": 58.65, "in_d": 0.55, "out_d": 1.10,
        "main": "Do you think I have forgotten", "main_font": ("PlayfairDisplay.ttf", FONT_SERIF, 42, 400, 1),
        "accent": "about you?", "acc_font": ("PlayfairDisplay-Italic.ttf", FONT_SERIF_ITALIC, 50, 500, 2),
        "acc_start": 55.25, "acc_d": 0.60, "acc_dy": 56.0,
        "cx": 540.0, "cy": 1615.0, "rot_deg": 0.0,
        "motion": "zoom_punch_overshoot", "style": "soft_rose_glow",
    },
]


class RTX3050Renderer:
    def __init__(self):
        self.ctx = moderngl.create_standalone_context(require=330)
        renderer_name = self.ctx.info.get("GL_RENDERER", "")
        vendor_name = self.ctx.info.get("GL_VENDOR", "")
        print(f"OpenGL Context -> RENDERER: {renderer_name} | VENDOR: {vendor_name}", flush=True)
        if "NVIDIA" not in renderer_name.upper() and "NVIDIA" not in vendor_name.upper():
            print("WARNING: OpenGL context did not bind to NVIDIA GPU!", flush=True)

        with open(ANALYSIS_JSON, "r", encoding="utf-8") as f:
            self.analysis = json.load(f)
        self.kick_times = self.analysis.get("kick_times", [])

        self._init_fbos()
        self._init_shaders()
        self._init_geometry()
        self._init_typography_textures()

    def _init_fbos(self):
        # HDR scene FBO (HalfFloat RGBA + Depth24)
        self.scene_tex = self.ctx.texture((WIDTH, HEIGHT), 4, dtype="f2")
        self.scene_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.scene_tex.repeat_x = False
        self.scene_tex.repeat_y = False
        self.scene_depth = self.ctx.depth_renderbuffer((WIDTH, HEIGHT))
        self.scene_fbo = self.ctx.framebuffer([self.scene_tex], self.scene_depth)

        # Half-res bloom ping-pong FBOs (540x960)
        bw, bh = WIDTH // 2, HEIGHT // 2
        self.bloom_tex_a = self.ctx.texture((bw, bh), 4, dtype="f2")
        self.bloom_tex_b = self.ctx.texture((bw, bh), 4, dtype="f2")
        for bt in (self.bloom_tex_a, self.bloom_tex_b):
            bt.filter = (moderngl.LINEAR, moderngl.LINEAR)
            bt.repeat_x = False
            bt.repeat_y = False
        self.bloom_fbo_a = self.ctx.framebuffer([self.bloom_tex_a])
        self.bloom_fbo_b = self.ctx.framebuffer([self.bloom_tex_b])

        # Final 8-bit RGB output FBO (6.22 MB readback per frame)
        self.final_tex = self.ctx.texture((WIDTH, HEIGHT), 4, dtype="f1")
        self.final_fbo = self.ctx.framebuffer([self.final_tex])

    def _init_shaders(self):
        quad_vs = """
        #version 330
        in vec2 in_pos;
        out vec2 vUv;
        void main() {
            vUv = in_pos * 0.5 + 0.5;
            gl_Position = vec4(in_pos, 0.0, 1.0);
        }
        """

        # 1. Cosmic Sky + Violet/Indigo Galaxy Nebula + Misty Horizon
        self.sky_prog = self.ctx.program(
            vertex_shader=quad_vs,
            fragment_shader="""
            #version 330
            in vec2 vUv;
            out vec4 fragColor;
            uniform float uTime;
            uniform float uPhaseShift;
            uniform float uWarmth;
            uniform float uAudioGlow;
            uniform vec2 uCamOffset;

            float hash(vec2 p) {
                return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
            }
            float noise(vec2 p) {
                vec2 i = floor(p);
                vec2 f = fract(p);
                f = f * f * (3.0 - 2.0 * f);
                return mix(
                    mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x),
                    mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x),
                    f.y
                );
            }
            float fbm(vec2 p) {
                float v = 0.0;
                float a = 0.5;
                for (int i = 0; i < 5; i++) {
                    v += a * noise(p);
                    p *= 2.04;
                    a *= 0.5;
                }
                return v;
            }

            void main() {
                vec2 uv = vUv + uCamOffset * 0.012;

                vec3 zenith = vec3(0.007, 0.011, 0.042);
                vec3 twilightBlue = mix(vec3(0.028, 0.040, 0.122), vec3(0.045, 0.038, 0.135), uPhaseShift);
                vec3 mutedLavender = mix(vec3(0.135, 0.115, 0.275), vec3(0.205, 0.135, 0.295), uPhaseShift);
                vec3 horizonRose = mix(vec3(0.42, 0.23, 0.36), vec3(0.64, 0.32, 0.46), uWarmth);
                vec3 warmMist = vec3(0.80, 0.49, 0.60);
                vec3 abyss = vec3(0.010, 0.012, 0.038);

                float hY = 0.50;
                float dy = uv.y - hY;

                vec3 col = mix(twilightBlue, zenith, smoothstep(0.03, 0.42, dy));
                float lavBand = exp(-pow((dy - 0.04) / 0.11, 2.0));
                col = mix(col, mutedLavender, lavBand * 0.72);

                // Diagonal violet/indigo galaxy nebula across sky & void
                vec2 galCoord = vec2((uv.x - 0.48) * 1.1, (uv.y - 0.58) * 1.4);
                float angle = 0.42;
                vec2 rGal = vec2(
                    galCoord.x * cos(angle) - galCoord.y * sin(angle),
                    galCoord.x * sin(angle) + galCoord.y * cos(angle)
                );
                float galBand = exp(-pow(rGal.y / 0.16, 2.0));
                float galNeb = fbm(rGal * 4.2 + vec2(uTime * 0.004, 1.3));
                float galDetail = fbm(rGal * 9.5 - vec2(uTime * 0.006, 2.9));
                float galMask = galBand * smoothstep(-0.35, 0.25, uv.y - 0.30);
                col += vec3(0.18, 0.12, 0.34) * galNeb * galMask * 0.52;
                col += vec3(0.42, 0.22, 0.44) * pow(galDetail, 1.6) * galMask * 0.28;

                // Soft horizon glow behind the gap
                float cx = (uv.x - 0.5) * 1.35;
                float coreBand = exp(-pow(dy / 0.032, 2.0)) * exp(-cx * cx * 1.15);
                float wideGlow = exp(-pow(dy / 0.095, 2.0)) * 0.36;
                float audioMod = 1.0 + uAudioGlow * 0.20;
                col += horizonRose * wideGlow * audioMod;
                col += warmMist * coreBand * (0.30 + uWarmth * 0.16) * audioMod;

                // Silky nocturnal mist
                float mist1 = fbm(vec2(uv.x * 4.2 + uTime * 0.012, uv.y * 7.5 - uTime * 0.005));
                float mist2 = fbm(vec2(uv.x * 7.0 - uTime * 0.015, uv.y * 11.0 + 2.7));
                float mistMask = exp(-pow(dy / 0.14, 2.0));
                col += vec3(0.17, 0.13, 0.31) * mist1 * mistMask * 0.32;
                col += vec3(0.40, 0.22, 0.36) * mist2 * mistMask * (0.12 + uWarmth * 0.09);

                vec3 voidCol = abyss + vec3(0.038, 0.024, 0.082) * galNeb * 0.60;
                col = mix(col, voidCol, smoothstep(-0.015, -0.14, dy));
                fragColor = vec4(col, 1.0);
            }
            """,
        )

        # 2. Multi-Depth Parallax Mist Quad Shader
        self.mist_prog = self.ctx.program(
            vertex_shader="""
            #version 330
            in vec2 in_uv;
            out vec2 vUv;
            uniform mat4 uMVP;
            uniform vec2 uSize;
            void main() {
                vUv = in_uv;
                vec2 p = (in_uv - 0.5) * uSize;
                gl_Position = uMVP * vec4(p, 0.0, 1.0);
            }
            """,
            fragment_shader="""
            #version 330
            in vec2 vUv;
            out vec4 fragColor;
            uniform float uTime;
            uniform float uSpeed;
            uniform float uSeed;
            uniform float uAlpha;
            uniform vec3 uColorA;
            uniform vec3 uColorB;

            float hash(vec2 p) { return fract(sin(dot(p, vec2(41.3, 289.1))) * 43758.5453); }
            float noise(vec2 p) {
                vec2 i = floor(p);
                vec2 f = fract(p);
                f = f * f * (3.0 - 2.0 * f);
                return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x),
                           mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x), f.y);
            }
            void main() {
                float n = noise(vec2(vUv.x * 3.8 + uTime * uSpeed + uSeed, vUv.y * 2.8));
                float n2 = noise(vec2(vUv.x * 6.5 - uTime * (uSpeed * 0.7), vUv.y * 4.5 + uSeed));
                vec2 c = (vUv - 0.5) * 2.0;
                float radial = smoothstep(1.0, 0.15, length(c));
                float d = (n * 0.6 + n2 * 0.4) * radial * radial;
                vec3 col = mix(uColorA, uColorB, smoothstep(0.3, 0.8, n2));
                fragColor = vec4(col, d * uAlpha);
            }
            """,
        )

        # 3. Cosmic Starfield & Sparse Galaxy Dust Points
        self.star_prog = self.ctx.program(
            vertex_shader="""
            #version 330
            in vec3 in_pos;
            in vec2 in_seed;
            in vec3 in_col;
            out float vTwinkle;
            out vec3 vColor;
            uniform mat4 uVP;
            uniform float uTime;
            uniform float uDrift;
            void main() {
                vColor = in_col;
                vec3 pos = in_pos;
                if (uDrift > 0.5) {
                    pos.x = mod(pos.x + uTime * 0.14 * in_seed.y + 14.0, 28.0) - 14.0;
                    pos.y += sin(uTime * 0.42 * in_seed.y + in_seed.x) * 0.22;
                }
                vTwinkle = 0.30 + 0.70 * pow(0.5 + 0.5 * sin(uTime * 1.3 + in_seed.x), 1.6);
                gl_Position = uVP * vec4(pos, 1.0);
                float dist = max(1.0, gl_Position.w);
                gl_PointSize = uDrift > 0.5 ? clamp((34.0 * in_seed.y) / dist, 2.5, 13.0) : (2.6 * in_seed.y);
            }
            """,
            fragment_shader="""
            #version 330
            in float vTwinkle;
            in vec3 vColor;
            out vec4 fragColor;
            uniform float uAlphaScale;
            void main() {
                float d = length(gl_PointCoord - 0.5) * 2.0;
                if (d > 1.0) discard;
                float a = exp(-d * d * 4.2) * vTwinkle * uAlphaScale;
                fragColor = vec4(vColor, a);
            }
            """,
        )

        # 4. Solid Black Shadow Silhouette Shader
        self.sil_prog = self.ctx.program(
            vertex_shader="""
            #version 330
            in vec3 in_pos;
            uniform mat4 uMVP;
            void main() {
                gl_Position = uMVP * vec4(in_pos, 1.0);
            }
            """,
            fragment_shader="""
            #version 330
            out vec4 fragColor;
            void main() {
                fragColor = vec4(0.008, 0.008, 0.022, 1.0);
            }
            """,
        )

        # 5. Delicate Crimson Red String + Traveling Warm Spark
        self.string_prog = self.ctx.program(
            vertex_shader="""
            #version 330
            in vec3 in_pos;
            in vec2 in_uv;
            out vec2 vUv;
            uniform mat4 uVP;
            uniform float uTime;
            uniform float uHalfWidth;
            void main() {
                vUv = in_uv;
                vec3 pos = in_pos;
                float pin = sin(in_uv.x * 3.14159265);
                float swayY = pin * (0.075 * sin(uTime * 1.15 + in_uv.x * 5.2) + 0.032 * cos(uTime * 2.1 - in_uv.x * 9.0));
                float swayZ = pin * 0.045 * sin(uTime * 0.85 + in_uv.x * 3.8);
                pos.y += swayY + (in_uv.y - 0.5) * 2.0 * uHalfWidth;
                pos.z += swayZ;
                gl_Position = uVP * vec4(pos, 1.0);
            }
            """,
            fragment_shader="""
            #version 330
            in vec2 vUv;
            out vec4 fragColor;
            uniform float uBaseAlpha;
            uniform float uSparkPos;
            uniform float uSparkStrength;
            void main() {
                float vDist = abs(vUv.y - 0.5) * 2.0;
                float core = exp(-vDist * vDist * 18.0);
                float halo = exp(-vDist * vDist * 4.5) * 0.30;

                float dSpark = abs(vUv.x - uSparkPos);
                float spark = exp(-dSpark * dSpark * 240.0) * uSparkStrength;
                float sparkTail = exp(-max(0.0, uSparkPos - vUv.x) * 16.0) * step(vUv.x, uSparkPos) * uSparkStrength * 0.50;
                float endFade = smoothstep(0.0, 0.025, vUv.x) * smoothstep(1.0, 0.975, vUv.x);

                vec3 crimson = vec3(0.78, 0.06, 0.14);
                vec3 warmSpark = vec3(1.0, 0.52, 0.44);
                vec3 col = mix(crimson, warmSpark, clamp((spark + sparkTail) * 1.15, 0.0, 1.0));
                float alpha = clamp(((core * 1.25 + halo) * uBaseAlpha + (core + halo) * (spark + sparkTail) * 0.95) * endFade, 0.0, 0.96);
                fragColor = vec4(col, alpha);
            }
            """,
        )

        # 6. GPU Bloom Bright-Pass + Separable Gaussian Blur
        self.bloom_bright_prog = self.ctx.program(
            vertex_shader=quad_vs,
            fragment_shader="""
            #version 330
            in vec2 vUv;
            out vec4 fragColor;
            uniform sampler2D uTex;
            uniform float uThresh;
            void main() {
                vec3 c = texture(uTex, vUv).rgb;
                float luma = dot(c, vec3(0.2126, 0.7152, 0.0722));
                float m = smoothstep(uThresh, uThresh + 0.35, luma);
                fragColor = vec4(c * m, 1.0);
            }
            """,
        )
        self.blur_prog = self.ctx.program(
            vertex_shader=quad_vs,
            fragment_shader="""
            #version 330
            in vec2 vUv;
            out vec4 fragColor;
            uniform sampler2D uTex;
            uniform vec2 uDir;
            void main() {
                float w[5] = float[](0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);
                vec3 res = texture(uTex, vUv).rgb * w[0];
                for (int i = 1; i < 5; i++) {
                    vec2 off = uDir * float(i) * 1.8;
                    res += texture(uTex, vUv + off).rgb * w[i];
                    res += texture(uTex, vUv - off).rgb * w[i];
                }
                fragColor = vec4(res, 1.0);
            }
            """,
        )

        # 7. Final Composite (Bloom + Halation + ACES + 35mm Grain + Vignette + Fade)
        # Note: flips vUv.y in output_fbo? No! Keep OpenGL up-right during lyric draw,
        # OR flip vUv.y in final pass AND draw lyrics flipped! Even cleaner: draw lyrics
        # in normal top-down coords inside a flip pass? Simplest: keep OpenGL normal,
        # render lyrics onto final_fbo, and do a 0.1ms final flip-blit OR flip lyric UV + scene UV!
        # Let's flip scene & bloom Y in final_prog (`uv = vec2(vUv.x, 1.0 - vUv.y)`), and
        # render lyrics with top-down Y directly into final_fbo! Zero CPU flip!
        self.final_prog = self.ctx.program(
            vertex_shader=quad_vs,
            fragment_shader="""
            #version 330
            in vec2 vUv;
            out vec4 fragColor;
            uniform sampler2D uScene;
            uniform sampler2D uBloom;
            uniform float uBloomStr;
            uniform float uHalation;
            uniform float uGrain;
            uniform float uVignette;
            uniform float uFrame;
            uniform float uFade;

            float rand(vec2 co) {
                return fract(sin(dot(co, vec2(12.9898, 78.233))) * 43758.5453);
            }
            vec3 acesFilm(vec3 x) {
                return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
            }
            void main() {
                vec2 uv = vec2(vUv.x, 1.0 - vUv.y);
                vec2 dir = uv - 0.5;
                float dist = length(dir);

                vec3 col = texture(uScene, uv).rgb;
                vec3 bloom = texture(uBloom, uv).rgb;
                col += bloom * uBloomStr;

                float luma = dot(bloom, vec3(0.2126, 0.7152, 0.0722));
                col += vec3(0.95, 0.42, 0.56) * smoothstep(0.25, 0.90, luma) * uHalation;

                col = acesFilm(col * 1.06);
                col = pow(col, vec3(1.0 / 2.2));

                float gNoise = rand(uv * vec2(1080.0, 1920.0) + vec2(uFrame * 17.13, uFrame * 43.7)) - 0.5;
                col += gNoise * uGrain * (0.65 + 0.45 * (1.0 - dist));

                float vig = smoothstep(0.96, 0.28, dist * (1.0 + uVignette * 0.42));
                col *= mix(0.28, 1.0, vig);
                col *= uFade;
                fragColor = vec4(col, 1.0);
            }
            """,
        )

        # 8. GPU Alight Motion Lyric Compositor (Top-Down Direct into flipped final_fbo)
        self.lyric_prog = self.ctx.program(
            vertex_shader="""
            #version 330
            in vec2 in_pos;
            out vec2 vTexUv;
            uniform vec2 uCenterPx;
            uniform vec2 uSizePx;
            uniform float uScale;
            uniform float uTrackStretch;
            uniform float uRotRad;
            void main() {
                vTexUv = in_pos * 0.5 + 0.5;
                vec2 local = in_pos * (uSizePx * 0.5) * vec2(uScale * uTrackStretch, uScale);
                float c = cos(uRotRad);
                float s = sin(uRotRad);
                vec2 rotLocal = vec2(local.x * c - local.y * s, local.x * s + local.y * c);
                vec2 px = uCenterPx + rotLocal;
                vec2 ndc = vec2(px.x / 540.0 - 1.0, px.y / 960.0 - 1.0);
                gl_Position = vec4(ndc, 0.0, 1.0);
            }
            """,
            fragment_shader="""
            #version 330
            in vec2 vTexUv;
            out vec4 fragColor;
            uniform sampler2D uTex;
            uniform vec2 uTexSize;
            uniform float uBlurPx;
            uniform vec2 uDirBlur;
            uniform float uAlpha;
            uniform float uGlowAlpha;
            uniform vec3 uGlowColor;
            uniform float uShadowStr;

            vec4 sampleBlur(vec2 uv, float radPx, vec2 dirPx) {
                if (radPx <= 0.15 && length(dirPx) <= 0.15) return texture(uTex, uv);
                vec2 stepUv = radPx / uTexSize;
                vec2 dirUv = dirPx / uTexSize;
                vec4 acc = texture(uTex, uv) * 0.20;
                acc += texture(uTex, uv + vec2( stepUv.x,  0.0) + dirUv * 0.6) * 0.12;
                acc += texture(uTex, uv + vec2(-stepUv.x,  0.0) - dirUv * 0.6) * 0.12;
                acc += texture(uTex, uv + vec2(0.0,  stepUv.y) + dirUv * 0.3) * 0.12;
                acc += texture(uTex, uv + vec2(0.0, -stepUv.y) - dirUv * 0.3) * 0.12;
                acc += texture(uTex, uv + vec2( stepUv.x,  stepUv.y) * 0.7 + dirUv) * 0.08;
                acc += texture(uTex, uv + vec2(-stepUv.x,  stepUv.y) * 0.7 - dirUv) * 0.08;
                acc += texture(uTex, uv + vec2( stepUv.x, -stepUv.y) * 0.7 + dirUv * 0.4) * 0.08;
                acc += texture(uTex, uv + vec2(-stepUv.x, -stepUv.y) * 0.7 - dirUv * 0.4) * 0.08;
                return acc;
            }

            void main() {
                vec2 uv = vTexUv;
                vec4 sharp = sampleBlur(uv, uBlurPx, uDirBlur);
                vec4 glow = sampleBlur(uv, max(4.2, uBlurPx + 5.2), uDirBlur * 0.5);
                float dropSh = texture(uTex, uv - vec2(2.5, 3.5) / uTexSize).a * uShadowStr;

                vec3 baseTint = mix(uGlowColor, sharp.rgb, clamp(sharp.a * 1.18, 0.0, 1.0));
                float shadowMask = clamp(dropSh * (1.0 - sharp.a), 0.0, 1.0);
                vec3 outCol = mix(baseTint, vec3(0.015, 0.015, 0.04), shadowMask * 0.85);
                float outA = clamp(sharp.a + glow.a * uGlowAlpha + shadowMask * 0.65, 0.0, 1.0) * uAlpha;
                fragColor = vec4(outCol, outA);
            }
            """,
        )

        # 9. 3D Perspective Chasm Grid Lines Shader
        self.grid_prog = self.ctx.program(
            vertex_shader="""
            #version 330
            in vec3 in_pos;
            in float in_center;
            out vec3 vWorldPos;
            out float vCenter;
            uniform mat4 uVP;
            void main() {
                vCenter = in_center;
                vWorldPos = in_pos;
                gl_Position = uVP * vec4(in_pos, 1.0);
            }
            """,
            fragment_shader="""
            #version 330
            in vec3 vWorldPos;
            in float vCenter;
            out vec4 fragColor;
            uniform float uTime;
            uniform float uPulse;
            uniform float uVisibility;
            void main() {
                float distFade = smoothstep(-95.0, -14.0, vWorldPos.z) * smoothstep(38.0, 5.0, vWorldPos.z);
                float pulseWave = 0.55 + 0.45 * sin(vWorldPos.z * 0.22 + uTime * 1.4);
                vec3 lav = vec3(0.45, 0.36, 0.90);
                vec3 rose = vec3(0.92, 0.44, 0.68);
                vec3 col = mix(lav, rose, vCenter * 0.50 + uPulse * 0.30);
                float alpha = distFade * (0.15 + 0.13 * pulseWave + uPulse * 0.14) * uVisibility;
                fragColor = vec4(col, alpha);
            }
            """,
        )

        # 10. Dimensional Obstacle Shaders (Dark Obsidian Body + Crisp Lavender Wireframe Edges)
        self.obs_solid_prog = self.ctx.program(
            vertex_shader="""
            #version 330
            in vec3 in_pos;
            uniform mat4 uMVP;
            void main() {
                gl_Position = uMVP * vec4(in_pos, 1.0);
            }
            """,
            fragment_shader="""
            #version 330
            out vec4 fragColor;
            uniform float uOpacity;
            void main() {
                fragColor = vec4(0.032, 0.025, 0.072, uOpacity);
            }
            """,
        )
        self.obs_edge_prog = self.ctx.program(
            vertex_shader="""
            #version 330
            in vec3 in_pos;
            uniform mat4 uMVP;
            void main() {
                gl_Position = uMVP * vec4(in_pos, 1.0);
            }
            """,
            fragment_shader="""
            #version 330
            out vec4 fragColor;
            uniform float uEdgeAlpha;
            void main() {
                fragColor = vec4(0.75, 0.64, 0.98, uEdgeAlpha);
            }
            """,
        )

        # 11. Shooting Stars Diagonal Meteor Trail Shader
        self.meteor_prog = self.ctx.program(
            vertex_shader="""
            #version 330
            in vec2 in_uv;
            out vec2 vUv;
            uniform mat4 uVP;
            uniform vec3 uHead;
            uniform vec3 uDir;
            uniform float uLen;
            uniform float uWidth;
            void main() {
                vUv = in_uv;
                vec3 side = normalize(cross(uDir, vec3(0.0, 0.0, 1.0)));
                vec3 pos = uHead - uDir * (in_uv.x * uLen) + side * ((in_uv.y - 0.5) * uWidth);
                gl_Position = uVP * vec4(pos, 1.0);
            }
            """,
            fragment_shader="""
            #version 330
            in vec2 vUv;
            out vec4 fragColor;
            uniform float uAlpha;
            uniform vec3 uColor;
            void main() {
                float along = pow(max(0.0, 1.0 - vUv.x), 2.3);
                float crossDist = abs(vUv.y - 0.5) * 2.0;
                float core = exp(-crossDist * crossDist * 14.0);
                float headSpark = exp(-vUv.x * 22.0) * exp(-crossDist * crossDist * 4.5);
                vec3 col = mix(uColor, vec3(1.0, 0.97, 1.0), clamp(headSpark * 1.4, 0.0, 1.0));
                float a = (along * core * 0.90 + headSpark * 1.15) * uAlpha;
                fragColor = vec4(col, a);
            }
            """,
        )

    def _init_geometry(self):
        # Fullscreen quad
        quad_v = np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype=np.float32)
        self.quad_vbo = self.ctx.buffer(quad_v.tobytes())
        self.sky_vao = self.ctx.simple_vertex_array(self.sky_prog, self.quad_vbo, "in_pos")
        self.bright_vao = self.ctx.simple_vertex_array(self.bloom_bright_prog, self.quad_vbo, "in_pos")
        self.blur_vao = self.ctx.simple_vertex_array(self.blur_prog, self.quad_vbo, "in_pos")
        self.final_vao = self.ctx.simple_vertex_array(self.final_prog, self.quad_vbo, "in_pos")
        self.lyric_vao = self.ctx.simple_vertex_array(self.lyric_prog, self.quad_vbo, "in_pos")

        # Mist unit UV quad
        mist_uv = np.array([0, 0, 1, 0, 0, 1, 1, 1], dtype=np.float32)
        self.mist_vbo = self.ctx.buffer(mist_uv.tobytes())
        self.mist_vao = self.ctx.simple_vertex_array(self.mist_prog, self.mist_vbo, "in_uv")
        self.mist_layers = [
            {"z": -52.0, "y": -1.8, "size": (165.0, 22.0), "alpha": 0.070, "speed": 0.018, "seed": 1.4, "ca": (0.23, 0.17, 0.42), "cb": (0.60, 0.32, 0.46)},
            {"z": -26.0, "y": -4.2, "size": (120.0, 16.0), "alpha": 0.055, "speed": 0.028, "seed": 5.2, "ca": (0.20, 0.16, 0.36), "cb": (0.53, 0.28, 0.43)},
            {"z":  -9.0, "y": -6.2, "size": (92.0,  14.0), "alpha": 0.042, "speed": 0.040, "seed": 9.1, "ca": (0.17, 0.14, 0.33), "cb": (0.45, 0.26, 0.41)},
            {"z":   4.0, "y": -1.2, "size": (38.0,   7.5), "alpha": 0.038, "speed": 0.065, "seed": 13.7, "ca": (0.30, 0.23, 0.47), "cb": (0.69, 0.42, 0.56)},
        ]

        # Static solid black cliffs + guy + girl body meshes merged into minimal draw calls
        rng = np.random.default_rng(301)
        static_parts = []
        for side in (-1.0, 1.0):
            v, i = build_box(20.0, 1.2, 6.4)
            static_parts.append(transform_mesh(v, i, mat4_trs((side * 18.6, -0.6, 0.0))))
            v, i = build_box(19.4, 28.0, 5.6)
            static_parts.append(transform_mesh(v, i, mat4_trs((side * 18.8, -14.6, -0.1))))
            for _ in range(10):
                bw = float(1.6 + rng.random() * 3.4)
                bh = float(0.8 + rng.random() * 4.8)
                bd = float(1.8 + rng.random() * 3.8)
                v, i = build_box(bw, bh, bd)
                m = mat4_trs(
                    (side * float(9.3 + rng.random() * 7.5), -0.7 - float(rng.random() * 12.0), float((rng.random() - 0.5) * 4.2)),
                    (0.0, 0.0, float((rng.random() - 0.5) * 0.12)),
                )
                static_parts.append(transform_mesh(v, i, m))

        # Guy silhouette on right cliff (9.12, 0, 0.15)
        gm = mat4_trs((9.12, 0.0, 0.15))
        for z_off in (-0.08, 0.08):
            v, i = build_capsule(0.068, 0.82)
            static_parts.append(transform_mesh(v, i, gm @ mat4_trs((0.0, 0.45, z_off))))
        v, i = build_capsule(0.165, 0.58)
        static_parts.append(transform_mesh(v, i, gm @ mat4_trs((0.0, 1.15, 0.0))))
        v, i = build_cylinder(0.16, 0.24, 0.62)
        static_parts.append(transform_mesh(v, i, gm @ mat4_trs((0.02, 0.75, 0.0))))
        v, i = build_uv_sphere(0.145)
        static_parts.append(transform_mesh(v, i, gm @ mat4_trs((-0.02, 1.66, 0.0), scale=(0.95, 1.08, 0.94))))

        # Girl static legs & arms at (-9.12, 0, 0.15)
        fm = mat4_trs((-9.12, 0.0, 0.15))
        for z_off in (-0.075, 0.075):
            v, i = build_capsule(0.062, 0.34)
            static_parts.append(transform_mesh(v, i, fm @ mat4_trs((0.24, 0.07, z_off), (0, 0, -math.pi * 0.46))))
            v, i = build_capsule(0.048, 0.38)
            static_parts.append(transform_mesh(v, i, fm @ mat4_trs((0.47, -0.18, z_off), (0, 0, 0.12))))
        v, i = build_capsule(0.040, 0.40)
        static_parts.append(transform_mesh(v, i, fm @ mat4_trs((-0.14, 0.24, -0.11), (0, 0, -0.52))))
        v, i = build_capsule(0.040, 0.38)
        static_parts.append(transform_mesh(v, i, fm @ mat4_trs((0.18, 0.34, 0.11), (0, 0, 0.65))))

        sv, si = merge_meshes(static_parts)
        self.static_vao = self.ctx.vertex_array(
            self.sil_prog,
            [(self.ctx.buffer(sv.tobytes()), "3f", "in_pos")],
            self.ctx.buffer(si.tobytes()),
        )

        # Girl dynamic torso + head mesh (animated slight breathing)
        torso_parts = []
        v, i = build_capsule(0.135, 0.44)
        torso_parts.append(transform_mesh(v, i, mat4_trs((0.0, 0.28, 0.0))))
        v, i = build_cylinder(0.04, 0.24, 0.34)
        torso_parts.append(transform_mesh(v, i, mat4_trs((0.03, 0.06, 0.0))))
        v, i = build_cylinder(0.042, 0.052, 0.13)
        torso_parts.append(transform_mesh(v, i, mat4_trs((0.02, 0.58, 0.0))))
        v, i = build_uv_sphere(0.135)
        torso_parts.append(transform_mesh(v, i, mat4_trs((0.04, 0.72, 0.0), scale=(0.95, 1.07, 0.94))))
        tv, ti = merge_meshes(torso_parts)
        self.girl_torso_vao = self.ctx.vertex_array(
            self.sil_prog,
            [(self.ctx.buffer(tv.tobytes()), "3f", "in_pos")],
            self.ctx.buffer(ti.tobytes()),
        )

        # Hair strand unit meshes
        v1, i1 = build_capsule(0.032, 0.22)
        v1, i1 = transform_mesh(v1, i1, mat4_trs((0.0, -0.11, 0.0)))
        self.hair_seg1_vao = self.ctx.vertex_array(
            self.sil_prog, [(self.ctx.buffer(v1.tobytes()), "3f", "in_pos")], self.ctx.buffer(i1.tobytes())
        )
        v2, i2 = build_cylinder(0.032, 0.002, 0.32)
        v2, i2 = transform_mesh(v2, i2, mat4_trs((0.0, -0.16, 0.0)))
        self.hair_seg2_vao = self.ctx.vertex_array(
            self.sil_prog, [(self.ctx.buffer(v2.tobytes()), "3f", "in_pos")], self.ctx.buffer(i2.tobytes())
        )

        # Guy dynamic coat tail
        cv, ci = build_box(0.24, 0.48, 0.22)
        self.coat_vao = self.ctx.vertex_array(
            self.sil_prog, [(self.ctx.buffer(cv.tobytes()), "3f", "in_pos")], self.ctx.buffer(ci.tobytes())
        )

        # Cosmic Stars + Dust VAOs
        srng = np.random.default_rng(4242)
        n_stars = 540
        s_pos = np.zeros((n_stars, 3), dtype=np.float32)
        s_seed = np.zeros((n_stars, 2), dtype=np.float32)
        s_col = np.zeros((n_stars, 3), dtype=np.float32)
        pal = np.array([[0.93, 0.95, 1.0], [0.82, 0.78, 1.0], [1.0, 0.83, 0.89], [0.77, 0.86, 1.0]], dtype=np.float32)
        for k in range(n_stars):
            is_void = k >= 410
            s_pos[k] = [(srng.random() - 0.5) * 230.0, (-42.0 + srng.random() * 38.0) if is_void else (2.5 + srng.random() * 88.0), -98.0 - srng.random() * 14.0]
            s_seed[k] = [srng.random() * 6.283, (0.6 + srng.random() * 0.6) if is_void else (0.8 + srng.random() * 1.3)]
            s_col[k] = pal[int(srng.random() * len(pal))]
        self.star_vao = self.ctx.vertex_array(
            self.star_prog,
            [
                (self.ctx.buffer(s_pos.tobytes()), "3f", "in_pos"),
                (self.ctx.buffer(s_seed.tobytes()), "2f", "in_seed"),
                (self.ctx.buffer(s_col.tobytes()), "3f", "in_col"),
            ],
        )

        # Opening glow sparkles & neon-tinted motes (220 total from t=0)
        n_dust = 220
        d_pos = np.zeros((n_dust, 3), dtype=np.float32)
        d_seed = np.zeros((n_dust, 2), dtype=np.float32)
        d_col = np.zeros((n_dust, 3), dtype=np.float32)
        d_pal = np.array([
            [1.00, 0.68, 0.82],  # soft rose neon
            [0.78, 0.66, 1.00],  # lavender glow
            [0.64, 0.86, 1.00],  # ice cyan sparkle
            [1.00, 0.84, 0.72],  # warm amber mote
        ], dtype=np.float32)
        for k in range(n_dust):
            near = k < 72
            d_pos[k] = [
                (-12.6 + srng.random() * 7.2) if near else ((srng.random() - 0.5) * 32.0),
                (-1.0 + srng.random() * 5.0) if near else (-10.0 + srng.random() * 21.0),
                (-3.0 + srng.random() * 6.5) if near else (-44.0 + srng.random() * 62.0),
            ]
            d_seed[k] = [srng.random() * 6.283, 0.6 + srng.random() * 1.2]
            d_col[k] = d_pal[int(srng.random() * len(d_pal))]
        self.dust_vao = self.ctx.vertex_array(
            self.star_prog,
            [
                (self.ctx.buffer(d_pos.tobytes()), "3f", "in_pos"),
                (self.ctx.buffer(d_seed.tobytes()), "2f", "in_seed"),
                (self.ctx.buffer(d_col.tobytes()), "3f", "in_col"),
            ],
        )

        # 3D Perspective Chasm Grid (floor y=-11.5 + vertical walls x=+-8.62)
        g_pos = []
        g_ctr = []
        for gx in range(-18, 19, 2):
            g_pos.extend([[float(gx), -11.5, -95.0], [float(gx), -11.5, 36.0]])
            cf = 1.0 - smoothstep(0.0, 12.0, abs(float(gx)))
            g_ctr.extend([cf, cf])
        for gz in range(-95, 37, 3):
            g_pos.extend([[-18.0, -11.5, float(gz)], [18.0, -11.5, float(gz)]])
            g_ctr.extend([0.45, 0.45])
        for side in (-1.0, 1.0):
            xw = side * 8.62
            for gy_i in range(7):
                gy = -11.5 + gy_i * 1.75
                g_pos.extend([[xw, gy, -64.0], [xw, gy, 22.0]])
                g_ctr.extend([0.8, 0.8])
            for gz in range(-64, 23, 4):
                g_pos.extend([[xw, -11.5, float(gz)], [xw, -1.0, float(gz)]])
                g_ctr.extend([0.8, 0.8])
        self.grid_vao = self.ctx.vertex_array(
            self.grid_prog,
            [
                (self.ctx.buffer(np.array(g_pos, dtype=np.float32).tobytes()), "3f", "in_pos"),
                (self.ctx.buffer(np.array(g_ctr, dtype=np.float32).tobytes()), "1f", "in_center"),
            ],
        )

        # Floating Dimensional Obstacles (faceted blocks, tetrahedra, octahedra + wireframe edges)
        def make_tetra(r):
            v = np.array([
                [1, 1, 1], [-1, -1, 1], [-1, 1, -1], [1, -1, -1]
            ], dtype=np.float32) * (r / math.sqrt(3.0))
            ti = np.array([0, 1, 2, 0, 3, 1, 0, 2, 3, 1, 3, 2], dtype=np.uint32)
            ei = np.array([0,1, 0,2, 0,3, 1,2, 1,3, 2,3], dtype=np.uint32)
            return v, ti, ei

        def make_octa(r):
            v = np.array([
                [1,0,0], [-1,0,0], [0,1,0], [0,-1,0], [0,0,1], [0,0,-1]
            ], dtype=np.float32) * r
            ti = np.array([
                0,2,4, 4,2,1, 1,2,5, 5,2,0,
                4,3,0, 1,3,4, 5,3,1, 0,3,5
            ], dtype=np.uint32)
            ei = np.array([0,2, 1,2, 4,2, 5,2, 0,3, 1,3, 4,3, 5,3, 0,4, 4,1, 1,5, 5,0], dtype=np.uint32)
            return v, ti, ei

        def make_slab(w, h, d):
            v, ti = build_box(w, h, d)
            cv = np.array([
                [-w/2,-h/2,-d/2], [w/2,-h/2,-d/2], [w/2,h/2,-d/2], [-w/2,h/2,-d/2],
                [-w/2,-h/2, d/2], [w/2,-h/2, d/2], [w/2,h/2, d/2], [-w/2,h/2, d/2],
            ], dtype=np.float32)
            ei = np.array([0,1, 1,2, 2,3, 3,0, 4,5, 5,6, 6,7, 7,4, 0,4, 1,5, 2,6, 3,7], dtype=np.uint32)
            return v, ti, cv, ei

        self.obstacles = []
        orng = np.random.default_rng(909)
        for idx_o in range(42):
            ox = float((orng.random() - 0.5) * 14.2)
            oy = float(-9.5 + orng.random() * 14.5)
            oz = float(-44.0 + orng.random() * 62.0)
            # Keep clear of the close-up shoulder orbit (z > 0.5 & x < -4) and central red-string tracking lane (|y - 0.5| < 1.3 & |z| < 4.5)
            if oz > -1.0 and ox < -4.5:
                oz -= 9.5
            if abs(oy - 0.5) < 1.5 and abs(oz) < 5.0:
                oy += 2.6 if oy >= 0.5 else -3.0

            kind = idx_o % 3
            if kind == 0:
                sv, si, ev, ei = make_slab(float(0.7 + orng.random() * 1.4), float(0.16 + orng.random() * 0.34), float(0.5 + orng.random() * 1.0))
                solid_vao = self.ctx.vertex_array(self.obs_solid_prog, [(self.ctx.buffer(sv.tobytes()), "3f", "in_pos")], self.ctx.buffer(si.tobytes()))
                edge_vao = self.ctx.vertex_array(self.obs_edge_prog, [(self.ctx.buffer(ev.tobytes()), "3f", "in_pos")], self.ctx.buffer(ei.tobytes()))
            elif kind == 1:
                v, ti, ei = make_octa(float(0.32 + orng.random() * 0.55))
                vbo = self.ctx.buffer(v.tobytes())
                solid_vao = self.ctx.vertex_array(self.obs_solid_prog, [(vbo, "3f", "in_pos")], self.ctx.buffer(ti.tobytes()))
                edge_vao = self.ctx.vertex_array(self.obs_edge_prog, [(vbo, "3f", "in_pos")], self.ctx.buffer(ei.tobytes()))
            else:
                v, ti, ei = make_tetra(float(0.36 + orng.random() * 0.52))
                vbo = self.ctx.buffer(v.tobytes())
                solid_vao = self.ctx.vertex_array(self.obs_solid_prog, [(vbo, "3f", "in_pos")], self.ctx.buffer(ti.tobytes()))
                edge_vao = self.ctx.vertex_array(self.obs_edge_prog, [(vbo, "3f", "in_pos")], self.ctx.buffer(ei.tobytes()))

            self.obstacles.append({
                "solid_vao": solid_vao, "edge_vao": edge_vao,
                "pos": (ox, oy, oz),
                "rot_spd": (float((orng.random() - 0.5) * 0.28), float((orng.random() - 0.5) * 0.38), float((orng.random() - 0.5) * 0.22)),
                "phase": float(orng.random() * 6.283),
                "bob_amp": float(0.18 + orng.random() * 0.42),
                "bob_freq": float(0.45 + orng.random() * 0.65),
            })

        # Choreographed Diagonal Shooting Stars across the 60s timeline (own VAO bound to meteor_prog)
        self.meteor_vao = self.ctx.simple_vertex_array(self.meteor_prog, self.mist_vbo, "in_uv")
        self.meteors = [
            {"t0": 1.8,  "dur": 1.50, "start": (-8.0,  11.5, -44.0), "dir": (0.80, -0.60, 0.0), "spd": 22.0, "len": 8.5,  "w": 0.62, "col": (0.94, 0.88, 1.0)},
            {"t0": 7.4,  "dur": 1.50, "start": (-14.0, 14.5, -56.0), "dir": (0.78, -0.62, 0.0), "spd": 26.0, "len": 9.5,  "w": 0.68, "col": (1.0,  0.78, 0.92)},
            {"t0": 13.5, "dur": 1.55, "start": ( 10.0, 17.5, -64.0), "dir": (-0.80,-0.60, 0.0), "spd": 30.0, "len": 11.0, "w": 0.74, "col": (0.82, 0.92, 1.0)},
            {"t0": 19.2, "dur": 1.50, "start": (-18.0, 19.5, -66.0), "dir": (0.84, -0.54, 0.0), "spd": 30.0, "len": 10.5, "w": 0.72, "col": (1.0,  0.82, 0.94)},
            {"t0": 25.0, "dur": 1.55, "start": ( -8.0, 21.0, -68.0), "dir": (0.76, -0.65, 0.0), "spd": 32.0, "len": 11.5, "w": 0.76, "col": (0.90, 0.84, 1.0)},
            {"t0": 30.8, "dur": 1.50, "start": ( 16.0, 19.0, -64.0), "dir": (-0.82,-0.57, 0.0), "spd": 30.0, "len": 10.5, "w": 0.72, "col": (1.0,  0.76, 0.88)},
            {"t0": 36.4, "dur": 1.55, "start": (-16.0, 17.0, -60.0), "dir": (0.85, -0.52, 0.0), "spd": 29.0, "len": 10.0, "w": 0.70, "col": (0.86, 0.94, 1.0)},
            {"t0": 41.8, "dur": 1.45, "start": (  4.0, 14.0, -52.0), "dir": (-0.79,-0.61, 0.0), "spd": 26.0, "len": 9.0,  "w": 0.65, "col": (1.0,  0.86, 0.94)},
            {"t0": 47.4, "dur": 1.45, "start": (-10.0, 11.5, -48.0), "dir": (0.86, -0.51, 0.0), "spd": 25.0, "len": 8.5,  "w": 0.62, "col": (0.95, 0.90, 1.0)},
            {"t0": 53.0, "dur": 1.70, "start": (-18.0, 22.0, -70.0), "dir": (0.81, -0.58, 0.0), "spd": 32.0, "len": 13.0, "w": 0.85, "col": (1.0,  0.80, 0.94)},
            {"t0": 56.2, "dur": 1.70, "start": ( 18.0, 24.0, -72.0), "dir": (-0.80,-0.60, 0.0), "spd": 32.0, "len": 13.0, "w": 0.85, "col": (0.86, 0.92, 1.0)},
        ]

        # Red string catenary ribbon (240 segments)
        segs = 240
        r_pos = np.zeros(((segs + 1) * 2, 3), dtype=np.float32)
        r_uv = np.zeros(((segs + 1) * 2, 2), dtype=np.float32)
        r_idx = []
        for i in range(segs + 1):
            u = i / segs
            x = -8.92 + (17.84 * u)
            yb = (0.46 + 0.50 * u) - 0.72 * math.sin(u * math.pi)
            for s in range(2):
                r_pos[i * 2 + s] = [x, yb, 0.16]
                r_uv[i * 2 + s] = [u, float(s)]
            if i < segs:
                a = i * 2
                r_idx.extend([a, a + 1, a + 2, a + 1, a + 3, a + 2])
        self.string_vao = self.ctx.vertex_array(
            self.string_prog,
            [
                (self.ctx.buffer(r_pos.tobytes()), "3f", "in_pos"),
                (self.ctx.buffer(r_uv.tobytes()), "2f", "in_uv"),
            ],
            self.ctx.buffer(np.array(r_idx, dtype=np.uint32).tobytes()),
        )

    def _init_typography_textures(self):
        title_f = resolve_font("PlayfairDisplay.ttf", FONT_SERIF, 40, 400)
        sub_f = resolve_font("Montserrat.ttf", FONT_SANS_LIGHT, 15, 300)
        self.title_main_tex = render_text_texture(
            self.ctx, "ABOUT YOU", title_f, (255, 232, 242, 245), box_w=960, box_h=96, letter_spacing=18
        )
        self.title_sub_tex = render_text_texture(
            self.ctx, "THE UNFILLABLE GAP", sub_f, (210, 202, 246, 205), box_w=960, box_h=64, letter_spacing=8
        )

        self.cue_textures = []
        for cue in LYRIC_CUES:
            fname, fback, fsize, fweight, ftrack = cue["main_font"]
            mf = resolve_font(fname, fback, fsize, fweight)
            mt = render_text_texture(
                self.ctx, cue["main"], mf, (255, 251, 254, 250), box_w=980, box_h=120, letter_spacing=ftrack
            )

            at = None
            if cue["accent"]:
                aname, aback, asize, aweight, atrack = cue["acc_font"]
                af = resolve_font(aname, aback, asize, aweight)
                at = render_text_texture(
                    self.ctx, cue["accent"], af, (255, 234, 244, 252), box_w=980, box_h=115, letter_spacing=atrack
                )
            self.cue_textures.append((mt, at))

    def _sample_audio(self, t: float) -> dict:
        frames = self.analysis["frames"]
        idx_f = clamp(t * self.analysis["fps"], 0.0, len(frames) - 1)
        i0 = int(idx_f)
        i1 = min(len(frames) - 1, i0 + 1)
        frac = idx_f - i0
        a, b = frames[i0], frames[i1]
        kick_imp = 0.0
        for kt in self.kick_times:
            dt = t - kt
            if 0.0 <= dt < 0.45:
                kick_imp = max(kick_imp, math.exp(-dt * 8.5))
        return {
            "rms": a["rms_norm"] * (1.0 - frac) + b["rms_norm"] * frac,
            "sub": a["sub_norm"] * (1.0 - frac) + b["sub_norm"] * frac,
            "mid": a["mid_norm"] * (1.0 - frac) + b["mid_norm"] * frac,
            "high": a["high_norm"] * (1.0 - frac) + b["high_norm"] * frac,
            "kick_imp": kick_imp,
        }

    def _draw_text_quad(
        self,
        tex_info,
        center_x: float,
        center_y: float,
        scale: float,
        track_stretch: float,
        rot_deg: float,
        blur_px: float,
        dir_blur: tuple[float, float],
        alpha: float,
        glow_alpha: float,
        glow_col: tuple[float, float, float] = (0.95, 0.50, 0.72),
        shadow_str: float = 0.55,
    ):
        if alpha <= 0.002:
            return
        tex, bw, bh = tex_info
        tex.use(location=0)
        self.lyric_prog["uTex"].value = 0
        self.lyric_prog["uTexSize"].value = (float(bw), float(bh))
        self.lyric_prog["uCenterPx"].value = (float(center_x), float(center_y))
        self.lyric_prog["uSizePx"].value = (float(bw), float(bh))
        self.lyric_prog["uScale"].value = float(scale)
        self.lyric_prog["uTrackStretch"].value = float(track_stretch)
        self.lyric_prog["uRotRad"].value = math.radians(rot_deg)
        self.lyric_prog["uBlurPx"].value = float(blur_px)
        self.lyric_prog["uDirBlur"].value = (float(dir_blur[0]), float(dir_blur[1]))
        self.lyric_prog["uAlpha"].value = float(alpha)
        self.lyric_prog["uGlowAlpha"].value = float(glow_alpha)
        self.lyric_prog["uGlowColor"].value = glow_col
        self.lyric_prog["uShadowStr"].value = float(shadow_str)
        self.lyric_vao.render(moderngl.TRIANGLE_STRIP)

    @staticmethod
    def _eval_motion_preset(preset: str, t: float, cue: dict, aud: dict) -> dict:
        in_raw = clamp((t - cue["start"]) / cue["in_d"], 0.0, 1.0)
        out_raw = clamp((t - (cue["end"] - cue["out_d"])) / cue["out_d"], 0.0, 1.0)
        life = clamp((t - cue["start"]) / max(0.1, cue["end"] - cue["start"]), 0.0, 1.0)

        in_q = ease_out_quart(in_raw)
        in_back = ease_out_back(in_raw, overshoot=1.75)
        out_c = ease_in_cubic(out_raw)

        dx, dy, scale, track, rot_off = 0.0, 0.0, 1.0, 1.0, 0.0
        blur_px = (1.0 - in_q) * 7.0 + out_c * 7.5
        dir_blur = (0.0, 0.0)

        if preset == "zoom_punch_overshoot":
            # Fast zoom-in punch with overshoot (1.24 -> 0.98 -> 1.00) + calm float + zoom-out snap
            scale = (1.24 - 0.24 * in_back) * (1.0 - 0.12 * out_c + aud["kick_imp"] * 0.015)
            dy = math.sin(t * 1.45 + cue["start"]) * 3.0 - out_c * 14.0
            track = 1.0 + life * 0.03
        elif preset == "whip_left":
            # Directional whip-in from left with horizontal stretch + motion blur streak
            dx = -(1.0 - in_back) * 145.0 + out_c * 130.0
            dy = math.sin(t * 1.3 + cue["start"]) * 2.5
            scale = 1.0 + aud["kick_imp"] * 0.012
            track = (1.0 + (1.0 - in_q) * 0.16) + out_c * 0.12
            dir_blur = (((1.0 - in_q) + out_c) * 18.0, 0.0)
            blur_px *= 0.45
        elif preset == "whip_right":
            # Directional whip-in from right -> slow drift -> slide-down dissolve
            dx = (1.0 - in_back) * 145.0 - out_c * 95.0
            dy = out_c * 24.0 + math.cos(t * 1.3 + cue["start"]) * 2.5
            track = 1.0 + (1.0 - in_q) * 0.15
            dir_blur = (((1.0 - in_q) + out_c * 0.8) * 16.0, out_c * 6.0)
            blur_px *= 0.50
        elif preset == "tracking_swell":
            # Smooth pop-in -> pronounced letter-spacing tracking pull & gentle swell
            scale = (0.90 + 0.10 * in_q) * (1.0 + life * 0.055 + out_c * 0.04)
            track = 0.94 + in_q * 0.04 + life * 0.11
            dy = (1.0 - in_q) * 14.0 - life * 5.0 - out_c * 16.0
        elif preset == "tilt_drop_pop":
            # Snappy vertical drop-in with subtle rotation settle
            dy = -(1.0 - in_back) * 42.0 + out_c * 26.0 + math.sin(t * 1.5) * 2.5
            rot_off = -(1.0 - in_back) * 3.6 + out_c * 2.2
            scale = (0.94 + 0.06 * in_back) * (1.0 - 0.06 * out_c)
            dir_blur = (0.0, ((1.0 - in_q) + out_c) * 10.0)

        alpha = clamp(in_q * (1.0 - out_c), 0.0, 1.0) * 0.96
        return {
            "dx": dx, "dy": dy, "scale": scale, "track": track,
            "rot_deg": cue["rot_deg"] + rot_off, "blur_px": blur_px,
            "dir_blur": dir_blur, "alpha": alpha, "out_c": out_c,
        }

    def render_frame(self, frame_idx: int) -> bytes:
        t = frame_idx / float(FPS)
        aud = self._sample_audio(t)

        cam_pos = eval_timed_spline(CAM_POS_KEYS, t)
        cam_look = eval_timed_spline(CAM_LOOK_KEYS, t)
        proj = mat4_perspective(44.0, WIDTH / float(HEIGHT), 0.1, 360.0)
        view = mat4_look_at(cam_pos, cam_look)
        vp = proj @ view
        vp_bytes = vp.T.tobytes()

        # --- Pass 1: HDR 3D Scene ---
        self.scene_fbo.use()
        self.ctx.viewport = (0, 0, WIDTH, HEIGHT)
        self.ctx.clear(0.01, 0.015, 0.05, 1.0, depth=1.0)

        # 1a. Sky + Galaxy Nebula
        self.ctx.disable(moderngl.DEPTH_TEST | moderngl.BLEND)
        self.sky_prog["uTime"].value = t
        self.sky_prog["uPhaseShift"].value = smoothstep(8.0, 46.0, t)
        self.sky_prog["uWarmth"].value = smoothstep(18.0, 52.0, t)
        self.sky_prog["uAudioGlow"].value = aud["rms"] * 0.65 + aud["kick_imp"] * 0.35
        self.sky_prog["uCamOffset"].value = (float(cam_pos[0]) * 0.08, float(cam_pos[1]) * 0.08)
        self.sky_vao.render(moderngl.TRIANGLE_STRIP)

        # 1b. Multi-Depth Parallax Mist Layers
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE)
        for ml in self.mist_layers:
            mvp = vp @ mat4_trs((0.0, ml["y"], ml["z"]))
            self.mist_prog["uMVP"].write(mvp.T.tobytes())
            self.mist_prog["uSize"].value = ml["size"]
            self.mist_prog["uTime"].value = t
            self.mist_prog["uSpeed"].value = ml["speed"]
            self.mist_prog["uSeed"].value = ml["seed"]
            self.mist_prog["uAlpha"].value = ml["alpha"]
            self.mist_prog["uColorA"].value = ml["ca"]
            self.mist_prog["uColorB"].value = ml["cb"]
            self.mist_vao.render(moderngl.TRIANGLE_STRIP)

        # 1c. Cosmic Stars + Opening Glow Sparkles + Diagonal Shooting Stars
        self.ctx.enable(moderngl.PROGRAM_POINT_SIZE)
        self.star_prog["uVP"].write(vp_bytes)
        self.star_prog["uTime"].value = t
        self.star_prog["uDrift"].value = 0.0
        self.star_prog["uAlphaScale"].value = 0.84
        self.star_vao.render(moderngl.POINTS)

        self.star_prog["uDrift"].value = 1.0
        self.star_prog["uAlphaScale"].value = 0.86 + 0.18 * aud["high"]
        self.dust_vao.render(moderngl.POINTS)

        # Diagonal Shooting Stars streaking across sky & gap
        self.meteor_prog["uVP"].write(vp_bytes)
        for met in self.meteors:
            dt = t - met["t0"]
            if 0.0 <= dt <= met["dur"]:
                p = dt / met["dur"]
                fade = smoothstep(0.0, 0.15, p) * (1.0 - smoothstep(0.65, 1.0, p))
                dvec = np.array(met["dir"], dtype=np.float32)
                dvec /= np.linalg.norm(dvec)
                head = np.array(met["start"], dtype=np.float32) + dvec * (dt * met["spd"])
                self.meteor_prog["uHead"].value = tuple(float(x) for x in head)
                self.meteor_prog["uDir"].value = tuple(float(x) for x in dvec)
                self.meteor_prog["uLen"].value = met["len"]
                self.meteor_prog["uWidth"].value = met["w"]
                self.meteor_prog["uAlpha"].value = fade * 1.35
                self.meteor_prog["uColor"].value = met["col"]
                self.meteor_vao.render(moderngl.TRIANGLE_STRIP)

        # 1d. 3D Perspective Chasm Floor & Wall Grid
        self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE)
        self.grid_prog["uVP"].write(vp_bytes)
        self.grid_prog["uTime"].value = t
        self.grid_prog["uPulse"].value = aud["sub"] * 0.45 + aud["kick_imp"] * 0.35
        self.grid_prog["uVisibility"].value = 0.32 + 0.68 * smoothstep(6.0, 32.0, t)
        self.grid_vao.render(moderngl.LINES)

        # 1e. Solid Black Shadow Silhouettes & Cliffs + Floating Dimensional Obstacles
        self.ctx.disable(moderngl.BLEND)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.depth_mask = True

        self.sil_prog["uMVP"].write(vp_bytes)
        self.static_vao.render(moderngl.TRIANGLES)

        # Floating Dimensional Obstacles (gradually increasing presence)
        obs_presence = 0.40 + 0.60 * smoothstep(5.0, 34.0, t)
        self.obs_solid_prog["uOpacity"].value = 1.0
        for obs in self.obstacles:
            ox, oy, oz = obs["pos"]
            by = oy + math.sin(t * obs["bob_freq"] + obs["phase"]) * obs["bob_amp"] + aud["sub"] * 0.22
            rx, ry, rz = (
                obs["rot_spd"][0] * t + obs["phase"],
                obs["rot_spd"][1] * t + obs["phase"],
                obs["rot_spd"][2] * t,
            )
            om = mat4_trs((ox, by, oz), (rx, ry, rz))
            omvp = (vp @ om).T.tobytes()
            self.obs_solid_prog["uMVP"].write(omvp)
            obs["solid_vao"].render(moderngl.TRIANGLES)

        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
        self.obs_edge_prog["uEdgeAlpha"].value = (0.34 + 0.24 * aud["mid"] + 0.16 * aud["kick_imp"]) * obs_presence
        for obs in self.obstacles:
            ox, oy, oz = obs["pos"]
            by = oy + math.sin(t * obs["bob_freq"] + obs["phase"]) * obs["bob_amp"] + aud["sub"] * 0.22
            rx, ry, rz = (
                obs["rot_spd"][0] * t + obs["phase"],
                obs["rot_spd"][1] * t + obs["phase"],
                obs["rot_spd"][2] * t,
            )
            om = mat4_trs((ox, by, oz), (rx, ry, rz), (1.015, 1.015, 1.015))
            self.obs_edge_prog["uMVP"].write((vp @ om).T.tobytes())
            obs["edge_vao"].render(moderngl.LINES)
        self.ctx.disable(moderngl.BLEND)

        # Girl torso + swaying hair strands
        torso_m = mat4_trs((-9.12, 0.0, 0.15)) @ mat4_trs((0.0, 0.25, 0.0), (0.0, 0.0, -0.12 + math.sin(t * 1.2) * 0.014))
        self.sil_prog["uMVP"].write((vp @ torso_m).T.tobytes())
        self.girl_torso_vao.render(moderngl.TRIANGLES)

        for i in range(9):
            base_z = -0.18 - (i % 3) * 0.07
            wave = math.sin(t * 2.6 + i * 0.72) * (0.055 + aud["mid"] * 0.04)
            strand_m = torso_m @ mat4_trs(
                (-0.04 - (i % 3) * 0.02, 0.76 - i * 0.012, ((i - 4) / 4.5) * 0.10),
                (0.0, 0.0, base_z + wave),
            )
            self.sil_prog["uMVP"].write((vp @ strand_m).T.tobytes())
            self.hair_seg1_vao.render(moderngl.TRIANGLES)

            tip_m = strand_m @ mat4_trs((0.0, -0.22, 0.0), (0.0, 0.0, -0.14 + math.sin(t * 3.6 + i * 0.72 - 0.8) * 0.065))
            self.sil_prog["uMVP"].write((vp @ tip_m).T.tobytes())
            self.hair_seg2_vao.render(moderngl.TRIANGLES)

        # Guy subtle coat tail sway
        coat_m = mat4_trs((9.12, 0.0, 0.15)) @ mat4_trs((0.12, 0.68, 0.0), (0.0, 0.0, 0.14 + math.sin(t * 2.2) * 0.045))
        self.sil_prog["uMVP"].write((vp @ coat_m).T.tobytes())
        self.coat_vao.render(moderngl.TRIANGLES)

        # 1e. Delicate Crimson Red String + Traveling Warm Spark (0:45-0:54 synced to camera tracking!)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
        self.ctx.depth_mask = False

        dist_factor = clamp(float(cam_pos[2]) / 54.0, 0.18, 1.05)
        self.string_prog["uVP"].write(vp_bytes)
        self.string_prog["uTime"].value = t
        self.string_prog["uHalfWidth"].value = 0.044 * (0.36 + 0.64 * dist_factor)
        self.string_prog["uBaseAlpha"].value = 0.28 + 0.44 * smoothstep(8.0, 48.0, t) + aud["mid"] * 0.08

        if t < 44.5:
            # Gentle early ambient drift pulse across 18s-44s
            if t >= 18.0:
                cyc = ((t - 18.0) % 6.0) / 6.0
                spark_pos = -0.05 + cyc * 1.12
                spark_str = 0.25 + 0.25 * smoothstep(18.0, 42.0, t)
            else:
                spark_pos, spark_str = -0.3, 0.0
        elif t <= 53.8:
            # Ending 0:45-0:54 tracking shot: spark travels 1:1 with the drone camera across the gap!
            u_track = clamp((t - 45.0) / 8.2, 0.0, 1.0)
            spark_pos = u_track
            spark_str = 0.95 + aud["kick_imp"] * 0.30
        else:
            # Soft warm afterglow pulse settling on the wide shot
            spark_pos = 1.0 - clamp((t - 53.8) / 6.2, 0.0, 0.5) * 0.15
            spark_str = 0.55 * (1.0 - smoothstep(55.5, 59.5, t))

        self.string_prog["uSparkPos"].value = spark_pos
        self.string_prog["uSparkStrength"].value = spark_str
        self.string_vao.render(moderngl.TRIANGLES)
        self.ctx.depth_mask = True

        # --- Pass 2: GPU Half-Res Separable Bloom ---
        self.ctx.disable(moderngl.DEPTH_TEST | moderngl.BLEND)
        bw, bh = WIDTH // 2, HEIGHT // 2
        self.ctx.viewport = (0, 0, bw, bh)

        self.bloom_fbo_a.use()
        self.scene_tex.use(location=0)
        self.bloom_bright_prog["uTex"].value = 0
        self.bloom_bright_prog["uThresh"].value = 0.64
        self.bright_vao.render(moderngl.TRIANGLE_STRIP)

        # Horizontal blur A -> B
        self.bloom_fbo_b.use()
        self.bloom_tex_a.use(location=0)
        self.blur_prog["uTex"].value = 0
        self.blur_prog["uDir"].value = (1.0 / bw, 0.0)
        self.blur_vao.render(moderngl.TRIANGLE_STRIP)

        # Vertical blur B -> A
        self.bloom_fbo_a.use()
        self.bloom_tex_b.use(location=0)
        self.blur_prog["uDir"].value = (0.0, 1.0 / bh)
        self.blur_vao.render(moderngl.TRIANGLE_STRIP)

        # --- Pass 3: Final Composite + Top-Down Flip + Alight Motion GPU Lyrics ---
        self.final_fbo.use()
        self.ctx.viewport = (0, 0, WIDTH, HEIGHT)
        self.scene_tex.use(location=0)
        self.bloom_tex_a.use(location=1)
        self.final_prog["uScene"].value = 0
        self.final_prog["uBloom"].value = 1
        self.final_prog["uBloomStr"].value = 0.34 + aud["mid"] * 0.12 + aud["kick_imp"] * 0.08
        self.final_prog["uHalation"].value = 0.13
        self.final_prog["uGrain"].value = 0.030
        self.final_prog["uVignette"].value = 0.62
        self.final_prog["uFrame"].value = float(frame_idx)
        fade_in = smoothstep(0.0, 0.6, t)
        fade_out = 1.0 - smoothstep(58.1, 60.0, t)
        self.final_prog["uFade"].value = fade_in * fade_out
        self.final_vao.render(moderngl.TRIANGLE_STRIP)

        # Blend Alight Motion typography on GPU
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)

        # Title card tucked cleanly in upper sky during final wide reveal (51.0s -> 58.6s)
        if 51.0 <= t <= 58.6:
            t_in = ease_out_quart((t - 51.0) / 1.2)
            t_out = ease_in_cubic((t - 57.0) / 1.6)
            ta = t_in * (1.0 - t_out) * 0.82
            t_blur = (1.0 - t_in) * 6.0 + t_out * 6.0
            t_scale = 0.95 + 0.05 * t_in
            ty = 185.0 + (1.0 - t_in) * 14.0 - t_out * 10.0
            self._draw_text_quad(self.title_main_tex, 540.0, ty, t_scale, 1.0, 0.0, t_blur, (0.0, 0.0), ta, 0.42, (0.95, 0.50, 0.72), 0.55)
            self._draw_text_quad(self.title_sub_tex, 540.0, ty + 48.0, t_scale, 1.0, 0.0, t_blur, (0.0, 0.0), ta * 0.85, 0.28, (0.70, 0.62, 1.0), 0.45)

        # Active Alight Motion lyric cue
        for idx, cue in enumerate(LYRIC_CUES):
            if cue["start"] <= t <= cue["end"]:
                st = STYLE_PRESETS[cue["style"]]
                m = self._eval_motion_preset(cue["motion"], t, cue, aud)
                glow_a = st["glow_a"] + aud["mid"] * 0.14 + aud["kick_imp"] * 0.08

                mt, at = self.cue_textures[idx]
                cx = cue["cx"] + m["dx"]
                cy = cue["cy"] + m["dy"]
                self._draw_text_quad(
                    mt, cx, cy, m["scale"], m["track"], m["rot_deg"],
                    m["blur_px"], m["dir_blur"], m["alpha"], glow_a, st["glow_col"], st["shadow"]
                )

                if at is not None:
                    acc_raw = clamp((t - cue["acc_start"]) / cue["acc_d"], 0.0, 1.0)
                    acc_back = ease_out_back(acc_raw, overshoot=1.85)
                    acc_q = ease_out_quart(acc_raw)
                    acc_a = clamp(acc_q * (1.0 - m["out_c"]), 0.0, 1.0) * 0.97
                    acc_blur = (1.0 - acc_q) * 7.0 + m["out_c"] * 7.0
                    # Independent accent pop + emotional tracking swell
                    acc_life = clamp((t - cue["acc_start"]) / max(0.2, cue["end"] - cue["acc_start"]), 0.0, 1.0)
                    acc_sc = (0.86 + 0.14 * acc_back) * (1.0 + acc_life * 0.075 - m["out_c"] * 0.06)
                    acc_track = 1.0 + acc_life * 0.085
                    acc_y = cy + cue["acc_dy"] + (1.0 - acc_back) * 12.0
                    self._draw_text_quad(
                        at, cx + 10.0, acc_y, acc_sc, acc_track, m["rot_deg"] * 0.65,
                        acc_blur, (0.0, 0.0), acc_a, glow_a * 1.15, st["glow_col"], st["shadow"]
                    )
                break

        return self.final_fbo.read(components=3, alignment=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true", help="Render 6 key PNGs to inspect orbit, lyrics, and ending tracking shot")
    parser.add_argument("--test-seconds", type=float, default=0.0, help="Run a short GPU + NVENC test render (e.g. 5s) and report GPU vs CPU utilization")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    gpu_renderer = RTX3050Renderer()

    if args.preview:
        times = [1.5, 2.8, 14.2, 24.0, 33.2, 45.2, 48.8, 53.9, 57.2]
        for ts in times:
            f_idx = min(TOTAL_FRAMES - 1, int(round(ts * FPS)))
            rgb = gpu_renderer.render_frame(f_idx)
            img = Image.frombytes("RGB", (WIDTH, HEIGHT), rgb)
            out_png = os.path.join(OUT_DIR, f"gpu_preview_{ts:05.2f}s.png")
            img.save(out_png)
            print(f"Saved GPU preview {f_idx} ({ts:.2f}s) -> {out_png}", flush=True)
        return

    enc_name, enc_flags = select_video_encoder()
    print(f"Selected FFmpeg encoder: {enc_name} ({' '.join(enc_flags)})", flush=True)

    is_test = args.test_seconds > 0.0
    if is_test:
        # Render ending tracking sequence (45s -> 45s + test_seconds) so we test both GPU+NVENC & ending shot!
        start_frame = int(45.0 * FPS)
        n_frames = min(TOTAL_FRAMES - start_frame, int(round(args.test_seconds * FPS)))
        out_mp4 = os.path.join(OUT_DIR, "test_rtx3050_5s.mp4")
        tmp_mp4 = out_mp4
        audio_ss = ["-ss", "45.0", "-t", str(args.test_seconds)]
    else:
        start_frame = 0
        n_frames = TOTAL_FRAMES
        out_mp4 = os.path.join(OUT_DIR, "about_you_reel.mp4")
        tmp_mp4 = os.path.join(OUT_DIR, ".about_you_reel.tmp.mp4")
        audio_ss = []

    ffmpeg_log = os.path.join(OUT_DIR, "ffmpeg_gpu.log")
    cmd = [
        FFMPEG_BIN, "-y",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{WIDTH}x{HEIGHT}",
        "-r", str(FPS),
        "-i", "-",
        *audio_ss,
        "-i", AUDIO_WAV,
        *enc_flags,
        "-c:a", "aac",
        "-b:a", "256k",
        "-shortest",
        "-movflags", "+faststart",
        tmp_mp4,
    ]

    mon = PerfMonitor(os.getpid())
    mon.start()
    t0 = time.time()

    with open(ffmpeg_log, "wb") as log_fh:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=log_fh, stderr=subprocess.STDOUT)
        try:
            for offset in range(n_frames):
                f_idx = start_frame + offset
                raw_rgb = gpu_renderer.render_frame(f_idx)
                proc.stdin.write(raw_rgb)
                if (offset + 1) % 240 == 0 or offset == n_frames - 1:
                    el = time.time() - t0
                    fps_rate = (offset + 1) / max(el, 1e-6)
                    eta = (n_frames - (offset + 1)) / max(fps_rate, 1e-6)
                    print(
                        f"Rendered {offset + 1}/{n_frames} frames @ {FPS}fps target "
                        f"({fps_rate:.1f} render-fps, elapsed {el:.1f}s, ETA {eta:.1f}s)",
                        flush=True,
                    )
        finally:
            if proc.stdin:
                proc.stdin.close()
        rc = proc.wait()

    mon.stop()
    if rc != 0:
        with open(ffmpeg_log, "r", encoding="utf-8", errors="replace") as lf:
            print(lf.read(), flush=True)
        raise RuntimeError(f"FFmpeg failed with code {rc}")

    if not is_test:
        os.replace(tmp_mp4, out_mp4)

    total_el = time.time() - t0
    print(f"Done -> {out_mp4} ({n_frames} frames in {total_el:.1f}s, avg {n_frames/total_el:.1f} fps)", flush=True)
    print("Telemetry:", mon.summary(), flush=True)


if __name__ == "__main__":
    main()

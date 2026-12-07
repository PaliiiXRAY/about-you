"""
Render 1080x1920 @ 60fps Three.js frames via headless Chromium (Playwright)
and pipe directly into ffmpeg-static alongside audio/track.wav to produce
output/about_you_reel.mp4.

Supports --preview to render 6 key story frames for visual verification.
"""

import argparse
import functools
import http.server
import json
import os
import socketserver
import subprocess
import sys
import threading
import time
from playwright.sync_api import sync_playwright

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(ROOT, "output")
FFMPEG_BIN = os.path.join(ROOT, "node_modules", "ffmpeg-static", "ffmpeg.exe")
AUDIO_WAV = os.path.join(ROOT, "audio", "reel_60s.wav")
ANALYSIS_JSON = os.path.join(ROOT, "audio", "analysis_60s.json")


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass


def start_static_server(directory: str) -> tuple[socketserver.TCPServer, int]:
    handler = functools.partial(QuietHandler, directory=directory)
    httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, port


def launch_browser(p):
    launch_args = [
        "--no-sandbox",
        "--ignore-gpu-blocklist",
        "--enable-webgl",
        "--disable-background-timer-throttling",
        "--disable-renderer-backgrounding",
    ]
    for channel in ("chrome", "msedge", None):
        try:
            kwargs = {"headless": True, "args": launch_args}
            if channel:
                kwargs["channel"] = channel
            browser = p.chromium.launch(**kwargs)
            print(f"Launched Chromium browser (channel={channel or 'bundled'})", flush=True)
            return browser
        except Exception as exc:
            print(f"Browser channel={channel} unavailable: {exc}", flush=True)
    raise RuntimeError("No Chromium browser could be launched via Playwright")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true", help="Render 6 keyframe PNGs only")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(ANALYSIS_JSON, "r", encoding="utf-8") as f:
        analysis = json.load(f)
    total_frames = int(analysis["n_frames"])
    fps = int(analysis["fps"])

    httpd, port = start_static_server(ROOT)
    url = f"http://127.0.0.1:{port}/renderer/index.html"
    print(f"Serving workspace at {url}", flush=True)

    errors = []
    with sync_playwright() as p:
        browser = launch_browser(p)
        context = browser.new_context(
            viewport={"width": 1080, "height": 1920},
            device_scale_factor=1,
        )
        page = context.new_page()
        page.on("pageerror", lambda err: errors.append(f"PAGEERROR: {err}"))
        page.on(
            "console",
            lambda msg: errors.append(f"CONSOLE[{msg.type}]: {msg.text}")
            if msg.type == "error"
            else None,
        )

        page.goto(url, wait_until="networkidle")
        page.wait_for_function("window.sceneReady === true", timeout=30000)

        if args.preview:
            preview_times = [1.2, 6.0, 15.0, 33.2, 44.3, 56.2]
            for t_s in preview_times:
                f_idx = min(total_frames - 1, int(round(t_s * fps)))
                page.evaluate(f"window.renderFrame({f_idx})")
                out_png = os.path.join(OUT_DIR, f"preview_{t_s:05.2f}s.png")
                page.screenshot(path=out_png, type="png")
                print(f"Saved preview frame {f_idx} ({t_s:.2f}s) -> {out_png}", flush=True)
        else:
            if not os.path.exists(FFMPEG_BIN):
                raise FileNotFoundError(f"ffmpeg-static not found at {FFMPEG_BIN}")
            out_mp4 = os.path.join(OUT_DIR, "about_you_reel.mp4")
            tmp_mp4 = os.path.join(OUT_DIR, ".about_you_reel.tmp.mp4")
            ffmpeg_log = os.path.join(OUT_DIR, "ffmpeg.log")

            cmd = [
                FFMPEG_BIN,
                "-y",
                "-f", "image2pipe",
                "-vcodec", "mjpeg",
                "-r", str(fps),
                "-i", "-",
                "-i", AUDIO_WAV,
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                "-profile:v", "high",
                "-crf", "16",
                "-preset", "medium",
                "-c:a", "aac",
                "-b:a", "256k",
                "-shortest",
                "-movflags", "+faststart",
                tmp_mp4,
            ]
            print("Starting ffmpeg mux pipeline:", " ".join(cmd), flush=True)
            with open(ffmpeg_log, "wb") as log_fh:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                )

                t0 = time.time()
                try:
                    for f_idx in range(total_frames):
                        page.evaluate(f"window.renderFrame({f_idx})")
                        jpg_bytes = page.screenshot(type="jpeg", quality=96)
                        proc.stdin.write(jpg_bytes)
                        if (f_idx + 1) % 60 == 0 or f_idx == total_frames - 1:
                            elapsed = time.time() - t0
                            rate = (f_idx + 1) / max(elapsed, 1e-6)
                            eta = (total_frames - (f_idx + 1)) / max(rate, 1e-6)
                            print(
                                f"Rendered {f_idx + 1}/{total_frames} frames "
                                f"({rate:.2f} fps, elapsed {elapsed:.1f}s, ETA {eta:.1f}s)",
                                flush=True,
                            )
                finally:
                    if proc.stdin:
                        proc.stdin.close()

                rc = proc.wait()
            if rc != 0:
                with open(ffmpeg_log, "r", encoding="utf-8", errors="replace") as lf:
                    print(lf.read(), flush=True)
                raise RuntimeError(f"ffmpeg failed with exit code {rc}")
            os.replace(tmp_mp4, out_mp4)
            print(f"Muxed final video -> {out_mp4}", flush=True)

        browser.close()
    httpd.shutdown()

    if errors:
        print("Browser errors encountered:", flush=True)
        for e in errors:
            print(" ", e, flush=True)
        sys.exit(1)
    else:
        print("Zero browser/WebGL errors.", flush=True)


if __name__ == "__main__":
    main()

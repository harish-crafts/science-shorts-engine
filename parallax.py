"""2.5D parallax: turns a still photo into a slow 3D camera move.

A small depth model (Depth Anything V2 Small, CPU-friendly) estimates which
parts of the image are near or far. Each frame then shifts near pixels more
than far ones while the camera gently pushes in, so stills feel filmed
instead of just zoomed. Any failure returns False and the caller falls back to
the classic Ken Burns zoom.
"""
import subprocess
import threading

import numpy as np

from config import WIDTH, HEIGHT, FPS, DEPTH_MODEL

try:
    import cv2
except ImportError:
    cv2 = None

_depth_pipe = None
_lock = threading.Lock()
OVERSCAN = 1.12


def _estimate_depth(bgr):
    """Returns float32 depth in [0,1] (1 = near) at the image's size, or None."""
    global _depth_pipe
    with _lock:
        if _depth_pipe is None:
            try:
                from transformers import pipeline
                print("🧠 Loading depth model for parallax...")
                _depth_pipe = pipeline("depth-estimation", model=DEPTH_MODEL, device=-1)
            except Exception as exc:
                print(f"   ⚠️ Depth model unavailable ({exc.__class__.__name__}); parallax off.")
                _depth_pipe = False
        if not _depth_pipe:
            return None
        from PIL import Image
        small = cv2.resize(bgr, (518, int(518 * bgr.shape[0] / bgr.shape[1])), interpolation=cv2.INTER_AREA)
        out = _depth_pipe(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
    depth = np.asarray(out["depth"], dtype=np.float32)
    depth = cv2.resize(depth, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_CUBIC)
    lo, hi = np.percentile(depth, 2), np.percentile(depth, 98)
    return np.clip((depth - lo) / max(1e-6, hi - lo), 0, 1)


def render_parallax(still_path, out_path, length, idx=0, depth_fn=None):
    """still_path must already be composed for 9:16 (any size). Returns True on success."""
    if cv2 is None:
        return False
    img = cv2.imread(still_path, cv2.IMREAD_COLOR)
    if img is None:
        return False
    ow, oh = int(WIDTH * OVERSCAN) // 2 * 2, int(HEIGHT * OVERSCAN) // 2 * 2
    img = cv2.resize(img, (ow, oh), interpolation=cv2.INTER_AREA)

    depth = (depth_fn or _estimate_depth)(img)
    if depth is None:
        return False
    # soften depth edges so the warp stretches instead of tearing
    depth = cv2.resize(depth.astype(np.float32), (ow, oh))
    depth = cv2.GaussianBlur(depth, (0, 0), 16)
    if float(depth.std()) < 0.03:      # flat image (diagram, texture): parallax adds nothing
        return False
    depth -= 0.4                       # pivot plane: mid-far stays put, near moves

    gx, gy = np.meshgrid(np.arange(WIDTH, dtype=np.float32) - WIDTH / 2,
                         np.arange(HEIGHT, dtype=np.float32) - HEIGHT / 2)

    moves = [(1, 0.35), (-1, 0.35), (0.4, -1), (-0.6, 1)]        # camera drift directions
    mx, my = moves[idx % len(moves)]
    amp = 36.0                                                   # px of parallax at full move
    frames = max(2, int(round(length * FPS)))

    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-",
           "-vf", "eq=contrast=1.05:saturation=1.1,vignette=PI/5",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", out_path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for f in range(frames):
            u = f / max(1, frames - 1)
            e = u * u * (3 - 2 * u)                              # smoothstep
            z = 1.0 + 0.07 * e                                   # gentle push-in
            s = (e - 0.5) * 2 * amp
            base_x = ow / 2 + gx / z
            base_y = oh / 2 + gy / z
            map_x, map_y = base_x, base_y
            # fixed-point iterations: look up depth where we actually sample from,
            # which removes the doubled-edge "ghost" of a single-pass warp
            for _ in range(3):
                d = cv2.remap(depth, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
                map_x = base_x - s * mx * d
                map_y = base_y - s * my * d
            frame = cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        return proc.wait() == 0
    except Exception as exc:
        proc.kill()
        print(f"   ⚠️ parallax failed: {exc}")
        return False

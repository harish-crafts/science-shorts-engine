"""Gemini-written Manim animations, rendered in a locked-down subprocess.

Flow: brief -> Gemini writes a Manim scene -> static safety check -> render
-> if it fails, the error goes back to Gemini to fix (up to MANIM_ATTEMPTS).

Safety: the script text is derived from news articles, so the generated code is
treated as untrusted. Before it runs:
  * only `manim`, `numpy`, `math`, `random` may be imported;
  * no dunder/private attributes, no eval/exec/open/getattr..., no file or
    network helpers (np.load, DataSource, ImageMobject, add_sound, ...);
  * no string that looks like a path or URL;
and it runs with an empty environment (no API keys), its own HOME and a timeout.
"""
import ast
import glob
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from config import (MANIM_ATTEMPTS, MANIM_TIMEOUT, FONTS_DIR, WIDTH, HEIGHT, FPS)
import llm

ALLOWED_MODULES = {"manim", "numpy", "math", "random"}
DENY_NAMES = {
    "open", "exec", "eval", "compile", "__import__", "input", "globals", "locals", "vars",
    "getattr", "setattr", "delattr", "breakpoint", "help", "memoryview", "exit", "quit",
    "ImageMobject", "SVGMobject", "Code", "Tex", "MathTex", "SingleStringMathTex", "MathTable",
    "Table", "Matrix", "DecimalNumber", "Integer", "Variable", "BraceLabel", "tempconfig",
    "VideoMobject", "os", "sys", "subprocess", "socket", "requests", "importlib", "builtins",
}
DENY_ATTRS = {
    "load", "loadtxt", "genfromtxt", "fromfile", "fromregex", "save", "savez",
    "savez_compressed", "savetxt", "tofile", "DataSource", "ctypeslib", "lib", "memmap",
    "add_sound", "system", "popen", "file_writer", "get_axis_labels", "add_coordinates",
}


class UnsafeCode(ValueError):
    pass


def check_code(code):
    """Raises UnsafeCode with a reason if the code is not allowed to run."""
    if len(code) > 12000:
        raise UnsafeCode("code too long")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise UnsafeCode(f"syntax error: {exc}")
    has_scene = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in ALLOWED_MODULES:
                    raise UnsafeCode(f"import of '{a.name}' is not allowed")
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] != "manim" or node.level:
                raise UnsafeCode(f"'from {node.module} import' is not allowed (only 'from manim import *')")
        elif isinstance(node, ast.Name):
            if node.id in DENY_NAMES or node.id.startswith("__"):
                raise UnsafeCode(f"'{node.id}' is not allowed")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr in DENY_ATTRS:
                raise UnsafeCode(f"attribute '.{node.attr}' is not allowed")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            v = node.value
            if "://" in v or v.startswith(("/", "~")) or ".." in v or "\\" in v:
                raise UnsafeCode("strings that look like paths or URLs are not allowed")
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            raise UnsafeCode("global/nonlocal not allowed")
        elif isinstance(node, ast.ClassDef) and node.name == "GeneratedScene":
            has_scene = True
    if not has_scene:
        raise UnsafeCode("class GeneratedScene is missing")


def _prompt(scene, length):
    return f"""Write a Manim Community Edition (v0.19+) animation for one shot of a vertical science Short.

NARRATION DURING THIS SHOT: "{scene['text']}"
WHAT TO SHOW: {scene.get('manim_brief') or scene['visual']}
DURATION: {length:.1f} seconds

Hard requirements:
- Exactly: `from manim import *` (plus optional `import numpy as np`, `import math`, `import random`).
- One class `GeneratedScene(Scene)` (or MovingCameraScene) with `construct(self)`.
- First line of construct: `self.camera.background_color = "#070b1e"`.
- Frame is vertical: visible x from -2.25 to 2.25, y from -4 to 4. Keep EVERYTHING inside
  x in [-2.0, 2.0] and y in [-0.8, 3.6] (the bottom part is covered by subtitles).
  Make the drawing BIG: the main objects together should span at least 3.4 units wide and
  2.5 units tall (most of that area). Small diagrams look like an empty screen on a phone.
  Nothing may go off-screen.
- Total time of all self.play(...) run_times plus self.wait(...) = {length:.1f} s. Start moving
  within 0.3 s; end with a self.wait() so it holds the final state.
- No LaTeX is installed: never use Tex, MathTex, DecimalNumber, Integer, Variable, Matrix,
  Table, BraceLabel, axis labels/coordinates or NumberLine numbers. Use Text(...) only,
  with font="Montserrat", weight=BOLD, font_size <= 34, at most 4 words per label.
- No images, SVGs, sound, files, URLs, randomness without random.seed(1).
- Colors: "#3DDCFF", "#FFD23F", "#FF5C8A", "#5CFFA1", WHITE, "#9AA7C7".
- Scientifically accurate and simple: 2-5 shapes (Circle, Dot, Line, Arrow, Arc, Rectangle,
  RoundedRectangle, Polygon, VGroup, Axes without labels, ParametricFunction), 3-6 animations
  (Create, FadeIn, GrowFromCenter, Transform, MoveAlongPath, Rotate, Indicate, LaggedStart,
  obj.animate...). Show the idea, not decoration.

Return JSON: {{"code": "<the full python file>"}}"""


def _fix_prompt(code, error, length):
    return f"""This Manim CE code failed. Fix it and return the full corrected file.
Keep the same visual idea, duration {length:.1f} s, class GeneratedScene, the same rules
(no LaTeX classes, only Text with font="Montserrat", stay inside x[-2,2] y[-0.8,3.6], no files).

ERROR:
{error[-2500:]}

CODE:
{code}

Return JSON: {{"code": "<the full corrected python file>"}}"""


def _render(code, out_path, tmp):
    """Runs manim in an isolated subprocess. Returns (ok, error_text)."""
    with open(os.path.join(tmp, "scene.py"), "w") as f:
        f.write(code)
    fonts = os.path.join(tmp, ".fonts")
    os.makedirs(fonts, exist_ok=True)
    for name in os.listdir(FONTS_DIR):
        shutil.copy(os.path.join(FONTS_DIR, name), fonts)
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": tmp,
           "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1", "MPLBACKEND": "Agg"}
    cmd = [sys.executable, "-m", "manim", "render", "scene.py", "GeneratedScene",
           "--resolution", f"{WIDTH},{HEIGHT}", "--frame_rate", str(FPS), "--format", "mp4",
           "--disable_caching", "--media_dir", "media", "-o", "out", "--progress_bar", "none"]
    try:
        res = subprocess.run(cmd, cwd=tmp, env=env, capture_output=True, text=True,
                             timeout=MANIM_TIMEOUT)
    except subprocess.TimeoutExpired:
        return False, f"Render timed out after {MANIM_TIMEOUT}s — simplify the animation."
    found = glob.glob(os.path.join(tmp, "media", "videos", "**", "out.mp4"), recursive=True)
    if res.returncode != 0 or not found:
        err = (res.stderr or "") + (res.stdout or "")
        return False, err[-3000:] or "manim produced no video"
    shutil.move(found[0], out_path)
    return True, ""


BG_RGB = (7, 11, 30)          # "#070b1e"
FIT_BOX = (60, 330, 1020, 1000)  # x0, y0, x1, y1: where the drawing should end up (safe zone)


def _content_bbox(path, samples=8, small=(270, 480)):
    """Union bounding box (in full-res pixels) of everything that isn't background."""
    sw, sh = small
    dur = 0.0
    try:
        dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                    "-of", "csv=p=0", path], capture_output=True, text=True).stdout)
    except ValueError:
        return None
    box = None
    for k in range(samples):
        t = dur * (k + 0.5) / samples
        raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", path,
                              "-frames:v", "1", "-vf", f"scale={sw}:{sh}", "-f", "rawvideo",
                              "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
        if len(raw) < sw * sh * 3:
            continue
        img = np.frombuffer(raw, np.uint8).reshape(sh, sw, 3).astype(np.int16)
        diff = np.abs(img - np.array(BG_RGB, np.int16)).max(axis=2) > 28
        ys, xs = np.nonzero(diff)
        if len(xs) < 20:
            continue
        b = (xs.min(), ys.min(), xs.max(), ys.max())
        box = b if box is None else (min(box[0], b[0]), min(box[1], b[1]),
                                     max(box[2], b[2]), max(box[3], b[3]))
    if box is None:
        return None
    fx, fy = WIDTH / sw, HEIGHT / sh
    return (box[0] * fx, box[1] * fy, (box[2] + 1) * fx, (box[3] + 1) * fy)


def autofit(path):
    """Scale the drawing up to fill the safe zone. Returns False if the render is ~empty.

    LLM-written Manim scenes are often drawn far too small (one video showed a 5-second,
    almost black screen with a tiny diagram in the middle) — a guaranteed swipe-away."""
    box = _content_bbox(path)
    if box is None:
        return False
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    if bw * bh < 0.01 * WIDTH * HEIGHT:
        print("   ⚠️ Manim render is almost empty")
        if bw * bh < 0.002 * WIDTH * HEIGHT:
            return False
    fx0, fy0, fx1, fy1 = FIT_BOX
    pad = 0.08
    x0, y0 = max(0, x0 - bw * pad), max(0, y0 - bh * pad)
    x1, y1 = min(WIDTH, x1 + bw * pad), min(HEIGHT, y1 + bh * pad)
    bw, bh = x1 - x0, y1 - y0
    scale = min((fx1 - fx0) / bw, (fy1 - fy0) / bh, 4.0)
    if 0.9 < scale < 1.15 and fx0 <= x0 and x1 <= fx1 and fy0 <= y0 and y1 <= fy1:
        return True                                    # already fills the safe zone
    cw, ch = int(bw) // 2 * 2, int(bh) // 2 * 2
    ow, oh = int(cw * scale) // 2 * 2, int(ch * scale) // 2 * 2
    px = int((fx0 + fx1) / 2 - ow / 2)
    py = int((fy0 + fy1) / 2 - oh / 2)
    vf = (f"crop={cw}:{ch}:{int(x0)}:{int(y0)},scale={ow}:{oh}:flags=lanczos,"
          f"pad={WIDTH}:{HEIGHT}:{px}:{py}:color=0x070b1e")
    tmp = path + ".fit.mp4"
    res = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-vf", vf,
                          "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                          "-pix_fmt", "yuv420p", tmp], capture_output=True, text=True)
    if res.returncode != 0:
        return True                                    # keep the original rather than fail
    os.replace(tmp, path)
    print(f"   🔍 Manim drawing scaled x{scale:.1f} to fill the frame")
    return True


def render_manim(scene, length, out_path, render_fn=None):
    """Returns out_path on success, else None (caller falls back)."""
    if render_fn is None and importlib.util.find_spec("manim") is None:
        print("   ⚠️ Manim not installed; skipping.")
        return None
    render_fn = render_fn or _render
    out = llm.generate(_prompt(scene, length), temperature=0.35, timeout=150)
    code = (out or {}).get("code") if isinstance(out, dict) else None
    for attempt in range(1, MANIM_ATTEMPTS + 1):
        if not code:
            return None
        try:
            check_code(code)
            tmp = tempfile.mkdtemp(prefix="manim_")
            try:
                ok, err = render_fn(code, out_path, tmp)
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
            if ok and not autofit(out_path):
                ok, err = False, ("The animation is empty or nearly invisible. Draw LARGE, bright "
                                  "shapes that fill x[-2,2] y[-0.8,3.6].")
            if ok:
                print(f"   ✨ Manim animation rendered (attempt {attempt})")
                return out_path
        except UnsafeCode as exc:
            err = f"Rejected by safety check: {exc}"
        print(f"   🔧 Manim attempt {attempt} failed: {err.strip().splitlines()[-1][:120] if err.strip() else '?'}")
        if attempt == MANIM_ATTEMPTS:
            break
        fixed = llm.generate(_fix_prompt(code, err, length), temperature=0.2, timeout=150)
        code = (fixed or {}).get("code") if isinstance(fixed, dict) else None
    return None

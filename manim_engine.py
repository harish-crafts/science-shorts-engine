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
  Scale objects to fit; nothing may go off-screen.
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

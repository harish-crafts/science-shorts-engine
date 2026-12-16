"""Motion-graphics templates drawn with cairo and piped straight into FFmpeg.

The visual director picks a template and fills in its parameters; no AI code is
executed here, so these never crash on bad model output (bad params -> None ->
the scene falls back to footage).

Templates (params):
  counter    {"label": str, "value": num, "suffix": str}            big number counting up
  percent    {"label": str, "value": 0-100}                          ring filling up
  comparison {"title": str, "unit": str, "items": [{"label","value"}] x2-4}   growing bars
  timeline   {"title": str, "events": [{"when","what"}] x2-5}        vertical timeline
  steps      {"title": str, "steps": [str] x2-4}                     process with arrows
  orbit      {"center": str, "bodies": [{"label","period"}] x1-3}    orbiting bodies
  callout    {"text": str, "sub": str}                               kinetic key phrase

All content stays inside the Shorts safe zone (y SAFE_TOP..SAFE_CONTENT_BOTTOM, and
clear of the right-hand button stack) so neither the player UI nor the subtitles cover it.
Colors come from the per-video theme in style.py.
"""
import math
import os
import random
import shutil
import subprocess

from config import WIDTH, HEIGHT, FPS, FONTS_DIR, SAFE_TOP, SAFE_CONTENT_BOTTOM, SAFE_RIGHT
import style

try:
    import cairo
except ImportError:          # pycairo missing -> templates disabled, footage used instead
    cairo = None

FONT = "Montserrat"
TOP, BOTTOM = SAFE_TOP - 20, SAFE_CONTENT_BOTTOM    # TOP + 70 = first title baseline (~y 340)
CX = WIDTH / 2
RIGHT_LIMIT = WIDTH - SAFE_RIGHT                       # keep lower content off the button stack
STEPS_CX = (110 + RIGHT_LIMIT) / 2

BG_TOP = (0.027, 0.043, 0.118)
BG_BOT = (0.075, 0.125, 0.290)
WHITE = (1, 1, 1)
MUTED = (0.62, 0.68, 0.82)
ACCENTS = [(0.24, 0.86, 1.0), (1.0, 0.82, 0.25), (1.0, 0.36, 0.54), (0.36, 1.0, 0.63)]

_fonts_ready = False


def _ensure_fonts():
    """Register the bundled fonts with fontconfig so cairo/pango can find them."""
    global _fonts_ready
    if _fonts_ready:
        return
    target = os.path.expanduser("~/.local/share/fonts")
    os.makedirs(target, exist_ok=True)
    for f in os.listdir(FONTS_DIR):
        if f.lower().endswith((".ttf", ".otf")) and not os.path.exists(os.path.join(target, f)):
            shutil.copy(os.path.join(FONTS_DIR, f), target)
    subprocess.run(["fc-cache", "-f", target], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    _fonts_ready = True


# ---------------------------------------------------------------------------
# easing + small helpers
# ---------------------------------------------------------------------------
def clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def ease_out(t):
    t = clamp(t)
    return 1 - (1 - t) ** 3


def ease_back(t):
    t = clamp(t)
    c1, c3 = 1.70158, 2.70158
    return 1 + c3 * (t - 1) ** 3 + c1 * (t - 1) ** 2


def phase(t, start, dur):
    return clamp((t - start) / dur) if dur > 0 else (1.0 if t >= start else 0.0)


def fmt_number(v, decimals):
    if decimals:
        return f"{v:,.{decimals}f}"
    return f"{int(round(v)):,}"


def _decimals(value):
    return 0 if abs(value - round(value)) < 1e-9 else (1 if abs(value * 10 - round(value * 10)) < 1e-9 else 2)


class Canvas:
    def __init__(self, seed=0):
        self.surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, WIDTH, HEIGHT)
        self.ctx = cairo.Context(self.surface)
        self.bg = self._make_background()
        rng = random.Random(seed)
        self.particles = [(rng.uniform(0, WIDTH), rng.uniform(0, HEIGHT), rng.uniform(1.5, 4),
                           rng.uniform(8, 30), rng.uniform(0, 6.28)) for _ in range(45)]

    def _make_background(self):
        bg = cairo.ImageSurface(cairo.FORMAT_ARGB32, WIDTH, HEIGHT)
        c = cairo.Context(bg)
        grad = cairo.LinearGradient(0, 0, 0, HEIGHT)
        grad.add_color_stop_rgb(0, *BG_TOP)
        grad.add_color_stop_rgb(1, *BG_BOT)
        c.set_source(grad)
        c.paint()
        glow = cairo.RadialGradient(CX, 640, 50, CX, 640, 900)
        glow.add_color_stop_rgba(0, *ACCENTS[0], 0.16)
        glow.add_color_stop_rgba(1, *ACCENTS[0], 0.0)
        c.set_source(glow)
        c.paint()
        c.set_source_rgba(1, 1, 1, 0.045)
        for x in range(0, WIDTH + 1, 60):
            for y in range(0, HEIGHT + 1, 60):
                c.arc(x, y, 1.6, 0, 2 * math.pi)
                c.fill()
        return bg

    def begin(self, t):
        c = self.ctx
        c.set_source_surface(self.bg, 0, 0)
        c.paint()
        for x, y, r, speed, ph in self.particles:
            yy = (y - speed * t) % HEIGHT
            c.set_source_rgba(0.6, 0.8, 1.0, 0.10 + 0.08 * math.sin(t * 1.3 + ph))
            c.arc(x + 6 * math.sin(t * 0.5 + ph), yy, r, 0, 2 * math.pi)
            c.fill()

    # ---- text -------------------------------------------------------------
    def font(self, size):
        self.ctx.select_font_face(FONT, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
        self.ctx.set_font_size(size)

    def fit_size(self, text, size, max_w):
        self.font(size)
        w = self.ctx.text_extents(text).x_advance
        return size if w <= max_w else max(24, size * max_w / w)

    def wrap(self, text, size, max_w, max_lines=3):
        """Shrinks font until text fits in max_lines lines of max_w."""
        words = text.split()
        while True:
            self.font(size)
            lines, cur = [], ""
            for w in words:
                trial = (cur + " " + w).strip()
                if self.ctx.text_extents(trial).x_advance <= max_w or not cur:
                    cur = trial
                else:
                    lines.append(cur)
                    cur = w
            if cur:
                lines.append(cur)
            widest = max((self.ctx.text_extents(l).x_advance for l in lines), default=0)
            if (len(lines) <= max_lines and widest <= max_w) or size <= 26:
                return lines, size
            size *= 0.92

    def text(self, s, x, y, size, color=WHITE, alpha=1.0, align="center", shadow=True, max_w=None):
        if max_w:
            size = self.fit_size(s, size, max_w)
        self.font(size)
        ext = self.ctx.text_extents(s)
        if align == "center":
            tx = x - ext.x_advance / 2
        elif align == "right":
            tx = x - ext.x_advance
        else:
            tx = x
        if shadow and alpha > 0:
            self.ctx.set_source_rgba(0, 0, 0, 0.45 * alpha)
            self.ctx.move_to(tx + 4, y + 5)
            self.ctx.show_text(s)
        self.ctx.set_source_rgba(*color, alpha)
        self.ctx.move_to(tx, y)
        self.ctx.show_text(s)
        self.ctx.new_path()      # show_text leaves a current point; never let it leak into shapes
        return ext.x_advance

    def lines(self, text, x, y, size, max_w, color=WHITE, alpha=1.0, max_lines=3, align="center"):
        ls, size = self.wrap(text, size, max_w, max_lines)
        for i, l in enumerate(ls):
            self.text(l, x, y + i * size * 1.18, size, color, alpha, align=align)
        return len(ls) * size * 1.18

    def title(self, s, t, y=TOP + 70):
        if not s:
            return
        a = ease_out(phase(t, 0.0, 0.5))
        self.lines(s.upper(), CX, y + 30 * (1 - a), 58, 900, MUTED, a, max_lines=2)

    def round_rect(self, x, y, w, h, r):
        c = self.ctx
        r = min(r, w / 2, h / 2)
        c.new_sub_path()
        c.arc(x + w - r, y + r, r, -math.pi / 2, 0)
        c.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
        c.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
        c.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
        c.close_path()

    def glow_circle(self, x, y, r, color, alpha=1.0):
        self.ctx.new_path()
        g = cairo.RadialGradient(x, y, r * 0.2, x, y, r * 2.2)
        g.add_color_stop_rgba(0, *color, 0.55 * alpha)
        g.add_color_stop_rgba(1, *color, 0)
        self.ctx.set_source(g)
        self.ctx.arc(x, y, r * 2.2, 0, 2 * math.pi)
        self.ctx.fill()
        self.ctx.set_source_rgba(*color, alpha)
        self.ctx.arc(x, y, r, 0, 2 * math.pi)
        self.ctx.fill()


# ---------------------------------------------------------------------------
# templates: each is draw(cv, t, L, p) with t = seconds, L = clip length
# ---------------------------------------------------------------------------
def draw_counter(cv, t, L, p):
    value = float(p["value"])
    dec = _decimals(value)
    cv.title(p.get("label", ""), t)
    k = ease_out(phase(t, 0.25, min(2.0, L * 0.55)))
    num = fmt_number(value * k, dec)
    final = fmt_number(value, dec)
    size = cv.fit_size(final, 230, 940)
    pop = 1 + 0.06 * math.sin(math.pi * phase(t, 0.25 + min(2.0, L * 0.55), 0.35))
    cv.ctx.save()
    cv.ctx.translate(CX, 650)
    cv.ctx.scale(pop, pop)
    cv.text(num, 0, 0, size, ACCENTS[1], 1.0)
    cv.ctx.restore()
    suffix = str(p.get("suffix", "")).upper()
    if suffix:
        a = ease_out(phase(t, 0.6, 0.6))
        cv.lines(suffix, CX, 800 + 40 * (1 - a), 74, 900, WHITE, a, max_lines=2)
    w = 700 * k
    cv.round_rect(CX - 350, 960, 700, 16, 8)
    cv.ctx.set_source_rgba(1, 1, 1, 0.12)
    cv.ctx.fill()
    cv.round_rect(CX - 350, 960, max(16, w), 16, 8)
    cv.ctx.set_source_rgba(*ACCENTS[0], 0.95)
    cv.ctx.fill()


def draw_percent(cv, t, L, p):
    value = clamp(float(p["value"]) / 100.0)
    cv.title(p.get("label", ""), t, y=TOP + 40)
    k = ease_out(phase(t, 0.2, min(2.0, L * 0.55)))
    cx, cy, r = CX, 720, 255
    c = cv.ctx
    c.set_line_width(56)
    c.set_line_cap(cairo.LINE_CAP_ROUND)
    c.set_source_rgba(1, 1, 1, 0.10)
    c.arc(cx, cy, r, 0, 2 * math.pi)
    c.stroke()
    if value * k > 0.002:
        c.set_source_rgba(*ACCENTS[0], 1)
        c.arc(cx, cy, r, -math.pi / 2, -math.pi / 2 + 2 * math.pi * value * k)
        c.stroke()
    dec = _decimals(float(p["value"]))
    cv.text(fmt_number(float(p["value"]) * k, dec) + "%", cx, cy + 60, 170, WHITE)


def draw_comparison(cv, t, L, p):
    items = p["items"][:4]
    cv.title(p.get("title", ""), t)
    vmax = max(float(i["value"]) for i in items) or 1
    n = len(items)
    top = TOP + 260
    gap = min(220, (BOTTOM - top - 40) / n)
    unit = str(p.get("unit", ""))
    for i, it in enumerate(items):
        start = 0.35 + i * min(0.45, L * 0.12)
        k = ease_out(phase(t, start, 0.9))
        a = ease_out(phase(t, start, 0.4))
        y = top + i * gap
        v = float(it["value"])
        cv.text(str(it["label"]).upper(), 110, y, 50, WHITE, a, align="left", max_w=380)
        full = (RIGHT_LIMIT - 110) * max(v / vmax, 0.02)
        color = ACCENTS[i % len(ACCENTS)]
        cv.round_rect(110, y + 26, max(24, full * k), 62, 31)
        cv.ctx.set_source_rgba(*color, 0.95 * a)
        cv.ctx.fill()
        label = fmt_number(v * k, _decimals(v)) + (f" {unit}" if unit else "")
        cv.text(label, RIGHT_LIMIT, y, 42, color, a, align="right", max_w=380)


def draw_timeline(cv, t, L, p):
    events = p["events"][:5]
    cv.title(p.get("title", ""), t)
    n = len(events)
    top, bottom = TOP + 230, BOTTOM - 130     # last event's 2-line text must end above captions
    step = (bottom - top) / max(1, n - 1) if n > 1 else 0
    x_line = 230
    per = min(0.6, (L * 0.7) / n)
    line_k = ease_out(phase(t, 0.2, per * n))
    c = cv.ctx
    c.set_line_width(8)
    c.set_source_rgba(1, 1, 1, 0.22)
    c.move_to(x_line, top)
    c.line_to(x_line, top + (bottom - top) * line_k)
    c.stroke()
    for i, ev in enumerate(events):
        start = 0.2 + i * per
        k = ease_back(phase(t, start, 0.45))
        a = ease_out(phase(t, start, 0.35))
        y = top + i * step
        color = ACCENTS[i % len(ACCENTS)]
        if k > 0:
            cv.glow_circle(x_line, y, 22 * k, color, a)
        cv.text(str(ev["when"]).upper(), 300 + 30 * (1 - a), y - 14, 54, color, a, align="left", max_w=RIGHT_LIMIT - 320)
        cv.lines(str(ev["what"]), 300 + 30 * (1 - a), y + 46, 40, RIGHT_LIMIT - 320, WHITE, a, max_lines=2, align="left")


def draw_steps(cv, t, L, p):
    steps = [str(s) for s in p["steps"][:4]]
    cv.title(p.get("title", ""), t)
    n = len(steps)
    top = TOP + 230
    box_h = min(170, (BOTTOM - top - (n - 1) * 70) / n)
    per = min(0.8, (L * 0.75) / n)
    c = cv.ctx
    for i, s in enumerate(steps):
        start = 0.25 + i * per
        k = ease_back(phase(t, start, 0.5))
        a = ease_out(phase(t, start, 0.35))
        y = top + i * (box_h + 70)
        color = ACCENTS[i % len(ACCENTS)]
        if a <= 0:
            continue
        c.save()
        c.translate(STEPS_CX, y + box_h / 2)
        c.scale(0.85 + 0.15 * k, 0.85 + 0.15 * k)
        cv.round_rect(-390, -box_h / 2, 780, box_h, 34)
        c.set_source_rgba(1, 1, 1, 0.09 * a)
        c.fill_preserve()
        c.set_source_rgba(*color, a)
        c.set_line_width(5)
        c.stroke()
        cv.glow_circle(-320, 0, 38, color, a)
        cv.text(str(i + 1), -320, 18, 50, BG_TOP, a, shadow=False)
        ls, size = cv.wrap(s, 46, 560, 2)
        y_first = -(len(ls) - 1) * size * 1.18 / 2 + size * 0.36     # vertically centred
        for li, l in enumerate(ls):
            cv.text(l, 50, y_first + li * size * 1.18, size, WHITE, a)
        c.restore()
        if i < n - 1:
            ak = ease_out(phase(t, start + 0.35, 0.3))
            ay = y + box_h + 12
            c.set_source_rgba(*MUTED, ak)
            c.set_line_width(7)
            c.move_to(STEPS_CX, ay)
            c.line_to(STEPS_CX, ay + 40 * ak)
            c.stroke()
            if ak > 0.6:
                c.move_to(STEPS_CX - 18, ay + 28)
                c.line_to(STEPS_CX, ay + 48)
                c.line_to(STEPS_CX + 18, ay + 28)
                c.stroke()


def draw_orbit(cv, t, L, p):
    bodies = p["bodies"][:3]
    cy = 720
    a_in = ease_out(phase(t, 0.0, 0.6))
    c = cv.ctx
    cv.title(str(p.get("center", "")), t, y=TOP + 70)
    n = len(bodies)
    radii = [260 + i * (230 / max(1, n - 1)) if n > 1 else 330 for i in range(n)]
    planets = []
    for i, b in enumerate(bodies):
        rx, ry = radii[i], radii[i] * 0.45
        k = ease_out(phase(t, 0.3 + 0.25 * i, 0.6))
        c.new_path()
        c.set_source_rgba(1, 1, 1, 0.25 * k)
        c.set_line_width(3)
        c.save()
        c.translate(CX, cy)
        c.scale(1, ry / rx)
        c.arc(0, 0, rx, 0, 2 * math.pi)
        c.restore()
        c.stroke()
        try:
            period = max(0.2, float(b.get("period", 1 + i)))
        except (TypeError, ValueError):
            period = 1 + i
        ang = 2 * math.pi * t / (3.6 * period ** 0.5) + i * 2.1
        planets.append((CX + rx * math.cos(ang), cy + ry * math.sin(ang), i, b, k))
    behind = [pl for pl in planets if pl[1] < cy]
    front = [pl for pl in planets if pl[1] >= cy]

    def draw_planet(x, y, i, b, k):
        color = ACCENTS[(i * 2) % len(ACCENTS)] if i else ACCENTS[0]
        scale = 0.85 + 0.15 * (y - cy + 200) / 400        # a touch of depth
        cv.glow_circle(x, y, (30 - 4 * i) * scale, color, k)
        label = str(b["label"]).upper()
        size = cv.fit_size(label, 40, 380)
        cv.font(size)
        half = cv.ctx.text_extents(label).x_advance / 2
        lx = clamp(x, 40 + half, WIDTH - 40 - half)       # keep labels on screen
        cv.text(label, lx, y - 56, size, WHITE, k)

    for pl in behind:
        draw_planet(*pl)
    cv.glow_circle(CX, cy, 80 * a_in, ACCENTS[1], a_in)
    for pl in front:
        draw_planet(*pl)


def draw_callout(cv, t, L, p):
    words = str(p["text"]).upper().split()[:8]
    lines, size = cv.wrap(" ".join(words), 132, 940, 3)
    y0 = 650 - (len(lines) - 1) * size * 0.6
    idx = 0
    for li, line in enumerate(lines):
        cv.font(size)
        lw = cv.ctx.text_extents(line).x_advance
        x = CX - lw / 2
        for w in line.split():
            a = ease_out(phase(t, 0.15 + idx * 0.13, 0.35))
            color = ACCENTS[1] if idx % 3 == 1 else WHITE
            cv.font(size)
            ww = cv.ctx.text_extents(w + " ").x_advance
            cv.text(w, x, y0 + li * size * 1.12 + 50 * (1 - a), size, color, a, align="left")
            x += ww
            idx += 1
    k = ease_out(phase(t, 0.2 + idx * 0.13, 0.5))
    uy = y0 + (len(lines) - 1) * size * 1.12 + 60
    cv.round_rect(CX - 300 * k, uy, 600 * k, 14, 7)
    cv.ctx.set_source_rgba(*ACCENTS[0], 1)
    cv.ctx.fill()
    if p.get("sub"):
        a = ease_out(phase(t, 0.5 + idx * 0.13, 0.5))
        cv.lines(str(p["sub"]), CX, uy + 110, 54, 800, MUTED, a, max_lines=2)


TEMPLATES = {
    "counter": (draw_counter, lambda p: isinstance(p.get("value"), (int, float))),
    "percent": (draw_percent, lambda p: isinstance(p.get("value"), (int, float)) and 0 <= p["value"] <= 100),
    "comparison": (draw_comparison, lambda p: 2 <= len(p.get("items") or []) <= 4 and all(
        isinstance(i, dict) and i.get("label") and isinstance(i.get("value"), (int, float)) and i["value"] >= 0
        for i in p["items"])),
    "timeline": (draw_timeline, lambda p: 2 <= len(p.get("events") or []) <= 5 and all(
        isinstance(e, dict) and e.get("when") and e.get("what") for e in p["events"])),
    "steps": (draw_steps, lambda p: 2 <= len(p.get("steps") or []) <= 4 and all(
        isinstance(s, str) and s.strip() for s in p["steps"])),
    "orbit": (draw_orbit, lambda p: 1 <= len(p.get("bodies") or []) <= 3 and all(
        isinstance(b, dict) and b.get("label") for b in p["bodies"])),
    "callout": (draw_callout, lambda p: isinstance(p.get("text"), str) and 0 < len(p["text"].split()) <= 8),
}

TEMPLATE_GUIDE = """counter    {"label": "short caption", "value": 200, "suffix": "million years"}  — one striking number
percent    {"label": "of the ocean is unexplored", "value": 80}                 — a share / percentage
comparison {"title": "...", "unit": "km", "items": [{"label": "Earth", "value": 12742}, ...2-4]} — sizes/amounts side by side
timeline   {"title": "...", "events": [{"when": "1998", "what": "first detected"}, ...2-5]}     — dates in order
steps      {"title": "...", "steps": ["Sunlight hits the leaf", "Water splits", ...2-4]}       — a process, max 6 words per step
orbit      {"center": "Star", "bodies": [{"label": "Planet b", "period": 1}, ...1-3]}            — things orbiting something
callout    {"text": "BITTER TASTE RECEPTORS", "sub": "inside every sucker"}                     — a key term, max 8 words"""


def validate(template, params):
    entry = TEMPLATES.get(template)
    if not entry or not isinstance(params, dict):
        return False
    try:
        return bool(entry[1](params))
    except Exception:
        return False


def _apply_theme():
    global BG_TOP, BG_BOT, ACCENTS
    t = style.theme()
    BG_TOP, BG_BOT = t["bg"]
    ACCENTS = [tuple(a) for a in t["accents"]]


def render_template(template, params, length, out_path, seed=0):
    """Renders one template clip. Returns out_path, or None if unavailable/invalid."""
    if cairo is None or not validate(template, params):
        return None
    _ensure_fonts()
    _apply_theme()
    draw = TEMPLATES[template][0]
    cv = Canvas(seed)
    frames = max(2, int(round(length * FPS)))
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgra",
           "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", out_path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for f in range(frames):
            t = f / FPS
            cv.begin(t)
            cv.ctx.save()
            draw(cv, t, length, params)
            cv.ctx.restore()
            cv.surface.flush()
            proc.stdin.write(bytes(cv.surface.get_data()))
        proc.stdin.close()
        if proc.wait() != 0:
            print(f"   ⚠️ template encode failed: {proc.stderr.read().decode()[-300:]}")
            return None
    except Exception as exc:
        proc.kill()
        print(f"   ⚠️ template '{template}' failed: {exc}")
        return None
    return out_path

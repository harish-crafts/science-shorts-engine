import os


def _env(*names, default=None):
    """Return the first non-empty environment variable among `names`.

    Accepts both naming styles (e.g. PEXELS_KEY and PEXELS_API_KEY) so the
    GitHub workflow and local .env files can't silently disagree again.
    """
    for name in names:
        value = os.getenv(name)
        if value and value.strip():
            return value.strip()
    return default


def _env_bool(name, default):
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


# --- API keys -----------------------------------------------------------------
GEMINI_KEY = _env("GEMINI_KEY", "GEMINI_API_KEY")
PEXELS_KEY = _env("PEXELS_KEY", "PEXELS_API_KEY")
PIXABAY_KEY = _env("PIXABAY_KEY", "PIXABAY_API_KEY")
POLLINATIONS_API_KEY = _env("POLLINATIONS_API_KEY", "POLLINATIONS_KEY")
INSTA_USER = _env("INSTA_USER")
INSTA_PASS = _env("INSTA_PASS")

# --- LLM ----------------------------------------------------------------------
# Tried in order; a model that 404s (retired / not enabled) is skipped.
# Override with e.g. GEMINI_MODELS="gemini-3.5-flash,gemini-2.5-flash"
GEMINI_MODELS = [m.strip() for m in _env(
    "GEMINI_MODELS",
    default="gemini-3.5-flash,gemini-3.1-flash-lite,gemini-2.5-flash",
).split(",") if m.strip()]

MAX_DAILY_CALLS = 200
USAGE_FILE = "usage.json"
MIN_SECONDS_BETWEEN_CALLS = 6.0   # free-tier friendly (~10 requests/minute max)

# --- Script -------------------------------------------------------------------
# Shorter = higher completion rate. ~35-45 s at the Kokoro speed below.
TARGET_WORDS = (95, 125)
TARGET_SCENES = (7, 10)

# --- Voice --------------------------------------------------------------------
KOKORO_VOICE = _env("KOKORO_VOICE", default="am_fenrir")
KOKORO_SPEED = float(_env("KOKORO_SPEED", default="1.08"))
SCENE_GAP_SECONDS = 0.12       # breath between scenes

# --- Media --------------------------------------------------------------------
# Minimum embedding similarity between a scene's visual description and a
# stock asset's tags/title before it is even considered.
MIN_SEMANTIC_SCORE = 0.30
# If the thumbnail check rejects everything AND no AI image can be made, a clip this
# close in meaning is still used instead of a blank gradient.
STRONG_SEMANTIC_SCORE = 0.45
CANDIDATES_PER_SCENE_FOR_VISION = 4
# Ask Gemini to look at thumbnails and pick the asset that really shows the scene.
VISION_RERANK = _env_bool("VISION_RERANK", True)
# "pollinations" or "gemini" (Gemini image model; may need a paid tier).
# Gemini image models have no free-tier quota (every call returned 429), so they are
# opt-in: AI_IMAGE_PROVIDERS="pollinations,gemini" only with a paid Gemini key.
AI_IMAGE_PROVIDERS = [p.strip() for p in _env(
    "AI_IMAGE_PROVIDERS", default="pollinations").split(",") if p.strip()]
GEMINI_IMAGE_MODEL = _env("GEMINI_IMAGE_MODEL", default="gemini-2.5-flash-image")

# --- Animations ---------------------------------------------------------------
ENABLE_TEMPLATES = _env_bool("ENABLE_TEMPLATES", True)    # counters, timelines, steps...
MAX_TEMPLATE_SCENES = 4
ENABLE_MANIM = _env_bool("ENABLE_MANIM", True)            # Gemini-written Manim scenes
MAX_MANIM_SCENES = 2
MANIM_ATTEMPTS = 3                                        # 1 try + 2 self-corrections
MANIM_TIMEOUT = 180                                       # seconds per render attempt
ENABLE_PARALLAX = _env_bool("ENABLE_PARALLAX", True)      # 2.5D motion on still images
DEPTH_MODEL = _env("DEPTH_MODEL", default="depth-anything/Depth-Anything-V2-Small-hf")

# --- Channel look ----------------------------------------------------------------
# "illustrated": every footage shot is an AI image in ONE fixed art style (cohesive,
#                branded look; animated with parallax). Stock footage is the fallback.
# "footage":     stock video first, AI images only when nothing matches (old behaviour).
# Default: illustrated only when a Pollinations API key is configured. The keyless
# endpoint answers most requests with HTTP 402 (payment required), so without a key
# the engine uses stock footage first, as v3 did.
VISUAL_MODE = _env("VISUAL_MODE", default="illustrated" if POLLINATIONS_API_KEY else "footage")
ART_STYLE = _env("ART_STYLE", default=(
    "stylized 3D illustration for a premium science explainer, soft global illumination, "
    "smooth matte materials, vivid harmonious colors, subtle rim light, gentle depth of field, "
    "clean uncluttered composition, deep blue-violet ambient background, main subject large "
    "and centered in the upper two thirds of the frame, vertical 9:16, no text, no letters, "
    "no labels, no watermark, no logo"))
ENABLE_MASCOT = _env_bool("ENABLE_MASCOT", True)          # Nova, the recurring robot host
MASCOT_NAME = "Nova"

# --- Render -------------------------------------------------------------------
WIDTH, HEIGHT, FPS = 1080, 1920, 30
TRANSITION_SECONDS = 0.25      # length of "accent" transitions (most cuts are hard cuts)
ACCENT_EVERY = 3               # every Nth scene change gets a whoosh transition
SPLIT_SHOT_SECONDS = 3.4       # footage scenes longer than this get a second shot
PUNCH_ZOOM = 0.07              # slow push-in / pull-out on stock video (7 %)

# --- Shorts safe zone (1080x1920) -----------------------------------------------
# The Shorts player covers the top bar, the bottom title/channel area and the
# right-hand button stack. Text and key graphics stay inside these bounds.
SAFE_TOP = 290
SAFE_CONTENT_BOTTOM = 1040     # animations end here
SUBTITLE_Y = 1130              # subtitle centre line (clear of the bottom UI)
SAFE_LEFT, SAFE_RIGHT = 60, 190

# --- Sound design ---------------------------------------------------------------
SFX_DIR = "sfx"
SFX_VOLUME = 0.35              # relative to the voice before loudness normalization

# --- Per-video look ---------------------------------------------------------------
# A different theme per video (picked from the article) so the channel never
# looks like the same template every day — YouTube demonetizes "template-based,
# near-identical" uploads under its inauthentic-content policy.
THEMES = [
    {"name": "electric", "highlight": "&H00E5FF&", "accents": [(0.24, 0.86, 1.0), (1.0, 0.82, 0.25), (1.0, 0.36, 0.54), (0.36, 1.0, 0.63)],
     "bg": ((0.027, 0.043, 0.118), (0.075, 0.125, 0.290)), "hook_box": "&H00E5FF&", "hook_text": "&H00101010&"},
    {"name": "lab-green", "highlight": "&H6BFF5C&", "accents": [(0.36, 1.0, 0.42), (0.98, 0.98, 0.98), (0.30, 0.75, 1.0), (1.0, 0.74, 0.28)],
     "bg": ((0.020, 0.075, 0.060), (0.040, 0.180, 0.140)), "hook_box": "&H6BFF5C&", "hook_text": "&H00101010&"},
    {"name": "solar", "highlight": "&H2AA8FF&", "accents": [(1.0, 0.66, 0.16), (1.0, 0.36, 0.30), (0.98, 0.92, 0.70), (0.45, 0.80, 1.0)],
     "bg": ((0.090, 0.035, 0.035), (0.220, 0.075, 0.090)), "hook_box": "&H2AA8FF&", "hook_text": "&H00101010&"},
    {"name": "violet", "highlight": "&HFF8AE0&", "accents": [(0.88, 0.54, 1.0), (0.35, 0.95, 1.0), (1.0, 0.85, 0.35), (1.0, 0.45, 0.65)],
     "bg": ((0.055, 0.030, 0.110), (0.150, 0.070, 0.260)), "hook_box": "&HFF8AE0&", "hook_text": "&H00101010&"},
]
SUBTITLE_FONT_FAMILY = "THE BOLD FONT (FREE VERSION)"   # name-table family of fonts/The-Bold-Font.ttf
FONTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")
MUSIC_DIR = "music"
MUSIC_VOLUME = 0.12
OUTPUT_DIR = "output"
WORK_DIR = "work"

# --- Sources ------------------------------------------------------------------
SCIENCE_FEEDS = [
    "https://www.quantamagazine.org/feed/",
    "https://www.nasa.gov/feed/",
    "https://phys.org/rss-feed/",
    "https://www.sciencealert.com/feed",
    "https://www.sciencedaily.com/rss/top/science.xml",
    "https://www.livescience.com/feeds/all",
]
ENTRIES_PER_FEED = 8
CANDIDATES_FOR_ANALYST = 20

HTTP_HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"),
    "Accept-Language": "en-US,en;q=0.9",
}

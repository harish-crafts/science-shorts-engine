"""The current video's visual theme (colors for captions, hook card, graphics).

Picked once per video from the article link, so reruns of the same story look
the same but consecutive videos look different.
"""
import hashlib

from config import THEMES

THEME = THEMES[0]


def set_theme(key):
    global THEME
    idx = int(hashlib.md5(str(key).encode()).hexdigest(), 16) % len(THEMES)
    THEME = THEMES[idx]
    print(f"🎨 Visual theme for this video: {THEME['name']}")
    return THEME


def theme():
    return THEME

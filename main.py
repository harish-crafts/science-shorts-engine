"""Science Shorts engine — orchestrator.

    python main.py                 # full run: pick story, render, upload
    python main.py --no-upload     # render only; video saved in ./output for review
    python main.py --topic URL     # build the video from one specific article

Flow:
  RSS -> Analyst -> full article -> Writer -> Fact-check Editor -> Visual Director
  -> Packager -> Kokoro voice (per scene, exact timing) -> stock/NASA/AI media with
  thumbnail vision check -> FFmpeg clips -> crossfades -> subtitles + music -> upload
"""
import argparse
import concurrent.futures
import json
import os
import random
import shutil
import subprocess
import sys
from datetime import datetime

from config import OUTPUT_DIR, WORK_DIR, MUSIC_DIR, VISUAL_MODE, ENABLE_MASCOT, MASCOT_NAME
from ai_agents import generate_unified_content
from audio_engine import synthesize_voice, get_audio_duration, word_timings, create_ass_subtitles
from media_engine import find_media, illustrate
from mascot import plan_appearances, render_appearance
from animations import render_template
from manim_engine import render_manim
from video_engine import plan_timeline, render_clip, assemble, final_mix, sfx_events
from style import set_theme


def render_animations(scenes, lengths, work_dir):
    """Template / Manim shots. Returns {scene_idx: media}; failures fall back to footage."""
    out = {}
    for i, s in enumerate(scenes):
        path = os.path.join(work_dir, f"anim_{i:02}.mp4")
        if s.get("kind") == "template":
            print(f"📊 scene {i}: '{s['template']}' animation")
            if render_template(s["template"], s["params"], lengths[i], path, seed=i):
                out[i] = {"kind": "anim", "path": path, "source": "Template"}
        elif s.get("kind") == "manim":
            print(f"✨ scene {i}: Manim animation — {s['manim_brief'][:70]}")
            if render_manim(s, lengths[i], path):
                out[i] = {"kind": "anim", "path": path, "source": "Manim"}
        if s.get("kind") in ("template", "manim") and i not in out:
            print(f"   ↩️ scene {i}: animation failed, falling back to footage")
    return out


def _split_points(bounds, lengths, offsets, words):
    """For each scene: seconds into its clip where a 2nd shot can cut (on a word start)."""
    starts = [0.0] + offsets
    points = []
    for i, (b0, b1) in enumerate(bounds):
        mid = (b0 + b1) / 2
        cands = [w["start"] for w in words if b0 + 0.8 < w["start"] < b1 - 0.6]
        if not cands:
            points.append(None)
            continue
        t = min(cands, key=lambda x: abs(x - mid)) - 0.04
        points.append(round(t - starts[i], 3))
    return points


def build_video(data, work_dir, synth=None):
    """Everything after the script: returns path of the finished video."""
    scenes = data["scenes"]
    texts = [s["text"] for s in scenes]
    set_theme(data.get("article_link") or data.get("youtube_title", ""))

    voice = os.path.join(work_dir, "voice.wav")
    bounds = synthesize_voice(texts, voice, synth=synth)
    total = get_audio_duration(voice)
    words = word_timings(texts, bounds, voice)
    kinds = [s.get("kind", "footage") for s in scenes]
    offsets, lengths, transitions = plan_timeline(bounds, total, kinds)
    print(f"⏱️ Voiceover {total:.1f}s across {len(scenes)} scenes")

    animated = render_animations(scenes, lengths, work_dir)
    if VISUAL_MODE == "illustrated":
        found = illustrate(scenes, lengths, work_dir, skip=set(animated))
    else:
        found = find_media(scenes, lengths, work_dir, skip=set(animated))
    media = [animated.get(i) or found[i] for i in range(len(scenes))]
    final_kinds = ["template" if m["source"] == "Template" else
                   "manim" if m["source"] == "Manim" else "footage" for m in media]

    print("🎞️ Rendering scene clips (punch-ins, parallax, second shots)...")
    splits = _split_points(bounds, lengths, offsets, words)
    # +0.25 s hidden tail: the transition filter stops the whole chain if a clip is even
    # one frame short of its cut point; the tail is never shown because the cut comes first.
    jobs = [(i, m, lengths[i] + 0.25, work_dir, splits[i]) for i, m in enumerate(media)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        clips = list(pool.map(render_clip, jobs))

    bg = os.path.join(work_dir, "bg.mp4")
    print("✂️ Cutting scenes together...")
    assemble(clips, offsets, transitions, bg)

    print("📝 Building captions and hook card...")
    subs = os.path.join(work_dir, "subs.ass")
    create_ass_subtitles(words, subs, hook_text=data.get("hook_text"))

    music = None
    if os.path.isdir(MUSIC_DIR):
        tracks = sorted(f for f in os.listdir(MUSIC_DIR) if f.lower().endswith((".mp3", ".m4a", ".wav")))
        if tracks:
            music = os.path.join(MUSIC_DIR, random.choice(tracks))

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out = os.path.join(OUTPUT_DIR, f"short_{datetime.now():%Y%m%d_%H%M%S}.mp4")
    overlays = []
    if ENABLE_MASCOT:
        for j, (start, dur, mood, x, y, flip) in enumerate(plan_appearances(bounds, final_kinds, total)):
            path = render_appearance(mood, dur, os.path.join(work_dir, f"nova_{j}.mov"), flip)
            if path:
                overlays.append((path, start, x, y))
        if overlays:
            print(f"🤖 {MASCOT_NAME} appears {len(overlays)} times")

    print("🔥 Final mix: mascot, captions, music ducking, sound effects, loudness...")
    final_mix(bg, voice, subs, music, total, out,
              sfx=sfx_events(offsets, transitions, final_kinds), overlays=overlays)

    sources = sorted({m["source"] for m in media})
    print(f"🖼️ Visual sources used: {', '.join(sources)}")
    if "NASA" in sources:
        data["caption"] = data.get("caption", "") + "\nSome imagery: NASA."
    return out


def job(upload=True, topic=None, keep_work=False):
    print("🚀 SCIENCE SHORTS ENGINE STARTING")
    posted = open("posted.txt").read().splitlines() if os.path.exists("posted.txt") else []

    article, data = generate_unified_content(posted, topic_link=topic)
    if not data:
        print("❌ No script produced — nothing posted (better than posting a generic video).")
        return False

    if os.path.isdir(WORK_DIR):
        shutil.rmtree(WORK_DIR)
    os.makedirs(WORK_DIR)
    try:
        video = build_video(data, WORK_DIR)
        with open(video.replace(".mp4", ".json"), "w") as f:
            json.dump({k: v for k, v in data.items()}, f, indent=2)
        print(f"🎬 Video ready: {video}")

        if not upload:
            print("⏸️ --no-upload: skipping YouTube/Instagram. Review the file above.")
            return True

        from uploaders import upload_to_youtube, upload_to_instagram
        yt = upload_to_youtube(video, data)
        cover = os.path.join(WORK_DIR, "cover.jpg")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", "1.5", "-i", video,
                        "-frames:v", "1", cover], check=False)
        upload_to_instagram(video, data.get("caption", ""), cover_image=cover)

        if yt:
            with open("posted.txt", "a") as f:
                f.write(article["link"] + "\n")
            print("✅ SUCCESS: Post live!")
            return True
        print("⚠️ YouTube upload failed; article not marked as posted.")
        return False
    finally:
        if not keep_work:
            shutil.rmtree(WORK_DIR, ignore_errors=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-upload", action="store_true", help="render only, don't publish")
    parser.add_argument("--topic", help="use this article URL instead of choosing from RSS")
    parser.add_argument("--keep-work", action="store_true", help="keep intermediate files in ./work")
    args = parser.parse_args()
    ok = job(upload=not args.no_upload, topic=args.topic, keep_work=args.keep_work)
    sys.exit(0 if ok else 1)

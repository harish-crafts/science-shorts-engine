"""Voiceover + timing + subtitles.

Changes vs. the old version:
  * Each scene is synthesized separately, so scene start/end times are EXACT
    (they used to be guessed from Whisper word counts, which drifted whenever
    Whisper split "1,000" or "CO2" differently, plus a +0.1 s per-scene bug).
  * Text is no longer stripped of apostrophes/hyphens before TTS
    ("we'll" -> "well", "it's" -> "its" changed both speech and meaning).
  * Subtitles show the SCRIPT's words (correct spelling) with Whisper's timing,
    and the ASS file points at the bundled font via fontsdir.
  * Output is a WAV (no MP3 encoder padding shifting the sync).
"""
import difflib
import os
import re
import subprocess

import numpy as np
import soundfile as sf

from config import (KOKORO_VOICE, KOKORO_SPEED, SCENE_GAP_SECONDS, SUBTITLE_FONT_FAMILY,
                    WIDTH, SUBTITLE_Y, SAFE_LEFT, SAFE_RIGHT)
import style

SAMPLE_RATE = 24000

try:
    from faster_whisper import WhisperModel
    WHISPER_AVAILABLE = True
except ImportError:
    WHISPER_AVAILABLE = False


def tts_text(text):
    """Light cleanup for speech: keep apostrophes, hyphens and sentence punctuation."""
    text = re.sub(r"\(.*?\)|\[.*?\]", "", text)
    text = text.replace("%", " percent").replace("&", " and ").replace("°C", " degrees Celsius")
    text = re.sub(r"[^\w\s\.,!\?'\-:;’]", " ", text)
    return " ".join(text.split()).strip()


def _synthesize_scene(pipeline, text):
    chunks = []
    for _, _, audio in pipeline(text, voice=KOKORO_VOICE, speed=KOKORO_SPEED, split_pattern=None):
        if audio is not None:
            chunks.append(np.asarray(audio, dtype=np.float32))
    if not chunks:
        return np.zeros(int(0.3 * SAMPLE_RATE), dtype=np.float32)
    audio = np.concatenate(chunks)
    # trim leading/trailing near-silence so cuts land on speech
    idx = np.where(np.abs(audio) > 0.01)[0]
    if len(idx):
        pad = int(0.04 * SAMPLE_RATE)
        audio = audio[max(0, idx[0] - pad): idx[-1] + pad]
    return audio


def synthesize_voice(scene_texts, out_wav, synth=None):
    """Returns list of (start, end) seconds per scene. `synth` is for tests."""
    if synth is None:
        from kokoro import KPipeline
        print("🎙️ Synthesizing voiceover with Kokoro (scene by scene)...")
        pipeline = KPipeline(lang_code="a")
        synth = lambda t: _synthesize_scene(pipeline, t)

    gap = np.zeros(int(SCENE_GAP_SECONDS * SAMPLE_RATE), dtype=np.float32)
    lead = np.zeros(int(0.15 * SAMPLE_RATE), dtype=np.float32)
    pieces, bounds, cursor = [lead], [], len(lead)
    for i, text in enumerate(scene_texts):
        audio = synth(tts_text(text))
        start = cursor / SAMPLE_RATE
        pieces.append(audio)
        cursor += len(audio)
        bounds.append([start, cursor / SAMPLE_RATE])
        pieces.append(gap if i < len(scene_texts) - 1 else np.zeros(int(0.6 * SAMPLE_RATE), np.float32))
        cursor += len(pieces[-1])

    raw = out_wav.replace(".wav", "_raw.wav")
    sf.write(raw, np.concatenate(pieces), SAMPLE_RATE)

    print("⚡ Mastering voice (EQ, compression, limiter)...")
    chain = ("highpass=f=70,"
             "equalizer=f=200:width_type=o:width=1.5:g=2,"
             "equalizer=f=3500:width_type=o:width=2:g=3,"
             "acompressor=threshold=-22dB:ratio=4:attack=5:release=80:makeup=4,"
             "alimiter=limit=0.89")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", raw, "-af", chain,
                    "-ar", "48000", out_wav], check=True)
    os.remove(raw)
    return bounds


def get_audio_duration(filename):
    res = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "default=noprint_wrappers=1:nokey=1", filename],
                         capture_output=True, text=True, check=True)
    return float(res.stdout.strip())


# ---------------------------------------------------------------------------
# Word timing
# ---------------------------------------------------------------------------
def _norm(word):
    return re.sub(r"[^a-z0-9]", "", word.lower())


def _whisper_words(wav, prompt):
    model = WhisperModel("base.en", device="cpu", compute_type="int8")
    segments, _ = model.transcribe(wav, word_timestamps=True, initial_prompt=prompt[:800],
                                   language="en", vad_filter=False)
    words = []
    for seg in segments:
        for w in seg.words or []:
            if w.word.strip():
                words.append({"word": w.word.strip(), "start": w.start, "end": w.end})
    return words


def _proportional(words, start, end):
    total = sum(len(w) + 1 for w in words) or 1
    out, t = [], start
    for w in words:
        d = (end - start) * (len(w) + 1) / total
        out.append({"word": w, "start": t, "end": t + d})
        t += d
    return out


def word_timings(scene_texts, bounds, wav):
    """Script words with timings. Whisper aligns them; scene bounds keep them honest."""
    script = []
    for s_idx, text in enumerate(scene_texts):
        for w in tts_text(text).split():
            script.append((s_idx, w))

    heard = []
    if WHISPER_AVAILABLE:
        try:
            print("🧠 Aligning subtitles with Whisper...")
            heard = _whisper_words(wav, " ".join(scene_texts))
        except Exception as exc:
            print(f"   ⚠️ Whisper failed ({exc.__class__.__name__}); using proportional timing.")

    timed = [None] * len(script)
    if heard:
        a = [_norm(w) for _, w in script]
        b = [_norm(h["word"]) for h in heard]
        for block in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks():
            for k in range(block.size):
                h = heard[block.b + k]
                s_idx = script[block.a + k][0]
                st, en = bounds[s_idx]
                # reject matches that land in the wrong scene
                if st - 0.3 <= h["start"] <= en + 0.3:
                    timed[block.a + k] = (max(st, h["start"]), min(en, max(h["end"], h["start"] + 0.08)))

    out = []
    for s_idx, text in enumerate(scene_texts):
        idxs = [k for k, (si, _) in enumerate(script) if si == s_idx]
        st, en = bounds[s_idx]
        k = 0
        while k < len(idxs):
            if timed[idxs[k]]:
                ws, we = timed[idxs[k]]
                out.append({"word": script[idxs[k]][1], "start": ws, "end": we})
                k += 1
                continue
            # run of unmatched words: spread between neighbours
            j = k
            while j < len(idxs) and not timed[idxs[j]]:
                j += 1
            left = out[-1]["end"] if out and k > 0 else st
            right = timed[idxs[j]][0] if j < len(idxs) else en
            if right <= left:
                right = left + 0.12 * (j - k)
            out.extend(_proportional([script[i][1] for i in idxs[k:j]], left, right))
            k = j
    return out


# ---------------------------------------------------------------------------
# Subtitles
# ---------------------------------------------------------------------------
def _ass_time(sec):
    sec = max(0.0, sec)
    cs = int(round(sec * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02}:{s:02}.{cs:02}"


NUMBER_WORDS = {"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
                "ten", "hundred", "hundreds", "thousand", "thousands", "million", "millions",
                "billion", "billions", "trillion", "percent", "half", "double", "twice"}


def _is_emphasis(word):
    w = re.sub(r"[^a-z0-9]", "", word.lower())
    return bool(re.search(r"\d", w)) or w in NUMBER_WORDS or len(w) >= 9


def _chunks(words, max_words=3, max_chars=14):
    chunks, cur = [], []
    for w in words:
        # start a new chunk *before* a word that would make the line too wide (no 2-line wraps)
        if cur and sum(len(x["word"]) + 1 for x in cur) + len(w["word"]) > max_chars:
            chunks.append(cur)
            cur = []
        cur.append(w)
        if len(cur) >= max_words or re.search(r"[\.!\?,;:]$", w["word"]):
            chunks.append(cur)
            cur = []
    if cur:
        chunks.append(cur)
    return chunks


def _ass_color(rgb):
    r, g, b = (int(max(0, min(1, c)) * 255) for c in rgb)
    return f"&H{b:02X}{g:02X}{r:02X}&"


def create_ass_subtitles(words, filename="subs.ass", hook_text=None):
    """Karaoke captions inside the Shorts safe zone + an on-screen hook card.

    * active word: theme highlight colour with a quick pop;
    * numbers and long key terms: theme accent colour (readers' eyes catch them);
    * hook card: big boxed headline for the first ~2.5 s — the frame that decides
      whether people swipe away.
    """
    th = style.theme()
    hi = th["highlight"]
    emph = _ass_color(th["accents"][1] if th["accents"][1] != (0.98, 0.98, 0.98) else th["accents"][2])
    cx = (SAFE_LEFT + WIDTH - SAFE_RIGHT) // 2 + 20
    header = (
        "[Script Info]\nScriptType: v4.00+\nPlayResX: 1080\nPlayResY: 1920\nWrapStyle: 0\n"
        "ScaledBorderAndShadow: yes\n\n[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
        "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
        "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Main,{SUBTITLE_FONT_FAMILY},88,&H00FFFFFF,&H000000FF,&H00000000,&H96000000,"
        f"-1,0,0,0,100,100,1,0,1,7,3,5,{SAFE_LEFT + 40},{SAFE_RIGHT},0,1\n"
        f"Style: Hook,{SUBTITLE_FONT_FAMILY},78,{th['hook_text']},&H000000FF,{th['hook_box']},"
        f"&H64000000&,-1,0,0,0,100,100,1,0,3,22,0,5,{SAFE_LEFT + 60},{SAFE_RIGHT + 20},0,1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n")
    lines = []

    if hook_text:
        end = 2.6
        if words:
            end = max(2.0, min(3.2, words[min(len(words) - 1, 7)]["end"]))
        hook = re.sub(r"[{}\\]", "", hook_text.upper())
        lines.append(f"Dialogue: 1,{_ass_time(0)},{_ass_time(end)},Hook,,0,0,0,,"
                     "{\\pos(" + f"{cx},470" + r")\fad(0,180)\fscx70\fscy70\t(0,140,\fscx106\fscy106)"
                     r"\t(140,230,\fscx100\fscy100)}" + hook)

    chunks = _chunks(words)
    for ci, chunk in enumerate(chunks):
        display = [re.sub(r"[{}\\]", "", w["word"]).upper().rstrip(",;:") for w in chunk]
        chunk_end = chunk[-1]["end"] + 0.25
        if ci + 1 < len(chunks):
            chunk_end = min(chunk_end, chunks[ci + 1][0]["start"])
        for i, w in enumerate(chunk):
            start = w["start"]
            end = chunk[i + 1]["start"] if i + 1 < len(chunk) else chunk_end
            if end <= start:
                continue
            parts = []
            for j, word in enumerate(display):
                if j == i:
                    parts.append("{\\c" + hi + r"\fscx116\fscy116\t(0,90,\fscx106\fscy106)}" + word + r"{\r}")
                elif _is_emphasis(chunk[j]["word"]):
                    parts.append("{\\c" + emph + "}" + word + r"{\r}")
                else:
                    parts.append(word)
            lines.append(f"Dialogue: 0,{_ass_time(start)},{_ass_time(end)},Main,,0,0,0,,"
                         + "{\\pos(" + f"{cx},{SUBTITLE_Y}" + ")}" + " ".join(parts))
    with open(filename, "w", encoding="utf-8") as f:
        f.write(header + "\n".join(lines) + "\n")

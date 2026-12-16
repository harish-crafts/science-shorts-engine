"""FFmpeg rendering: per-scene clips -> cut/transitioned background -> subtitles + audio mix.

Editing style (what Shorts viewers expect):
  * mostly HARD CUTS; every few scenes an accent transition (whip/zoom) with a whoosh;
  * long footage scenes get a second shot, cut on a word boundary (~2 s per shot);
  * stock video gets a slow sub-pixel push-in / pull-out so nothing feels static;
  * sound design from ./sfx: impact on the hook, whooshes, pops on graphics.

Fixes vs. the old version:
  * scene cuts come from exact per-scene audio times (no drift);
  * xfade offsets are absolute and clip lengths are derived from them;
  * stills are rendered at 2x before zoompan (removes the Ken Burns jitter), and
    landscape photos get a blurred backdrop instead of a 70% crop;
  * stock videos are no longer zoompanned (that resampled them to 25 fps and stuttered);
  * the subtitle font is loaded from the repo via fontsdir (it silently fell back
    to a default font on GitHub runners before);
  * the "color" fallback was a blurred TV test pattern; now a calm gradient;
  * final loudness normalized to -14 LUFS (what YouTube/Instagram target).
"""
import os
import subprocess

import numpy as np

from config import (WIDTH, HEIGHT, FPS, TRANSITION_SECONDS, FONTS_DIR, MUSIC_VOLUME,
                    ENABLE_PARALLAX, ACCENT_EVERY, PUNCH_ZOOM, SFX_DIR, SFX_VOLUME)

try:
    import cv2
except ImportError:
    cv2 = None

CUT = 1.0 / FPS                      # a one-frame "transition" == a hard cut
ACCENT_TRANSITIONS = ["smoothleft", "zoomin", "smoothup", "slideleft", "coverleft"]

GRADE = "eq=contrast=1.06:saturation=1.12,vignette=PI/5"
X264 = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", "-r", str(FPS)]


def _run(cmd, what):
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg failed while {what}:\n{res.stderr[-1500:]}")


def _probe_size(path):
    res = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height", "-of", "csv=p=0", path],
                         capture_output=True, text=True)
    try:
        w, h = res.stdout.strip().split("\n")[0].split(",")[:2]
        return int(w), int(h)
    except Exception:
        return 0, 0


def plan_timeline(bounds, total, kinds=None):
    """Absolute xfade offsets, per-clip lengths and per-cut transitions.

    Each cut lands just before its line starts. Most cuts are hard cuts; every
    ACCENT_EVERY-th cut, and any cut into/out of an animation, gets an accent
    transition. Returns (offsets, lengths, transitions) where transitions[k] is
    (name, duration) for the cut into clip k+1.
    """
    kinds = kinds or ["footage"] * len(bounds)
    transitions = []
    for k in range(1, len(bounds)):
        animated = kinds[k] != "footage" or kinds[k - 1] != "footage"
        if k % ACCENT_EVERY == 0 or animated:
            transitions.append((ACCENT_TRANSITIONS[(k // ACCENT_EVERY) % len(ACCENT_TRANSITIONS)],
                                TRANSITION_SECONDS))
        else:
            transitions.append(("fade", CUT))
    cuts = [max(0.0, b[0] - 0.06) for b in bounds[1:]]          # cut just before speech
    offsets = []
    for k, c in enumerate(cuts):
        d = transitions[k][1]
        prev_end = (offsets[k - 1] + transitions[k - 1][1]) if k else 0.0
        offsets.append(max(c - d / 2, prev_end + 0.5))           # every clip >= 0.5 s visible
    lengths = []
    starts = [0.0] + offsets
    for k in range(len(starts)):
        end = (offsets[k] + transitions[k][1]) if k < len(offsets) else total
        lengths.append(round(end - starts[k], 3))
    return offsets, lengths, transitions


def _exposure_fix(src, at=0.5):
    """Extra filter that lifts dark/murky footage (dark shots read as 'nothing here' on a
    phone and get swiped). Returns '' if the shot is already bright enough."""
    try:
        res = subprocess.run(["ffmpeg", "-hide_banner", "-ss", f"{at}", "-i", src, "-frames:v", "1",
                              "-vf", "scale=270:-2,signalstats,metadata=print:key=lavfi.signalstats.YAVG",
                              "-f", "null", "-"], capture_output=True, text=True, timeout=30)
        yavg = float(res.stderr.split("YAVG=")[1].split()[0])
    except Exception:
        return ""
    if yavg >= 75:
        return ""
    gamma, lift = (1.7, 0.05) if yavg < 45 else (1.35, 0.03)
    return f"eq=gamma={gamma}:brightness={lift}:contrast=1.1:saturation=1.1,"


def _still_to_clip(src, out, length, idx):
    w2, h2 = WIDTH * 2, HEIGHT * 2
    w, h = _probe_size(src)
    still = out.replace(".mp4", "_still.jpg")
    if w and h and w / h > 0.8:          # landscape/square: blurred backdrop + centered photo
        fg_w = int(w2 * 1.25)
        vf = (f"split[a][b];[a]scale={w2}:{h2}:force_original_aspect_ratio=increase,crop={w2}:{h2},"
              f"boxblur=40:3,eq=brightness=-0.12:saturation=1.1[bg];"
              f"[b]scale={fg_w}:-2,crop=min(iw\\,{w2}):min(ih\\,{h2})[fg];"
              f"[bg][fg]overlay=(W-w)/2:(H-h)/2")
    else:
        vf = f"scale={w2}:{h2}:force_original_aspect_ratio=increase,crop={w2}:{h2}"
    vf = _exposure_fix(src, at=0) + vf
    _run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-filter_complex", vf,
          "-frames:v", "1", "-q:v", "2", still], "preparing still")

    if ENABLE_PARALLAX:
        from parallax import render_parallax
        if render_parallax(still, out, length, idx):
            os.remove(still)
            return

    frames = max(2, int(round(length * FPS)))
    z = 0.14
    moves = [
        (f"1+{z}*on/{frames}", "iw/2-(iw/zoom/2)", "ih/2-(ih/zoom/2)"),                 # push in
        (f"{1+z}-{z}*on/{frames}", "iw/2-(iw/zoom/2)", "ih/2-(ih/zoom/2)"),             # pull out
        (f"{1+z}", "iw/2-(iw/zoom/2)", f"(ih-ih/zoom)*(0.15+0.7*on/{frames})"),         # tilt down
        (f"{1+z}", f"(iw-iw/zoom)*(0.8-0.6*on/{frames})", "ih/2-(ih/zoom/2)"),          # pan left
    ]
    zexp, xexp, yexp = moves[idx % len(moves)]
    vf = (f"zoompan=z='{zexp}':x='{xexp}':y='{yexp}':d={frames}:s={WIDTH}x{HEIGHT}:fps={FPS},"
          f"setsar=1,{GRADE}")
    _run(["ffmpeg", "-y", "-loglevel", "error", "-i", still, "-vf", vf, "-frames:v", str(frames),
          *X264, out], "animating still")
    os.remove(still)


def _video_to_clip(src, out, length, idx=0):
    cover = (f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase:flags=lanczos,"
             f"crop={WIDTH}:{HEIGHT},fps={FPS},setsar=1,{_exposure_fix(src)}"
             f"unsharp=5:5:0.4:5:5:0,{GRADE}")
    dur = 0.0
    try:
        dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                    "-of", "csv=p=0", src], capture_output=True, text=True).stdout.strip())
    except ValueError:
        pass
    skip = 0.6 if dur > length + 1.2 else 0.0      # stock clips often open with a fade
    decode = ["ffmpeg", "-loglevel", "error", "-ss", f"{skip}", "-stream_loop", "-1", "-i", src,
              "-t", f"{length:.3f}", "-vf", cover, "-an"]
    if cv2 is None or PUNCH_ZOOM <= 0:
        _run(["ffmpeg", "-y", *decode[1:], *X264, out], "processing video clip")
        return
    _punch_pipe(decode, out, length, idx)


def _punch_pipe(decode_cmd, out, length, idx):
    """Decode -> slow eased zoom with cv2.warpAffine (sub-pixel, so no jitter) -> encode."""
    frames = max(2, int(round(length * FPS)))
    reader = subprocess.Popen(decode_cmd + ["-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    writer = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
                               "-pix_fmt", "bgr24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS),
                               "-i", "-", *X264, out], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    size = WIDTH * HEIGHT * 3
    push_in = idx % 2 == 0
    drift = (-1) ** (idx // 2) * 0.012 * WIDTH          # tiny sideways drift, alternating
    last = None
    try:
        for f in range(frames):
            buf = reader.stdout.read(size)
            if len(buf) < size:
                if last is None:
                    break
                frame = last                              # source ran short: hold last frame
            else:
                frame = np.frombuffer(buf, np.uint8).reshape(HEIGHT, WIDTH, 3)
                last = frame
            u = f / max(1, frames - 1)
            e = u * u * (3 - 2 * u)
            z = 1 + PUNCH_ZOOM * (e if push_in else 1 - e)
            tx = (1 - z) * WIDTH / 2 + drift * (e - 0.5)
            ty = (1 - z) * HEIGHT / 2
            m = np.float32([[z, 0, tx], [0, z, ty]])
            writer.stdin.write(cv2.warpAffine(frame, m, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR,
                                              borderMode=cv2.BORDER_REFLECT).tobytes())
        writer.stdin.close()
        reader.stdout.close()
        reader.wait()
        if writer.wait() != 0 or last is None:
            raise RuntimeError("punch-in encode failed")
    except BrokenPipeError:
        raise RuntimeError("punch-in pipe broke")
    finally:
        for p in (reader, writer):
            if p.poll() is None:
                p.kill()


def _anim_to_clip(src, out, length):
    """Template/Manim clip: fit to 9:16, hold the last frame if it is too short."""
    vf = (f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=decrease,"
          f"pad={WIDTH}:{HEIGHT}:(ow-iw)/2:(oh-ih)/2:color=0x070b1e,fps={FPS},setsar=1,"
          f"tpad=stop_mode=clone:stop_duration={length:.3f}")
    _run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-t", f"{length:.3f}", "-vf", vf,
          "-an", *X264, out], "processing animation")


def _color_clip(out, length):
    src = (f"gradients=s={WIDTH}x{HEIGHT}:c0=0x0b1026:c1=0x1e3a6e:c2=0x3a1f5d:nb_colors=3:"
           f"speed=0.008:r={FPS}:d={length:.3f}")
    _run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", src, "-vf", GRADE,
          *X264, out], "making fallback gradient")


def _render_one(media, out, length, idx):
    if media["kind"] == "anim":
        _anim_to_clip(media["path"], out, length)
    elif media["kind"] == "video":
        _video_to_clip(media["path"], out, length, idx)
    elif media["kind"] == "image":
        _still_to_clip(media["path"], out, length, idx)
    else:
        _color_clip(out, length)


def render_clip(args):
    """args: (idx, media, length, work_dir[, split_at]). `media` may carry an "alt" shot;
    with split_at (seconds into the clip) the scene is cut into two shots there."""
    idx, media, length, work_dir = args[:4]
    split_at = args[4] if len(args) > 4 else None
    out = os.path.join(work_dir, f"clip_{idx:02}.mp4")
    try:
        alt = media.get("alt")
        if alt and split_at and 0.9 < split_at < length - 0.9:
            a = os.path.join(work_dir, f"clip_{idx:02}a.mp4")
            b = os.path.join(work_dir, f"clip_{idx:02}b.mp4")
            _render_one(media, a, split_at, idx)
            _render_one(alt, b, length - split_at, idx + 1)
            lst = os.path.join(work_dir, f"clip_{idx:02}.txt")
            with open(lst, "w") as f:
                f.write(f"file '{os.path.abspath(a)}'\nfile '{os.path.abspath(b)}'\n")
            _run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst,
                  "-c", "copy", out], "joining sub-shots")
        else:
            _render_one(media, out, length, idx)
    except RuntimeError as exc:
        print(f"   ⚠️ clip {idx} failed, using gradient: {str(exc).splitlines()[0]}")
        _color_clip(out, length)
    return out


def assemble(clips, offsets, transitions, out):
    if len(clips) == 1:
        _run(["ffmpeg", "-y", "-loglevel", "error", "-i", clips[0], "-c", "copy", out], "copying")
        return
    inputs = []
    for c in clips:
        inputs += ["-i", c]
    norm = "".join(f"[{i}:v]settb=AVTB,fps={FPS},format=yuv420p[n{i}];" for i in range(len(clips)))
    chain, prev = "", "[n0]"
    for k, off in enumerate(offsets, start=1):
        name, dur = transitions[k - 1]
        label = f"[x{k}]" if k < len(offsets) else "[vout]"
        chain += (f"{prev}[n{k}]xfade=transition={name}:duration={dur:.4f}:offset={off:.3f}{label};")
        prev = label
    _run(["ffmpeg", "-y", "-loglevel", "error", *inputs, "-filter_complex", norm + chain.rstrip(";"),
          "-map", "[vout]", *X264, out], "cutting clips together")


def sfx_events(offsets, transitions, kinds):
    """(time, file, volume) cues: impact on the hook, whoosh on accent cuts, pop on graphics."""
    def path(name):
        for ext in (".mp3", ".MP3", ".wav"):
            p = os.path.join(SFX_DIR, name + ext)
            if os.path.exists(p):
                return p
        return None
    ev = []
    if path("impact"):
        ev.append((0.0, path("impact"), 0.55))
    for k, ((name, dur), off) in enumerate(zip(transitions, offsets), start=1):
        if dur > CUT and path("swoosh"):
            ev.append((max(0.0, off - 0.12), path("swoosh"), 0.6))
        if kinds[k] == "template" and path("pop"):
            ev.append((off + dur + 0.25, path("pop"), 0.45))
    return ev


def final_mix(bg_video, voice_wav, subs_ass, music_file, total, out, sfx=(), overlays=()):
    """Mascot overlays, burned captions, ducked music, sound effects, loudness.
    overlays: [(path_to_transparent_mov, start_seconds, x, y)] — drawn under the captions."""
    subs = subs_ass.replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
    fonts = FONTS_DIR.replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", bg_video, "-i", voice_wav]
    fmt = "aformat=sample_rates=48000:channel_layouts=stereo"
    af = f"[1:a]{fmt},asplit=2[vm][vsc];"
    n = 2
    vf, base = "", "[0:v]"
    for j, (path, start, x, y) in enumerate(overlays):
        cmd += ["-i", path]
        vf += (f"[{n}:v]setpts=PTS-STARTPTS+{start:.3f}/TB[m{j}];"
               f"{base}[m{j}]overlay={x}:{y}:eof_action=pass[o{j}];")
        base = f"[o{j}]"
        n += 1
    vf += f"{base}ass=filename='{subs}':fontsdir='{fonts}'[v]"
    beds = ["[vm]"]
    if music_file:
        cmd += ["-stream_loop", "-1", "-i", music_file]
        fade_at = max(0.0, total - 0.8)
        af += (f"[{n}:a]{fmt},volume={MUSIC_VOLUME},afade=t=in:d=0.5,"
               f"afade=t=out:st={fade_at:.2f}:d=0.8[bg];"
               f"[bg][vsc]sidechaincompress=threshold=0.04:ratio=6:attack=15:release=350[duck];")
        beds.append("[duck]")
        n += 1
    else:
        af += "[vsc]anullsink;"
    sfx = [e for e in sfx if e[1] and e[0] < total - 0.2]
    for j, (t, path, vol) in enumerate(sfx):
        cmd += ["-i", path]
        ms = int(t * 1000)
        af += f"[{n}:a]{fmt},volume={vol * SFX_VOLUME:.3f},adelay={ms}|{ms}[s{j}];"
        beds.append(f"[s{j}]")
        n += 1
    af += (f"{''.join(beds)}amix=inputs={len(beds)}:duration=first:normalize=0,"
           f"loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000[a]")
    cmd += ["-filter_complex", f"{vf};{af}", "-map", "[v]", "-map", "[a]", "-t", f"{total:.3f}",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-r", str(FPS), "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", out]
    _run(cmd, "final mix")

"""Finds the right visual for every scene.

Pipeline per scene:
  1. Search several sources with the visual director's 3 literal queries:
     Pexels videos + photos, Pixabay videos + photos, NASA image library (space shots).
  2. Score every candidate by meaning (sentence embeddings) against the scene's
     *visual description*, plus small bonuses (motion, portrait, resolution).
  3. Gemini looks at the thumbnails of the top candidates and ranks the ones that
     actually show the subject (tags alone are noisy).
  4. Anything with no good match gets an AI image drawn from a precise prompt.

Bugs this replaces:
  * main.py used an undefined `session`, so every stock search raised NameError,
    was swallowed by `except: pass`, and every scene fell back to AI images.
  * candidates were scored against narration fragments ("Completely shatter.")
    and against the Pexels URL including "https www pexels com video 12345".
  * Pixabay results had to be >=1080x1920 portrait; almost none are, so it never hit.
"""
import concurrent.futures
import os
import random
import re
import subprocess
import threading
import time
import urllib.parse

from config import (PEXELS_KEY, PIXABAY_KEY, POLLINATIONS_API_KEY, MIN_SEMANTIC_SCORE,
                    CANDIDATES_PER_SCENE_FOR_VISION, VISION_RERANK, AI_IMAGE_PROVIDERS,
                    GEMINI_IMAGE_MODEL, GEMINI_KEY, SPLIT_SHOT_SECONDS, ART_STYLE,
                    STRONG_SEMANTIC_SCORE)
from net import session, download
import llm

_model = None
_model_lock = threading.Lock()
_STOP = set("a an the of in on at to for with and or is are was were be by from into "
            "its it this that as over under near".split())


# ---------------------------------------------------------------------------
# Similarity
# ---------------------------------------------------------------------------
def _embedder():
    global _model
    with _model_lock:
        if _model is None:
            try:
                from sentence_transformers import SentenceTransformer
                print("🧠 Loading semantic embedding model...")
                _model = SentenceTransformer("all-MiniLM-L6-v2")
            except Exception as exc:
                print(f"⚠️ Embeddings unavailable ({exc.__class__.__name__}); using keyword overlap.")
                _model = False
    return _model


def _words(text):
    out = set()
    for w in re.findall(r"[a-z]+", (text or "").lower()):
        if w in _STOP or len(w) < 3:
            continue
        out.add(w[:-1] if w.endswith("s") and len(w) > 4 else w)
    return out


def similarity_scores(query, texts):
    if not texts:
        return []
    model = _embedder()
    if model:
        from sentence_transformers import util
        q = model.encode(query, convert_to_tensor=True)
        c = model.encode(texts, convert_to_tensor=True, batch_size=64)
        return util.cos_sim(q, c)[0].tolist()
    qw = _words(query)
    return [len(qw & _words(t)) / max(1, min(len(qw), 6)) for t in texts]


# ---------------------------------------------------------------------------
# Sources -> list of candidate dicts
# ---------------------------------------------------------------------------
def _pexels_slug(url):
    m = re.search(r"/(?:video|photo)/([^/]+)/?$", url or "")
    slug = m.group(1) if m else ""
    slug = re.sub(r"-?\d+$", "", slug)
    return slug.replace("-", " ").strip()


def _pexels_videos(query):
    if not PEXELS_KEY:
        return []
    try:
        res = session.get("https://api.pexels.com/videos/search",
                          params={"query": query, "per_page": 15, "size": "medium"},
                          headers={"Authorization": PEXELS_KEY}, timeout=15)
        videos = res.json().get("videos", []) if res.status_code == 200 else []
    except Exception:
        return []
    out = []
    for v in videos:
        files = [f for f in v.get("video_files", [])
                 if f.get("link") and f.get("width") and f.get("height")
                 and "mp4" in (f.get("file_type") or "mp4")]
        if not files:
            continue
        # Smallest file that is still >= 1080 on its short side; else the biggest one.
        good = [f for f in files if min(f["width"], f["height"]) >= 1080]
        best = min(good, key=lambda f: f["width"] * f["height"]) if good else \
            max(files, key=lambda f: f["width"] * f["height"])
        out.append({"id": f"pexels-v-{v['id']}", "kind": "video", "source": "Pexels",
                    "url": best["link"], "thumb": v.get("image"),
                    "text": _pexels_slug(v.get("url", "")),
                    "w": best["width"], "h": best["height"],
                    "duration": v.get("duration", 0)})
    return out


def _pexels_photos(query):
    if not PEXELS_KEY:
        return []
    try:
        res = session.get("https://api.pexels.com/v1/search",
                          params={"query": query, "per_page": 12},
                          headers={"Authorization": PEXELS_KEY}, timeout=15)
        photos = res.json().get("photos", []) if res.status_code == 200 else []
    except Exception:
        return []
    out = []
    for p in photos:
        src = p.get("src", {})
        if not src.get("original"):
            continue
        out.append({"id": f"pexels-p-{p['id']}", "kind": "image", "source": "Pexels",
                    "url": src["original"] + "?auto=compress&cs=tinysrgb&fit=max&w=2400&h=2400",
                    "thumb": src.get("medium") or src.get("small"),
                    "text": p.get("alt") or _pexels_slug(p.get("url", "")),
                    "w": p.get("width", 0), "h": p.get("height", 0)})
    return out


def _pixabay_videos(query):
    if not PIXABAY_KEY:
        return []
    try:
        res = session.get("https://pixabay.com/api/videos/",
                          params={"key": PIXABAY_KEY, "q": query[:100], "per_page": 15,
                                  "safesearch": "true"}, timeout=15)
        hits = res.json().get("hits", []) if res.status_code == 200 else []
    except Exception:
        return []
    out = []
    for h in hits:
        sizes = h.get("videos", {})
        options = [s for s in (sizes.get("large"), sizes.get("medium")) if s and s.get("url")]
        options = [s for s in options if min(s.get("width", 0), s.get("height", 0)) >= 720]
        if not options:
            continue
        best = options[0]
        thumb = (sizes.get("small") or {}).get("thumbnail") or (sizes.get("tiny") or {}).get("thumbnail")
        out.append({"id": f"pixabay-v-{h['id']}", "kind": "video", "source": "Pixabay",
                    "url": best["url"], "thumb": thumb, "text": h.get("tags", ""),
                    "w": best.get("width", 0), "h": best.get("height", 0),
                    "duration": h.get("duration", 0)})
    return out


def _pixabay_photos(query):
    if not PIXABAY_KEY:
        return []
    try:
        res = session.get("https://pixabay.com/api/",
                          params={"key": PIXABAY_KEY, "q": query[:100], "per_page": 12,
                                  "image_type": "photo", "safesearch": "true"}, timeout=15)
        hits = res.json().get("hits", []) if res.status_code == 200 else []
    except Exception:
        return []
    return [{"id": f"pixabay-p-{h['id']}", "kind": "image", "source": "Pixabay",
             "url": h.get("largeImageURL"), "thumb": h.get("webformatURL") or h.get("previewURL"),
             "text": h.get("tags", ""), "w": h.get("imageWidth", 0), "h": h.get("imageHeight", 0)}
            for h in hits if h.get("largeImageURL")]


def _nasa_images(query):
    """NASA Image and Video Library: free, no key, public domain. Great for space."""
    try:
        res = session.get("https://images-api.nasa.gov/search",
                          params={"q": query, "media_type": "image", "page_size": 15}, timeout=15)
        items = res.json().get("collection", {}).get("items", []) if res.status_code == 200 else []
    except Exception:
        return []
    out = []
    for it in items:
        data = (it.get("data") or [{}])[0]
        links = it.get("links") or []
        nasa_id = data.get("nasa_id")
        if not nasa_id or not links:
            continue
        text = " ".join([data.get("title", ""), " ".join(data.get("keywords", [])[:8]),
                         (data.get("description") or "")[:200]])
        out.append({"id": f"nasa-{nasa_id}", "kind": "image", "source": "NASA",
                    "url": None, "collection": it.get("href"),
                    "thumb": links[0].get("href"), "text": text, "w": 0, "h": 0})
    return out


def _resolve_nasa(cand):
    try:
        files = session.get(cand["collection"], timeout=15).json()
    except Exception:
        return None
    files = [f.replace(" ", "%20") for f in files if isinstance(f, str)]
    for tag in ("~large.jpg", "~orig.jpg", "~medium.jpg", "~large.png", "~orig.png"):
        for f in files:
            if f.lower().endswith(tag):
                return f.replace("http://", "https://")
    return None


def gather_candidates(scene):
    queries = scene["queries"]
    jobs = []
    for q in queries:
        jobs += [(_pexels_videos, q), (_pixabay_videos, q)]
    for q in queries[:2]:
        jobs += [(_pexels_photos, q), (_pixabay_photos, q)]
        if scene.get("space"):
            jobs.append((_nasa_images, q))
    found = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        for results in pool.map(lambda j: j[0](j[1]), jobs):
            for c in results:
                found.setdefault(c["id"], c)
    return list(found.values())


# ---------------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------------
def _quality_bonus(c, scene, need_seconds):
    bonus = 0.0
    w, h = c.get("w") or 0, c.get("h") or 0
    if c["kind"] == "video":
        bonus += 0.06
        if c.get("duration", 0) >= need_seconds:
            bonus += 0.02
    if h and w:
        if h > w:
            bonus += 0.05                      # native vertical, no crop needed
        elif h < 1080:
            bonus -= 0.06                      # landscape crop will be soft
    if c["source"] == "NASA" and scene.get("space"):
        bonus += 0.06
    if scene.get("prefer_ai"):
        bonus -= 0.08
    return bonus


def rank_candidates(scene, cands, need_seconds):
    if not cands:
        return []
    target = f"{scene['visual']}. {scene['queries'][0]}"
    sims = similarity_scores(target, [c["text"] or "" for c in cands])
    ranked = []
    for c, s in zip(cands, sims):
        if s < MIN_SEMANTIC_SCORE:
            continue
        c = dict(c, sim=round(s, 3), score=round(s + _quality_bonus(c, scene, need_seconds), 3))
        ranked.append(c)
    ranked.sort(key=lambda c: c["score"], reverse=True)
    return ranked


def _thumb_bytes(url, tmp):
    """Small JPEG bytes from a URL or a local file path."""
    if url and os.path.isfile(url):
        tmp = url
    elif not url or not download(url, tmp, timeout=20, max_bytes=8 * 1024 * 1024):
        return None
    small = tmp + ".s.jpg"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-vf",
                    "scale=320:320:force_original_aspect_ratio=decrease", "-frames:v", "1",
                    "-q:v", "5", small], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if not os.path.exists(small):
        return None
    with open(small, "rb") as f:
        return f.read()


def vision_rerank(scenes, ranked_lists, work_dir):
    """Let Gemini look at thumbnails; returns {scene_idx: [candidate ids best->worst]}."""
    letters = "abcdefgh"
    decisions = {}
    batch = []
    for i, ranked in enumerate(ranked_lists):
        if ranked:
            batch.append(i)
    for start in range(0, len(batch), 5):
        chunk = batch[start:start + 5]
        parts = [{"text": "You are checking B-roll for a science video. For each scene, look at "
                          "the numbered candidate thumbnails and rank ONLY the ones that clearly "
                          "show the described subject (right animal/object/place, not just a "
                          "similar mood). Be strict. Exclude: the wrong era, culture or place "
                          "(e.g. Egyptian hieroglyphs or Arabic/Chinese books for a Roman story); "
                          "medical imagery (CT scanners, brain scans, X-ray films) unless the "
                          "scene is medical; visible text, magazine titles, brand names, logos or "
                          "watermarks; people posing for the camera when the scene is not about "
                          "people; dark, murky or out-of-focus shots. For scene 0 (the hook) only "
                          "accept a bright, sharp, striking image. An empty list means none fit.\n"}]
        labels = {}
        for i in chunk:
            parts.append({"text": f"\nSCENE {i}: narration \"{scenes[i]['text']}\" — wanted shot: "
                                  f"{scenes[i]['visual']}"})
            for j, c in enumerate(ranked_lists[i][:CANDIDATES_PER_SCENE_FOR_VISION]):
                img = _thumb_bytes(c["thumb"], os.path.join(work_dir, f"thumb_{i}_{j}"))
                if not img:
                    continue
                label = f"{i}{letters[j]}"
                labels[label] = c["id"]
                parts.append({"text": f"candidate {label} ({c['kind']}):"})
                parts.append(llm.image_part(img))
        if not labels:
            continue
        parts.append({"text": '\nReturn JSON: {"scenes": [{"scene": 0, "ranking": ["0b", "0a"]}]}'})
        out = llm.generate(parts, temperature=0.1, timeout=150)
        for s in (out or {}).get("scenes", []) if isinstance(out, dict) else []:
            try:
                idx = int(s.get("scene"))
            except (TypeError, ValueError):
                continue
            ids = [labels[l] for l in s.get("ranking", []) if l in labels]
            decisions[idx] = ids
    return decisions


# ---------------------------------------------------------------------------
# AI images
# ---------------------------------------------------------------------------
def _is_image(path):
    if not os.path.exists(path) or os.path.getsize(path) < 10_000:
        return False
    with open(path, "rb") as f:
        head = f.read(12)
    return head[:3] == b"\xff\xd8\xff" or head[:8] == b"\x89PNG\r\n\x1a\n" or head[8:12] == b"WEBP"


# Pollinations limits: the keyless endpoint allows ~1 request / 15 s; a free key
# (enter.pollinations.ai) allows much faster use. Requests are serialized and spaced
# so parallel scene workers never burst past the limit (bursts came back as HTTP 402).
_poll_lock = threading.Lock()
_poll_last = 0.0
_poll_402 = {}                 # endpoint -> count of 402/401/403 answers
_blocked_endpoints = set()
_gemini_image_off = False


def _poll_interval():
    return 5.0 if POLLINATIONS_API_KEY else 16.0


def _pollinations(prompt, path):
    global _poll_last
    q = urllib.parse.quote(prompt[:1200], safe="")
    seed = random.randint(1, 10**8)
    urls = []
    if POLLINATIONS_API_KEY:
        urls.append(f"https://gen.pollinations.ai/image/{q}?width=1080&height=1920&model=flux"
                    f"&nologo=true&seed={seed}&key={POLLINATIONS_API_KEY}")
    urls.append(f"https://image.pollinations.ai/prompt/{q}?width=1080&height=1920&model=flux"
                f"&nologo=true&seed={seed}")
    for url in urls:
        endpoint = url.split("/")[2]
        for _ in range(2):
            if endpoint in _blocked_endpoints:
                break
            with _poll_lock:                       # one request at a time, spaced
                wait = _poll_interval() - (time.time() - _poll_last)
                if wait > 0:
                    time.sleep(wait)
                status = _download_status(url, path)
                _poll_last = time.time()
            if status == 200 and _is_image(path):
                return True
            if status in (401, 402, 403):
                # 402 = insufficient balance / over the free limit. Give it one spaced
                # retry; after 3 such answers stop using this endpoint for the run.
                _poll_402[endpoint] = _poll_402.get(endpoint, 0) + 1
                if _poll_402[endpoint] >= 3 and endpoint not in _blocked_endpoints:
                    print(f"   🚫 {endpoint} keeps answering {status}; not using it again this run"
                          + ("" if POLLINATIONS_API_KEY else " (a free POLLINATIONS_API_KEY lifts this)"))
                    _blocked_endpoints.add(endpoint)
            elif status != 200:
                print(f"   ⚠️ {endpoint} answered {status}")
    return False


def _download_status(url, path):
    """Like net.download but returns the HTTP status (0 on network error)."""
    try:
        with session.get(url, stream=True, timeout=120) as res:
            if res.status_code != 200:
                return res.status_code
            with open(path, "wb") as f:
                for chunk in res.iter_content(1024 * 256):
                    f.write(chunk)
            return 200
    except Exception:
        return 0


def ai_images_available():
    """False once every configured image provider has been shut off for this run."""
    for p in AI_IMAGE_PROVIDERS:
        if p == "pollinations":
            endpoints = {"image.pollinations.ai"} | ({"gen.pollinations.ai"} if POLLINATIONS_API_KEY else set())
            if not endpoints <= _blocked_endpoints:
                return True
        if p == "gemini" and GEMINI_KEY and not _gemini_image_off:
            return True
    return False


def _gemini_image(prompt, path):
    global _gemini_image_off
    if not GEMINI_KEY or _gemini_image_off:
        return False
    import base64
    parts = llm.generate(
        [{"text": prompt}],
        json_mode=False, temperature=0.8, models=[GEMINI_IMAGE_MODEL], timeout=180, attempts=1,
        extra_config={"responseModalities": ["IMAGE"], "imageConfig": {"aspectRatio": "9:16"}})
    if not parts and llm.last_status.get(GEMINI_IMAGE_MODEL) == 429:
        print(f"   🚫 {GEMINI_IMAGE_MODEL} has no quota on this key; not using it again this run")
        _gemini_image_off = True
    for p in parts or []:
        data = (p.get("inlineData") or p.get("inline_data") or {}).get("data")
        if data:
            with open(path, "wb") as f:
                f.write(base64.b64decode(data))
            return _is_image(path)
    return False


def generate_ai_image(prompt, path, styled=False):
    """styled=True: the channel's fixed ART_STYLE (illustrated mode); else photoreal."""
    base = prompt.strip().rstrip(".")
    if styled:
        full = f"{base}. {ART_STYLE}"
    else:
        full = f"{base}. Vertical 9:16, photorealistic, sharp focus, natural colors, no text, no watermark"
    for provider in AI_IMAGE_PROVIDERS:
        fn = {"pollinations": _pollinations, "gemini": _gemini_image}.get(provider)
        if fn and fn(full, path):
            print(f"   🎨 AI image via {provider}")
            return True
    return False


# ---------------------------------------------------------------------------
# Illustrated mode: one art style for the whole video
# ---------------------------------------------------------------------------
def _qa_images(items, work_dir):
    """Gemini checks each generated image against its shot. Returns set of bad keys."""
    if not (VISION_RERANK and GEMINI_KEY) or not items:
        return set()
    parts = [{"text": "You are the art director of a science channel. For each image, decide if it "
                      "clearly and accurately shows the requested shot (right subject, no garbled "
                      "anatomy or objects, no text/letters/watermarks, not empty or abstract mush, "
                      "right era/culture/place, bright enough to read on a phone). "
                      "Be strict about scientific and historical accuracy, lenient about artistic "
                      "details.\n"}]
    keys = []
    for key, (path, want) in items.items():
        img = _thumb_bytes(os.path.abspath(path), os.path.join(work_dir, f"qa_{key}"))
        if not img:
            continue
        keys.append(key)
        parts.append({"text": f"\nimage {key} — requested: {want}"})
        parts.append(llm.image_part(img))
    if not keys:
        return set()
    parts.append({"text": '\nReturn JSON: {"results": [{"image": "<key>", "ok": true, "problem": ""}]}'})
    out = llm.generate(parts, temperature=0.1, timeout=150)
    bad = set()
    for r in (out or {}).get("results", []) if isinstance(out, dict) else []:
        if str(r.get("image")) in keys and r.get("ok") is False:
            bad.add(str(r["image"]))
            print(f"   🧐 art director rejected image {r['image']}: {str(r.get('problem'))[:80]}")
    return bad


def illustrate(scenes, durations, work_dir, skip=frozenset()):
    """Every footage scene becomes 1-2 images in the channel's art style.
    Scenes whose images fail fall back to stock search. Same return shape as find_media."""
    os.makedirs(work_dir, exist_ok=True)
    jobs = {}
    for i, sc in enumerate(scenes):
        if i in skip:
            continue
        jobs[f"{i}a"] = (sc["image_prompt"], sc["visual"])
        if durations[i] > SPLIT_SHOT_SECONDS:
            jobs[f"{i}b"] = (sc.get("image_prompt_2") or f"{sc['image_prompt']}, extreme close-up detail",
                             sc["visual"])
    print(f"🎨 Illustrating {len(jobs)} shots in the channel art style...")

    def make(key, prompt):
        path = os.path.join(work_dir, f"illus_{key}.jpg")
        return key, (path if generate_ai_image(prompt, path, styled=True) else None)

    def run(batch):
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            return dict(pool.map(lambda kv: make(kv[0], kv[1][0]), batch.items()))

    made = run(jobs)
    ok_count = sum(1 for p in made.values() if p)
    if ok_count < max(2, len(jobs) // 2):
        # Image service unavailable (e.g. 402 without a key): don't burn time and quota
        # on redraws — use stock footage for the whole video instead.
        print(f"   ⚠️ Only {ok_count}/{len(jobs)} illustrations could be made; "
              f"switching this video to stock footage.")
        return find_media(scenes, durations, work_dir, skip=skip)
    bad = _qa_images({k: (p, jobs[k][1]) for k, p in made.items() if p}, work_dir)
    retry = {k: (f"{jobs[k][0]}, clearly showing {jobs[k][1]}", jobs[k][1])
             for k in jobs if not made.get(k) or k in bad}
    if retry:
        print(f"   🔁 Redrawing {len(retry)} shot(s)...")
        for k, p in run(retry).items():
            made[k] = p
        still_bad = _qa_images({k: (made[k], jobs[k][1]) for k in retry if made.get(k)}, work_dir)
        for k in still_bad:
            made[k] = None

    results, fallback = [], set()
    for i in range(len(scenes)):
        if i in skip:
            results.append(None)
            continue
        a, b = made.get(f"{i}a"), made.get(f"{i}b")
        if not a and b:
            a, b = b, None
        if not a:
            results.append(None)
            fallback.add(i)
            continue
        media = {"kind": "image", "path": a, "source": "Illustration"}
        if b:
            media["alt"] = {"kind": "image", "path": b, "source": "Illustration"}
        results.append(media)

    if fallback:
        print(f"   ↩️ {len(fallback)} scene(s) fall back to stock footage")
        stock = find_media(scenes, durations, work_dir,
                           skip=frozenset(i for i in range(len(scenes)) if i not in fallback))
        for i in fallback:
            results[i] = stock[i]
    return results


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def _fetch_asset(c, scene_idx, work_dir):
    url = c["url"]
    if c["source"] == "NASA":
        url = _resolve_nasa(c)
        if not url:
            return None
    ext = ".mp4" if c["kind"] == "video" else ".jpg"
    path = os.path.join(work_dir, f"scene_{scene_idx}_{re.sub(r'[^a-z0-9-]', '', c['id'].lower())}{ext}")
    if download(url, path, timeout=90):
        if c["kind"] == "image" and not _is_image(path):
            return None
        return path
    return None


def find_media(scenes, durations, work_dir, skip=frozenset()):
    """Returns list of dicts: {kind: video|image|color, path, source}.
    Scenes in `skip` (already animated) get None and are not searched."""
    os.makedirs(work_dir, exist_ok=True)
    print("🔎 Searching stock libraries for the footage scenes...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        all_cands = list(pool.map(lambda s: [] if s[0] in skip else gather_candidates(s[1]),
                                  enumerate(scenes)))

    ranked_lists = []
    for i, (scene, cands) in enumerate(zip(scenes, all_cands)):
        ranked = rank_candidates(scene, cands, durations[i])
        ranked_lists.append(ranked)
        if i in skip:
            continue
        top = ranked[0] if ranked else None
        print(f"   scene {i}: {len(cands)} found, {len(ranked)} relevant"
              + (f" — best: [{top['source']} {top['kind']}] '{top['text'][:50]}' ({top['score']})" if top else ""))

    order = {i: [c["id"] for c in r] for i, r in enumerate(ranked_lists)}
    embed_order = {i: list(ids) for i, ids in order.items()}   # kept as a last resort
    if VISION_RERANK and GEMINI_KEY and any(ranked_lists):
        print("👁️ Gemini is checking thumbnails for real relevance...")
        try:
            decided = vision_rerank(scenes, ranked_lists, work_dir)
            for i, ids in decided.items():
                order[i] = ids          # may be [] => nothing fits => AI image
        except Exception as exc:
            print(f"   ⚠️ Vision check failed ({exc}); using embedding ranking.")

    used, results = set(), []
    for i, scene in enumerate(scenes):
        if i in skip:
            results.append(None)
            continue
        by_id = {c["id"]: c for c in ranked_lists[i]}
        # long scenes get two different shots (cut mid-scene on a word) for Shorts pacing
        want = 2 if durations[i] > SPLIT_SHOT_SECONDS else 1
        picked = []
        for cid in order.get(i, []):
            if len(picked) >= want:
                break
            if cid in used or cid not in by_id:
                continue
            path = _fetch_asset(by_id[cid], i, work_dir)
            if path:
                picked.append(dict(by_id[cid], path=path))
                used.add(cid)
        if picked:
            chosen = picked[0]
            print(f"   ✅ scene {i}: {chosen['source']} {chosen['kind']} — {chosen['text'][:60]}"
                  + (f"  (+2nd shot: {picked[1]['text'][:40]})" if len(picked) > 1 else ""))
            media = {"kind": chosen["kind"], "path": chosen["path"], "source": chosen["source"]}
            if len(picked) > 1:
                media["alt"] = {"kind": picked[1]["kind"], "path": picked[1]["path"],
                                "source": picked[1]["source"]}
            results.append(media)
            continue
        path = os.path.join(work_dir, f"scene_{i}_ai.jpg")
        if ai_images_available():
            print(f"   🎨 scene {i}: no approved stock, generating: {scene['image_prompt'][:70]}...")
            if generate_ai_image(scene["image_prompt"], path):
                results.append({"kind": "image", "path": path, "source": "AI"})
                continue
        # Last resort before a plain gradient: the best clip by meaning, if it is a strong
        # match (e.g. the hook's 0.66 "naked mole rat" clip that the strict check refused).
        fallback = None
        for cid in embed_order.get(i, []):
            c = by_id.get(cid)
            if c and cid not in used and c.get("sim", 0) >= STRONG_SEMANTIC_SCORE:
                p_ = _fetch_asset(c, i, work_dir)
                if p_:
                    fallback = dict(c, path=p_)
                    used.add(cid)
                    break
        if fallback:
            print(f"   ↩️ scene {i}: using best semantic match — {fallback['text'][:60]} ({fallback['sim']})")
            results.append({"kind": fallback["kind"], "path": fallback["path"],
                            "source": fallback["source"]})
        else:
            print(f"   ⚠️ scene {i}: nothing usable, using a gradient background")
            results.append({"kind": "color", "path": None, "source": "none"})
    return results

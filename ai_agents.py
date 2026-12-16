"""The writers' room: Analyst -> Writer -> Fact-check Editor -> Visual Director -> Packager.

Why the old scripts were weak:
  * the writer saw only a title + ~400 chars of RSS summary, so it invented filler;
  * it was told to chop the script into 2-3 word "rhythmic chunks", which made
    every scene a fragment ("Completely shatter.") that no stock search can match;
  * the "perfect loop" rule forced awkward last lines;
  * nobody checked the facts or the flow.
"""
import json
import random
from urllib.parse import urlparse

from config import (TARGET_WORDS, TARGET_SCENES, CANDIDATES_FOR_ANALYST, ENABLE_TEMPLATES,
                    MAX_TEMPLATE_SCENES, ENABLE_MANIM, MAX_MANIM_SCENES)
from animations import TEMPLATE_GUIDE, validate as validate_template
import llm
from news_sources import fetch_candidates, fetch_article_text

BANNED = ["did you know", "mind-blowing", "mind blowing", "groundbreaking", "game-changer",
          "you won't believe", "shocking", "delve", "tapestry", "testament", "realm",
          "stay curious", "like and subscribe", "in a world where", "buckle up",
          "scientists have discovered", "unlock the secrets"]


# ---------------------------------------------------------------------------
# Growth signal from your own channel (optional)
# ---------------------------------------------------------------------------
def get_youtube_growth_analytics():
    try:
        from uploaders import _load_youtube_credentials
        from googleapiclient.discovery import build
        creds = _load_youtube_credentials()
        yt = build("youtube", "v3", credentials=creds, cache_discovery=False)
        uploads = yt.channels().list(mine=True, part="contentDetails").execute()
        playlist = uploads["items"][0]["contentDetails"]["relatedPlaylists"]["uploads"]
        items = yt.playlistItems().list(playlistId=playlist, part="snippet",
                                        maxResults=30).execute()["items"]
        ids = [i["snippet"]["resourceId"]["videoId"] for i in items]
        if not ids:
            return ""
        vids = yt.videos().list(id=",".join(ids), part="snippet,statistics").execute()["items"]
        vids.sort(key=lambda v: int(v["statistics"].get("viewCount", 0)), reverse=True)
        top = [f'{v["snippet"]["title"]} ({v["statistics"].get("viewCount", 0)} views)'
               for v in vids[:5] if int(v["statistics"].get("viewCount", 0)) > 0]
        if top:
            return "Your channel's best-performing recent videos: " + "; ".join(top)
    except Exception:
        pass
    return ""


# ---------------------------------------------------------------------------
# Agent 1: Analyst
# ---------------------------------------------------------------------------
def pick_topics(candidates, growth_context):
    listing = "\n".join(f"[{i}] ({c['source']}) {c['title']} — {c['summary'][:220]}"
                        for i, c in enumerate(candidates))
    prompt = f"""You choose stories for a science YouTube Shorts / Instagram Reels channel.
{growth_context}

Candidate articles:
{listing}

Pick the 3 best stories for a 50-second vertical video. A great pick has ALL of:
- one concrete, surprising, TRUE claim you can state in a single sentence;
- a physical subject people can picture or that stock/space footage can show
  (animals, the body, planets, machines, weather, materials, experiments);
- broad appeal — a curious 16-year-old would stop scrolling.
Reject: funding/policy/personnel news, conference or award announcements, product PR,
opinion pieces, stories that only make sense with a chart, and repeat topics.

For each pick give the angle: the specific surprising fact to lead with and the
"so what" payoff. Lead with the most FAMOUS or VIVID element of the story — a place,
event, animal or object millions already know (e.g. "Pompeii's volcano", "the Moon",
"your brain") — not the technical method (e.g. "lead traces in ink"). Do not exaggerate
beyond what the summary supports.

Return JSON: {{"picks": [{{"index": 0, "hook_fact": "...", "payoff": "...", "why": "..."}}]}}"""
    out = llm.generate(prompt, temperature=0.4)
    picks = (out or {}).get("picks", []) if isinstance(out, dict) else []
    valid = []
    for p in picks:
        try:
            idx = int(p.get("index"))
        except (TypeError, ValueError):
            continue
        if 0 <= idx < len(candidates) and idx not in [v[0] for v in valid]:
            valid.append((idx, p))
    return valid


# ---------------------------------------------------------------------------
# Agent 2: Writer
# ---------------------------------------------------------------------------
def write_script(article, text, pick):
    lo, hi = TARGET_WORDS
    s_lo, s_hi = TARGET_SCENES
    prompt = f"""You write narration for science Shorts in the style of Kurzgesagt / Veritasium:
clear, vivid, accurate, conversational. The voice is a text-to-speech engine.

ARTICLE TITLE: {article['title']}
SOURCE: {article['source']}
ARTICLE TEXT:
\"\"\"{text}\"\"\"

ANGLE: lead with "{pick.get('hook_fact', '')}"; payoff: "{pick.get('payoff', '')}"

Write {lo}-{hi} words total as {s_lo}-{s_hi} scenes. Each scene is ONE complete,
grammatical spoken sentence (6-20 words) that could be shown with one shot.

Structure:
1. HOOK (scene 1, 6-12 words): the most surprising concrete fact, stated plainly in the
   first breath. It must make sense with zero context and open a curiosity gap.
   - Start with the famous/vivid anchor (a household-name place, event, creature or number),
     never with the technique: "These scrolls survived Vesuvius — and AI just read them"
     beats "Traces of lead in Roman ink may help unlock scrolls".
   - No hedging words in the hook (may, could, might, traces, some, possibly); move any
     uncertainty to a later line. No jargon. No "Did you know", greeting or "In this video".
2. CONTEXT (1-2 scenes): who found it and where/how, briefly (e.g. "Researchers in Japan...").
3. HOW IT WORKS (3-5 scenes): explain the mechanism step by step, simply, with one
   everyday analogy. Each sentence must follow logically from the one before.
4. PAYOFF (1-2 scenes): why it matters or what it changes.
5. LAST LINE: a short, memorable closing thought that echoes the hook's subject, so when
   the Short loops back to the start it flows naturally. No call to action.

Hard rules:
- Use ONLY facts in the article. Keep numbers, names and units exactly as reported.
  If the article says "may" or "could", keep that uncertainty.
- Write for the ear: contractions, short common words, numbers written as spoken
  ("about two hundred million", "nineteen ninety-eight"), units spelled out
  ("degrees Celsius"), no abbreviations, symbols, emojis, parentheses or lists.
- Never use: {", ".join(BANNED)}.

Return JSON: {{"scenes": [{{"narration": "..."}}]}}"""
    out = llm.generate(prompt, temperature=0.75)
    return _scenes_from(out)


# ---------------------------------------------------------------------------
# Agent 3: Fact-check editor
# ---------------------------------------------------------------------------
def edit_script(article, text, scenes):
    lo, hi = TARGET_WORDS
    draft = json.dumps({"scenes": [{"narration": s} for s in scenes]}, indent=1)
    prompt = f"""You are the fact-checker and editor for a science Shorts channel.

ARTICLE TEXT:
\"\"\"{text}\"\"\"

DRAFT SCRIPT:
{draft}

Check and fix, in this order:
1. ACCURACY: every claim must be supported by the article. Fix or remove anything
   invented, overstated, or with wrong numbers/names. Keep hedges ("may", "could").
2. FLOW: read it aloud. Each sentence must connect to the previous one; remove
   repetition, vague filler ("this is huge", "it's incredible") and jargon left unexplained.
3. HOOK: scene 1 must be a concrete surprising fact under 15 words that makes sense alone.
4. FORMAT: {lo}-{hi} words total; each scene one complete spoken sentence (6-20 words);
   no symbols, digits-with-units, abbreviations or banned phrases ({", ".join(BANNED[:8])}...).

Return JSON: {{"issues_fixed": ["..."], "scenes": [{{"narration": "..."}}]}}"""
    out = llm.generate(prompt, temperature=0.3)
    fixed = _scenes_from(out)
    if isinstance(out, dict) and out.get("issues_fixed"):
        print("   ✏️ Editor fixed: " + " | ".join(str(i) for i in out["issues_fixed"][:6]))
    return fixed or scenes


# ---------------------------------------------------------------------------
# Agent 4: Visual director
# ---------------------------------------------------------------------------
def direct_visuals(article, scenes):
    numbered = "\n".join(f"{i}. {s}" for i, s in enumerate(scenes))
    prompt = f"""You are the B-roll researcher for a science Short about: "{article['title']}".

Narration, one shot per line:
{numbered}

For EACH line, plan the single shot a viewer should see while hearing it. Show the
literal subject being talked about (the animal, organ, planet, machine, material,
place, experiment), not a mood. Never use generic filler (random galaxies, glowing
particles, abstract lines) unless the line is literally about that.

Choose a "kind" for each shot:
- "footage" (default): real video/photo of a real subject. ALWAYS use footage for line 0
  and for animals, people, places, machines. Line 0 is the thumbnail moment: plan the
  single most striking, BRIGHT, in-focus image of the famous anchor (an erupting volcano,
  not a dim close-up of a shelf).
- Match the story's era, culture and place exactly (Roman scrolls are Greek/Latin papyrus
  rolls — never Egyptian hieroglyphs, Arabic or Chinese books). Never use medical imagery
  (CT scanners, brain scans) unless the story is medical.
- "template": an animated infographic, when the line is about a NUMBER, a SIZE or AMOUNT
  COMPARISON, a DATE SEQUENCE, a PROCESS, an ORBIT or one KEY TERM. Use real values from
  the narration only. Available templates and their params:
{TEMPLATE_GUIDE}
- "manim": a custom 2D scientific animation, only for a mechanism that can't be filmed and
  is easy to draw with simple shapes (waves, forces, particles, molecules bonding, light
  bending, cells dividing). Give a precise "manim_brief" (shapes, motion, 1-3 short labels).
Use at most {MAX_TEMPLATE_SCENES} template and {MAX_MANIM_SCENES} manim shots, never two
animated shots in a row, and only where they explain better than footage would.

For each line return:
- "kind", plus "template" + "params" (template) or "manim_brief" (manim).
- Always ALSO fill the footage fields below — they are the fallback if an animation fails.
- "visual": one sentence describing exactly what is on screen (concrete nouns + action).
- "queries": 3 stock-footage searches, 1-4 words each, MOST specific first, literal
  nouns a videographer would tag a clip with (e.g. "octopus changing color",
  "octopus reef", "coral reef"). No words like concept, science, mystery, cinematic, 4k.
- "space": true only if NASA's image library would have real footage of it
  (planets, moons, stars, galaxies, Earth from orbit, rockets, astronauts, spacecraft).
- "prefer_ai": true if the shot cannot realistically be filmed (inside a cell, an atom,
  an extinct animal, the surface of an exoplanet, a specific mechanism).
- "image_prompt": what an illustrator should draw for this exact shot: the subject, what it
  is doing, the setting and the camera framing (e.g. "extreme close-up", "wide shot from
  below"). Scientifically accurate (right anatomy, right planet colours, right scale).
  Describe CONTENT only — no art-style words, the channel's style is added automatically.
- "image_prompt_2": a second, different framing of the same idea (closer or wider, another
  angle or the next moment), used when the line is long enough for two shots.

Return JSON: {{"shots": [{{"line": 0, "kind": "footage", "template": null, "params": null,
"manim_brief": null, "visual": "...", "queries": ["..."], "space": false, "prefer_ai": false,
"image_prompt": "...", "image_prompt_2": "..."}}]}} with exactly {len(scenes)} shots in order."""
    out = llm.generate(prompt, temperature=0.4)
    shots = (out or {}).get("shots", []) if isinstance(out, dict) else []
    by_line = {}
    for pos, shot in enumerate(shots):
        try:
            line = int(shot.get("line", pos))
        except (TypeError, ValueError):
            line = pos
        by_line.setdefault(line, shot)

    result = []
    n_template = n_manim = 0
    prev_animated = False
    for i, narration in enumerate(scenes):
        shot = by_line.get(i) or {}
        queries = [q.strip() for q in shot.get("queries", []) if isinstance(q, str) and q.strip()]
        kind = shot.get("kind") if shot.get("kind") in ("footage", "template", "manim") else "footage"
        # enforce the rules in code too: hook is footage, caps, no back-to-back animations
        if i == 0 or prev_animated:
            kind = "footage"
        if kind == "template" and not (ENABLE_TEMPLATES and n_template < MAX_TEMPLATE_SCENES
                                       and validate_template(shot.get("template"), shot.get("params"))):
            kind = "footage"
        if kind == "manim" and not (ENABLE_MANIM and n_manim < MAX_MANIM_SCENES
                                    and isinstance(shot.get("manim_brief"), str)):
            kind = "footage"
        n_template += kind == "template"
        n_manim += kind == "manim"
        prev_animated = kind != "footage"
        result.append({
            "kind": kind,
            "template": shot.get("template") if kind == "template" else None,
            "params": shot.get("params") if kind == "template" else None,
            "manim_brief": shot.get("manim_brief") if kind == "manim" else None,
            "text": narration,
            "visual": shot.get("visual") or narration,
            "queries": queries[:3] or [" ".join(narration.split()[:4])],
            "space": bool(shot.get("space", False)),
            "prefer_ai": bool(shot.get("prefer_ai", False)),
            "image_prompt": shot.get("image_prompt") or shot.get("visual") or narration,
            "image_prompt_2": shot.get("image_prompt_2") or "",
        })
    return result


# ---------------------------------------------------------------------------
# Agent 5: Packager
# ---------------------------------------------------------------------------
def package(article, scenes):
    script = " ".join(scenes)
    prompt = f"""Write publishing metadata for this science Short.

SCRIPT: {script}
SOURCE ARTICLE: {article['title']} ({article['source']})

Rules: title max 60 characters, specific and curiosity-driven but 100% accurate
(no "SHOCKING", no fake claims), ends with " #shorts". Caption: 1-2 sentences that
add one detail not in the title, then 4-6 relevant hashtags. 10-15 lowercase tags.

Also write "hook_text": the on-screen headline shown during the first 2.5 seconds,
3-6 words, punchy, readable at a glance, true to the script, NOT a copy of the first
spoken line. It must create curiosity (a contrast, a question or an impossible-sounding
claim), not summarise: "BURNED 2000 YEARS AGO. READ TODAY." beats "LEAD INK SAVES BURNT
SCROLLS". Use the famous anchor, never jargon.
The title must contain the famous anchor word people search for (e.g. Vesuvius, Pompeii,
Mars, black hole) within the first 40 characters.

Return JSON: {{"youtube_title": "...", "caption": "...", "youtube_tags": ["..."], "hook_text": "..."}}"""
    out = llm.generate(prompt, temperature=0.6)
    if not isinstance(out, dict):
        out = {}
    title = str(out.get("youtube_title") or article["title"])[:95]
    if "#shorts" not in title.lower():
        title = title[:90] + " #shorts"
    caption = str(out.get("caption") or "#science #shorts")
    tags = out.get("youtube_tags") if isinstance(out.get("youtube_tags"), list) else ["science"]
    caption += f"\n\nSource: {article['title']} — {article['link']}"
    hook = " ".join(str(out.get("hook_text") or "").split()[:6]).upper()
    return {"youtube_title": title, "caption": caption, "youtube_tags": tags, "hook_text": hook}


# ---------------------------------------------------------------------------
def _scenes_from(out):
    if not isinstance(out, dict):
        return []
    scenes = []
    for s in out.get("scenes", []):
        text = s.get("narration") if isinstance(s, dict) else s
        if isinstance(text, str) and text.strip():
            scenes.append(" ".join(text.split()))
    return scenes


def _script_ok(scenes):
    words = sum(len(s.split()) for s in scenes)
    lowered = " ".join(scenes).lower()
    banned_hits = [b for b in BANNED if b in lowered]
    ok = len(scenes) >= 5 and TARGET_WORDS[0] * 0.75 <= words <= TARGET_WORDS[1] * 1.3
    return ok and not banned_hits, words, banned_hits


def generate_unified_content(posted_links, topic_link=None):
    """Returns (article, data) where data has scenes + metadata, or (None, None)."""
    candidates = fetch_candidates(posted_links)
    if topic_link:
        candidates = [c for c in candidates if c["link"] == topic_link] or \
                     [{"title": topic_link, "link": topic_link, "source": urlparse(topic_link).netloc,
                       "summary": "", "feed_text": ""}]
    if not candidates:
        print("🚨 No fresh articles found.")
        return None, None

    random.shuffle(candidates)
    candidates = candidates[:CANDIDATES_FOR_ANALYST]

    if len(candidates) == 1:
        picks = [(0, {})]
    else:
        print("🧠 Agent 1/5: Analyst picking the strongest story...")
        picks = pick_topics(candidates, get_youtube_growth_analytics()) or [(0, {})]

    for idx, pick in picks:
        article = candidates[idx]
        print(f"🎯 Trying: {article['title']} ({article['source']})")
        text = fetch_article_text(article)
        if len(text) < 500:
            print(f"   ⚠️ Only {len(text)} chars of article text — too thin, next story.")
            continue

        print("✍️ Agent 2/5: Writer drafting from the full article...")
        scenes = write_script(article, text, pick)
        if not scenes:
            continue

        print("🔎 Agent 3/5: Editor fact-checking and tightening...")
        scenes = edit_script(article, text, scenes)
        ok, words, banned = _script_ok(scenes)
        print(f"   📏 {len(scenes)} scenes, {words} words" + (f", banned: {banned}" if banned else ""))
        if not ok:
            print("   ↩️ Script outside limits, asking the editor once more...")
            scenes = edit_script(article, text, scenes)
            ok, words, banned = _script_ok(scenes)
            if not ok and len(scenes) < 5:
                continue

        print("🎬 Agent 4/5: Visual director planning shots...")
        shots = direct_visuals(article, scenes)

        print("📦 Agent 5/5: Packager writing title and caption...")
        meta = package(article, scenes)

        data = {"scenes": shots, **meta,
                "script_text_full": "\n".join(scenes),
                "article_title": article["title"], "article_link": article["link"]}
        print("\n📜 SCRIPT:\n" + "\n".join(f"  {i+1:>2}. {s}" for i, s in enumerate(scenes)) + "\n")
        return article, data

    print("🚨 Could not produce a usable script from any pick.")
    return None, None

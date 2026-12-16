"""RSS discovery + full-article extraction.

The old version gave the scriptwriter only the title and a 400-character RSS
summary (often still containing HTML). With so little to work with, the model
padded the script with vague filler. Now the writer gets the real article.
"""
import concurrent.futures
import html
import re
from urllib.parse import urlparse

import feedparser

from config import SCIENCE_FEEDS, ENTRIES_PER_FEED
from net import session

try:
    import trafilatura
except ImportError:
    trafilatura = None


def strip_html(text):
    if not text:
        return ""
    text = re.sub(r"(?is)<(script|style|figure|figcaption).*?</\1>", " ", text)
    text = re.sub(r"(?s)<br\s*/?>|</p>", "\n", text)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    text = html.unescape(text)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def _entry_text(entry):
    """Longest text the feed itself carries (content:encoded beats summary)."""
    best = entry.get("summary", "") or ""
    for c in entry.get("content", []) or []:
        if len(c.get("value", "")) > len(best):
            best = c["value"]
    return strip_html(best)


def _fetch_feed(url):
    try:
        res = session.get(url, timeout=15)
        if res.status_code != 200:
            print(f"   ⚠️ feed {res.status_code}: {url}")
            return []
        entries = feedparser.parse(res.content).entries[:ENTRIES_PER_FEED]
        out = []
        for e in entries:
            if not e.get("link") or not e.get("title"):
                continue
            out.append({
                "title": strip_html(e.title),
                "link": e.link,
                "source": urlparse(url).netloc.replace("www.", ""),
                "summary": _entry_text(e)[:600],
                "feed_text": _entry_text(e),
            })
        return out
    except Exception as exc:
        print(f"   ⚠️ feed failed ({exc.__class__.__name__}): {url}")
        return []


def fetch_candidates(posted_links):
    posted = set(posted_links)
    seen_titles = set()
    candidates = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for entries in pool.map(_fetch_feed, SCIENCE_FEEDS):
            for c in entries:
                key = re.sub(r"\W+", " ", c["title"].lower()).strip()
                if c["link"] in posted or key in seen_titles:
                    continue
                if len(c["summary"]) < 80:
                    continue
                seen_titles.add(key)
                candidates.append(c)
    print(f"📰 {len(candidates)} fresh candidate articles from {len(SCIENCE_FEEDS)} feeds")
    return candidates


def fetch_article_text(candidate, max_chars=6000):
    """Best-effort full text: page extraction, else the feed's own content."""
    text = ""
    try:
        res = session.get(candidate["link"], timeout=20)
        if res.status_code == 200:
            if trafilatura:
                text = trafilatura.extract(res.text, include_comments=False,
                                           include_tables=False, favor_precision=True) or ""
            if len(text) < 800:
                paras = re.findall(r"(?is)<p[^>]*>(.*?)</p>", res.text)
                fallback = "\n".join(strip_html(p) for p in paras if len(strip_html(p)) > 60)
                if len(fallback) > len(text):
                    text = fallback
        else:
            print(f"   ⚠️ article HTTP {res.status_code}, using feed text")
    except Exception as exc:
        print(f"   ⚠️ article fetch failed ({exc.__class__.__name__}), using feed text")
    if len(candidate.get("feed_text", "")) > len(text):
        text = candidate["feed_text"]
    return text[:max_chars].strip()

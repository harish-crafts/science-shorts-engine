# Science Shorts Engine

Turns a fresh science news story into a ~50-second vertical video with voiceover,
matching B-roll, animated subtitles and music, then posts it to YouTube Shorts
(and optionally Instagram Reels).

## How it works

```
RSS feeds ─► Analyst (picks 3 best stories)
          ─► full article text (trafilatura)
          ─► Writer (hook → context → mechanism → payoff, 115-150 words)
          ─► Fact-check Editor (checks every claim against the article)
          ─► Visual Director (literal shot + 3 stock queries + AI prompt per line)
          ─► Packager (title, caption with source link, tags)
          ─► Kokoro TTS, one scene at a time (exact cut timing)
          ─► Media: Pexels/Pixabay videos+photos, NASA library ─► embedding rank
                    ─► Gemini looks at thumbnails ─► else AI image (Pollinations/Gemini)
          ─► FFmpeg: clips ─► crossfades ─► subtitles + ducked music ─► -14 LUFS
          ─► YouTube / Instagram
```

| File | Role |
|---|---|
| `main.py` | Orchestrator and CLI |
| `ai_agents.py` | The five LLM agents and their prompts |
| `llm.py` | Gemini client (JSON mode, model fallback, vision) |
| `news_sources.py` | RSS discovery and article extraction |
| `media_engine.py` | Stock/NASA search, relevance ranking, AI image fallback |
| `audio_engine.py` | Voiceover, word timing, ASS subtitles |
| `video_engine.py` | FFmpeg rendering |
| `uploaders.py` | YouTube and Instagram publishing |
| `config.py` | All settings |

## Run locally

```bash
sudo apt install ffmpeg espeak-ng          # Python 3.10–3.12
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

export GEMINI_KEY=...  PEXELS_KEY=...  PIXABAY_KEY=...
python main.py --no-upload                  # renders to ./output for review
python main.py --no-upload --topic https://www.sciencealert.com/some-article
```

## GitHub Actions secrets

`GEMINI_KEY`, `PEXELS_KEY`, `PIXABAY_KEY`, `YOUTUBE_TOKEN` (required);
`POLLINATIONS_API_KEY`, `INSTA_USER`, `INSTA_PASS` (optional).

`POLLINATIONS_API_KEY` (free at enter.pollinations.ai) switches the channel to illustrated
mode. Without it the keyless image endpoint is limited to about one image per 15 seconds,
so the engine uses stock footage first. See CHANGELOG.md for version history.

Run the workflow manually with **upload = false** to get the video as a
downloadable artifact without posting it.

## Music

Put royalty-free tracks in `music/` (for example from the YouTube Audio Library
or Pixabay Music). Copyrighted songs get Content ID claims and muted on Instagram.

# Changelog

## v6 — reliability on free tiers
Fixes the flood of errors seen after v4/v5 (HTTP 402 from Pollinations, Gemini 429/503).
- **Visual mode follows your keys.** Illustrated mode (every shot an AI image) runs only when
  `POLLINATIONS_API_KEY` is set. Without a key the engine works stock-first like v3, with
  AI images only as an occasional fallback. Override with `VISUAL_MODE=illustrated|footage`.
- **Pollinations requests are serialized and spaced** (16 s without a key, 5 s with one),
  so parallel workers no longer burst past the free limit. An endpoint that keeps
  answering 401/402/403 is dropped for the rest of the run after 3 refusals.
- **Gemini image generation is opt-in** (`AI_IMAGE_PROVIDERS=pollinations,gemini`): the free
  tier has no quota for image models, so every call returned 429. When enabled it gets one
  attempt and is switched off for the run on 429.
- **Gemini text calls:** 429 and 503 ("high demand") both rest that model (using Google's
  retry delay when given) and move to the next model; calls are spaced 6 s apart.
- **Illustrated mode gives up early:** if fewer than half the illustrations can be made,
  the video switches to stock footage instead of spending minutes on redraws.
- **No blank hook:** if the thumbnail check rejects every clip and no AI image can be made,
  a strong semantic match (similarity >= 0.45) is used before falling back to a gradient.

## v5.1
- PyTorch pinned below 2.10 (`torch.jit.script` removal crashed Kokoro via spaCy).
- Removed feeds that block bots (IFLScience 403, New Scientist 406).

## v5 — fixes from reviewing a published Short
- Manim drawings auto-scaled to fill the frame; near-empty renders rejected.
- Hook rules: lead with the famous element, no hedge words or jargon; curiosity hook card;
  famous keyword in the title; bright, striking first shot.
- Stricter visual checks (era/culture/place, medical imagery, visible brand text, murky shots).
- Dark footage brightened automatically; timeline graphic kept above the captions.

## v4
- Illustrated mode (one fixed art style + Gemini art-director check) and Nova, the mascot.

## v3
- Hook card, Shorts safe-zone captions, hard cuts + second shots, punch-in motion,
  sound effects, per-video colour themes, 35-45 s scripts.

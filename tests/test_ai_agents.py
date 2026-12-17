"""Tests for script parsing and the quality gate used between the writer and editor agents."""
import ai_agents
from config import TARGET_WORDS


def make_scenes(n_scenes, words_each, word="atom"):
    return [" ".join([word] * words_each) for _ in range(n_scenes)]


# --- _scenes_from ---------------------------------------------------------------
def test_scenes_from_dict_scenes():
    out = {"scenes": [{"narration": "  Hello   world "}, {"narration": "Second line"}]}
    assert ai_agents._scenes_from(out) == ["Hello world", "Second line"]


def test_scenes_from_plain_strings():
    assert ai_agents._scenes_from({"scenes": ["One", "Two"]}) == ["One", "Two"]


def test_scenes_from_skips_empty_and_bad_items():
    out = {"scenes": [{"narration": ""}, {"narration": "   "}, {"other": "x"}, 42, "Keep me"]}
    assert ai_agents._scenes_from(out) == ["Keep me"]


def test_scenes_from_non_dict_returns_empty():
    assert ai_agents._scenes_from(None) == []
    assert ai_agents._scenes_from(["not", "a", "dict"]) == []
    assert ai_agents._scenes_from({}) == []


# --- _script_ok -----------------------------------------------------------------
def test_script_ok_accepts_good_script():
    scenes = make_scenes(8, 14)                      # 112 words, inside the target
    ok, words, banned = ai_agents._script_ok(scenes)
    assert ok and words == 112 and banned == []


def test_script_ok_rejects_too_few_scenes():
    ok, _, _ = ai_agents._script_ok(make_scenes(4, 28))
    assert not ok


def test_script_ok_rejects_too_short():
    too_few = int(TARGET_WORDS[0] * 0.75) - 5
    ok, words, _ = ai_agents._script_ok(make_scenes(5, too_few // 5))
    assert not ok and words < TARGET_WORDS[0] * 0.75


def test_script_ok_rejects_too_long():
    ok, words, _ = ai_agents._script_ok(make_scenes(10, 30))
    assert not ok and words > TARGET_WORDS[1] * 1.3


def test_script_ok_boundaries_are_inclusive():
    low = int(TARGET_WORDS[0] * 0.75 + 0.999)       # smallest allowed word count
    scenes = make_scenes(5, 1)
    scenes[0] = " ".join(["atom"] * (low - 4))
    ok, words, _ = ai_agents._script_ok(scenes)
    assert words == low and ok


def test_script_ok_flags_banned_phrases_case_insensitive():
    scenes = make_scenes(8, 14)
    scenes[0] = "Did You Know that " + scenes[0]
    ok, _, banned = ai_agents._script_ok(scenes)
    assert not ok and "did you know" in banned

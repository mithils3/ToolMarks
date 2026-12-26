import numpy as np
import pytest

from toolmarks.detectors import atlas, scout, threshold, write_commands
from toolmarks.runs import Run

CALL = 'ToolCall (from assistant)\nname: shell\narguments:\n{\n  "command": "ls"\n}'
BODY = CALL.split("\n", 1)[1]


def test_extract_call():
    assert write_commands.extract_call(CALL + "\n</parameter>") == BODY
    assert write_commands.extract_call(CALL.replace("\n", "\\n").replace('"', '\\"') + '"}') == BODY
    assert write_commands.extract_call("name: shell\narguments:\n{\n") is None


def test_prompts_end_where_each_call_starts():
    row = {
        "run_set": "a",
        "task": "t",
        "ids": list(range(20)),
        "command_tokens": [4, 5, 6, 11, 12],
        "chars": [[3, 0, 0, 1], [4, 0, 1, 3], [5, 0, 3, 5], [11, 1, 0, 2]],
    }
    todo = write_commands.prompts([row], "some/model")
    assert [(k, len(ids), seed) for _, k, ids, seed in todo] == [(0, 4, 0), (1, 11, 1)]
    assert write_commands.written_rows([row], todo, [CALL, "nothing"])[0]["commands"] == [BODY, None]
    assert write_commands.is_harmony("openai/gpt-oss-20b") and not write_commands.is_harmony("some/model")
    harmony = write_commands.with_empty_analysis([1, 200006, 173781, 2])
    assert harmony == [1, *write_commands.HARMONY_EMPTY_ANALYSIS, 200006, 173781, 2]


def test_documents_and_common_commands():
    suspects = {"x": {("a", "t"): ["one", "two"]}, "y": {("a", "t"): [None, "2"]}}
    keep = write_commands.common_commands(suspects)
    assert keep == {("a", "t", 1)}
    assert write_commands.documents(suspects["x"], keep) == {("a", "t"): "two"}
    assert write_commands.documents(suspects["y"]) == {("a", "t"): "2"}


def test_fit_threshold():
    assert threshold.fit_threshold([0.1, 0.2, 0.8], [False, False, True]) == 0.5
    assert threshold.fit_threshold([0.9, 0.8, 0.1], [True, True, True]) == -1e9
    assert threshold.gap_p_value(np.linspace(0, 1, 9), 3, -1e9) < 1e-12


def test_scout_names_the_nearest_teacher():
    rng = np.random.default_rng(0)
    tags = {name: rng.dirichlet(np.ones(4) * 5) for name in ("a", "b", "c")}

    def reply(name):
        return scout.features(" ".join(rng.choice(list("WXYZ"), 200, p=tags[name])), str.split)

    pool = scout.Pool([[reply(n) for _ in range(12)] for n in tags], list(tags))
    out = scout.detect(pool, {name + "-s2": [[reply(name)] for _ in range(12)] for name in tags})
    assert all(min(d, key=d.get) == name[0] for name, d in out["distance"].items())
    assert len(out["threshold_fit"]) == 6 and set(out["named"]) == {"a-s2", "b-s2", "c-s2"}


def test_atlas_texts_and_shares():
    call = {"function": {"arguments": {"command": CALL}}}
    runs = {"claude-x": [Run("claude-x", "t1", 0, [{"role": "assistant", "tool_calls": [call]}]), Run("claude-x", "t2", 0, [])]}
    rows = atlas.training_texts(runs, {"train": ["t1"], "held_out": ["t2"]}, {"gemini-y": {(0, "t2"): ["g"]}})
    assert [(r["source"], r["split"], r["text"]) for r in rows] == [("claude", "train", BODY), ("gemini", "test", "g")]
    scores = atlas.relative_scores(
        np.array([[[-1.0, -1.0], [-3.0, -9.0], [-2.0, -2.0]]]), np.full((1, 2), -2.0), np.array([[True, False]])
    )
    assert scores.tolist() == [[1.0, -1.0, 0.0]]
    rng = np.random.default_rng(0)
    by_model = {m: rng.normal(size=(20, 3)) for m in atlas.Z_REFERENCE}
    by_model["s"] = rng.normal(size=(20, 3)) + [5, 0, 0]
    summary = atlas.family_summary(by_model)
    assert atlas.their_rule(summary["s"]["share"]) == "claude" and summary["s"]["mean_z"]["Anthropic"] > 2


def test_tfidf_separates_the_companies():
    pytest.importorskip("sklearn")
    from toolmarks.detectors import tfidf

    texts = ["grep alpha files", "grep alpha here", "cat beta docs", "cat beta there"]
    model = tfidf.fit(texts, [True, True, False, False], ["a", "b", "c", "d"])
    values = tfidf.decision_values(model, {"s": {("a", "t"): ["grep alpha"]}, "o": {("a", "t"): ["cat beta", None]}})
    assert values["s"] > 0 > values["o"]

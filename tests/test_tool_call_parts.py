import json
import sys
from collections import Counter

import numpy as np

from analysis import call_characters as chars
from analysis import tool_call_parts as parts
from analysis import what_the_test_reads as wtr
from toolmarks import align, runs, stored
from toolmarks.align import Layout
from toolmarks.runs import Run


def render(name, arguments):
    return f"ToolCall (from assistant)\nname: {name}\narguments:\n{json.dumps(arguments, indent=2)}"


def run(run_set, task, commands, trial=0):
    messages = [{"role": "assistant", "tool_calls": [{"function": {"arguments": {"command": c}}}]} for c in commands]
    return Run(run_set, task, trial, messages)


GREP = render("shell", {"command": 'grep -ril "late fee" . | head -50'})
SEARCH = render("KB_search_bm25", {"query": "card fee", "k": 8})


def test_parts_of_a_call():
    part = chars.character_parts(SEARCH)
    by_part = {p: "".join(c for c, k in zip(SEARCH, part) if k == i) for i, p in enumerate(chars.PARTS)}
    assert by_part["tool_name"] == "KB_search_bm25"
    assert by_part["quote"] == '""'
    assert by_part["value_punct"] == " "
    assert by_part["value_content"] == "cardfee8"


def test_tool_calls_and_layout_parts():
    run_set = "claude-opus-5"
    runs = {run_set: [run(run_set, "a", [GREP, SEARCH]), run(run_set, "a", [GREP], trial=1), run(run_set, "b", [GREP])]}
    split = {"held_out": ["a"]}
    calls = list(chars.tool_calls(runs, split))
    assert calls == [(run_set, "a", 0, GREP), (run_set, "a", 1, SEARCH)]
    part = chars.layout_parts(calls, Layout(runs, split))
    assert part.size == len(GREP) + len(SEARCH)
    shares = chars.part_shares(part, {"T": (part == chars.VALUE_CONTENT).astype(float)})
    assert shares["T"]["value_content"] == 1.0
    assert abs(sum(shares["characters"].values()) - 1) < 1e-12


def test_company_test_on_a_part_of_the_characters():
    """A student that learned only the habits in the values is found on the values and not on the rest."""
    runs = {s: [run(s, task, [SEARCH] * 5) for task in ("a", "b")] for s in ("claude-opus-5", "claude-fable-5")}
    split = {"held_out": ["a", "b"]}
    layout, calls = Layout(runs, split), list(chars.tool_calls(runs, split))
    masks, tasks = parts.characters_kept(calls, layout, ["a", "b"])
    assert not masks["all"][layout.mask(run_sets=["claude-fable-5"])].any()
    assert (masks["values"] ^ masks["everything but values"]).sum() == masks["all"].sum() == 10 * len(SEARCH)
    assert (tasks["a"] == masks["all"] & layout.mask(tasks=["b"])).all()

    rng = np.random.default_rng(0)
    weights = {t: rng.random(layout.size) for t in parts.TEACHERS}
    mean_bits = np.full(layout.size, 3.0)
    student = mean_bits + rng.normal(0, 0.01, layout.size)
    for t in stored.SELECTED["Anthropic"]:
        student -= 0.4 * weights[t] * masks["values"]
    bits = {f"ref{i}": mean_bits + rng.normal(0, 0.05, layout.size) for i in range(6)} | {"student": student}
    scores = {
        m: {name: parts.teacher_scores(b, weights, mean_bits, keep) for name, keep in masks.items()} for m, b in bits.items()
    }
    refs = {c: [f"ref{i}" for i in range(6)] for c in parts.COMPANIES}
    groups, later = {"held_out": [("student", "Opus 5", "Anthropic")]}, {"china_based": ["student", "ref0"]}
    counts = {name: parts.test_counts(parts.test_on(scores, name, refs), groups, later) for name in masks}
    assert counts["values"]["held_out"] == 1 and counts["values"]["wrong"] == 0
    assert counts["values"]["china_based"] == 1
    assert counts["everything but values"]["held_out"] == 0


def test_style_markers():
    commands = {"claude-opus-5": 'grep -ril "fee" .', "gpt-5.4": 'grep -R "fee" .'}
    runs = {s: [run(s, "a", [render("shell", {"command": c})] * 20)] for s, c in commands.items()}
    runs["claude-fable-5"] = [run("claude-fable-5", "a", [GREP])]
    split = {"held_out": ["a"]}
    calls, layout = list(chars.tool_calls(runs, split)), Layout(runs, split)
    weights = {t: np.ones(layout.size) for t in parts.RECENT}
    bits = {g: [np.full(layout.size, v)] for g, v in (("claude_students", 1.0), ("gpt_students", 3.0), ("later_other", 2.0))}
    rows, counts = parts.style_markers(calls, layout, weights, np.zeros(layout.size), bits)
    ril = next(r for r in rows if r["label"] == "grep -ril")
    width = len(" -ril")
    assert (ril["uses_claude"], ril["uses_gpt"], ril["characters"]) == (20, 0, 20 * width)
    assert ril["claude_students"] == width and ril["gpt_students"] == 3 * width and ril["later_other"] == 2 * width
    assert ril["share"] == ril["characters"] / counts["scored_characters"]
    assert counts["calls"] == {"claude shell": 20, "gpt shell": 20}
    assert wtr.is_style_marker(ril, counts["calls"])
    assert not wtr.is_style_marker({**ril, "gpt_students": ril["claude_students"]}, counts["calls"])


def test_shell_counts():
    commands = ['grep -R "a" . ; ls', "grep -i -rl b . && cat c", "for f in *; do echo ';'; done"]
    calls = [("gpt-5.4", "a", i, render("shell", {"command": c})) for i, c in enumerate(commands)]
    calls.append(("gpt-5.4", "a", 3, render("shell", {"cmd": "ls"})))
    want = Counter(shell=3, capital_r=1, lower_r=1, semicolon=1) + Counter({"and": 1})
    assert +parts.shell_counts(calls)["GPT-5.4"] == want


def test_command_writes_the_stored_files(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    for name in ("runs", "students", "references", "public"):
        (tmp_path / name).mkdir()
    for name in runs.RUN_SETS:
        rows = [vars(run(name, task, [GREP] * 2 + [SEARCH])) for task in ("a", "b")]
        (tmp_path / "runs" / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    split = {"held_out": ["a", "b"]}
    (tmp_path / "split.json").write_text(json.dumps(split))
    size = Layout(runs.load(tmp_path / "runs"), split).size

    def write(folder, name):
        align.save(tmp_path / folder / f"{name}.npz", rng.uniform(1, 4, size).astype(np.float32), name, list(runs.RUN_SETS))

    for seed in range(1, 6):
        for model, _, _ in stored.students(seed):
            write("students", model)
    for row in stored.table("reference_models.csv"):
        write("references", row["model"])
    for model in ("GLM-5.3", "Ergo"):
        write("public", model)
    folders = [x for n in ("runs", "students", "references", "public") for x in (f"--{n}", str(tmp_path / n))]
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["parts", *folders, "--split", str(tmp_path / "split.json"), "--out", str(out)])
    parts.main()
    written = sorted(p.name for p in out.iterdir())
    assert written == sorted(p.name for p in wtr.STORED.iterdir() if p.name != "running_example.csv")
    for name in written:
        if name.endswith(".csv"):
            assert (out / name).read_text().splitlines()[0] == (wtr.STORED / name).read_text().splitlines()[0]
    counts = json.loads((out / "style_marker_counts.json").read_text())
    assert counts["models"] == json.loads((wtr.STORED / "style_marker_counts.json").read_text())["models"] | {
        "later_chinese": 1,
        "later_other": 1,
    }

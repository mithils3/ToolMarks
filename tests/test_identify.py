"""The whole test on made-up bits: 13 students, reference models without a habit, and suspects with a known teacher."""

import json
import sys

import numpy as np
import pytest

from toolmarks import align, identify, runs, stored

TEXT = "ToolCall (from assistant)\nname: shell\narguments:\n" + "x" * 150


def call(text):
    return {"role": "assistant", "content": "", "tool_calls": [{"id": "0", "function": {"arguments": {"command": text}}}]}


@pytest.fixture(scope="module")
def folders(tmp_path_factory):
    """Runs of two held-out tasks per teacher, and bits in which every teacher has its own cheap characters."""
    root, rng = tmp_path_factory.mktemp("identify"), np.random.default_rng(0)
    for name in ("runs", "students", "references", "suspects"):
        (root / name).mkdir()
    for name in runs.RUN_SETS:
        rows = [dict(run_set=name, task=task, trial=0, messages=[call(TEXT)]) for task in ("t1", "t2")]
        (root / "runs" / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    split = {"train": [], "held_out": ["t1", "t2"]}
    (root / "split.json").write_text(json.dumps(split))
    size = align.Layout(runs.load(root / "runs"), split).size
    base = rng.uniform(1, 4, size)
    habit = {t: np.where(rng.random(size) < 0.1, -0.8, 0.0) for t in stored.TEACHERS}

    def write(folder, name, teacher=None):
        bits = base + rng.normal(0, 0.2, size) + (habit[teacher] if teacher else 0)
        align.save(root / folder / f"{name}.npz", bits.astype(np.float32), name, list(runs.RUN_SETS))

    for row in stored.table("teachers.csv"):
        write("students", f"{row['run_set']}-s1", row["teacher"])
    for row in stored.table("reference_models.csv"):
        write("references", row["model"])
    write("suspects", "learned-from-opus-5", "Opus 5")
    write("suspects", "learned-from-gpt-5.4", "GPT-5.4")
    write("suspects", "learned-from-nobody")
    return root


def test_command_names_the_company(folders, monkeypatch, capsys):
    suspects = [str(folders / "suspects" / f"learned-from-{x}.npz") for x in ("opus-5", "gpt-5.4", "nobody")]
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "identify",
            "--runs",
            str(folders / "runs"),
            "--split",
            str(folders / "split.json"),
            "--students",
            str(folders / "students"),
            "--references",
            str(folders / "references"),
            *suspects,
        ],
    )
    identify.main()
    out = capsys.readouterr().out
    assert "learned-from-opus-5: Anthropic" in out
    assert "learned-from-gpt-5.4: OpenAI" in out
    assert "learned-from-nobody: no company" in out
    assert "(19 reference models)" in out and "(17 reference models)" in out


def test_company_tests_agree_with_the_stored_test():
    model = "claude-opus-5-s3"
    names = {m for company in stored.COMPANIES for m in stored.references(company)}
    tests = identify.company_tests(stored.scores(model), {m: stored.scores(m) for m in names})
    for company in stored.COMPANIES:
        assert tests[company][1:3] == pytest.approx(stored.Test().company(model, company))


def test_stored_weights_need_only_the_suspect(tmp_path, monkeypatch, capsys):
    """A made-up model that saves half a bit where the weight of Opus 5 is large."""
    w, mean_bits = stored.character_weights()
    bits = np.where(w["Opus 5"] > 1, mean_bits - 0.5, mean_bits)
    align.save(tmp_path / "suspect.npz", bits.astype(np.float32), "suspect", [])
    monkeypatch.setattr(sys, "argv", ["identify", str(tmp_path / "suspect.npz")])
    identify.main()
    out = capsys.readouterr().out
    assert "(19 reference models)" in out
    assert out.split("by teacher: ")[1].startswith("Opus 5")

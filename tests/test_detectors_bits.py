import json
import sys

import numpy as np
import pytest

from analysis import detectors
from toolmarks import align, runs, stored
from toolmarks.detectors import rawat

RUN_SETS = ["claude-opus-4-8", "claude-opus-5", "gpt-5.4"]
TASKS = ["a", "b"]


class Layout:
    """Four characters on each run, in the order run set, task."""

    size = len(RUN_SETS) * len(TASKS) * 4

    def mask(self, run_sets=None, tasks=None):
        run_set = np.repeat(RUN_SETS, len(TASKS) * 4)
        task = np.tile(np.repeat(TASKS, 4), len(RUN_SETS))
        return np.isin(run_set, run_sets or RUN_SETS) & np.isin(task, tasks or TASKS)


def test_gains_name_the_teacher_with_the_largest_gain():
    layout = Layout()
    base = np.full(layout.size, 2.0)
    suspect = base - 1.0 * layout.mask(run_sets=["claude-opus-5"]) - 0.25 * layout.mask(run_sets=["gpt-5.4"])
    suspect[0] = np.nan
    gains = rawat.gains(base, suspect, layout, RUN_SETS, TASKS)
    assert gains[1, 0] == pytest.approx(np.log(2.0))
    by_teacher = rawat.teacher_gains(gains, RUN_SETS)
    assert by_teacher["Opus 4.8"] == 0.0
    assert rawat.named_company(by_teacher) == "Anthropic"


def test_threshold_cells_drop_runs_without_a_value():
    run_sets = [*RUN_SETS, "claude-fable-5"]
    gains = np.array([[1.0, 1.0, 1.0], [0.2, 0.4, 0.0], [0.1, 0.1, np.nan], [np.nan] * 3])
    cells = rawat.threshold_cells({"claude-opus-4-8": gains, "claude-opus-5": gains[[1, 0, 2, 3]]}, run_sets)
    assert [c[0] for c in cells] == ["claude-opus-4-8"] * 2 + ["claude-opus-5"] * 2
    assert cells[0][1] == pytest.approx(0.7)
    assert cells[1][1] == pytest.approx(0.2)
    assert set(rawat.held_out_thresholds(cells)) == {"claude-opus-4-8", "claude-opus-5"}
    assert rawat.detected(gains[:2, :2], -1e9)


def test_classifier_fit():
    classifier = pytest.importorskip("toolmarks.detectors.classifier")
    layout = Layout()
    rng = np.random.default_rng(0)
    students = {r: 2.0 - 0.5 * layout.mask(run_sets=[r]) + 0.01 * rng.random(layout.size) for r in RUN_SETS}
    students["gpt-5.6-sol"] = 2.0 + 0.01 * rng.random(layout.size)
    X, y, groups = classifier.training_data(students, layout)
    assert X.shape == (4, len(classifier.TEACHERS))
    assert np.allclose(X.sum(axis=1), 0.0)
    assert list(y) == [1, 1, 0, 0]
    fitted = classifier.model(1.0).fit(X, y)
    assert classifier.decision(fitted, X[0]) > 0 > classifier.decision(fitted, X[2])


def test_classifier_command(tmp_path, monkeypatch, capsys):
    classifier = pytest.importorskip("toolmarks.detectors.classifier")
    call = {"function": {"arguments": {"command": "x" * 40}}}
    for name in runs.RUN_SETS:
        row = {"run_set": name, "task": "a", "trial": 0, "messages": [{"role": "assistant", "tool_calls": [call]}]}
        (tmp_path / f"{name}.jsonl").write_text(json.dumps(row) + "\n")
    split = {"held_out": ["a"]}
    (tmp_path / "split.json").write_text(json.dumps(split))
    layout = align.Layout(runs.load(tmp_path), split)
    rng = np.random.default_rng(0)

    def write(name, cheap):
        bits = 2.0 - 0.5 * layout.mask(run_sets=cheap) + 0.01 * rng.random(layout.size)
        align.save(tmp_path / f"{name}.npz", bits.astype(np.float32), name, list(runs.RUN_SETS))

    rows = stored.table("teachers.csv")
    for row in rows:
        write(f"{row['run_set']}-s1", [row["run_set"]])
    for company in stored.COMPANIES:
        write(company, [row["run_set"] for row in rows if row["company"] == company])
    args = ["--runs", str(tmp_path), "--split", str(tmp_path / "split.json"), "--students", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", ["classifier", *args, *(str(tmp_path / f"{c}.npz") for c in stored.COMPANIES)])
    classifier.main()
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[-1] for line in lines] == list(stored.COMPANIES)


def test_detector_table():
    assert detectors.detector_table() == [
        ("Rawat et al.", 11, 2, 9, 9),
        ("ATLAS", 12, 1, 18, 18),
        ("SCOUT", 12, 1, 9, 9),
        ("Ours", 13, 0, 1, 9),
    ]


def test_auroc_table():
    table = {name: (f"{v['Anthropic']:.2f}", f"{v['OpenAI']:.2f}") for name, v in detectors.auroc_table()}
    assert table == {
        "Rawat et al.": ("0.56", "0.96"),
        "ATLAS": ("1.00", "0.89"),
        "SCOUT": ("0.94", "0.96"),
        "Classifier": ("0.36", "1.00"),
        "Ours": ("1.00", "1.00"),
    }


def test_checks_table():
    assert [(name, f"{auroc:.2f}", *counts) for name, auroc, *counts in detectors.checks_table()] == [
        ("Rawat et al.", "0.95", 0, 10, 1, 16),
        ("ATLAS", "0.88", 7, 10, 0, 16),
        ("SCOUT", "1.00", 7, 10, 0, 16),
        ("Classifier", "1.00", 0, 10, 1, 16),
        ("Ours", "1.00", 10, 10, 1, 16),
    ]


def test_counts_named_in_the_text():
    assert list(detectors.text_counts().values()) == [[-1e9], 0, [-1e9], 0, 6, 0, 1, 16, 3]

"""The values of the figures against the counts of the paper, from the stored results. One figure is drawn."""

import pytest

pytest.importorskip("matplotlib")

from analysis import figures  # noqa: E402
from toolmarks.significance import ALPHA  # noqa: E402


def values(name):
    return figures.FIGURES[name][0]()


def test_map_counts():
    rows = values("map").values()
    for series, expected in (("Chinese labs", (18, 30)), ("other labs", (1, 14))):
        z = [x for row in rows for x in row.get(series, [])]
        assert (sum(x >= figures.CUTOFF for x in z), len(z)) == expected


def test_heavier_tail_counts():
    past = {name: (sum(x <= ALPHA for x in p), len(p)) for name, p in values("threshold-tail").items()}
    assert past["held-out students, t with 3 df"] == (30, 39)
    assert past["Chinese labs, t with 3 df"] == (2, 30)


def test_one_reference_test_past_the_cutoff():
    z = values("null-calibration")[:, 0]
    assert (int((z >= figures.CUTOFF).sum()), len(z)) == (1, 36)


def test_each_student_is_highest_on_its_own_teacher():
    teacher = {model: t for model, t, _ in figures.CALIBRATION + figures.HELD_OUT}
    matrix = values("score-matrix")
    assert len(matrix) == 52
    assert all(figures.ORDER[row.index(max(row))] == teacher[model] for model, row in matrix.items())


def test_saves_a_pdf(tmp_path):
    assert figures.save("jumps", tmp_path).read_bytes().startswith(b"%PDF")

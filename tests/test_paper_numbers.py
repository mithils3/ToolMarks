"""The numbers of the paper, recomputed from the stored scores."""

import pytest

from analysis import controls, known_answers, public_models
from toolmarks.stored import CALIBRATION, HELD_OUT, SELECTED, Test


def test_calibration_and_held_out_students():
    test = Test()
    assert test.count(CALIBRATION) == (13, 0)
    assert test.count(HELD_OUT) == (35, 0)


def test_one_false_positive_in_36_reference_tests():
    false, tests = Test().false_positives()
    assert tests == 36
    assert [(model, company) for model, company, _ in false] == [("LFM2.5-24B-A2B", "Anthropic")]
    assert false[0][2] == pytest.approx(3.38e-3, rel=2e-3)


def test_all_students_with_a_known_teacher():
    rows = [r for r in known_answers.known_answers() if r["group"] != "calibration"]
    assert known_answers.tally(rows) == (147, 0, 157, 158)
    by_group = {g: known_answers.tally([r for r in rows if r["group"] == g]) for g in ("half the tokens", "other base")}
    assert by_group["half the tokens"][::3] == (62, 65)
    assert by_group["other base"][::3] == (50, 54)


def test_teacher_selection():
    assert known_answers.select_teachers() == SELECTED
    larger = known_answers.select_teachers("final")
    assert sum(map(len, larger.values())) == 9 and "Opus 4.6" not in larger["Anthropic"]


def test_running_example():
    assert known_answers.running_example() == pytest.approx((0.5135, 0.184, 5.82, 8.13e-6), rel=3e-3)


def test_repeat_training_runs():
    right = [r[0] for r in known_answers.repeats().values()]
    assert (min(right), max(right), 13 * 20 - sum(right)) == (11, 13, 21)


def test_reference_ablation():
    rows = controls.reference_ablation()
    assert rows["All"] == (19, 17, 35, 13, 1, 36)
    assert len(rows) == 9


def test_heavier_tail():
    rows = controls.heavy_tail()
    assert rows["Our score"]["m-1"][0] == (12, 0)
    assert rows["Our score"][3][0] == (9, 0) and rows["Our score"][3][1] == (27, 0)


def test_map_of_public_models():
    counts = public_models.map_counts()
    assert counts["Chinese labs"] == (18, 30)
    assert counts["other labs, starred models left out"] == (1, 14)
    assert counts["other labs, all"] == (3, 28)
    assert public_models.year_counts("Anthropic") == {"Chinese labs": (19, 43), "other labs": (3, 46)}
    assert public_models.year_counts("OpenAI") == {"Chinese labs": (0, 43), "other labs": (0, 46)}


def test_base_models():
    bases, lower, _ = public_models.base_models()
    assert bases == (0, 38) and lower == (27, 35)


@pytest.mark.parametrize(
    "teacher, chinese, other",
    [
        ("Opus 5", 13, 0),
        ("Opus 4.8", 15, 0),
        ("Opus 4.7", 0, 0),
        ("GPT-5.6 Sol", 3, 3),
        ("GPT-5.5", 3, 2),
        ("GPT-5.4", 1, 0),
        ("GPT-5.2", 0, 1),
    ],
)
def test_models_released_after_opus_5(teacher, chinese, other):
    groups, earlier = public_models.above_earlier(teacher)
    assert earlier == 126
    assert [(len(above), len(models)) for above, models in groups.values()] == [(chinese, 20), (other, 20)]


def test_release_rule():
    counts, tests = public_models.release_rule()
    assert counts == (12, 25) and len(tests) == 13

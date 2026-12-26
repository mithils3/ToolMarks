"""The numbers of the paper, recomputed from the stored losses."""

import math

import pytest

from analysis import controls, known_answers, public_models
from analysis.public_models import CHINA, OTHER, STARRED
from toolmarks import stored
from toolmarks.stored import CALIBRATION, HELD_OUT, SELECTED, Test

T3 = Test(cutoff=controls.T3_CUTOFF)


def test_all_ten_teachers_are_used():
    assert {c: len(t) for c, t in SELECTED.items()} == {"Anthropic": 6, "OpenAI": 4}
    assert [len(stored.references(c)) for c in stored.COMPANIES] == [19, 17]


def test_the_default_test_is_the_formula_of_the_paper():
    """r_T = ln(B_T / L_T), centred over the ten teachers, standardized on the references, averaged, one-sided t."""
    from scipy import stats

    def centred(model):
        loss, baseline = stored.losses(model)
        r = {t: math.log(baseline[t] / loss[t]) for t in loss}
        return {t: x - sum(r.values()) / 10 for t, x in r.items()}

    def mean_sd(x):
        mean = sum(x) / len(x)
        return mean, math.sqrt(sum((v - mean) ** 2 for v in x) / (len(x) - 1))

    for model in ("GLM-5.3", "LFM2.5-24B-A2B", "claude-opus-5-s4"):
        for company, teachers in SELECTED.items():
            refs = [centred(r) for r in stored.references(company) if r != model]
            fits = {t: mean_sd([r[t] for r in refs]) for t in teachers}

            def v(s, fits=fits):
                return sum((s[t] - mean) / sd for t, (mean, sd) in fits.items()) / len(fits)

            mean, sd = mean_sd([v(r) for r in refs])
            t = (v(centred(model)) - mean) / (sd * math.sqrt(1 + 1 / len(refs)))
            expected = v(centred(model)), t, stats.t.sf(t, len(refs) - 1)
            assert Test().company(model, company) == pytest.approx(expected, rel=1e-9)


def test_calibration_and_held_out_students():
    test = Test()
    assert test.count(CALIBRATION) == (13, 0)
    assert test.count(HELD_OUT) == (39, 0)


def test_158_of_158_unseen_students_and_none_of_the_wrong_company():
    rows = [r for r in known_answers.known_answers() if r["group"] != "calibration"]
    assert known_answers.tally(rows)[:2] == (158, 0) and len(rows) == 158
    for group, n in (("held-out", 39), ("half the tokens", 65), ("other base", 54)):
        assert known_answers.tally([r for r in rows if r["group"] == group])[:2] == (n, 0)


def test_one_false_positive_in_36_reference_tests():
    false, tests = Test().false_positives()
    assert tests == 36
    assert [(model, company) for model, company, _ in false] == [("LFM2.5-24B-A2B", "Anthropic")]
    assert false[0][2] == pytest.approx(4.92e-3, rel=2e-3)


def test_none_of_the_8_held_out_public_models():
    test = Test()
    assert len(known_answers.HELD_OUT_UNRELATED) == 8
    assert not any(test.passes(m, c) for m in known_answers.HELD_OUT_UNRELATED for c in stored.COMPANIES)


def test_teacher_selection():
    kept = {
        r: sum(stays for stays, _, _ in known_answers.select_teachers(r).values()) for r in ("final", "first-corrected", "first")
    }
    assert kept == {"final": 10, "first-corrected": 10, "first": 8}


def test_running_example():
    assert known_answers.running_example() == pytest.approx((0.3714, 9.94, 3.66, 7.33, 4.16e-7), rel=1e-3)


def test_repeat_training_runs():
    """The stored p-values of all pairs of seeds. Those with the weights of seed 1 are also recomputed."""
    repeats = known_answers.repeats()
    assert len(repeats) == 20 and all(len(row) == 13 and max(row.values()) <= 0.0125 for row in repeats.values())
    for (weights, seed), row in repeats.items():
        if weights == 1:
            for model, _, company in stored.students(seed):
                assert row[model.rsplit("-s", 1)[0]] == pytest.approx(Test().p_value(model, company), rel=1e-3)


def test_reference_ablation():
    rows = controls.reference_ablation()
    assert rows["All"] == (19, 17, 39, 13, 1, 36)
    assert len(rows) == 9 and all(row[2:4] == (39, 13) and row[4] <= 1 for row in rows.values())


def test_heavier_tail():
    rows = controls.heavy_tail()
    assert rows["First"] == {"m-1": ((13, 0), (39, 0), (1, 16)), 3: ((13, 0), (38, 0), (0, 16))}
    assert rows["Larger"] == {"m-1": ((13, 0), (39, 0), (1, 36)), 3: ((13, 0), (38, 0), (0, 36))}


def test_calibrated_heavy_tail():
    assert T3.count(HELD_OUT) == (39, 0) and T3.false_positives()[0] == []
    assert public_models.map_counts(T3) == {CHINA: (17, 30), OTHER: (0, 15), STARRED: (0, 14)}
    for company, cutoff in controls.T3_CUTOFF.items():
        assert controls.simulated_rates(company)["calibrated cutoff"] == pytest.approx(cutoff, abs=0.06)


def test_teacher_subsets():
    assert controls.teacher_subsets() == (945, 495, 0)


def test_public_counts_under_other_choices():
    rows = controls.public_counts()
    assert rows["Cutoff 0.05 / 29"] == (17, 0, 0) and rows["Cutoff 0.001"] == (16, 0, 0)
    assert rows["t with 3 df, cutoff 4.18"] == (10, 0, 0) and rows["Without Liquid AI references"] == (20, 2, 4)
    assert rows["One teacher left out, fewest"] == (15, 0, 2) and rows["One teacher left out, most"] == (20, 2, 4)
    assert rows["Mean not subtracted"] == (24, 5, 3) and rows["Not standardized"] == (12, 0, 2)
    assert controls.larger_than_references() == {CHINA: (16, 25), OTHER: (0, 4), STARRED: (2, 4)}
    assert list(controls.china_based_nulls().values()) == [(12, (20, 30)), (20, (21, 30))]


def test_map_of_public_models():
    assert public_models.map_counts() == {CHINA: (18, 30), OTHER: (2, 15), STARRED: (2, 14)}
    assert public_models.year_counts("Anthropic") == {CHINA: (22, 43), OTHER: (6, 47)}
    assert Test().like(public_models.on_map(), "OpenAI") == ["Hy4-FP8"]


def test_labs():
    after = public_models.LATER
    labs, p = public_models.lab_counts(after[CHINA] + after[OTHER])
    assert labs == [(7, 9), (2, 8)] and p == pytest.approx(0.044, abs=5e-4)
    labs, p = public_models.lab_counts(public_models.on_map())
    assert labs == [(8, 9), (5, 18)] and p == pytest.approx(0.0040, abs=5e-5)


def test_models_released_before_opus_45_and_base_models():
    early = [m for m in public_models.MODELS if public_models.released(m) < public_models.OPUS_45]
    assert public_models.count(early) == (0, 53)
    bases, lower, crossed = public_models.base_models()
    assert bases == (0, 38) and lower == (18, 35)
    assert set(crossed) == {"DeepSeek-V4-Flash", "Qwen3-Coder-Next", "LFM2.5-24B-A2B"}


@pytest.mark.parametrize(
    "teacher, china, other",
    [
        ("Opus 5", 5, 0),
        ("Fable 5", 14, 0),
        ("Opus 4.8", 15, 0),
        ("Opus 4.7", 0, 0),
        ("Opus 4.6", 0, 0),
        ("Opus 4.5", 0, 0),
        ("GPT-5.6 Sol", 3, 3),
        ("GPT-5.5", 1, 1),
        ("GPT-5.4", 3, 2),
        ("GPT-5.2", 0, 1),
    ],
)
def test_models_released_after_opus_5(teacher, china, other):
    groups, earlier, _ = public_models.above_earlier(teacher)
    assert earlier == 126
    assert [(len(above), len(models)) for above, models in groups.values()] == [(china, 20), (other, 20)]


def test_earlier_models_as_references():
    n, groups = public_models.against_earlier_models()
    assert n == 104
    assert [row["Claude-like"] for row in groups.values()] == [18, 0, 2]
    assert [row["Claude-like, t with 3 df"] for row in groups.values()] == [7, 0, 0]


def test_release_rule():
    named, tests = public_models.release_rule()
    assert named == {CHINA: (15, 30), OTHER: (1, 15), STARRED: (2, 14)}
    assert len(tests) == 21 and [m for m, _, p in tests if p <= 0.0125] == ["LFM2.5-24B-A2B"]

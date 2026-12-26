"""The score and the test on small arrays, against values worked out by hand or by a direct loop."""

import math

import numpy as np
import pytest
from scipy import stats

from toolmarks import score, significance

RNG = np.random.default_rng(0)
STUDENTS = {"a1": "A", "a2": "A", "b": "B", "c": "C"}


def student_bits(n=400):
    bits = {name: RNG.uniform(0, 4, n) for name in STUDENTS}
    bits["b"][:3] = np.nan
    return bits


def test_scores_equal_a_direct_loop():
    bits = student_bits()
    suspect = RNG.uniform(0, 4, 400)
    suspect[10:20] = np.nan
    keep = np.ones(400, bool)
    keep[-50:] = False
    teacher = score.average_run_sets(bits, STUDENTS)
    weights, mean_bits = score.character_weights(teacher)
    got = score.teacher_scores(suspect, weights, mean_bits, keep)

    loss, baseline, total = (dict.fromkeys("ABC", 0.0) for _ in range(3))
    for i in range(3, 350):
        if 10 <= i < 20:
            continue
        b = {"A": (bits["a1"][i] + bits["a2"][i]) / 2, "B": bits["b"][i], "C": bits["c"][i]}
        for t in b:
            w = max(0.0, sum(b[u] for u in b if u != t) / 2 - b[t])
            loss[t] += w * suspect[i]
            baseline[t] += w * sum(b.values()) / 3
            total[t] += w
    ratio = {t: math.log((baseline[t] / total[t]) / (loss[t] / total[t])) for t in loss}
    centre = sum(ratio.values()) / 3
    assert got == pytest.approx({t: r - centre for t, r in ratio.items()})


def test_a_student_scores_highest_on_its_own_teacher():
    base = RNG.uniform(1, 4, 5000)
    habit = {t: np.where(RNG.random(5000) < 0.1, -0.8, 0.0) for t in "ABCD"}

    def student(t):
        return base + habit[t] + RNG.normal(0, 0.1, 5000)

    weights, mean_bits = score.character_weights({t: student(t) for t in "ABCD"})
    for t in "ABCD":
        s = score.teacher_scores(student(t), weights, mean_bits)
        assert max(s, key=s.get) == t


def test_scores_sum_to_zero_and_ignore_a_factor_shared_by_all_characters():
    weights, mean_bits = score.character_weights(score.average_run_sets(student_bits(), STUDENTS))
    suspect = RNG.uniform(0, 4, 400)
    s = score.teacher_scores(suspect, weights, mean_bits)
    assert sum(s.values()) == pytest.approx(0, abs=1e-12)
    assert score.teacher_scores(suspect * 1.5, weights, mean_bits) == pytest.approx(s)


def test_baseline_is_the_mean_loss_of_the_weight_students():
    bits = {name: RNG.uniform(0, 4, 400) for name in "ABC"}
    weights, mean_bits = score.character_weights(bits)
    _, baseline = score.losses(bits["A"], weights, mean_bits)
    each = [score.losses(b, weights, mean_bits)[0] for b in bits.values()]
    assert baseline == pytest.approx({t: sum(row[t] for row in each) / 3 for t in weights})


def test_predictive_t_is_a_two_sample_t_test_with_one_value():
    reference = RNG.normal(0, 1, 19)
    expected = stats.ttest_ind([2.0], reference, alternative="greater")
    assert significance.predictive_t(2.0, reference) == pytest.approx((expected.statistic, expected.pvalue))


def test_company_statistic_is_the_mean_z_score():
    refs = [{"A": a, "B": b, "C": 0.0} for a, b in RNG.normal(0, [1.0, 5.0], (9, 2))]
    own, null = {"A": 2.0, "B": 3.0, "C": 9.0}, significance.CompanyNull(refs, ["A", "B"])
    z = [(own[t] - np.mean(x)) / np.std(x, ddof=1) for t in "AB" for x in [[r[t] for r in refs]]]
    v, t, p = null.test(own)
    assert v == pytest.approx(np.mean(z))
    assert (t, p) == pytest.approx(significance.predictive_t(v, [null.statistic(r) for r in refs]))


def test_verdict():
    assert significance.identify({"Anthropic": 0.01, "OpenAI": 0.002}) == "OpenAI"
    assert significance.identify({"Anthropic": 0.0126, "OpenAI": 0.5}) is None


def test_exact_interval():
    low, high = significance.clopper_pearson(35, 39)
    assert stats.binom.sf(34, 39, low) == pytest.approx(0.025)
    assert stats.binom.cdf(35, 39, high) == pytest.approx(0.025)
    assert significance.upper_bound(0, 8) == pytest.approx(1 - 0.025 ** (1 / 8))

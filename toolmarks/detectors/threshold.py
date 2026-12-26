"""A threshold on the gap between the two nearest teachers, fit on students with known teachers, and the test against it.

The fit and the test follow DistillDetect (MIT, Copyright (c) 2026 Rajat Rawat).
"""

import numpy as np
from scipy import stats

BOUND = 1e9  # a threshold of -BOUND accepts every model


def fit_threshold(margins, present):
    """The threshold with the highest F1 for "margin >= threshold means that the teacher is among the candidates".

    margins: one gap per case; present: whether the teacher was a candidate in that case. The thresholds tried are -1e9,
    the midpoints between neighboring margins and 1e9. Ties go to the higher accuracy, then to the lower threshold.
    """
    margins, present = np.asarray(margins, dtype=float), np.asarray(present, dtype=bool)
    values = np.unique(margins)
    grid = [-BOUND, *((values[:-1] + values[1:]) / 2), BOUND]

    def quality(threshold):
        said = margins >= threshold
        hits, false_alarms, misses = int(np.sum(said & present)), int(np.sum(said & ~present)), int(np.sum(~said & present))
        precision = hits / (hits + false_alarms) if hits + false_alarms else 0.0
        recall = hits / (hits + misses) if hits + misses else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return f1, float(np.mean(said == present)), -threshold

    return float(max(grid, key=quality))


def gap_p_value(gaps, candidates, threshold):
    """One-sided p-value that the typical gap over the prompts exceeds the threshold, times (candidates - 1), at most 1.

    A t-test if the gaps pass a Shapiro-Wilk test of normality at 0.05, else a Wilcoxon signed-rank test.
    """
    gaps = np.asarray(gaps, dtype=float)
    if gaps.size < 3 or stats.shapiro(gaps).pvalue > 0.05:
        p = stats.ttest_1samp(gaps, threshold, alternative="greater").pvalue
    else:
        p = stats.wilcoxon(gaps - threshold, alternative="greater").pvalue
    return min(1.0, float(p) * (candidates - 1))

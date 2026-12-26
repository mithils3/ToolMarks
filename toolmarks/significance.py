"""From scores to a p-value and a verdict and the intervals of the paper."""

import numpy as np
from scipy import stats

ALPHA = 0.05 / 4  # the cutoff of the test
STRICT_ALPHA = 0.05 / 29  # a teacher is left out if a model that predates it passes this cutoff


def predictive_t(value, reference, df=None):
    """One-sided p-value of ``value`` as one more draw from the normal that gave the ``reference`` values.

    Returns (t, p). ``df`` replaces the m - 1 degrees of freedom (heavier-tailed null).
    """
    reference = np.asarray(reference, dtype=float)
    m = len(reference)
    t = (value - reference.mean()) / (reference.std(ddof=1) * np.sqrt(1 + 1 / m))
    return float(t), float(stats.t.sf(t, df or m - 1))


def company_statistic(scores, teachers):
    """v_c(M): the mean of s_T(M) over the selected teachers of a company."""
    return float(np.mean([scores[t] for t in teachers]))


def identify(p_values, alpha=ALPHA):
    """The company with the smallest p-value if that p-value is at most alpha, else None."""
    best = min(p_values, key=p_values.get)
    return best if p_values[best] <= alpha else None


def clopper_pearson(k, n, level=0.95):
    """Exact interval for a rate of k in n."""
    tail = (1 - level) / 2
    low = stats.beta.ppf(tail, k, n - k + 1) if k else 0.0
    high = stats.beta.ppf(1 - tail, k + 1, n - k) if k < n else 1.0
    return float(low), float(high)


def upper_bound(k, n, level=0.95):
    """Exact two-sided upper limit for k false positives in n tests."""
    return clopper_pearson(k, n, level)[1]


def cluster_bootstrap(hits, groups, draws=100_000, seed=0, level=0.95):
    """Percentile interval for a rate when whole groups (here: sets of teacher runs) are resampled."""
    names = sorted(set(groups))
    table = np.array([[sum(h for h, g in zip(hits, groups) if g == name), groups.count(name)] for name in names])
    picks = np.random.default_rng(seed).integers(0, len(names), (draws, len(names)))
    sums = table[picks].sum(axis=1)
    tail = 50 * (1 - level)
    low, high = np.percentile(sums[:, 0] / sums[:, 1], [tail, 100 - tail])
    return float(low), float(high)

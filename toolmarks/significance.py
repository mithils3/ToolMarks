"""From scores to a p-value and a verdict and the intervals of the paper."""

import math

import numpy as np
from scipy import special, stats

ALPHA = 0.05 / 4  # the cutoff of the test
STRICT_ALPHA = 0.05 / 29  # a teacher is left out if a model that predates it passes this cutoff


class Null:
    """The normal that gave the reference values, for one-sided tests of one more value."""

    def __init__(self, reference):
        reference = np.asarray(reference, dtype=float)
        self.m, self.mean, self.sd = len(reference), float(reference.mean()), float(reference.std(ddof=1))
        self.scale = self.sd * math.sqrt(1 + 1 / self.m)

    def test(self, value, df=None):
        """(t, p) of a value. ``df`` replaces the m - 1 degrees of freedom (heavier-tailed null)."""
        t = (float(value) - self.mean) / self.scale
        return t, float(special.stdtr(df or self.m - 1, -t))

    def cutoff(self, alpha=ALPHA):
        """The value at which p equals alpha."""
        return self.mean + self.scale * float(stats.t.isf(alpha, self.m - 1))


def predictive_t(value, reference, df=None):
    """(t, p): one-sided p-value of ``value`` as one more draw from the normal that gave the ``reference`` values."""
    return Null(reference).test(value, df)


class CompanyNull:
    """The test of one company against a list of reference models, each {teacher: s_T}.

    z_T is s_T in standard deviations of the reference models from their mean, and v_c is the mean of z_T over ``teachers``.
    ``standardize=False`` averages s_T itself.
    """

    def __init__(self, references, teachers, standardize=True):
        self.teachers = teachers
        values = np.array([[r[t] for t in teachers] for r in references], dtype=float)
        k = len(teachers)
        self.mean = values.mean(axis=0) if standardize else np.zeros(k)
        self.sd = values.std(axis=0, ddof=1) if standardize else np.ones(k)
        self.null = Null(((values - self.mean) / self.sd).mean(axis=1))

    def z_scores(self, own):
        """{teacher: z_T} of a model with the scores ``own`` = {teacher: s_T}."""
        return {t: (own[t] - m) / sd for t, m, sd in zip(self.teachers, self.mean.tolist(), self.sd.tolist())}

    def statistic(self, own):
        """v_c of a model."""
        return sum(self.z_scores(own).values()) / len(self.teachers)

    def test(self, own, df=None):
        """(v_c, t, p) of a model that is not in the reference set."""
        v = self.statistic(own)
        return v, *self.null.test(v, df)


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

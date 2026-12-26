"""The stored scores behind the paper (``data/``) and the test of the paper on them.

``data/scores/weighted_scores.csv`` holds s_T(M) for every Qwen3.5-9B student and reference model:

- ``final``: the scores of the main counts, for the 19 and 17 reference models.
- ``first``: the scores that selected the teachers, for the first 9 and 7 reference models. The prompts of most
  reference models still held the sentences that the agent wrote beside its calls.
- ``first-corrected``: the same runs, read again without those sentences.

``weight_seed`` is the training seed of the students that set the character weights (1 in the paper).
"""

import csv
import functools
from pathlib import Path

import numpy as np

from toolmarks import significance

DATA = Path(__file__).resolve().parent.parent / "data"
COMPANIES = ("Anthropic", "OpenAI")


def table(name):
    """The rows of ``data/<name>`` as dictionaries of strings."""
    with open(DATA / name, newline="") as f:
        return list(csv.DictReader(f))


@functools.cache
def _scores(name):
    out = {}
    for row in table(name):
        key = (row.pop("reads"), int(row.pop("weight_seed", 1)), row.pop("model"))
        out[key] = {teacher: float(value) for teacher, value in row.items()}
    return out


def scores(model, reads="final", weight_seed=1):
    """{teacher: s_T(M)} for a student or a reference model."""
    return _scores("scores/weighted_scores.csv")[reads, weight_seed, model]


def weighted_bits(model, reads="final"):
    """{teacher: L_T(M)}, the weighted bits per character behind the log score."""
    return _scores("scores/weighted_bits.csv")[reads, 1, model]


def character_weights():
    """({teacher: w_T}, mean bits) of the students of seed 1, in half precision. The weights are 0 on the runs of Claude
    Fable 5, which the main counts leave out."""
    with np.load(DATA / "character_weights.npz") as f:
        arrays = {name: f[name].astype(np.float64) for name in f.files}
    return {teacher: arrays[teacher] for teacher in TEACHERS}, arrays["mean_bits"]


TEACHERS = {row["teacher"]: row for row in table("teachers.csv")}
SELECTED = {c: [t for t, row in TEACHERS.items() if row["company"] == c and row["selected"] == "yes"] for c in COMPANIES}
ALL_TEACHERS = {c: [t for t, row in TEACHERS.items() if row["company"] == c] for c in COMPANIES}


def references(company, first=False):
    """The unrelated reference models of a company: 19 or 17, or the first 9 or 7."""
    column = ("first_" if first else "") + company.lower()
    return [row["model"] for row in table("reference_models.csv") if row[column] == "yes"]


def students(*seeds):
    """The Qwen3.5-9B students of the given training seeds: [(model, teacher, company)]."""
    return [(f"{row['run_set']}-s{seed}", row["teacher"], row["company"]) for seed in seeds for row in table("teachers.csv")]


CALIBRATION = students(2)
HELD_OUT = students(3, 4, 5)


class Test:
    """The company test with one set of choices. The defaults are the choices of the paper."""

    __test__ = False  # not a pytest class

    def __init__(self, reads="final", weight_seed=1, teachers=None, refs=None, alpha=significance.ALPHA, df=None, score=None):
        self.teachers = teachers or SELECTED
        self.refs = refs or {c: references(c, first=reads != "final") for c in COMPANIES}
        self.alpha, self.df = alpha, df
        self.score = score or (lambda model: scores(model, reads, weight_seed))

    def statistic(self, model, company):
        return significance.company_statistic(self.score(model), self.teachers[company])

    def company(self, model, company):
        """(t, p) of a model for a company. A reference model is left out of its own null."""
        null = [self.statistic(r, company) for r in self.refs[company] if r != model]
        return significance.predictive_t(self.statistic(model, company), null, self.df)

    def p_values(self, model):
        return {c: self.company(model, c)[1] for c in COMPANIES}

    def verdict(self, model):
        return significance.identify(self.p_values(model), self.alpha)

    def count(self, students):
        """(right, wrong) over students with a known teacher."""
        verdicts = [(self.verdict(model), company) for model, _, company in students]
        return sum(v == c for v, c in verdicts), sum(v not in (None, c) for v, c in verdicts)

    def false_positives(self):
        """[(model, company, p)] of the reference models that the test identifies when they are left out."""
        tests = [(r, c, self.company(r, c)[1]) for c in COMPANIES for r in self.refs[c]]
        return [t for t in tests if t[2] <= self.alpha], len(tests)

"""The stored losses behind the paper (``data/``) and the test of the paper on them.

``data/scores/losses.csv`` holds L_T(M) for every student, reference model and public model, and names the row of
``data/scores/baselines.csv`` with B_T on the characters that the model was read on. ``reads`` is one of

- ``final``: the main counts, on the held-out runs without those of Claude Fable 5 (the kept runs).
- ``no-shell``: the same without shell calls.
- ``first``: the first reads, for the first 9 and 7 reference models. The prompts of most reference models still held the
  sentences that the agent wrote beside its calls.
- ``first-corrected``: the same runs, read again without those sentences.

The students of training seed 1 set the character weights.
"""

import csv
import functools
from pathlib import Path

import numpy as np

from toolmarks import score, significance

DATA = Path(__file__).resolve().parent.parent / "data"
COMPANIES = ("Anthropic", "OpenAI")


def table(name):
    """The rows of ``data/<name>`` as dictionaries of strings."""
    with open(DATA / name, newline="") as f:
        return list(csv.DictReader(f))


@functools.cache
def _losses():
    baselines = {row.pop("baseline"): {t: float(x) for t, x in row.items()} for row in table("scores/baselines.csv")}
    out = {}
    for row in table("scores/losses.csv"):
        key, baseline = (row.pop("reads"), row.pop("model")), baselines[row.pop("baseline")]
        out[key] = {t: float(x) for t, x in row.items()}, baseline
    return out


def losses(model, reads="final"):
    """({teacher: L_T(M)}, {teacher: B_T}) of a stored model."""
    return _losses()[reads, model]


@functools.cache
def log_ratios(model, reads="final"):
    """{teacher: r_T(M)} of a stored model."""
    return score.log_ratios(*losses(model, reads))


@functools.cache
def scores(model, reads="final"):
    """{teacher: s_T(M)} of a stored model."""
    return score.centred(log_ratios(model, reads))


def character_weights():
    """({teacher: w_T}, mean bits) of the students of seed 1, in half precision. The weights are 0 on the runs of Claude
    Fable 5, which the main counts leave out."""
    with np.load(DATA / "character_weights.npz") as f:
        arrays = {name: f[name].astype(np.float64) for name in f.files}
    return {teacher: arrays[teacher] for teacher in TEACHERS}, arrays["mean_bits"]


TEACHERS = {row["teacher"]: row for row in table("teachers.csv")}
SELECTED = {c: [t for t, row in TEACHERS.items() if row["company"] == c and row["selected"] == "yes"] for c in COMPANIES}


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
    """The company test with one set of choices. The defaults are the choices of the paper.

    ``score`` maps a model to {teacher: score}. ``cutoff`` = {company: t} replaces the cutoff ``alpha`` on p.
    """

    __test__ = False  # not a pytest class

    def __init__(
        self,
        reads="final",
        teachers=None,
        refs=None,
        alpha=significance.ALPHA,
        df=None,
        score=None,
        standardize=True,
        cutoff=None,
    ):
        self.teachers = teachers or SELECTED
        self.refs = refs or {c: references(c, first=reads.startswith("first")) for c in COMPANIES}
        self.alpha, self.df, self.standardize, self.cutoff = alpha, df, standardize, cutoff
        self.score = score or (lambda model: scores(model, reads))

        self._nulls = {}

    def null(self, company, without=None):
        """The reference models of a company, without one of them if it is the model under test."""
        without = without if without in self.refs[company] else None
        if (company, without) not in self._nulls:
            models = [self.score(r) for r in self.refs[company] if r != without]
            self._nulls[company, without] = significance.CompanyNull(models, self.teachers[company], self.standardize)
        return self._nulls[company, without]

    def company(self, model, company):
        """(v_c, t, p) of a model for a company. A reference model is left out of its own null and of the standardization."""
        return self.null(company, model).test(self.score(model), self.df)

    def p_value(self, model, company):
        return self.company(model, company)[2]

    def p_values(self, model):
        return {c: self.p_value(model, c) for c in COMPANIES}

    def passes(self, model, company):
        """Whether a model is past the cutoff for a company."""
        _, t, p = self.company(model, company)
        return t >= self.cutoff[company] if self.cutoff else p <= self.alpha

    def count(self, students):
        """(right, wrong) over students with a known teacher: past the cutoff for its own and for the other company."""
        right = sum(self.passes(model, company) for model, _, company in students)
        wrong = sum(self.passes(model, c) for model, _, company in students for c in COMPANIES if c != company)
        return right, wrong

    def like(self, models, company="Anthropic"):
        """The models of a list that are past the cutoff for a company."""
        return [m for m in models if self.passes(m, company)]

    def false_positives(self):
        """[(model, company, p)] of the reference models that the test identifies when they are left out, and all tests."""
        tests = [(r, c) for c in COMPANIES for r in self.refs[c]]
        return [(r, c, self.p_value(r, c)) for r, c in tests if self.passes(r, c)], len(tests)

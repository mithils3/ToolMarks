"""Controls and robustness of the appendix: the test under other nulls, cutoffs, reference models, scores and teachers.

python -m analysis.controls
"""

import functools
import itertools
import re

import numpy as np
from scipy import stats

from toolmarks.significance import ALPHA, STRICT_ALPHA, predictive_t
from toolmarks.stored import ALL_TEACHERS, CALIBRATION, COMPANIES, HELD_OUT, SELECTED, Test, references, scores, weighted_bits

FAMILIES = {"EXAONE": "EXAONE", "LFM": "LFM", "Llama": "Llama", "Mistral": "Mistral", "Gemma 4": "gemma-4", "gpt-oss": "gpt-oss"}
SEED = 20261217
DRAWS = 200
ALL_STUDENTS = CALIBRATION + HELD_OUT


@functools.cache
def log_score(model, reads="final"):
    """-log L_T(M), centred over the ten teachers."""
    log = {t: -np.log(x) for t, x in weighted_bits(model, reads).items()}
    mean = np.mean(list(log.values()))
    return {t: x - mean for t, x in log.items()}


def uncentred_score(model):
    """Our score without subtracting the mean over teachers. The constant mean of the students cancels in the t test."""
    return {t: -x for t, x in weighted_bits(model).items()}


def subset(keep):
    return {c: [r for r in references(c) if keep(r)] for c in COMPANIES}


def size_in_billions(model):
    number, unit = re.search(r"(\d+(?:\.\d+)?)([bm])(?![a-z])", model, re.I).groups()
    return float(number) / (1000 if unit.lower() == "m" else 1)


def reference_ablation():
    """{reference set: (n Anthropic, n OpenAI, held-out, calibration, false positives, tests)}."""
    sets = {"All": subset(lambda r: True)}
    sets |= {f"Without {name}": subset(lambda r, p=prefix: not r.startswith(p)) for name, prefix in FAMILIES.items()}
    sets["Only 20B or more"] = subset(lambda r: size_in_billions(r) >= 20)
    sets["Only under 20B"] = subset(lambda r: size_in_billions(r) < 20)
    out = {}
    for name, refs in sets.items():
        test = Test(refs=refs)
        false, tests = test.false_positives()
        assert test.count(ALL_STUDENTS)[1] == 0
        out[name] = (*(len(refs[c]) for c in COMPANIES), test.count(HELD_OUT)[0], test.count(CALIBRATION)[0], len(false), tests)
    return out


def summary(tests):
    """Median, lowest and highest held-out count, then the most students of the wrong company and the most false positives."""
    counts = [t.count(HELD_OUT) for t in tests]
    right = [r for r, _ in counts]
    return (
        float(np.median(right)),
        min(right),
        max(right),
        max(w for _, w in counts),
        max(len(t.false_positives()[0]) for t in tests),
    )


def choices():
    """The held-out count under each other choice."""
    rng = np.random.default_rng(SEED)
    halves = [
        {c: [str(r) for r in rng.choice(references(c), round(len(references(c)) / 2), replace=False)] for c in COMPANIES}
        for _ in range(DRAWS)
    ]
    pairs = itertools.product(*SELECTED.values())
    return {
        "Our test": summary([Test()]),
        "References under 20B": summary([Test(refs=subset(lambda r: size_in_billions(r) < 20))]),
        "References of 20B or more": summary([Test(refs=subset(lambda r: size_in_billions(r) >= 20))]),
        "One reference family left out": summary(
            [Test(refs=subset(lambda r, p=p: not r.startswith(p))) for p in FAMILIES.values()]
        ),
        "Half of the references": summary([Test(refs=refs) for refs in halves]),
        "Log score, all ten teachers": summary([Test(score=log_score, teachers=ALL_TEACHERS)]),
        "Log score": summary([Test(score=log_score)]),
        "Mean not subtracted": summary([Test(score=uncentred_score)]),
        "All ten teachers": summary([Test(teachers=ALL_TEACHERS)]),
        "One teacher per company": summary([Test(teachers={"Anthropic": [a], "OpenAI": [o]}) for a, o in pairs]),
        "Twice the cutoff": summary([Test(alpha=2 * ALPHA)]),
        "Half the cutoff": summary([Test(alpha=ALPHA / 2)]),
        "t with 3 degrees of freedom": summary([Test(df=3)]),
    }


def teacher_subsets():
    """Every choice of selected teachers that keeps both companies: the number of choices and their extra false positives."""

    def nonempty(teachers):
        return [list(c) for n in range(1, len(teachers) + 1) for c in itertools.combinations(teachers, n)]

    pairs = itertools.product(*(nonempty(SELECTED[c]) for c in COMPANIES))
    tests = [Test(teachers=dict(zip(COMPANIES, pair))) for pair in pairs]
    false = [t.false_positives()[0] for t in tests]
    second = {(model, company) for f in false if len(f) > 1 for model, company, _ in f} - {("LFM2.5-24B-A2B", "Anthropic")}
    return len(tests), sum(len(f) > 1 for f in false), second, max(t.count(HELD_OUT)[1] for t in tests)


def small_reference_sets(fractions=(0.2, 0.3, 0.4, 0.5)):
    """Random reference sets of 20% to 50% of the models.

    Returns {models drawn for both companies: median, 5th and 95th percentile of the 52 students identified}.
    """
    rng = np.random.default_rng(SEED)
    out = {}
    for fraction in fractions:
        counts = []
        for _ in range(DRAWS):
            refs = {}
            for c in COMPANIES:
                size = max(3, round(len(references(c)) * fraction))
                refs[c] = [str(r) for r in rng.choice(references(c), size, replace=False)]
            right, wrong = Test(refs=refs).count(ALL_STUDENTS)
            assert wrong == 0
            counts.append(right)
        out[sum(map(len, refs.values()))] = (float(np.median(counts)), *np.percentile(counts, [5, 95]).tolist())
    return out


def heavy_tail():
    """Students identified on the first reference sets under t with m - 1 and with 3 degrees of freedom."""
    first = references("Anthropic", first=True)
    rows = {}
    for name in ("Log score", "Our score"):
        rows[name] = {}
        for df in (None, 3):
            if name == "Log score":
                kw = dict(
                    score=lambda m: log_score(m, "first"), teachers=ALL_TEACHERS, refs=dict.fromkeys(COMPANIES, first), df=df
                )
                calibration, held_out = Test(**kw), Test(**kw)
            else:
                calibration, held_out = Test(reads="first", df=df), Test(reads="first-corrected", df=df)
            false, tests = calibration.false_positives()
            rows[name][df or "m-1"] = calibration.count(CALIBRATION), held_out.count(HELD_OUT), (len(false), tests)
    return rows


def normality():
    """Shapiro-Wilk p-value of the company statistic of the reference models, on the first and on the larger sets."""
    out = {}
    for reads in ("first", "final"):
        test = Test(reads=reads)
        out[reads] = {c: float(stats.shapiro([test.statistic(r, c) for r in test.refs[c]]).pvalue) for c in COMPANIES}
    return out


def opus_46():
    """Why the Opus 4.6 student stands out less: its t with and without Gemma 4, and that of the Opus 4.8 student."""

    def t(teacher, student, refs):
        return predictive_t(scores(student)[teacher], [scores(r)[teacher] for r in refs])[0]

    refs = references("Anthropic")
    return {
        "Opus 4.6": t("Opus 4.6", "claude-opus-4-6-s2", refs),
        "Opus 4.6 without Gemma 4": t("Opus 4.6", "claude-opus-4-6-s2", [r for r in refs if not r.startswith("gemma")]),
        "Opus 4.8": t("Opus 4.8", "claude-opus-4-8-s2", refs),
    }


def main():
    print("Choice of reference models: Anthropic, OpenAI, held-out of 39, calibration of 13, false positives")
    for name, (a, o, held, cal, false, tests) in reference_ablation().items():
        print(f"  {name:18} {a:3} {o:3} {held:4} {cal:4}   {false} of {tests}")
    print("\nOther choices: held-out students identified, of 39: median, range, most wrong, most false positives")
    for name, (median, low, high, wrong, false) in choices().items():
        print(f"  {name:32} {median:5g}  {low} to {high}  {wrong}  {false}")
    n, second, models, wrong = teacher_subsets()
    print(
        f"\n{n} subsets of the selected teachers: {second} give a second false positive {sorted(models)},",
        f"most students of the wrong company {wrong}",
    )
    print("\nSmall reference sets: models drawn, then the median and the middle 90% of the 52 students identified")
    for size, (median, low, high) in small_reference_sets().items():
        print(f"  {size:3}  {median:g}  {low:g} to {high:g}")
    print(
        "\nHeavier-tailed null on the first reference sets:",
        "(right, wrong) of 13 calibration and 39 held-out students, false positives",
    )
    for name, row in heavy_tail().items():
        for df, counts in row.items():
            print(f"  {name:10} df {df!s:4}", *counts)
    print("\nShapiro-Wilk p:", {k: {c: round(p, 4) for c, p in v.items()} for k, v in normality().items()})
    print("t of a calibration student on its own teacher:", {k: round(t, 2) for k, t in opus_46().items()})
    strict = {c: [r for r, co, p in Test(alpha=STRICT_ALPHA).false_positives()[0] if co == c] for c in COMPANIES}
    print("reference models past the stricter cutoff:", strict)


if __name__ == "__main__":
    main()

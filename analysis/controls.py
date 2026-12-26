"""Controls and robustness of the appendix: the test under other nulls, cutoffs, reference models, scores and teachers.

python -m analysis.controls
"""

import itertools
import re

import numpy as np
from scipy import stats

from analysis.public_models import CHINA, LATER, MODELS, OPUS_45, OPUS_47, china_based, count, is_base, map_counts, released, show
from toolmarks.significance import ALPHA, STRICT_ALPHA, predictive_t
from toolmarks.stored import CALIBRATION, COMPANIES, HELD_OUT, SELECTED, TEACHERS, Test, log_ratios, references, scores

FAMILIES = {"EXAONE": "EXAONE", "LFM": "LFM", "Llama": "Llama", "Mistral": "Mistral", "Gemma 4": "gemma-4", "gpt-oss": "gpt-oss"}
SEED = 20261217
DRAWS = 200
ALL_STUDENTS = CALIBRATION + HELD_OUT
T3_CUTOFF = {"Anthropic": 3.36, "OpenAI": 3.24}  # passed by 1.25% of simulated models with 3 degrees of freedom


def uncentred_score(model):
    """r_T(M), our score without subtracting the mean over teachers."""
    return log_ratios(model)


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
        "Mean not subtracted": summary([Test(score=uncentred_score)]),
        "Not standardized": summary([Test(standardize=False)]),
        "One teacher per company": summary([Test(teachers={"Anthropic": [a], "OpenAI": [o]}) for a, o in pairs]),
        "Twice the cutoff": summary([Test(alpha=2 * ALPHA)]),
        "Half the cutoff": summary([Test(alpha=ALPHA / 2)]),
        "t with 3 df": summary([Test(df=3)]),
        "t with 3 df, half the cutoff": summary([Test(df=3, alpha=ALPHA / 2)]),
        "t with 3 df, calibrated cutoff": summary([Test(cutoff=T3_CUTOFF)]),
    }


def teacher_subsets():
    """Every choice of teachers that keeps both companies.

    Returns the number of choices, how many of them give a false positive, and the most students of the wrong company.
    """

    def nonempty(teachers):
        return [list(c) for n in range(1, len(teachers) + 1) for c in itertools.combinations(teachers, n)]

    false, wrong = {}, {}
    for c, other in (COMPANIES, COMPANIES[::-1]):
        # The two companies are tested apart, so each subset of one company needs one pass.
        for chosen in nonempty(SELECTED[c]):
            test = Test(teachers={c: chosen})
            false[c, tuple(chosen)] = len(test.like(references(c), c))
            wrong[c, tuple(chosen)] = len(test.like([m for m, _, co in HELD_OUT if co == other], c))
    pairs = list(itertools.product(*(nonempty(SELECTED[c]) for c in COMPANIES)))

    def total(counts, pair):
        return sum(counts[c, tuple(chosen)] for c, chosen in zip(COMPANIES, pair))

    return len(pairs), sum(total(false, p) > 0 for p in pairs), max(total(wrong, p) for p in pairs)


def small_reference_sets(sizes=(3, 5, 7, 9), draws=1000):
    """{models drawn for each company: median, 5th and 95th percentile of the 52 students identified} over random draws."""
    rng = np.random.default_rng(SEED)
    out = {}
    for size in sizes:
        counts = []
        for _ in range(draws):
            refs = {c: [str(r) for r in rng.choice(references(c), size, replace=False)] for c in COMPANIES}
            right, wrong = Test(refs=refs).count(ALL_STUDENTS)
            assert wrong == 0
            counts.append(right)
        out[size] = (float(np.median(counts)), *np.percentile(counts, [5, 95]).tolist())
    return out


def heavy_tail():
    """{reference sets: {df: (calibration, held-out, false positives)}} under t with m - 1 and with 3 degrees of freedom."""
    rows = {}
    for name, reads in (("First", "first-corrected"), ("Larger", "final")):
        rows[name] = {}
        for df in (None, 3):
            test = Test(reads=reads, df=df)
            false, tests = test.false_positives()
            rows[name][df or "m-1"] = test.count(CALIBRATION), test.count(HELD_OUT), (len(false), tests)
    return rows


def simulate(company, df=None, draws=200_000, seed=SEED):
    """The t of simulated unrelated models under the whole test, sorted.

    The reference models and one more model are drawn from a normal, or from a multivariate t with ``df`` degrees of freedom,
    with the covariance of the scores of the real reference models.
    """
    x = np.array([[scores(r)[t] for t in SELECTED[company]] for r in references(company)])
    m, k = x.shape
    values, vectors = np.linalg.eigh(np.cov(x, rowvar=False))
    root = vectors * np.sqrt(np.maximum(values, 0))
    rng, out = np.random.default_rng(seed), []
    for _ in range(draws // 20_000):
        w = rng.standard_normal((20_000, m + 1, k)) @ root.T
        if df:
            w /= np.sqrt(rng.chisquare(df, (20_000, m + 1, 1)) / df)
        refs, own = w[:, :m], w[:, m:]
        mean, sd = refs.mean(axis=1, keepdims=True), refs.std(axis=1, ddof=1, keepdims=True)
        null, v = ((refs - mean) / sd).mean(axis=2), ((own - mean) / sd).mean(axis=2)[:, 0]
        out.append((v - null.mean(axis=1)) / (null.std(axis=1, ddof=1) * np.sqrt(1 + 1 / m)))
    return np.sort(np.concatenate(out))


def simulated_rates(company):
    """The t that a share ALPHA of simulated heavy-tailed models pass, and the shares past the cutoffs of the test."""
    heavy, normal = simulate(company, 3), simulate(company)
    ours, uncalibrated = (stats.t.isf(ALPHA, df) for df in (len(references(company)) - 1, 3))
    return {
        "calibrated cutoff": float(np.quantile(heavy, 1 - ALPHA)),
        "heavy tail, our cutoff": float(np.mean(heavy >= ours)),
        "heavy tail, uncalibrated cutoff": float(np.mean(heavy >= uncalibrated)),
        "normal, our cutoff": float(np.mean(normal >= ours)),
    }


def public_counts():
    """{choice: Claude-like models after Opus 4.7 of China-based labs, of other labs and of starred models of other labs}."""

    def row(**kw):
        return tuple(n for n, _ in map_counts(Test(**kw)).values())

    # The teacher leaves the average over the company's teachers. The scores stay centred over all ten.
    without = [row(teachers={c: [t for t in SELECTED[c] if t != out] for c in COMPANIES}) for out in TEACHERS]
    return {
        "Our test": row(),
        "Cutoff 0.05 / 29": row(alpha=STRICT_ALPHA),
        "Cutoff 0.001": row(alpha=0.001),
        "t with 3 df, cutoff 4.18": row(df=3),
        "t with 3 df, calibrated cutoff": row(cutoff=T3_CUTOFF),
        "Without Liquid AI references": row(refs=subset(lambda r: not r.startswith("LFM"))),
        "One teacher left out, fewest": tuple(map(min, zip(*without))),
        "One teacher left out, most": tuple(map(max, zip(*without))),
        "Mean not subtracted": row(score=uncentred_score),
        "Not standardized": row(standardize=False),
        "Without shell calls": row(reads="no-shell"),
    }


def larger_than_references():
    """{group: (Claude-like, all)} of the models after Opus 4.7 with more than 128 billion parameters."""
    return {g: count(m for m in models if float(MODELS[m]["size_b"] or 0) > 128) for g, models in LATER.items()}


def china_based_nulls():
    """The count of China-based models after Opus 4.7 with models of China-based labs as the reference set."""
    nulls = {
        "base models released by Opus 4.7": [m for m in MODELS if china_based(m) and is_base(m) and released(m) <= OPUS_47],
        "released before Opus 4.5": [m for m in MODELS if china_based(m) and released(m) < OPUS_45],
    }
    return {name: (len(refs), count(LATER[CHINA], test=Test(refs={"Anthropic": refs}))) for name, refs in nulls.items()}


def holm(level=0.05):
    """{group: (models left, all)} of the releases after Opus 4.7 under a Holm correction over all of them."""
    p = {m: Test().p_value(m, "Anthropic") for models in LATER.values() for m in models}
    kept = set()
    for i, m in enumerate(sorted(p, key=p.get)):
        if p[m] > level / (len(p) - i):
            break
        kept.add(m)
    return {g: (sum(m in kept for m in models), len(models)) for g, models in LATER.items()}


def normality():
    """{company: Shapiro-Wilk p-value of v_c over the reference models}."""
    test = Test()
    return {c: float(stats.shapiro([test.null(c).statistic(scores(r)) for r in test.refs[c]]).pvalue) for c in COMPANIES}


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
    n, false, wrong = teacher_subsets()
    print(f"\n{n} subsets of the teachers: {false} give a false positive, most students of the wrong company {wrong}")
    print(
        "\nSmall reference sets: models drawn for each company, then the median and the middle 90% of the 52 students identified"
    )
    for size, (median, low, high) in small_reference_sets().items():
        print(f"  {size:3}  {median:g}  {low:g} to {high:g}")
    print("\nHeavier-tailed null: (right, wrong) of 13 calibration and 39 held-out students, false positives")
    for name, row in heavy_tail().items():
        for df, counts in row.items():
            print(f"  {name:7} df {df!s:4}", *counts)
    print("\nSimulated unrelated models: t cutoff that 1.25% pass under t with 3 df, and shares past the cutoffs")
    for c in COMPANIES:
        cutoff, *rates = simulated_rates(c).values()
        print(f"  {c:10}{cutoff:.2f} (the paper uses {T3_CUTOFF[c]})  ", "  ".join(f"{x:.1%}" for x in rates))
    print("\nClaude-like models after Opus 4.7: China-based of 30, other labs of 15, starred of 14")
    print(*(f"  {name:32}" + "".join(f"{x:4}" for x in row) for name, row in public_counts().items()), sep="\n")
    print("  more than 128B parameters:", ", ".join(f"{g} {show(x)}" for g, x in larger_than_references().items()))
    for name, (n, hits) in china_based_nulls().items():
        print(f"  null of {n} China-based models, {name}: {show(hits)}")
    print("  after a Holm correction at 0.05:", ", ".join(f"{g} {show(x)}" for g, x in holm().items()))
    print("\nShapiro-Wilk p:", {c: round(p, 2) for c, p in normality().items()})
    print("t of a calibration student on its own teacher:", {k: round(t, 2) for k, t in opus_46().items()})
    strict = {c: [r for r, co, p in Test(alpha=STRICT_ALPHA).false_positives()[0] if co == c] for c in COMPANIES}
    print("reference models past the stricter cutoff:", strict)


if __name__ == "__main__":
    main()

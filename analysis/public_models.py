"""The public models: the map, base models, release dates and the release rule.

``data/public_models.csv`` holds s_T(M) of 171 public models for the seven selected teachers. ``starred`` marks a model
that is documented as trained on outputs or weights of a named model of another lab (``documented``), or whose report says
that it learned from teachers without naming them (``unnamed teachers``). The training of public models is not known, so a
Claude-like model is one whose tool calls resemble those of Claude models, and nothing more.

    python -m analysis.public_models
"""

import collections
import datetime
import itertools

import numpy as np
from scipy import stats

from toolmarks.significance import ALPHA, predictive_t
from toolmarks.stored import COMPANIES, SELECTED, TEACHERS, references, table

MODELS = {row["model"]: row for row in table("public_models.csv")}
OPUS_47, OPUS_48, OPUS_5 = (TEACHERS[t]["released"] for t in ("Opus 4.7", "Opus 4.8", "Opus 5"))
VERSIONS = [("GLM-5.2-FP8", "GLM-5.3"), ("MiMo-V2.5", "MiMo-V2.6-Flash-RL"), ("MiMo-V2.5-Pro", "MiMo-V2.6-Pro-RL")]
NOT_ON_MAP = {"Muse-Glimmer-1.5-30B"}  # read after the map was drawn; the release-date results include it


def chinese(model):
    return MODELS[model]["chinese_lab"] == "yes"


def released(model):
    return MODELS[model]["released"]


def is_base(model):
    return MODELS[model]["base_model"] == "yes"


def documented(model):
    return MODELS[model]["starred"] == "documented"


def score(model, teachers):
    """The mean of s_T(M) over the teachers."""
    return sum(float(MODELS[model][t]) for t in teachers) / len(teachers)


def p_value(model, company, null=None, teachers=None, df=None):
    """p of a public model for a company, against its reference models (or the models of ``null``) without the model itself."""
    teachers = teachers or SELECTED[company]
    others = [score(r, teachers) for r in null or references(company) if r != model]
    return predictive_t(score(model, teachers), others, df)[1]


def count(models, company="Anthropic"):
    """(models past the cutoff, all models)."""
    models = list(models)
    return sum(p_value(m, company) <= ALPHA for m in models), len(models)


def on_map(since="2026-01-01"):
    """The models on the map: released models (no base models) from a date on."""
    return [m for m in MODELS if released(m) >= since and not is_base(m) and m not in NOT_ON_MAP]


def map_counts():
    """Claude-like models among the releases after Opus 4.7, by group of labs."""
    after = [m for m in on_map() if released(m) > OPUS_47]
    others = [m for m in after if not chinese(m)]
    return {
        "Chinese labs": count(filter(chinese, after)),
        "other labs, starred models left out": count(m for m in others if not MODELS[m]["starred"]),
        "other labs, with K-EXAONE 2.0": count(m for m in others if not documented(m)),
        "other labs, all": count(others),
    }


def year_counts(company):
    """Models of 2026 past the cutoff for a company, by group of labs."""
    return {
        "Chinese labs": count(filter(chinese, on_map()), company),
        "other labs": count((m for m in on_map() if not chinese(m)), company),
    }


def base_models():
    """(Claude-like, all) base models; (released versions that score lower than their own base, all such pairs); and the
    released versions past the cutoff."""
    pairs = [(m, row["trained_from"]) for m, row in MODELS.items() if row["trained_from"]]
    lower = sum(p_value(m, "Anthropic") > p_value(base, "Anthropic") for m, base in pairs)
    crossed = [m for m, _ in pairs if p_value(m, "Anthropic") <= ALPHA]
    return count(filter(is_base, MODELS)), (lower, len(pairs)), crossed


def by_period():
    """Claude-like models by period and group of labs, without documented models, and the 20 highest of them."""
    models = [m for m in MODELS if not is_base(m) and not documented(m)]
    ends = {
        "2024 and 2025": "2025-12-31",
        "2026 up to Opus 4.7": OPUS_47,
        "up to Opus 4.8": OPUS_48,
        "up to Opus 5": OPUS_5,
        "after Opus 5": "9999",
    }
    period = {m: next(name for name, end in ends.items() if released(m) <= end) for m in models}
    counts = {
        name: [count(m for m in models if period[m] == name and chinese(m) == group) for group in (True, False)] for name in ends
    }
    top = sorted(models, key=lambda m: p_value(m, "Anthropic"))[:20]
    return len(models), counts, top


def above_earlier(teacher, bases=True):
    """Models released after Opus 5 that score higher on a teacher than every model released by that day.

    Returns {group: ([models above], models after)}, the number of earlier models. ``bases=False`` drops earlier base models.
    """
    earlier = [m for m in MODELS if released(m) <= OPUS_5 and (bases or not is_base(m))]
    line = max(score(m, [teacher]) for m in earlier)
    later = [m for m in MODELS if released(m) > OPUS_5 and not is_base(m)]
    groups = {"Chinese labs": [m for m in later if chinese(m)], "other labs": [m for m in later if not chinese(m)]}
    return {name: ([m for m in models if score(m, [teacher]) > line], models) for name, models in groups.items()}, len(earlier)


def labs_above_earlier(teacher="Opus 5"):
    """[labs with a model above every earlier one, labs] for both groups, and the one-sided Fisher p-value."""
    groups, _ = above_earlier(teacher)
    labs = [[len({MODELS[m]["lab"] for m in models}) for models in pair] for pair in groups.values()]
    p = stats.fisher_exact([[a, n - a] for a, n in labs], alternative="greater")[1]
    return labs, p


def lab_rises(teacher):
    """Change of each lab's mean score from its 2026 releases up to Opus 5 to its later ones.

    Returns {group: (labs that rose, labs)}, the difference of the mean change between the groups, and its one-sided
    p-value over every relabeling of the labs.
    """
    models, change = collections.defaultdict(lambda: ([], [])), {}
    for m in on_map() + sorted(NOT_ON_MAP):
        models[MODELS[m]["lab"], chinese(m)][released(m) > OPUS_5].append(score(m, [teacher]))
    for lab, (before, after) in models.items():
        if before and after:
            change[lab] = np.mean(after) - np.mean(before)
    x, group = np.array(list(change.values())), np.array([is_chinese for _, is_chinese in change])
    rose = {name: (int((x[mask] > 0).sum()), int(mask.sum())) for name, mask in (("Chinese labs", group), ("other labs", ~group))}
    gap = x[group].mean() - x[~group].mean()
    draws = [x[list(pick)].mean() - np.delete(x, pick).mean() for pick in itertools.combinations(range(len(x)), group.sum())]
    return rose, gap, np.mean(np.array(draws) >= gap - 1e-12)


def passes_before_opus_48():
    """Models of 2026 released before Opus 4.8 that pass the cutoff on it against all models released by its day."""
    earlier = [m for m in MODELS if released(m) <= OPUS_48]
    return [m for m in earlier if released(m) >= "2026" and not is_base(m) and p_value(m, None, earlier, ["Opus 4.8"]) <= ALPHA]


def against_earlier_models():
    """The company test for Anthropic after Opus 4.7, with every model released by its day as the reference set."""
    earlier = [m for m in MODELS if released(m) <= OPUS_47]
    top = max(score(m, SELECTED["Anthropic"]) for m in earlier)
    out = {}
    for name, group in (("Chinese labs", True), ("other labs", False)):
        later = [m for m in MODELS if released(m) > OPUS_47 and not is_base(m) and chinese(m) == group]
        out[name] = {
            "models": len(later),
            "above all earlier": sum(score(m, SELECTED["Anthropic"]) > top for m in later),
            **{
                label: sum(p_value(m, "Anthropic", earlier, df=df) <= ALPHA for m in later)
                for label, df in (("Claude-like", None), ("Claude-like, t with 3 degrees of freedom", 3))
            },
        }
    return len(earlier), out


def rise(old, new, teacher):
    """How much the score on a teacher changed between two versions of a model line."""
    return score(new, [teacher]) - score(old, [teacher])


def eligible(day, company, gap=30):
    """The selected teachers of a company released at least ``gap`` days before a day."""
    age = {t: datetime.date.fromisoformat(day) - datetime.date.fromisoformat(TEACHERS[t]["released"]) for t in SELECTED[company]}
    return [t for t in age if age[t].days >= gap]


def release_rule():
    """The test with only the teachers that were released at least 30 days before the model.

    Returns (Claude-like, tested) of the Chinese labs, then for the reference models [(model, company, p)] of every test left.
    """
    models = [m for m in MODELS if chinese(m) and not is_base(m) and eligible(released(m), "Anthropic")]
    named = sum(p_value(m, "Anthropic", teachers=eligible(released(m), "Anthropic")) <= ALPHA for m in models)
    tests = [
        (r, c, p_value(r, c, teachers=eligible(released(r), c)))
        for c in COMPANIES
        for r in references(c)
        if eligible(released(r), c)
    ]
    return (named, len(models)), tests


def main():
    show = "{0[0]} of {0[1]}".format
    print("Claude-like models released after Opus 4.7")
    print(*(f"  {name:38s}{show(n)}" for name, n in map_counts().items()), sep="\n")
    for company, like in zip(COMPANIES, ("Claude-like", "GPT-like")):
        counts = (f"{name} {show(n)} (chance {n[1] * ALPHA:.1f})" for name, n in year_counts(company).items())
        print(f"{like} models of 2026:", ", ".join(counts))
    bases, lower, crossed = base_models()
    print(
        f"Base models: {show(bases)} Claude-like; {show(lower)} released versions score lower than their base;",
        f"past the cutoff: {crossed}",
    )
    n, periods, top = by_period()
    print("\nChange of the score between two versions of a line")
    teachers = ("Opus 4.7", "Opus 4.8", "Opus 5", "GPT-5.6 Sol")
    for old, new in VERSIONS:
        print(f"  {old} to {new}:", ", ".join(f"{t} {rise(old, new, t):+.3f}" for t in teachers))
    early = rise("GLM-5.1-FP8", "GLM-5.2-FP8", "Opus 5") / rise("GLM-5.1-FP8", "GLM-5.3", "Opus 5")
    print(f"  share of the rise on Opus 5 from GLM-5.1 to GLM-5.3 already in GLM-5.2: {early:.0%}")
    print(f"\n{n} models without the documented ones (Chinese labs, other labs):")
    print(*(f"  {name:22s}{show(a):10s}{show(b)}" for name, (a, b) in periods.items()), sep="\n")
    print(f"  {sum(map(chinese, top))} of the 20 highest are from Chinese labs; earliest release {min(map(released, top))}")
    print("\nReleased after Opus 5 and above every earlier model (Chinese labs, other labs)")
    for company in COMPANIES:
        for t in reversed(SELECTED[company]):
            groups, earlier = above_earlier(t)
            print(f"  {t:12s}", *(f"{len(above)} of {len(models):<5d}" for above, models in groups.values()))
    without_bases = [len(above) for above, _ in above_earlier("Opus 5", bases=False)[0].values()]
    print(f"  {earlier} earlier models; without base models among them, on Opus 5: {without_bases}")
    labs, p = labs_above_earlier()
    print(f"  labs with such a model on Opus 5: {show(labs[0])} and {show(labs[1])}, one-sided Fisher p = {p:.4f}")
    for t in ("Opus 5", "GPT-5.6 Sol"):
        rose, gap, p = lab_rises(t)
        print(f"  change of the lab means on {t}: rose at {rose}; gap {gap:.3f} bits per character, permutation p = {p:.3f}")
    print("  pass on Opus 4.8 although released before it:", passes_before_opus_48())
    earlier, groups = against_earlier_models()
    print(f"\nCompany test against the {earlier} models released by Opus 4.7")
    print(*(f"  {name}: {n}" for name, n in groups.items()), sep="\n")
    named, tests = release_rule()
    print(
        f"\nRelease rule: {show(named)} Chinese-lab models Claude-like; {len(tests)} reference tests left,",
        f"{sum(c == 'Anthropic' for _, c, _ in tests)} for Anthropic;",
        f"false positives {[(m, c) for m, c, p in tests if p <= ALPHA]}",
    )


if __name__ == "__main__":
    main()

"""The public models: the map, base models, release dates and the release rule.

``data/public_models.csv`` lists 171 public models, whose losses are in ``data/scores/losses.csv``. ``starred`` marks a model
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

from toolmarks.significance import ALPHA
from toolmarks.stored import COMPANIES, SELECTED, TEACHERS, Test, references, scores, table

MODELS = {row["model"]: row for row in table("public_models.csv")}
OPUS_45, OPUS_47, OPUS_48, OPUS_5 = (TEACHERS[t]["released"] for t in ("Opus 4.5", "Opus 4.7", "Opus 4.8", "Opus 5"))
VERSIONS = [("GLM-5.2-FP8", "GLM-5.3"), ("MiMo-V2.5", "MiMo-V2.6-Flash-RL"), ("MiMo-V2.5-Pro", "MiMo-V2.6-Pro-RL")]
CHINA, OTHER, STARRED = GROUPS = ("China-based labs", "other labs", "other labs, starred")
TEST = Test()


def china_based(model):
    return MODELS[model]["chinese_lab"] == "yes"


def released(model):
    return MODELS[model]["released"]


def is_base(model):
    return MODELS[model]["base_model"] == "yes"


def starred(model):
    return bool(MODELS[model]["starred"])


def documented(model):
    return MODELS[model]["starred"] == "documented"


def group(model):
    return CHINA if china_based(model) else STARRED if starred(model) else OTHER


def by_group(models):
    """{group: its models}."""
    models = list(models)
    return {g: [m for m in models if group(m) == g] for g in GROUPS}


def score(model, teacher):
    """s_T(M)."""
    return scores(model)[teacher]


def p_value(model, company, test=TEST):
    return test.p_value(model, company)


def count(models, company="Anthropic", test=TEST):
    """(models past the cutoff, all models)."""
    models = list(models)
    return len(test.like(models, company)), len(models)


def on_map(since="2026-01-01"):
    """The released models (no base models) from a date on."""
    return [m for m in MODELS if released(m) >= since and not is_base(m)]


def after(day):
    """The released models (no base models) after a day."""
    return [m for m in MODELS if released(m) > day and not is_base(m)]


LATER = by_group(after(OPUS_47))  # the 30, 15 and 14 models of the main comparison


def map_counts(test=TEST):
    """{group: (Claude-like models, all)} among the releases after Opus 4.7."""
    return {g: count(models, test=test) for g, models in LATER.items()}


def year_counts(company):
    """Models of 2026 past the cutoff for a company, from China-based labs and from all other labs."""
    return {
        CHINA: count(filter(china_based, on_map()), company),
        OTHER: count((m for m in on_map() if not china_based(m)), company),
    }


def lab_counts(models):
    """(labs with a Claude-like model, labs) of China-based and of other labs, and the one-sided Fisher p-value."""
    return labs_with(models, set(TEST.like(models)))


def labs_with(models, chosen):
    """(labs with a model in ``chosen``, labs) of China-based and of other labs, and the one-sided Fisher p-value."""
    labs = {side: {MODELS[m]["lab"] for m in models if china_based(m) == side} for side in (True, False)}
    hit = {side: {MODELS[m]["lab"] for m in chosen if china_based(m) == side} for side in (True, False)}
    pairs = [(len(hit[side]), len(labs[side])) for side in (True, False)]
    return pairs, fisher(*pairs)


def fisher(first, second):
    """One-sided Fisher test that the first (k, n) is a larger share than the second."""
    return float(stats.fisher_exact([[k, n - k] for k, n in (first, second)], alternative="greater").pvalue)


def lab_permutation(models):
    """One-sided p of the difference in the share of Claude-like models, over every relabeling of whole labs."""
    models = list(models)
    labs = sorted(
        {MODELS[m]["lab"] for m in models}, key=lambda lab: min(not china_based(m) for m in models if MODELS[m]["lab"] == lab)
    )
    like, tally = set(TEST.like(models)), np.zeros((len(labs), 2))
    for m in models:
        tally[labs.index(MODELS[m]["lab"])] += (m in like, 1)
    k = len({MODELS[m]["lab"] for m in models if china_based(m)})
    picks = np.fromiter(itertools.chain.from_iterable(itertools.combinations(range(len(labs)), k)), np.int16).reshape(-1, k)
    inside = tally[picks].sum(axis=1)
    outside = tally.sum(axis=0) - inside
    gap = inside[:, 0] / inside[:, 1] - outside[:, 0] / outside[:, 1]  # the first pick is the real one
    return float(np.mean(gap >= gap[0] - 1e-9))


def base_models():
    """(Claude-like, all) base models; (released versions that score lower than their own base, all such pairs); and the
    released versions past the cutoff."""
    pairs = [(m, row["trained_from"]) for m, row in MODELS.items() if row["trained_from"]]
    lower = sum(TEST.company(m, "Anthropic")[1] < TEST.company(base, "Anthropic")[1] for m, base in pairs)
    return count(filter(is_base, MODELS)), (lower, len(pairs)), TEST.like([m for m, _ in pairs])


def by_period():
    """{period: {group: (Claude-like, all)}}, then the 20 models with the smallest p without documented ones."""
    periods = {
        "2024 and 2025": [m for m in on_map("2024") if released(m) < "2026"],
        "2026 up to Opus 4.7": [m for m in on_map() if released(m) <= OPUS_47],
        "after Opus 4.7": after(OPUS_47),
    }
    counts = {name: {g: count(ms) for g, ms in by_group(models).items()} for name, models in periods.items()}
    shown = [m for m in MODELS if not is_base(m) and not documented(m)]
    return counts, len(shown), sorted(shown, key=lambda m: p_value(m, "Anthropic"))[:20]


def above_earlier(teacher, day=OPUS_5, bases=True):
    """Models released after a day that score higher on a teacher than every model released by that day.

    Returns {group: ([models above], models after)} for China-based and all other labs, the number of earlier models and the
    earlier model with the highest score. ``bases=False`` drops earlier base models.
    """
    earlier = [m for m in MODELS if released(m) <= day and (bases or not is_base(m))]
    top = max(earlier, key=lambda m: score(m, teacher))
    later = after(day)
    groups = {CHINA: [m for m in later if china_based(m)], OTHER: [m for m in later if not china_based(m)]}
    above = {g: ([m for m in models if score(m, teacher) > score(top, teacher)], models) for g, models in groups.items()}
    return above, len(earlier), top


def labs_above_earlier(teacher):
    """[labs with a model above every earlier one, labs] for both groups, and the one-sided Fisher p-value."""
    groups, _, _ = above_earlier(teacher)
    return labs_with([m for _, models in groups.values() for m in models], [m for above, _ in groups.values() for m in above])


def lab_rises(teacher):
    """Change of each lab's mean score from its 2026 releases up to Opus 5 to its later ones.

    Returns {group: (labs that rose, labs)}, the difference of the mean change between the groups, and its one-sided
    p-value over every relabeling of the labs.
    """
    models, change = collections.defaultdict(lambda: ([], [])), {}
    for m in on_map():
        models[MODELS[m]["lab"], china_based(m)][released(m) > OPUS_5].append(score(m, teacher))
    for lab, (before, later) in models.items():
        if before and later:
            change[lab] = np.mean(later) - np.mean(before)
    x, inside = np.array(list(change.values())), np.array([side for _, side in change])
    rose = {name: (int((x[mask] > 0).sum()), int(mask.sum())) for name, mask in ((CHINA, inside), (OTHER, ~inside))}
    gap = x[inside].mean() - x[~inside].mean()
    draws = [x[list(pick)].mean() - np.delete(x, pick).mean() for pick in itertools.combinations(range(len(x)), inside.sum())]
    return rose, gap, np.mean(np.array(draws) >= gap - 1e-12)


def passes_before_opus_48():
    """Models of 2026 released before Opus 4.8 that pass the cutoff on it against all models released by its day."""
    earlier = [m for m in MODELS if released(m) <= OPUS_48]
    test = Test(refs={"Anthropic": earlier}, teachers={"Anthropic": ["Opus 4.8"]})
    return test.like([m for m in on_map() if released(m) <= OPUS_48])


def against_earlier_models():
    """The company test for Anthropic after Opus 4.7, with every model released by its day as the reference set.

    Returns the number of those models and {group: counts}, also under t with 3 degrees of freedom, and how many models are
    above every earlier one.
    """
    refs = {"Anthropic": [m for m in MODELS if released(m) <= OPUS_47]}
    test, heavy = Test(refs=refs), Test(refs=refs, df=3)
    null = test.null("Anthropic")
    top = max(null.statistic(scores(m)) for m in refs["Anthropic"])
    out = {}
    for g, later in LATER.items():
        out[g] = {
            "models": len(later),
            "Claude-like": len(test.like(later)),
            "Claude-like, t with 3 df": len(heavy.like(later)),
            "above all earlier": sum(null.statistic(scores(m)) > top for m in later),
        }
    return len(refs["Anthropic"]), out


def rise(old, new, teacher):
    """How much the score on a teacher changed between two versions of a model line."""
    return score(new, teacher) - score(old, teacher)


def eligible(day, company, gap=30):
    """The teachers of a company released at least ``gap`` days before a day."""
    age = {t: datetime.date.fromisoformat(day) - datetime.date.fromisoformat(TEACHERS[t]["released"]) for t in SELECTED[company]}
    return [t for t in age if age[t].days >= gap]


def release_rule():
    """The test with only the teachers that were released at least 30 days before the model.

    Returns {group: (Claude-like, all)} of the releases after Opus 4.7, then [(model, company, p)] of every reference test left.
    """

    def p(model, company):
        return p_value(model, company, Test(teachers={company: eligible(released(model), company)}))

    named = {g: (sum(p(m, "Anthropic") <= ALPHA for m in models), len(models)) for g, models in LATER.items()}
    return named, [(r, c, p(r, c)) for c in COMPANIES for r in references(c) if eligible(released(r), c)]


def pairs_above(starred_too=False):
    """Share of pairs in which a China-based model released after Opus 4.7 has a higher v_c than a model of another lab."""
    v = {g: [TEST.company(m, "Anthropic")[0] for m in models] for g, models in LATER.items()}
    others = v[OTHER] + (v[STARRED] if starred_too else [])
    return float(np.mean([(a > b) + 0.5 * (a == b) for a in v[CHINA] for b in others]))


show = "{0[0]} of {0[1]}".format


def main():
    print("Claude-like models released after Opus 4.7")
    counts = map_counts()
    print(*(f"  {name:20s}{show(n)}" for name, n in counts.items()), sep="\n")
    hits, models = (sum(counts[g][i] for g in (OTHER, STARRED)) for i in (0, 1))
    print(f"  {'all other labs':20s}{hits} of {models}")
    print("  other labs past the cutoff:", ", ".join(m for g in (OTHER, STARRED) for m in TEST.like(LATER[g])))
    print(f"  with K-EXAONE 2.0 as unstarred: {show(count(m for m in LATER[OTHER] + LATER[STARRED] if not documented(m)))}")
    refs = set(references("Anthropic"))
    print(f"  other labs without reference models: {show(count(m for m in LATER[OTHER] if m not in refs))}")
    unstarred = LATER[CHINA] + LATER[OTHER]
    (a, b), p = lab_counts(unstarred)
    print(f"  labs: {show(a)} and {show(b)}, one-sided Fisher p = {p:.3f}")
    print(f"  p with whole labs relabeled, starred models included: {lab_permutation(after(OPUS_47)):.4f}")
    print(f"  a China-based model has the higher v than one of another lab in {pairs_above():.0%} of pairs", end="")
    print(f" ({pairs_above(True):.0%} with starred models)")

    print("\nModels of 2026")
    for company, like in zip(COMPANIES, ("Claude-like", "GPT-like")):
        parts = (f"{name} {show(n)} (chance {n[1] * ALPHA:.1f})" for name, n in year_counts(company).items())
        print(f"  {like}: {', '.join(parts)}")
    print("  GPT-like:", ", ".join(f"{m} (p = {p_value(m, 'OpenAI'):.3f})" for m in TEST.like(on_map(), "OpenAI")))
    (a, b), p = lab_counts(on_map())
    print(f"  labs with a Claude-like model: {show(a)} and {show(b)}, one-sided Fisher p = {p:.4f}")
    print(f"  p with whole labs relabeled: {lab_permutation(on_map()):.4f}")

    bases, lower, crossed = base_models()
    print(f"\nBase models: {show(bases)} Claude-like; {show(lower)} released versions score lower than their base")
    print(f"  released versions past the cutoff: {', '.join(crossed)}")
    print(f"Models released before Opus 4.5, base models included: {show(count(m for m in MODELS if released(m) < OPUS_45))}")
    print("\nClaude-like by release date (" + "; ".join(GROUPS) + ")")
    periods, n, top = by_period()
    print(*(f"  {name:22s}" + "  ".join(f"{show(x):9s}" for x in row.values()) for name, row in periods.items()), sep="\n")
    print(
        f"  {sum(map(china_based, top))} of the 20 highest of {n} models without the documented ones are from China-based labs;",
        f"earliest release {min(map(released, top))}",
    )

    print("\nChange of the score between two versions of a line")
    for old, new in VERSIONS:
        shown = ("Opus 4.7", "Opus 4.8", "Fable 5", "Opus 5", "GPT-5.6 Sol")
        print(f"  {old} to {new}:", ", ".join(f"{t} {rise(old, new, t):+.3f}" for t in shown))
    early = rise("GLM-5.1-FP8", "GLM-5.2-FP8", "Opus 5") / rise("GLM-5.1-FP8", "GLM-5.3", "Opus 5")
    print(f"  share of the rise on Opus 5 from GLM-5.1 to GLM-5.3 already in GLM-5.2: {early:.0%}")

    for name, day in (("Opus 5", OPUS_5), ("Opus 4.8", OPUS_48)):
        print(f"\nReleased after {name} and above every earlier model (China-based labs, other labs)")
        for company in COMPANIES:
            for t in sorted(SELECTED[company], key=lambda t: TEACHERS[t]["released"], reverse=True):
                groups, earlier, top = above_earlier(t, day)
                line = "  ".join(f"{show((len(above), len(models))):9s}" for above, models in groups.values())
                print(f"  {t:12s}{line}  highest earlier: {top} {score(top, t):+.3f}")
        print(f"  {earlier} earlier models")
    same = all(
        [len(a) for a, _ in above_earlier(t, bases=False)[0].values()] == [len(a) for a, _ in above_earlier(t)[0].values()]
        for t in TEACHERS
    )
    print(f"\nWithout base models among the models up to Opus 5 the counts are {'the same' if same else 'different'}")
    for t in ("Opus 4.8", "Fable 5", "Opus 5"):
        (a, b), p = labs_above_earlier(t)
        print(f"  labs above every earlier model on {t}: {show(a)} and {show(b)}, one-sided Fisher p = {p:.4f}")
    for t in ("Opus 5", "GPT-5.6 Sol"):
        rose, gap, p = lab_rises(t)
        rises = ", ".join(f"{show(n)} {g}" for g, n in rose.items())
        print(f"  change of the lab means on {t}: rose at {rises}; gap {gap:+.3f}, permutation p = {p:.4f}")
    print("  pass on Opus 4.8 although released before it:", ", ".join(passes_before_opus_48()))

    earlier, groups = against_earlier_models()
    print(f"\nCompany test against the {earlier} models released by Opus 4.7")
    print(*(f"  {name}: {n}" for name, n in groups.items()), sep="\n")
    named, tests = release_rule()
    print(
        "\nOnly teachers released 30 days before the model:",
        ", ".join(f"{g} {show(n)}" for g, n in named.items()) + ";",
        f"{len(tests)} reference tests left, {sum(c == 'Anthropic' for _, c, _ in tests)} for Anthropic,",
        f"false positives {[(m, c) for m, c, p in tests if p <= ALPHA]}",
    )


if __name__ == "__main__":
    main()

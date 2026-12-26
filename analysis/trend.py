"""The weaker results of the appendix: does closeness to Claude rise faster at the reported companies?

    python -m analysis.trend

Closeness to Claude is a model's score for Claude in standard deviations of the first 9 reference models. ``K`` is the number of
Claude teachers released before the model, and ``d`` is the extra rise in closeness per teacher at one group of companies over
all others. Errors are clustered by company (CR2 with Satterthwaite degrees of freedom). ``data/trend/`` holds the stored
closeness of every model; which public models are Claude-like comes from their scores (``analysis.public_models``). The other
versions of the comparison follow (``analysis.trend_versions``).
"""

import itertools
import math
import random
from datetime import date

import numpy as np
from scipy import stats

from analysis import public_models as public_map
from toolmarks.significance import ALPHA
from toolmarks.stored import TEACHERS, table

NAMED = frozenset({"Alibaba", "DeepSeek", "MiniMax", "Moonshot", "Xiaomi", "Zhipu"})  # the companies of Anthropic's report
REPORTED = NAMED | {"StepFun"}  # StepFun is named only by the advisory
CLAUDE_DATES = sorted({row["released"] for row in TEACHERS.values() if row["company"] == "Anthropic"})
FROZEN = "2026-11-27"  # models released after this day are new to the frozen test
LABEL_SEED, LABEL_DRAWS = 20261211, 200_000  # random sets of companies labelled Chinese
RELABEL_SEED, RELABEL_DRAWS = 20261219, 20_000  # random sets of companies labelled reported


def reads():
    """The models with a stored closeness to Claude, with ``K``.

    ``size_b`` and ``weights_b`` are total parameters in billions, empty if unknown: the first takes the size in the model
    name before the size of the weights file, the second the other way round. ``starred`` models are left out of some
    comparisons, ``first_set`` marks the 39 models of the first time-trend fits, and the two ``bits`` columns are bits per
    character toward the Claude and the GPT teachers.
    """
    rows = table("trend/reads.csv")
    for r in rows:
        r["K"] = sum(day < r["released"] for day in CLAUDE_DATES)
        r["closeness"] = float(r["closeness"])
        r["starred"], r["first_set"] = r["starred"] == "1", r["first_set"] == "1"
    return rows


def public_models():
    """The public models, without base models and documented ones, with their p-value in the test for Anthropic."""
    rows = []
    for model, row in public_map.MODELS.items():
        if public_map.is_base(model) or public_map.documented(model):
            continue
        p = public_map.p_value(model, "Anthropic")
        rows.append(
            {
                "model": model,
                "company": row["lab"],
                "released": row["released"],
                "chinese": public_map.chinese(model),
                "p": p,
                "claude_like": int(p <= ALPHA),
            }
        )
    return rows


def column(rows, key):
    return np.array([r[key] for r in rows], float)


def company_index(rows):
    """(sorted company names, index of each row's company)."""
    names = sorted({r["company"] for r in rows})
    return names, np.array([names.index(r["company"]) for r in rows])


def group_fit(x, y, company, groups):
    """Least squares of y = a + b x + c g + d x g, one fit for each row g of ``groups`` (fits, models).

    Returns {"d", "se" (CR2), "se_cr1", "df" (Satterthwaite)}, one array each, NaN where the design is singular. A cluster
    whose block of I - H is singular gets the pseudo-inverse square root.
    """
    g = np.atleast_2d(groups).astype(float)
    X = np.stack(np.broadcast_arrays(1.0, x, g, x * g), axis=-1)
    ok = np.linalg.matrix_rank(X) == 4
    X = X[ok]
    Xt = X.transpose(0, 2, 1)
    M = np.linalg.inv(Xt @ X)
    beta = M @ (Xt @ y)[..., None]
    e = y - (X @ beta)[..., 0]
    residual_maker = np.eye(len(y)) - X @ M @ Xt
    h = M[:, :, 3]
    n, G = len(y), company.max() + 1
    cr1 = cr2 = 0
    U = []
    for c in range(G):
        i = np.flatnonzero(company == c)
        w, Q = np.linalg.eigh(residual_maker[:, i[:, None], i])
        inverse_root = np.where(w > 1e-10, np.clip(w, 1e-10, None) ** -0.5, 0.0)
        a = (Q * inverse_root[:, None, :]) @ Q.transpose(0, 2, 1) @ (X[:, i] @ h[..., None])
        cr2 += (a[..., 0] * e[:, i]).sum(axis=1) ** 2
        cr1 += np.einsum("ski,sk,si->s", X[:, i], e[:, i], h) ** 2
        U.append((residual_maker[:, :, i] @ a)[..., 0])
    U = np.stack(U, axis=1)
    C = U @ U.transpose(0, 2, 1)
    values = {
        "d": beta[:, 3, 0],
        "se": np.sqrt(cr2),
        "se_cr1": np.sqrt(cr1 * G / (G - 1) * (n - 1) / (n - 4)),
        "df": np.trace(C, axis1=1, axis2=2) ** 2 / (C**2).sum(axis=(1, 2)),
    }
    out = {name: np.full(len(g), np.nan) for name in values}
    for name, value in values.items():
        out[name][ok] = value
    return out


def pooled_fit(rows, group, y="closeness", x="K"):
    """The extra rise ``d`` at the companies of ``group``: {"d", "se", "df", "p" (two-sided)}."""
    _, company = company_index(rows)
    values = column(rows, x) if isinstance(x, str) else x
    f = group_fit(values, column(rows, y), company, [r["company"] in group for r in rows])
    d, se, df = (float(f[k][0]) for k in ("d", "se", "df"))
    return {"d": d, "se": se, "df": df, "p": float(2 * stats.t.sf(abs(d) / se, df))}


def company_sets(n, k):
    """Every set of k of n companies, one per row."""
    flat = itertools.chain.from_iterable(itertools.combinations(range(n), k))
    return np.fromiter(flat, np.int16, math.comb(n, k) * k).reshape(-1, k)


def slope_gaps(x, y, company, sets):
    """``d`` of each set of company indices against all other models, from per-company sums. NaN where a side has one x."""
    per_company = np.array([np.bincount(company, weights=v) for v in (np.ones_like(x), x, x * x, y, x * y)]).T
    inside = per_company[sets].sum(axis=1)

    def slope(sums):
        n, sx, sxx, sy, sxy = sums.T
        den = n * sxx - sx * sx
        return np.where(den > 1e-9, (n * sxy - sx * sy) / np.where(den > 1e-9, den, 1.0), np.nan)

    return slope(inside) - slope(per_company.sum(axis=0) - inside)


def reaching(values, real):
    """(values at or above ``real``, values that exist)."""
    values = values[~np.isnan(values)]
    return int((values >= real - 1e-12 * max(1.0, abs(real))).sum()), len(values)


def random_groups(rows):
    """(sets that reach, sets): each set of 7 of the companies that nobody reported against the other such companies."""
    real = pooled_fit(rows, REPORTED)["d"]
    others = [r for r in rows if r["company"] not in REPORTED]
    names, company = company_index(others)
    k = len({r["company"] for r in rows} & REPORTED)
    gaps = slope_gaps(column(others, "K"), column(others, "closeness"), company, company_sets(len(names), k))
    return reaching(gaps, real)


def random_chinese_labels(rows, chinese, draws=LABEL_DRAWS):
    """(sets that reach, sets): the label "Chinese" on ``draws`` distinct random sets of as many companies."""
    names, company = company_index(rows)
    k = len(chinese & set(names))
    rng = np.random.default_rng(LABEL_SEED)
    sets = {}  # keeps the order of the draws
    while len(sets) < draws:
        sets[tuple(sorted(rng.choice(len(names), size=k, replace=False).tolist()))] = None
    gaps = slope_gaps(column(rows, "K"), column(rows, "closeness"), company, np.array(list(sets)))
    return reaching(gaps, pooled_fit(rows, chinese)["d"])


def company_comparison(rows):
    """Claude-like models and companies, reported against others, with their one-sided p-values.

    The permutation gives the label "reported" to random sets of 7 companies; its statistic is the difference in the share of
    Claude-like models.
    """
    models = {}
    for r in rows:
        models.setdefault(r["company"], []).append(r["claude_like"])
    names = sorted(models)
    reported = [c for c in names if c in REPORTED]

    def counts(companies):
        flags = [flag for c in companies for flag in models[c]]
        return sum(flags), len(flags)

    total, n = counts(names)

    def gap(companies):
        k, size = counts(companies)
        return k / size - (total - k) / (n - size)

    observed = gap(reported)
    rng = random.Random(RELABEL_SEED)
    at_least = sum(gap(rng.sample(names, len(reported))) >= observed - 1e-12 for _ in range(RELABEL_DRAWS))
    others = [c for c in names if c not in REPORTED]
    (a, na), (b, nb) = counts(reported), counts(others)
    return {
        "models": (a, na, b, nb),
        "companies": tuple(x for side in (reported, others) for x in (sum(any(models[c]) for c in side), len(side))),
        "p_models": fisher(a, na, b, nb),
        "p_companies": (at_least + 1) / (RELABEL_DRAWS + 1),
    }


def fisher(a, na, b, nb):
    """One-sided Fisher test that a of na is a larger share than b of nb."""
    return float(stats.fisher_exact([[a, na - a], [b, nb - b]], alternative="greater").pvalue)


def claude_minus_openai(rows):
    """{number of models: fit of (bits toward Claude) - (bits toward GPT) on K} for the first set of models and for all."""
    with_bits = [dict(r, contrast=float(r["claude_bits"]) - float(r["openai_bits"])) for r in rows if r["claude_bits"]]
    sets = ([r for r in with_bits if r["first_set"]], with_bits)
    return {len(s): pooled_fit(s, REPORTED, y="contrast") for s in sets}


def years(rows):
    return np.array([(date.fromisoformat(r["released"]) - date(2026, 1, 1)).days / 365.25 for r in rows])


def reported_sets(rows):
    """(groups, real group) for every choice of as many companies as are reported, over the models of ``rows``."""
    names, company = company_index(rows)
    k = len(set(names) & REPORTED)
    sets = company_sets(len(names), k)
    member = np.zeros((len(sets), len(names)), bool)
    np.put_along_axis(member, sets.astype(int), True, axis=1)
    return member[:, company], np.array([r["company"] in REPORTED for r in rows])


def largest_t(rows, groups):
    """For each group, the largest t of ``d`` over four fits: release date or K, CR1 or CR2 errors. Singular sets give inf."""
    _, company = company_index(rows)
    t = []
    for x in (years(rows), column(rows, "K")):
        f = group_fit(x, column(rows, "closeness"), company, groups)
        t += [f["d"] / f["se_cr1"], f["d"] / f["se"]]
    best = np.max(t, axis=0)
    return np.where(np.isfinite(best), best, np.inf)


def family_wise(rows):
    """The family-wise test on the first set of models.

    "all": every choice of reported companies, fitted on all models (the real choice is one of them). "registered": choices
    among the unreported companies only, fitted without the reported models, against the same real statistic.
    """
    first = [r for r in rows if r["first_set"]]
    groups, real_group = reported_sets(first)
    real = float(largest_t(first, real_group)[0])
    reach, n = reaching(largest_t(first, groups), real)
    others = [r for r in first if r["company"] not in REPORTED]
    names, company = company_index(others)
    sets = company_sets(len(names), len({r["company"] for r in first} & REPORTED))
    placebo = np.array([np.isin(company, s) for s in sets])
    placebo_reach, placebo_n = reaching(largest_t(others, placebo), real)
    return {"all": (reach, n, reach / n), "registered": (placebo_reach, placebo_n, (1 + placebo_reach) / (1 + placebo_n))}


def weaker_results():
    rows, public = reads(), public_models()
    print("Weaker results")
    f = pooled_fit(rows, REPORTED)
    reach, n = random_groups(rows)
    print(
        f"Trend with the number of earlier Claude teachers, {len(rows)} models: d {f['d']:.3f} (se {f['se']:.3f},"
        f" df {f['df']:.2f}), p {f['p']:.3f} two-sided; {(1 + reach) / (1 + n):.3f} in random groups, (1+{reach:,})/(1+{n:,})"
    )
    c = company_comparison(public)
    a, na, b, nb = c["models"]
    ca, ma, cb, mb = c["companies"]
    print(
        f"Seven reported companies against other labs: models {a} of {na} against {b} of {nb}; companies {ca} of {ma} against"
        f" {cb} of {mb}; p {c['p_models']:.2g} on models (Fisher), {c['p_companies']:.2g} with company labels permuted"
    )
    fits = claude_minus_openai(rows)
    print("Claude minus OpenAI contrast, two-sided p:", " and ".join(f"{x['p']:.4f} (n {size})" for size, x in fits.items()))
    w = family_wise(rows)
    reach, n, p = w["all"]
    print(f"Family-wise test of four time-trend fits: {reach:,} of {n:,} sets reach the real maximum, p {p:.4f}")
    reach, n, p = w["registered"]
    print(f"  registered variant, placebo fits on unreported companies only: (1+{reach})/(1+{n:,}) = {p:.3f}")
    moonshot = [r["claude_like"] for r in public if r["company"] == "Moonshot"]
    print(f"Models of Moonshot that are Claude-like: {sum(moonshot)} of {len(moonshot)}")
    new = [r for r in public if r["released"] > FROZEN]
    a, b = ([r["claude_like"] for r in new if (r["company"] in REPORTED) == side] for side in (True, False))
    print(
        f"Models released after {FROZEN} that are Claude-like, reported against others (not the frozen test):"
        f" {sum(a)} of {len(a)} against {sum(b)} of {len(b)}, p {fisher(sum(a), len(a), sum(b), len(b)):.2f} (Fisher)"
    )


def main():
    from analysis import trend_versions

    weaker_results()
    print()
    trend_versions.main()


if __name__ == "__main__":
    main()

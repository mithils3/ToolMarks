"""The weaker results of the appendix: does closeness to Claude rise faster at the reported companies?

    python -m analysis.trend

Closeness to Claude is a model's company statistic for Anthropic in standard deviations of the 19 reference models. ``K`` is
the number of Claude teachers released before the model, and ``d`` is the extra rise in closeness per teacher at one group of
companies over all others. Errors are clustered by company (CR2 with Satterthwaite degrees of freedom). ``data/trend/`` lists
the models, and their scores come from the stored losses. The other versions of the comparison follow
(``analysis.trend_versions``).
"""

import itertools
import math

import numpy as np
from scipy import stats

from analysis import public_models as public_map
from analysis.public_models import fisher
from toolmarks.stored import COMPANIES, SELECTED, TEACHERS, log_ratios, references, table

NAMED = frozenset({"Alibaba", "DeepSeek", "MiniMax", "Moonshot", "Xiaomi", "Zhipu"})  # the companies of Anthropic's report
REPORTED = NAMED | {"StepFun"}  # StepFun is named only by the advisory
CLAUDE_DATES = sorted({row["released"] for row in TEACHERS.values() if row["company"] == "Anthropic"})
LAST_DAY = "2026-11-27"  # models released after this day are compared on their own


def closeness(model):
    """(v - mean) / sd over the reference models for Anthropic, without the model itself if it is one of them."""
    null = public_map.TEST.null("Anthropic", model).null
    return (public_map.TEST.company(model, "Anthropic")[0] - null.mean) / null.sd


def reads():
    """The models of the trend comparisons with their closeness to Claude and ``K``.

    ``size_b`` and ``weights_b`` are total parameters in billions, empty if unknown: the first takes the size in the model
    name before the size of the weights file, the second the other way round. ``starred`` models are left out of some
    comparisons. ``first_set`` marks the 39 models and ``contrast_set`` the 57 models of the comparison with OpenAI.
    """
    rows = table("trend/reads.csv")
    for r in rows:
        r["K"] = sum(day < r["released"] for day in CLAUDE_DATES)
        r["closeness"] = closeness(r["model"])
        for flag in ("starred", "first_set", "contrast_set"):
            r[flag] = r[flag] == "1"
    return rows


def public_models():
    """The public models, without base models and documented ones, with their closeness to Claude."""
    rows = []
    for model, row in public_map.MODELS.items():
        if public_map.is_base(model) or public_map.documented(model):
            continue
        rows.append(
            {
                "model": model,
                "company": row["lab"],
                "released": row["released"],
                "china_based": public_map.china_based(model),
                "closeness": closeness(model),
                "claude_like": int(public_map.TEST.passes(model, "Anthropic")),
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

    Returns {"d", "se" (CR2), "df" (Satterthwaite)}, one array each, NaN where the design is singular. A cluster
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
    cr2 = 0
    U = []
    for c in range(company.max() + 1):
        i = np.flatnonzero(company == c)
        w, Q = np.linalg.eigh(residual_maker[:, i[:, None], i])
        inverse_root = np.where(w > 1e-10, np.clip(w, 1e-10, None) ** -0.5, 0.0)
        a = (Q * inverse_root[:, None, :]) @ Q.transpose(0, 2, 1) @ (X[:, i] @ h[..., None])
        cr2 += (a[..., 0] * e[:, i]).sum(axis=1) ** 2
        U.append((residual_maker[:, :, i] @ a)[..., 0])
    U = np.stack(U, axis=1)
    C = U @ U.transpose(0, 2, 1)
    values = {
        "d": beta[:, 3, 0],
        "se": np.sqrt(cr2),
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


def company_comparison(rows):
    """Claude-like models and companies, reported against others, with their one-sided p-values.

    The permutation gives the label "reported" to every set of as many companies; its statistic is the difference in the share
    of Claude-like models.
    """
    names, company = company_index(rows)
    like = np.bincount(company, weights=column(rows, "claude_like"))
    models = np.bincount(company).astype(float)
    reported = np.array([c in REPORTED for c in names])

    def gap(k, n):
        return k / n - (like.sum() - k) / (models.sum() - n)

    sets = company_sets(len(names), int(reported.sum()))
    gaps = gap(like[sets].sum(axis=1), models[sets].sum(axis=1))
    reach, n = reaching(gaps, gap(like[reported].sum(), models[reported].sum()))
    a, na, b, nb = (int(x[side].sum()) for side in (reported, ~reported) for x in (like, models))
    return {
        "models": (a, na, b, nb),
        "companies": tuple(int(x) for side in (reported, ~reported) for x in ((like[side] > 0).sum(), side.sum())),
        "p_models": fisher((a, na), (b, nb)),
        "p_companies": reach / n,
    }


def mean_ratio(model, company):
    """The mean of r_T over the teachers of a company, minus the same mean over its reference models."""

    def mean(m):
        return float(np.mean([log_ratios(m)[t] for t in SELECTED[company]]))

    return mean(model) - float(np.mean([mean(r) for r in references(company)]))


def contrast_fits(rows):
    """{number of models: {"claude", "gpt", "difference": fit on K}} for the 39 and the 57 models, in r_T."""
    out = {}
    for flag in ("first_set", "contrast_set"):
        chosen = [
            dict(r, **dict(zip(("claude", "gpt"), (mean_ratio(r["model"], c) for c in COMPANIES)))) for r in rows if r[flag]
        ]
        chosen = [dict(r, difference=r["claude"] - r["gpt"]) for r in chosen]
        out[len(chosen)] = {y: pooled_fit(chosen, REPORTED, y=y) for y in ("claude", "gpt", "difference")}
    return out


def weaker_results():
    rows, public = reads(), public_models()
    print("Weaker results")
    f = pooled_fit(rows, REPORTED)
    reach, n = random_groups(rows)
    print(
        f"Trend with the number of earlier Claude teachers, {len(rows)} models: d {f['d']:.3f} (se {f['se']:.3f},"
        f" df {f['df']:.2f}), p {f['p']:.3f} two-sided; {(1 + reach) / (1 + n):.4f} in random groups, (1+{reach:,})/(1+{n:,})"
    )
    c = company_comparison(public)
    a, na, b, nb = c["models"]
    ca, ma, cb, mb = c["companies"]
    print(
        f"Seven reported companies against other labs: models {a} of {na} against {b} of {nb}; companies {ca} of {ma} against"
        f" {cb} of {mb}; p {c['p_models']:.2g} on models (Fisher), {c['p_companies']:.3f} with company labels permuted"
    )
    fits = contrast_fits(rows)
    print(
        "Claude minus OpenAI contrast in r_T, two-sided p:",
        " and ".join(f"{x['difference']['p']:.2f} (n {n})" for n, x in fits.items()),
    )
    moonshot = [r["claude_like"] for r in public if r["company"] == "Moonshot"]
    print(f"Models of Moonshot that are Claude-like: {sum(moonshot)} of {len(moonshot)}")
    new = [r for r in public if r["released"] > LAST_DAY]
    a, b = ([r["claude_like"] for r in new if (r["company"] in REPORTED) == side] for side in (True, False))
    print(
        f"Models released after {LAST_DAY} that are Claude-like, reported against others:"
        f" {sum(a)} of {len(a)} against {sum(b)} of {len(b)}, p {fisher((sum(a), len(a)), (sum(b), len(b))):.2f} (Fisher)"
    )


def main():
    from analysis import trend_versions

    weaker_results()
    print()
    trend_versions.main()


if __name__ == "__main__":
    main()

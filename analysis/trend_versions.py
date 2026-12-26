"""The 15 versions of the trend comparison, all chosen after seeing the scores.

    python -m analysis.trend_versions

"Named" are the companies of Anthropic's report. A company's rise is the least-squares slope of closeness to Claude over its
models and needs models in two release periods (two values of ``K``). Gaps in rise are pooled fits over models with errors
clustered by company (``analysis.trend``). The medians and the company groups leave out starred models, and the comparisons of
named against other companies also leave out StepFun.
"""

from datetime import date

import numpy as np
from scipy import stats

from analysis.public_models import TEST, eligible
from analysis.trend import CLAUDE_DATES, NAMED, REPORTED, column, contrast_fits, pooled_fit, public_models, reads
from toolmarks.stored import scores, table

PERIODS = ["before Opus 4.5", "Opus 4.5", "Opus 4.6", "Opus 4.7", "Opus 4.8", "Fable 5", "Opus 5"]  # newest teacher, by K
SPLIT = "2026-02-23"  # the day of Anthropic's first post on distillation
COUNTRIES = {
    "China": {"China"},
    "United States": {"United States"},
    "South Korea": {"South Korea"},
    "Europe": {"France", "Switzerland", "European Union (consortium)"},
    "India": {"India"},
}
SIZE_BANDS = {"under 10B": (0, 10), "10B to 100B": (10, 100), "over 100B": (100, float("inf"))}
LAG_BANDS = {"under 30 days": (0, 30), "30 to 90 days": (30, 90), "over 90 days": (90, float("inf"))}


def months(rows):
    return np.array([(date.fromisoformat(r["released"]) - date(2025, 1, 1)).days / 30.4375 for r in rows])


def lag_days(released):
    """Days since the newest Claude teacher released before ``released``."""
    newest = max(day for day in CLAUDE_DATES if day < released)
    return (date.fromisoformat(released) - date.fromisoformat(newest)).days


def split(rows):
    """(models of named companies, other models)."""
    return [r for r in rows if r["company"] in NAMED], [r for r in rows if r["company"] not in NAMED]


def labs(rows):
    """How many named and other companies ``rows`` hold, as text."""
    named, other = (len({r["company"] for r in side}) for side in split(rows))
    return f"{named} named and {other} other companies"


def median(values):
    return float(np.median(values)) if len(values) else float("nan")


def bands(rows, key, edges):
    """{band: ((median, models) of named companies, (median, models) of others)}."""
    out = {}
    for name, (low, high) in edges.items():
        sides = split([r for r in rows if low <= r[key] < high])
        out[name] = tuple((median(column(side, "closeness")), len(side)) for side in sides)
    return out


def rises(rows, x=None, top=False):
    """{company: slope of closeness} on K, on ``x`` if given. ``top`` keeps the closest model of each release period."""
    x = column(rows, "K") if x is None else x
    out = {}
    for company in sorted({r["company"] for r in rows}):
        i = [j for j, r in enumerate(rows) if r["company"] == company]
        if len({rows[j]["K"] for j in i}) < 2:
            continue
        if top:
            i = [max((j for j in i if rows[j]["K"] == k), key=lambda j: rows[j]["closeness"]) for k in {rows[j]["K"] for j in i}]
        out[company] = float(np.polyfit(x[i], [rows[j]["closeness"] for j in i], 1)[0])
    return out


def median_rise(slopes, group):
    """(median, companies) inside and outside ``group``."""
    sides = ([v for c, v in slopes.items() if c in group], [v for c, v in slopes.items() if c not in group])
    return tuple((median(side), len(side)) for side in sides)


def closest(public):
    """The 20 public models closest to Claude."""
    ranked = sorted(public, key=lambda r: -r["closeness"])
    china = [r for r in public if r["china_based"]]
    top = sum(r["china_based"] for r in ranked[:20])
    return {
        "top": (top, 20 - top),
        "not_claude_like": (sum(not r["claude_like"] for r in china), len(china)),
        "others": [(i, r["model"]) for i, r in enumerate(ranked[:20], 1) if not r["china_based"]],
    }


def by_period(rows):
    """[(median, models) of named companies, of others] by the newest Claude teacher at release."""
    out = {}
    for k, name in enumerate(PERIODS):
        out[name] = tuple((median(column(side, "closeness")), len(side)) for side in split([r for r in rows if r["K"] == k]))
    return out


def closest_teacher(model, released):
    """The Claude teacher with the highest z_T among those released at least 30 days before the model."""
    z = TEST.null("Anthropic", model).z_scores(scores(model))
    return max(eligible(released, "Anthropic"), key=z.get)


def by_teacher(rows):
    """{teacher: models closest to it} for the 19 models of ``data/trend/closest_teacher.csv``, and their companies."""
    released = {r["model"]: r["released"] for r in rows}
    chosen = table("trend/closest_teacher.csv")
    names = [closest_teacher(r["model"], released[r["model"]]) for r in chosen]
    return {t: names.count(t) for t in sorted(set(names), key=names.count, reverse=True)}, sorted({r["company"] for r in chosen})


def before_and_after(rows):
    """{side: ((models, slope per month) before the split, (models, slope) after)}."""
    out = {}
    for name, side in zip(("named", "other"), split(rows)):
        parts = [[r for r in side if (r["released"] < SPLIT) == early] for early in (True, False)]
        out[name] = tuple((len(p), float(np.polyfit(months(p), column(p, "closeness"), 1)[0])) for p in parts)
    early = [r["company"] for r in split(rows)[0] if r["released"] < SPLIT]
    out["one_earlier"] = sum(early.count(c) == 1 for c in NAMED)
    return out


def big_companies(rows):
    """The companies with a model of more than 100 billion total parameters."""
    return {r["company"] for r in rows if r["weights_b"] and float(r["weights_b"]) > 100}


def by_country(rows):
    """{country group: (median rise, companies with one, fit against all others or None if one company)}."""
    country = {r["company"]: r["country"] for r in table("trend/companies.csv")}
    slopes = rises(rows)
    out = {}
    for name, members in COUNTRIES.items():
        group = {r["company"] for r in rows if country[r["company"]] in members}
        rise = [v for c, v in slopes.items() if c in group]
        out[name] = (median(rise), len(rise), pooled_fit(rows, group) if len(group) > 1 else None)
    return out


def four_choices(rows):
    """[(name, fit, models, other companies)] under four choices of models."""
    base = [r for r in rows if not r["model"].endswith(("-Base", "-base"))]
    plain = [r for r in base if not r["starred"]]
    no_stepfun = [r for r in plain if r["company"] != "StepFun"]
    choices = (
        ("all", rows, REPORTED),
        ("without base models", base, REPORTED),
        ("without starred models", plain, REPORTED),
        ("also without StepFun", no_stepfun, NAMED),
    )
    out = []
    for name, chosen, group in choices:
        f = pooled_fit(chosen, group)
        half = stats.t.ppf(0.975, f["df"]) * f["se"]
        f["interval"] = (f["d"] - half, f["d"] + half)
        out.append((name, f, len(chosen), len({r["company"] for r in chosen} - group)))
    return out


def plus(values, digits=2):
    return ", ".join(f"{v:+.{digits}f}" for v in values)


def gap_text(f):
    return f"{f['d']:+.2f} ({f['p']:#.2g})"


def medians_of_bands(out):
    return f"named {plus([a[0] for a, _ in out.values()], 1)}; others {plus([b[0] for _, b in out.values()], 1)}"


def print_closeness(rows, public, every):
    """The closeness comparisons. ``rows`` leave out starred models and StepFun; ``every`` is all models."""
    print("Closeness to Claude, in standard deviations of the 19 reference models")
    c = closest(public)
    top, rest = c["top"]
    not_like, china = c["not_claude_like"]
    others = ", ".join(f"number {i} is {m}" for i, m in c["others"])
    print(
        f" 1 20 models closest to Claude: China-based {top}, other {rest} ({others}); {not_like} of {china} China-based models"
        " are not Claude-like"
    )
    p = by_period(rows)
    named, other = ([side[i][0] for side in p.values()] for i in (0, 1))
    falls = sum(b < a for a, b in zip(named, named[1:]))
    print(
        f" 2 by newest Claude at release, first to last period: named {named[0]:+.1f} to {named[-1]:+.1f}, others"
        f" {other[0]:+.1f} to {other[-1]:+.1f}; named median falls in {falls} of {len(named) - 1} steps; Opus 4.8 period has"
        f" {p['Opus 4.8'][0][1]} and {p['Opus 4.8'][1][1]} models; {labs(rows)}"
    )
    sized = [dict(r, size=float(r["size_b"])) for r in rows if r["size_b"]]
    s = bands(sized, "size", SIZE_BANDS)
    print(
        f" 3 by size (under 10B, 10B to 100B, over 100B): {medians_of_bands(s)}; {len(rows) - len(sized)} of {len(rows)}"
        f" unknown; {s['over 100B'][1][1]} models of others over 100B; {labs(sized)}"
    )
    lagged = [dict(r, lag=lag_days(r["released"])) for r in rows if r["K"]]
    s = bands(lagged, "lag", LAG_BANDS)
    print(
        f" 4 by days since a Claude release (under 30, 30 to 90, over 90): {medians_of_bands(s)};"
        f" {len(rows) - len(lagged)} of {len(rows)} before Opus 4.5; {s['over 90 days'][0][1]} named over 90 days;"
        f" {labs(lagged)}"
    )
    counts, companies = by_teacher(every)
    print(
        f" 5 closest teacher released at least 30 days before the model: {', '.join(f'{t} for {n}' for t, n in counts.items())}"
        f" of {sum(counts.values())} models, {len(set(companies) & NAMED)} named companies and StepFun"
    )


def rise_line(number, name, slopes, gap=""):
    (a, na), (b, nb) = median_rise(slopes, NAMED)
    falls = ", ".join(f"{c} {v:+.2f}" for c, v in slopes.items() if c in NAMED and v < 0)
    best = max(v for c, v in slopes.items() if c in NAMED)
    above = ", ".join(f"{c} {v:+.2f}" for c, v in slopes.items() if c not in NAMED and v > best)
    print(
        f"{number:2} {name}: named {a:+.2f}, others {b:+.2f} ({na} and {nb} companies){gap}; named that fall: {falls};"
        f" others above every named: {above or 'none'}"
    )


def print_rises(rows):
    """The rise per company. ``rows`` leave out starred models and StepFun."""
    print("Rise in closeness per Claude release, median company")
    rise_line(6, "all models", rises(rows), f"; gap {gap_text(pooled_fit(rows, NAMED))}")
    rise_line(7, "top model of each period", rises(rows, top=True))
    slopes = rises(rows, x=months(rows))
    rise_line(8, "per calendar month", slopes)
    others = {c: v for c, v in slopes.items() if c not in NAMED}
    best = max(others, key=others.get)
    print(f"   {best} {others[best]:+.2f} rises more than {sum(slopes[c] < others[best] for c in NAMED)} named companies")


def group_line(number, name, rows, group):
    (a, na), (b, nb) = median_rise(rises(rows), group)
    f = pooled_fit(rows, group)
    print(f"{number:2} {name}: {a:+.2f}, others {b:+.2f} ({na} and {nb} companies); gap {gap_text(f)}, df {f['df']:.1f}")


def print_groups(plain):
    """The groups of companies. ``plain`` leaves out starred models."""
    country = {r["company"]: r["country"] for r in table("trend/companies.csv")}
    group_line(9, "China-based companies", plain, {c for c, name in country.items() if name == "China"})
    group_line(10, "companies of any public report", plain, REPORTED)
    big = big_companies(plain)
    group_line(11, "reported, among companies with a model over 100B", [r for r in plain if r["company"] in big], REPORTED)
    c = by_country(plain)
    parts = [
        f"{k} {m:+.2f} (companies: {n_labs})" + (f", gap {gap_text(f)}" if f else ", no fit") for k, (m, n_labs, f) in c.items()
    ]
    print("12 by country:", "; ".join(parts))
    rows = [r for r in plain if r["company"] != "StepFun"]
    s = before_and_after(rows)
    named, other = ([part[1] for part in s[k]] for k in ("named", "other"))
    print(
        f"13 all models pooled, per month, before and after {SPLIT}: named {plus(named)} ({named[1] / named[0]:.1f} times),"
        f" others {plus(other)} ({other[1] / other[0]:.1f} times); {s['one_earlier']} of {len(NAMED)} named companies have one"
        f" earlier model; {labs(rows)}"
    )


def print_pooled(every):
    """The pooled gap under other choices of models, and the rise toward Claude against that toward GPT."""
    print("Pooled gap in the rise per Claude release, all models")
    for name, f, n, others in four_choices(every):
        low, high = f["interval"]
        print(f"14 {name}: {gap_text(f)}, 95% interval [{low:+.2f}, {high:+.2f}]; {n} models, {others} other companies")
    first = {r["company"] for r in every if r["first_set"]}
    n, fits = next(iter(contrast_fits(every).items()))
    print(
        f"15 in r_T, {n} models: "
        + ", ".join(f"{k} {f['d']:+.3f} ({f['p']:#.2g})" for k, f in fits.items())
        + f"; {len(first & REPORTED)} reported and {len(first - REPORTED)} other companies"
    )


def main():
    every = reads()
    plain = [r for r in every if not r["starred"]]
    rows = [r for r in plain if r["company"] != "StepFun"]
    print("Other versions of the trend comparison")
    print_closeness(rows, public_models(), every)
    print_rises(rows)
    print_groups(plain)
    print_pooled(every)


if __name__ == "__main__":
    main()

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

from analysis.trend import (
    CLAUDE_DATES,
    NAMED,
    REPORTED,
    column,
    company_index,
    group_fit,
    pooled_fit,
    public_models,
    random_chinese_labels,
    reaching,
    reads,
    reported_sets,
    years,
)
from toolmarks.stored import table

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


def date_permutation(rows):
    """Two-sided p of the gap on release date when the reported label goes to every set of as many companies."""
    first = [r for r in rows if r["first_set"]]
    groups, real = reported_sets(first)
    _, company = company_index(first)
    x, y = years(first), column(first, "closeness")
    gap = abs(group_fit(x, y, company, real)["d"][0])
    reach, n = reaching(np.abs(group_fit(x, y, company, groups)["d"]), gap)
    return reach / n


def closest(public):
    """The 20 public models closest to Claude (smallest p-value in the test for Anthropic)."""
    ranked = sorted(public, key=lambda r: r["p"])
    chinese = [r for r in public if r["chinese"]]
    top = sum(r["chinese"] for r in ranked[:20])
    return {
        "top": (top, 20 - top),
        "chinese_not_claude_like": (sum(not r["claude_like"] for r in chinese), len(chinese)),
        "next": ranked[20],
    }


def by_period(rows):
    """[(median, models) of named companies, of others] by the newest Claude teacher at release."""
    out = {}
    for k, name in enumerate(PERIODS):
        out[name] = tuple((median(column(side, "closeness")), len(side)) for side in split([r for r in rows if r["K"] == k]))
    return out


def by_teacher():
    """From the stored closest teacher of each model of a named company: models with a teacher released before them
    that they are closest to, and models that are closest only to a later teacher."""
    rows = table("trend/closest_teacher.csv")
    before = [r for r in rows if r["before"]]
    return {
        "before": {t: sum(r["before"] == t for r in before) for t in sorted({r["before"] for r in before})},
        "companies": len({r["company"] for r in before}),
        "only_later": sum(not r["before"] for r in rows),
    }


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


def bits_fits(rows):
    """The gap in bits per release toward Claude, toward GPT, and their difference, on the first set of models."""
    first = [dict(r, claude=float(r["claude_bits"]), gpt=float(r["openai_bits"])) for r in rows if r["first_set"]]
    for r in first:
        r["difference"] = r["claude"] - r["gpt"]
    companies = [len({r["company"] for r in first if (r["company"] in REPORTED) == side}) for side in (True, False)]
    return {y: pooled_fit(first, REPORTED, y=y) for y in ("claude", "gpt", "difference")}, companies


def plus(values, digits=2):
    return ", ".join(f"{v:+.{digits}f}" for v in values)


def gap_text(f):
    return f"{f['d']:+.2f} ({f['p']:#.2g})"


def medians_of_bands(out):
    return f"named {plus([a[0] for a, _ in out.values()], 1)}; others {plus([b[0] for _, b in out.values()], 1)}"


def print_closeness(rows, public):
    """The closeness comparisons. ``rows`` leave out starred models and StepFun."""
    print("Closeness to Claude, in standard deviations of the first 9 reference models")
    c = closest(public)
    top, rest = c["top"]
    not_like, chinese = c["chinese_not_claude_like"]
    kind = "Chinese" if c["next"]["chinese"] else "not Chinese"
    print(
        f" 1 20 models closest to Claude: Chinese {top} of 20, other {rest} of 20; {not_like} of {chinese} Chinese models"
        f" are not Claude-like; the 21st closest is {c['next']['model']} ({kind})"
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
    t = by_teacher()
    total = sum(t["before"].values())
    counts = ", ".join(f"{teacher} for {n}" for teacher, n in t["before"].items())
    print(
        f" 5 closest teacher released before the model (stored closest teacher): {counts} of {total} models,"
        f" {t['companies']} named companies; {t['only_later']} more are closest only to a later teacher"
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


def print_rises(rows, every):
    """The rise per company. ``rows`` leave out starred models and StepFun; ``every`` is all models."""
    print("Rise in closeness per Claude release, median company")
    rise_line(6, "all models", rises(rows), f"; gap {gap_text(pooled_fit(rows, NAMED))}")
    rise_line(7, "top model of each period", rises(rows, top=True))
    slopes = rises(rows, x=months(rows))
    rise_line(8, "per calendar month", slopes)
    above = sum(v < slopes["LGAI-EXAONE"] for c, v in slopes.items() if c in NAMED)
    print(
        f"   LG {slopes['LGAI-EXAONE']:+.2f} rises more than {above} named companies; fit on release dates, permutation"
        f" p {date_permutation(every):.2f}"
    )


def group_line(number, name, rows, group, note=""):
    (a, na), (b, nb) = median_rise(rises(rows), group)
    f = pooled_fit(rows, group)
    print(f"{number:2} {name}: {a:+.2f}, others {b:+.2f} ({na} and {nb} companies); gap {gap_text(f)}, df {f['df']:.1f}{note}")


def print_groups(plain, every):
    """The groups of companies. ``plain`` leaves out starred models; ``every`` is all models."""
    country = {r["company"]: r["country"] for r in table("trend/companies.csv")}
    chinese = {c for c, name in country.items() if name == "China"}
    reach, n = random_chinese_labels(every, chinese)
    group_line(
        9,
        "Chinese companies",
        plain,
        chinese,
        f"; with all {len(every)} models {(1 + reach) / (1 + n):.0%} of {n:,} random groups reach the gap",
    )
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
    """The pooled gap under other choices of models, and in bits against GPT."""
    print("Pooled gap in the rise per Claude release, all models")
    for name, f, n, others in four_choices(every):
        low, high = f["interval"]
        print(f"14 {name}: {gap_text(f)}, 95% interval [{low:+.2f}, {high:+.2f}]; {n} models, {others} other companies")
    fits, companies = bits_fits(every)
    print(
        "15 in bits, first set of models: "
        + ", ".join(f"{k} {f['d']:+.3f} ({f['p']:#.2g})" for k, f in fits.items())
        + f"; {companies[0]} reported and {companies[1]} other companies"
    )


def main():
    every = reads()
    plain = [r for r in every if not r["starred"]]
    rows = [r for r in plain if r["company"] != "StepFun"]
    print("Other versions of the trend comparison")
    print_closeness(rows, public_models())
    print_rises(rows, every)
    print_groups(plain, every)
    print_pooled(every)


if __name__ == "__main__":
    main()

import math

import numpy as np
from scipy import stats

from analysis import trend, trend_versions


def synthetic(seed=0, per_company=(3, 4, 2, 5, 3, 4)):
    rng = np.random.default_rng(seed)
    rows = []
    for c, n in enumerate(per_company):
        for i in range(n):
            rows.append(
                {
                    "model": f"m{c}-{i}",
                    "company": f"c{c}",
                    "K": int((i + c) % 4),
                    "closeness": float(rng.normal()),
                }
            )
    return rows


def cr2_one_side(x, y, company):
    """Slope of y on x and its CR2 variance, written out cluster by cluster."""
    X = np.column_stack([np.ones_like(x), x])
    M = np.linalg.inv(X.T @ X)
    e = y - X @ (M @ X.T @ y)
    variance = 0.0
    for c in np.unique(company):
        i = company == c
        w, Q = np.linalg.eigh(np.eye(i.sum()) - X[i] @ M @ X[i].T)
        variance += (M @ X[i].T @ Q @ np.diag(w**-0.5) @ Q.T @ e[i])[1] ** 2
    return (M @ X.T @ y)[1], variance


def test_pooled_fit_is_the_difference_of_two_slopes_with_their_errors():
    rows = synthetic()
    group = {"c0", "c1", "c2"}
    fit = trend.pooled_fit(rows, group)
    sides = []
    for inside in (True, False):
        side = [r for r in rows if (r["company"] in group) == inside]
        sides.append(cr2_one_side(trend.column(side, "K"), trend.column(side, "closeness"), trend.company_index(side)[1]))
    assert math.isclose(fit["d"], sides[0][0] - sides[1][0], rel_tol=1e-9)
    assert math.isclose(fit["se"], math.sqrt(sides[0][1] + sides[1][1]), rel_tol=1e-9)
    assert math.isclose(fit["p"], 2 * stats.t.sf(abs(fit["d"]) / fit["se"], fit["df"]))


def test_slope_gaps_match_the_fit_and_singular_sets_are_nan():
    rows = synthetic()
    names, company = trend.company_index(rows)
    x, y = trend.column(rows, "K"), trend.column(rows, "closeness")
    sets = trend.company_sets(len(names), 3)
    groups = np.array([np.isin(company, s) for s in sets])
    assert np.allclose(trend.slope_gaps(x, y, company, sets), trend.group_fit(x, y, company, groups)["d"])
    flat = np.where(company == 0, 1.0, x)
    assert np.isnan(trend.slope_gaps(flat, y, company, np.array([[0]]))).all()
    assert np.isnan(trend.group_fit(flat, y, company, company == 0)["d"]).all()


def test_reaching_counts_ties_and_drops_nan():
    assert trend.reaching(np.array([0.1, 0.3, np.nan, 0.3 - 1e-15]), 0.3) == (2, 3)


def test_company_comparison():
    rows = [{"company": "DeepSeek", "claude_like": 1}] * 3 + [{"company": c, "claude_like": 0} for c in "abcd"]
    out = trend.company_comparison(rows)
    assert out["models"] == (3, 3, 0, 4)
    assert out["companies"] == (1, 1, 0, 4)
    assert math.isclose(out["p_companies"], 1 / 5)  # one of five companies can carry the label
    assert math.isclose(out["p_models"], 1 / math.comb(7, 3))


def test_rises_need_two_release_periods():
    rows = [{"company": "Zhipu", "K": k, "closeness": v} for k, v in ((0, 0.0), (1, 1.0), (1, 3.0))]
    rows.append({"company": "x", "K": 2, "closeness": 5.0})
    assert math.isclose(trend_versions.rises(rows)["Zhipu"], 2.0)
    assert math.isclose(trend_versions.rises(rows, top=True)["Zhipu"], 3.0)
    assert "x" not in trend_versions.rises(rows)


def test_lag_and_bands():
    assert trend_versions.lag_days("2025-12-04") == 10
    rows = [{"company": "Zhipu", "size": 5, "closeness": 1.0}, {"company": "x", "size": 50, "closeness": 2.0}]
    out = trend_versions.bands(rows, "size", trend_versions.SIZE_BANDS)
    assert out["under 10B"][0] == (1.0, 1)
    assert out["10B to 100B"][1] == (2.0, 1)


def test_weaker_results_of_the_paper():
    rows = trend.reads()
    fit = trend.pooled_fit(rows, trend.REPORTED)
    assert (len(rows), round(fit["d"], 3), round(fit["se"], 3), round(fit["df"], 2)) == (127, 0.270, 0.152, 9.32)
    assert trend.random_groups(rows) == (8278, 1184040)
    c = trend.company_comparison(trend.public_models())
    assert c["models"] == (22, 53, 4, 49) and c["companies"] == (7, 7, 4, 17)
    assert (round(c["p_models"], 6), round(c["p_companies"], 3)) == (8.7e-5, 0.019)
    assert {n: round(f["difference"]["p"], 2) for n, f in trend.contrast_fits(rows).items()} == {39: 0.61, 57: 0.18}


def test_closest_teachers():
    rows = trend.reads()
    released = {r["model"]: r["released"] for r in rows}
    for r in trend.table("trend/closest_teacher.csv"):
        assert trend_versions.closest_teacher(r["model"], released[r["model"]]) == r["closest_teacher"]
    assert trend_versions.by_teacher(rows)[0] == {"Opus 4.8": 10, "Opus 4.5": 5, "Opus 4.6": 3, "Opus 4.7": 1}

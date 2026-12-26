"""Plain versions of the data figures, drawn from the stored results in ``data/``. Needs matplotlib.

    python -m analysis.figures --out figures

Each function returns the values of one figure and ``FIGURES`` says how to draw them. z is the standard normal
quantile of 1 - p, so that the cutoff of the test is one value of z for both companies.
"""

import argparse
import datetime
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from analysis import controls, known_answers, what_the_test_reads
from analysis import public_models as public
from toolmarks.significance import ALPHA, STRICT_ALPHA
from toolmarks.stored import CALIBRATION, COMPANIES, HELD_OUT, TEACHERS, Test, scores, students, table

ORDER = sorted(TEACHERS, key=lambda t: (COMPANIES.index(TEACHERS[t]["company"]), TEACHERS[t]["released"]))
RUN_SETS = [r["run_set"] for r in sorted(table("teachers.csv"), key=lambda r: ORDER.index(r["teacher"]))]
GROUPS = ("Chinese labs", "other labs")
CUTOFF = float(stats.norm.isf(ALPHA))


def z(p):
    return float(stats.norm.isf(p))


def group(model):
    return GROUPS[0] if public.chinese(model) else GROUPS[1]


def by_lab(models, company="Anthropic", starred=False):
    """{"lab (group of labs)": {series: [z]}}, Chinese labs first. ``starred`` puts starred models in their own series."""
    out = {}
    for m in sorted(models, key=lambda m: (not public.chinese(m), public.MODELS[m]["lab"].lower())):
        row = out.setdefault(f"{public.MODELS[m]['lab']}{' (China)' if public.chinese(m) else ''}", {})
        series = group(m) + (", starred (hollow)" if starred and public.MODELS[m]["starred"] else "")
        row.setdefault(series, []).append(z(public.p_value(m, company)))
    return out


def map_of_releases():
    """Releases after Opus 4.7. Starred models are drawn hollow and are not part of the counts."""
    return by_lab([m for m in public.on_map() if public.released(m) > public.OPUS_47], starred=True)


def base_versions():
    """z for Anthropic of each base model and of the released version made from it, the largest drop first."""
    pairs = [(m, row["trained_from"]) for m, row in public.MODELS.items() if row["trained_from"]]
    values = {
        m: {"base model": [z(public.p_value(b, "Anthropic"))], "released version": [z(public.p_value(m, "Anthropic"))]}
        for m, b in pairs
    }
    return dict(sorted(values.items(), key=lambda kv: kv[1]["released version"][0] - kv[1]["base model"][0]))


def jumps():
    """s_T(M) of the older and the newer version of three model lines, on four teachers."""
    return {
        f"{old} to {new}: {t}": {"older version": [public.score(old, [t])], "newer version": [public.score(new, [t])]}
        for old, new in public.VERSIONS
        for t in ("Opus 4.7", "Opus 4.8", "GPT-5.6 Sol", "Opus 5")
    }


def weights():
    """Share of the held-out characters and of each teacher's weight, by part of the call."""
    shares = {r["teacher"]: r for r in what_the_test_reads.stored("weight_shares.csv")}
    parts = {
        "format": ["format"],
        "tool name": ["tool_name"],
        "punctuation in values": ["quote", "value_punct"],
        "text in values": ["value_content"],
    }

    def share(row, names):
        return sum(float(shares[row][n]) for n in names)

    return {
        part: {
            "characters": [share("characters", names)],
            **{f"weight, each {c} teacher": [share(t, names) for t in ORDER if TEACHERS[t]["company"] == c] for c in COMPANIES},
        }
        for part, names in parts.items()
    }


def style_rows():
    """The style markers among the stored candidates, the largest share of the weight first."""
    calls = json.loads((what_the_test_reads.STORED / "style_marker_counts.json").read_text())["calls"]
    rows = [{k: v if k == "label" else float(v) for k, v in r.items()} for r in what_the_test_reads.stored("style_markers.csv")]
    return sorted((r for r in rows if what_the_test_reads.is_style_marker(r, calls)), key=lambda r: -r["share"])


def style_bits(**series):
    """{marker: {series: [bits per use]}}; ``series`` maps a column of the stored candidates to the name of a series."""
    return {r["label"]: {name: [r[column]] for column, name in series.items()} for r in style_rows()}


def seeds():
    """p of each set of teacher runs for the teacher's company, over the 20 pairs of seeds (weights, student)."""
    out = {run_set: {"one pair of seeds": []} for run_set in RUN_SETS}
    for w, s in known_answers.repeats():
        test = Test(weight_seed=w)
        for model, _, company in students(s):
            out[model.rsplit("-s", 1)[0]]["one pair of seeds"].append(test.company(model, company)[1])
    return out


def choices():
    """Held-out students identified, of 39, under each other choice: the median and the range over its variants."""
    return {
        name: {"lowest and highest": [low, high], "median": [median]}
        for name, (median, low, high, _, _) in controls.choices().items()
    }


def score_unrelated():
    """s_T of each company's reference models on each teacher of that company."""
    refs = Test().refs
    return {t: {f"{c} reference models": [scores(r)[t] for r in refs[c]]} for t in ORDER for c in [TEACHERS[t]["company"]]}


def score_matrix():
    """{student: s_T(M) for the teachers in ``ORDER``} for the 52 students."""
    models = sorted((m for m, _, _ in CALIBRATION + HELD_OUT), key=lambda m: (RUN_SETS.index(m.rsplit("-s", 1)[0]), m))
    return {m: [scores(m)[t] for t in ORDER] for m in models}


def timeline():
    """{model: (release date, z for Anthropic, series)} of the public models without the documented ones."""
    return {
        m: (
            public.released(m),
            z(public.p_value(m, "Anthropic")),
            group(m) + (", starred (hollow)" if public.MODELS[m]["starred"] else ""),
        )
        for m in public.MODELS
        if not public.is_base(m) and not public.documented(m)
    }


def null_calibration():
    """The leave-one-out z of the reference tests, the highest first, each as (z, expected z, band low, band high).

    The i-th smallest of n independent uniform p-values is Beta(i, n + 1 - i), which gives the pointwise 95% band.
    """
    test = Test()
    p = np.sort([test.company(r, c)[1] for c in COMPANIES for r in test.refs[c]])
    n, rank = len(p), np.arange(1, len(p) + 1)
    bounds = (stats.beta.ppf(q, rank, n + 1 - rank) for q in (0.975, 0.025))
    return np.column_stack([stats.norm.isf(x) for x in (p, (rank - 0.5) / n, *bounds)])


def p_of_series(df=None):
    """Sorted p-values of the held-out students for their own company, and of the Chinese-lab releases after Opus 4.7."""
    test = Test(df=df)
    china = [m for m in public.on_map() if public.chinese(m) and public.released(m) > public.OPUS_47]
    return {
        "held-out students": sorted(test.company(m, c)[1] for m, _, c in HELD_OUT),
        "Chinese labs": sorted(public.p_value(m, "Anthropic", df=df) for m in china),
    }


def threshold():
    out = p_of_series()
    test = Test()
    later = [m for m in public.on_map() if public.released(m) > public.OPUS_47]
    out["other labs"] = sorted(
        public.p_value(m, "Anthropic") for m in later if not public.chinese(m) and not public.MODELS[m]["starred"]
    )
    out["unrelated models"] = sorted(test.company(r, c)[1] for c in COMPANIES for r in test.refs[c])
    out["unrelated, Anthropic only"] = sorted(test.company(r, "Anthropic")[1] for r in test.refs["Anthropic"])
    return out


def threshold_tail():
    return {**p_of_series(), **{f"{name}, t with 3 df": p for name, p in p_of_series(df=3).items()}}


def draw_dots(rows, xlabel, line=None, log=False, join=False):
    """One row of the axis per key of ``rows``, one color per series. ``join`` connects the dots of a row."""
    names = list(dict.fromkeys(s for row in rows.values() for s in row))
    fig, ax = plt.subplots(figsize=(7, 1.4 + 0.22 * len(rows)))
    for i, name in enumerate(names):
        points = [(x, y) for y, row in enumerate(rows.values()) for x in row.get(name, [])]
        color = f"C{names.index(name.removesuffix(', starred (hollow)')) if 'hollow' in name else i}"
        ax.scatter(*zip(*points), s=22, label=name, edgecolors=color, facecolors="none" if "hollow" in name else color)
    if join:
        for y, row in enumerate(rows.values()):
            (a,), (b,) = row.values()
            ax.annotate("", (b, y), (a, y), arrowprops={"arrowstyle": "->", "color": "gray"})
    if line is not None:
        ax.axvline(line, color="black", linestyle="--", linewidth=1, label="cutoff")
    ax.set(xlabel=xlabel, xscale="log" if log else "linear", ylim=(len(rows) - 0.5, -0.5))
    ax.set_yticks(range(len(rows)), list(rows), fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1), ncol=2, fontsize=8, frameon=False)
    return fig


def draw_matrix(values):
    fig, ax = plt.subplots(figsize=(6.5, 9))
    data = np.array(list(values.values()))
    limit = np.abs(data).max()
    fig.colorbar(ax.imshow(data, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto"), ax=ax, label="score $s_T(M)$")
    ax.set_xticks(range(len(ORDER)), ORDER, rotation=90, fontsize=8)
    ax.set_yticks(range(len(values)), list(values), fontsize=6)
    ax.set(xlabel="teacher", ylabel="student")
    return fig


def draw_timeline(values):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, name in enumerate((GROUPS[0], GROUPS[1], GROUPS[1] + ", starred (hollow)")):
        points = [(datetime.date.fromisoformat(day), y) for day, y, series in values.values() if series == name]
        ax.scatter(*zip(*points), s=18, label=name, edgecolors=f"C{min(i, 1)}", facecolors="none" if i == 2 else f"C{i}")
    for teacher in ("Opus 4.7", "Opus 4.8", "Opus 5"):
        day = datetime.date.fromisoformat(TEACHERS[teacher]["released"])
        ax.axvline(day, color="gray", linewidth=0.8)
        ax.text(day, 1.01, teacher, transform=ax.get_xaxis_transform(), rotation=45, fontsize=8, va="bottom")
    ax.axhline(CUTOFF, color="black", linestyle="--", linewidth=1, label="cutoff")
    ax.set(xlabel="release date of the model", ylabel="z for Anthropic")
    ax.legend(fontsize=8)
    return fig


def draw_null(values):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    observed, expected, low, high = values.T
    ax.fill_between(expected, low, high, alpha=0.2, label="pointwise 95% band")
    ax.plot(expected, expected, color="gray", label="expected by chance")
    ax.scatter(expected, observed, s=18, color="black", label="reference tests")
    ax.axhline(CUTOFF, color="black", linestyle="--", linewidth=1, label="cutoff")
    ax.set(xlabel="expected z", ylabel="leave-one-out z")
    ax.legend(fontsize=8)
    return fig


def draw_shares(values):
    """The share of each series with p at most the threshold, for thresholds from 1e-4 to 0.1."""
    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.geomspace(1e-4, 1e-1, 600)
    for name, p in values.items():
        ax.plot(x, np.searchsorted(p, x, side="right") / len(p), label=f"{name} ({len(p)})")
    for value, style, name in ((ALPHA, "--", "cutoff"), (STRICT_ALPHA, ":", "stricter cutoff")):
        ax.axvline(value, color="black", linestyle=style, linewidth=1, label=name)
    ax.set(xscale="log", xlabel="threshold on p", ylabel="share with p at most the threshold")
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
    return fig


Z_A, Z_O, BITS = "z for Anthropic", "z for OpenAI", "bits per use"
FIGURES = {
    "map": (map_of_releases, draw_dots, {"xlabel": Z_A, "line": CUTOFF}),
    "jumps": (jumps, draw_dots, {"xlabel": "score $s_T(M)$", "join": True}),
    "weights": (weights, draw_dots, {"xlabel": "share"}),
    "style-weight": (
        lambda: {r["label"]: {"share of weight": [r["share"]]} for r in style_rows()},
        draw_dots,
        {"xlabel": "share of weight"},
    ),
    "style-students": (
        lambda: style_bits(claude_students="Claude students", gpt_students="GPT students", reference="reference models"),
        draw_dots,
        {"xlabel": BITS},
    ),
    "style-public": (
        lambda: style_bits(
            later_chinese="later models, Chinese labs", later_other="later models, other labs", reference="reference models"
        ),
        draw_dots,
        {"xlabel": BITS},
    ),
    "score-matrix": (score_matrix, draw_matrix, {}),
    "seeds": (seeds, draw_dots, {"xlabel": "p for the teacher's company", "line": ALPHA, "log": True}),
    "public-all": (lambda: by_lab(public.on_map()), draw_dots, {"xlabel": Z_A, "line": CUTOFF}),
    "public-openai": (lambda: by_lab(public.on_map(), "OpenAI"), draw_dots, {"xlabel": Z_O, "line": CUTOFF}),
    "base-only": (lambda: by_lab(m for m in public.MODELS if public.is_base(m)), draw_dots, {"xlabel": Z_A, "line": CUTOFF}),
    "base-versions": (base_versions, draw_dots, {"xlabel": Z_A, "line": CUTOFF, "join": True}),
    "timeline": (timeline, draw_timeline, {}),
    "choices": (choices, draw_dots, {"xlabel": "held-out students identified, of 39"}),
    "null-calibration": (null_calibration, draw_null, {}),
    "threshold": (threshold, draw_shares, {}),
    "threshold-tail": (threshold_tail, draw_shares, {}),
    "score-unrelated": (score_unrelated, draw_dots, {"xlabel": "score $s_T(M)$"}),
}


def save(name, out):
    """Draws one figure to <out>/<name>.pdf and returns the path."""
    values, draw, options = FIGURES[name]
    fig = draw(values(), **options)
    path = Path(out) / f"{name}.pdf"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="figures", type=Path, help="folder for the PDF files")
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    for name in FIGURES:
        print(save(name, out))


if __name__ == "__main__":
    main()

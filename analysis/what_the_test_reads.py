"""What the test reads: the parts of a tool call that carry the weight, the test on a part of the characters, and the
habits of Claude models that students of Claude predict in few bits.

    python -m analysis.what_the_test_reads

The bits of every character are too large for the repository. Every value that the command prints therefore comes from
small stored results in ``data/what_the_test_reads/``; ``analysis.tool_call_parts`` makes them from a finished run of the
pipeline. The stored running example took its searches from a sample of two Opus 4.7 runs (the first 5,000 characters of
calls of each), so the same rule over all held-out runs can pick another call.
"""

import json
import statistics
from collections import Counter

from toolmarks.significance import ALPHA, identify
from toolmarks.stored import COMPANIES, DATA, SELECTED, TEACHERS, table

FAMILY = {"Anthropic": "claude", "OpenAI": "gpt"}
RUN_SETS = {row["run_set"]: row for row in table("teachers.csv")}
LEFT_OUT = "Fable 5"  # its held-out runs are not scored
MIN_USES, MIN_BITS = 20, 1.0
STORED = DATA / "what_the_test_reads"


def is_style_marker(row, n_calls):
    """Used at least MIN_USES times by Claude, more often per call than by GPT, and at least MIN_BITS more bits per use
    for GPT students than for Claude students."""
    kind = "search" if "search query" in row["label"] or row["label"].startswith('"k"') else "shell"
    rate = {family: row[f"uses_{family}"] / n_calls[f"{family} {kind}"] for family in FAMILY.values()}
    return bool(
        row["uses_claude"] >= MIN_USES
        and row["gpt_students"] - row["claude_students"] >= MIN_BITS
        and rate["claude"] > rate["gpt"]
    )


def stored(name):
    return table(f"what_the_test_reads/{name}")


def print_weights():
    shares = {r.pop("teacher"): {p: float(v) for p, v in r.items()} for r in stored("weight_shares.csv")}
    characters = shares.pop("characters")
    figure = {
        "format": ["format"],
        "tool name": ["tool_name"],
        "punctuation in values": ["quote", "value_punct"],
        "text in values": ["value_content"],
    }
    print("Share of the held-out characters and of the weight w_T of each teacher, by part of the call")
    for name, parts in figure.items():
        chars = sum(characters[p] for p in parts)
        weight = {t: sum(s[p] for p in parts) for t, s in shares.items()}
        means = {c: statistics.mean(v for t, v in weight.items() if TEACHERS[t]["company"] == c) for c in COMPANIES}
        print(
            f"  {name}: {chars:.1%} of characters, {min(weight.values()):.1%} to {max(weight.values()):.1%} of weight ("
            + ", ".join(f"{c} mean {v:.1%} or {v / chars:.2f} per share of characters" for c, v in means.items())
            + ")"
        )
    named = [s["tool_name"] + s["value_punct"] + s["value_content"] for s in shares.values()]
    print(f"  tool name and argument values without their quotes: {min(named):.0%} to {max(named):.0%} of weight")


def selected_students():
    """{run set: company} of the run sets of the selected teachers."""
    return {run_set: row["company"] for run_set, row in RUN_SETS.items() if row["selected"] == "yes"}


def print_structure():
    print("Selected teachers' calibration students on the first reference sets, on a part of the characters")
    selected = selected_students()
    for variant in ("all", "structure", "argument"):
        p = {
            r["run_set"]: {c: float(r[f"p_{c.lower()}"]) for c in COMPANIES}
            for r in stored("structure_and_argument.csv")
            if r["variant"] == variant
        }
        right = sum(min(p[s], key=p[s].get) == c for s, c in selected.items())
        hits = [c for s, c in selected.items() if identify(p[s]) == c]
        print(
            f"  {variant}: right company has the smaller p for {right} of {len(selected)}, identified {len(hits)} "
            f"({', '.join(f'{hits.count(c)} {c}' for c in COMPANIES)})"
        )


def print_left_out():
    rows = stored("task_left_out.csv")
    full = {
        r["run_set"]: float(r[f"p_{RUN_SETS[r['run_set']]['company'].lower()}"])
        for r in stored("structure_and_argument.csv")
        if r["variant"] == "all"
    }
    tasks = {r["task"] for r in rows}
    hit = Counter(r["run_set"] for r in rows if float(r["p_own_company"]) <= ALPHA and r["p_other_below_cutoff"] == "False")
    selected = selected_students()
    print(
        f"One of {len(tasks)} held-out tasks left out: {sum(hit[s] == len(tasks) for s in selected)} of {len(selected)} "
        "calibration students identified in every run"
    )
    for s in (s for s in selected if hit[s] < len(tasks)):
        p = [float(r["p_own_company"]) for r in rows if r["run_set"] == s]
        print(
            f"  {s}: p = {full[s]:.3g} with all tasks, {min(p):.3g} to {max(p):.3g} with one left out, "
            f"identified in {hit[s]} of {len(tasks)}"
        )


def print_markers():
    counts = json.loads((STORED / "style_marker_counts.json").read_text())
    rows = [{k: v if k == "label" else float(v) for k, v in r.items()} for r in stored("style_markers.csv")]
    kept = sorted((r for r in rows if is_style_marker(r, counts["calls"])), key=lambda r: -r["share"])
    chars = sum(r["characters"] for r in kept) / counts["scored_characters"]
    print(
        f"Style markers: {len(kept)} of {len(rows)} candidates qualify; {sum(r['share'] for r in kept):.1%} of the weight "
        f"on {chars:.2%} of the characters"
    )
    ril = next(r for r in kept if r["label"] == "grep -ril")
    part = ril["characters"] / counts["scored_characters"]
    print(
        f"  grep -ril: Claude {ril['uses_claude']:.0f} uses, GPT {ril['uses_gpt']:.0f}; {ril['share']:.2%} of weight on "
        f"{part:.4%} of characters, {ril['share'] / part:.0f} times the average"
    )
    print(
        f"  bits per use: Claude students {ril['claude_students']:.2f}, GPT students {ril['gpt_students']:.2f}, "
        f"reference models {ril['reference']:.2f}"
    )
    for group in ("claude_students", "gpt_students"):
        print(f"  {group.replace('_', ' ')} below the reference models on {sum(r[group] < r['reference'] for r in kept)}")
    for group, name in (("later_chinese", "Chinese labs"), ("later_other", "other labs")):
        above = [r["label"] for r in kept if r[group] >= r["reference"]]
        print(
            f"  later models of {name} ({counts['models'][group]}): median {ril[group]:.2f} bits on grep -ril; "
            f"not below the reference models on: {', '.join(above) or 'none'}"
        )
    print("  " + ", ".join(f"{r['model']} {r['bits_per_use']}" for r in stored("grep_ril_by_model.csv")) + " bits on grep -ril")


def print_flags():
    rows = {r.pop("teacher"): {k: int(v) for k, v in r.items()} for r in stored("shell_calls.csv")}
    for name, teachers in (("GPT", [t for t in rows if t.startswith("GPT")]), ("Opus 4.7, 4.8 and 5", SELECTED["Anthropic"])):
        capital, lower = (sum(rows[t][k] for t in teachers) for k in ("capital_r", "lower_r"))
        print(f"Recursive grep of {name}: -R in {capital} of {capital + lower} uses ({capital / (capital + lower):.0%})")
    sol = rows["GPT-5.6 Sol"]
    print(f"GPT-5.6 Sol: ; in {sol['semicolon']} of {sol['shell']} shell calls, && in {sol['and']}")


def print_example():
    v = {r["quantity"]: float(r["value"]) for r in stored("running_example.csv")}
    print(
        f"Running example, the median-weight call of {v['calls_in_pool']:.0f} searches, in saved bits per weighted character: "
        f"{v['own_students']:.0f} students of its teacher {v['saved_bits_own']:.3f}, "
        f"{v['other_students']:.0f} GPT students {v['saved_bits_other']:.3f}"
    )
    print(
        f"  lead of its teacher's students in bits: last {v['gap_last']:.1f}, closing quote {v['gap_closing_quote']:.1f}, "
        f"digits {v['gap_digits']:.1f}, find {v['gap_find']:.1f}"
    )


def main():
    for show in (print_weights, print_structure, print_left_out, print_markers, print_flags, print_example):
        show()


if __name__ == "__main__":
    main()

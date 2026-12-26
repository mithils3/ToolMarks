"""Makes the stored results of ``analysis.what_the_test_reads`` from the runs and the bits per character of the models.

    python -m analysis.tool_call_parts --runs runs --split sets/split.json --students bits/students \\
        --references bits/references --public bits/public --out what_the_test_reads

``--students`` holds ``<set of runs>-s<seed>.npz`` for seeds 1 to 5, ``--references`` and ``--public`` hold ``<model>.npz``.
``--students`` can also hold the students of ``data/students.csv`` on half the tokens or on another base model.
Without ``--public`` the columns of the public models and ``grep_ril_by_model.csv`` are left out. ``running_example.csv`` is
not written, because its values come from a sample of the searches that these inputs do not fix.

``held_calls`` is the list from ``tool_calls``, ``weights`` is {teacher: w_T} for all ten teachers and ``mean_bits`` the mean
bits of the ten students that set the weights (``toolmarks.score.character_weights``).
"""

import argparse
import csv
import json
import re
import statistics
from collections import Counter
from pathlib import Path

import numpy as np

from analysis.call_characters import FORMAT, HEADER, VALUE_CONTENT, VALUE_PUNCT, layout_parts, part_shares, tool_calls
from analysis.public_models import LATER
from analysis.what_the_test_reads import FAMILY, LEFT_OUT, MIN_USES, RECENT, RUN_SETS
from toolmarks import align, identify, runs
from toolmarks.score import teacher_scores
from toolmarks.stored import COMPANIES, TEACHERS, Test, references, students, table

# a command-line token with the spaces in front of it
TOKEN = re.compile(r'\s*(?:\\\\\||&&|\|\||2>/dev/null|--?[A-Za-z][\w-]*|-\d+|\\"|[\w./*-]+|[^\w\s])|\s+')
AFTER_SEMICOLON = (
    (r"head(?: -n)?(?: -?\d+)?$", "; after head"),
    (r"\.md$", "; after a file name"),
    (r"""echo (?:\\"[^"]*\\"|'[^']*')$""", "; after 'echo ...'"),
)
COMMANDS = ("ls", "grep", "cat", "head", "echo", "find", "sort", "sed")
OPERATORS = ("\\\\|", "|", "&&", "||", "2>/dev/null")
GREP_RIL_MODELS = ("GLM-5.2", "GLM-5.3", "MiMo-V2.5", "MiMo-V2.6-Flash-RL")


def characters_kept(held_calls, layout, held_out):
    """({part of a call: mask}, {held-out task: mask without that task}), both without the runs of the left-out teacher."""
    scored = layout.mask(run_sets=[name for name, row in RUN_SETS.items() if row["teacher"] != LEFT_OUT])
    part = layout_parts(held_calls, layout)
    values = np.isin(part, (VALUE_PUNCT, VALUE_CONTENT))
    masks = {
        "all": scored,
        "format": scored & (part == FORMAT),
        "everything but values": scored & ~values,
        "values": scored & values,
    }
    return masks, {task: scored & ~layout.mask(tasks=[task]) for task in held_out}


def test_on(scores, name, references):
    """The company test on one set of characters. scores: {model: {name of the set: {teacher: s_T}}}."""
    return Test(score=lambda model: scores[model][name], refs=references)


def test_counts(test, groups, later):
    """The counts of the test: {column: count}.

    groups: {column: [(student, teacher, company)]}; later: {column: [public models]}, counted when they are Claude-like.
    """
    counts = {name: test.count(members) for name, members in groups.items()}
    return (
        {name: right for name, (right, _) in counts.items()}
        | {"wrong": sum(wrong for _, wrong in counts.values()), "false_positives": len(test.false_positives()[0])}
        | {name: len(test.like(models)) for name, models in later.items()}
    )


def marker_label(call, match, tool):
    """The habit that a TOKEN match belongs to, or None. tool: "shell", or a search tool whose name starts with KB."""
    token, before, after = match.group().strip(), call[: match.start()], call[match.end() :]
    if tool.startswith("KB"):
        if token != '"':
            return '"k": ' + token if re.search(r'"k":\s*$', before) else None
        if before.rstrip().endswith('"query":'):
            return "opening quote of a search query"
        if re.match(r"\s*[,}]", after) or not after.strip():
            return 'end of a search query, no "k"' if '"k"' not in after else 'end of a search query, "k" follows'
        return None
    if token == ";":
        return next((name for pattern, name in AFTER_SEMICOLON if re.search(pattern, before.rstrip())), "; elsewhere")
    if re.fullmatch(r"-\d+", token):
        return "head " + token if re.search(r"head$", before.rstrip()) else None
    if re.fullmatch(r"-[A-Za-z]+", token):
        words = re.findall(r"\b(grep|head|sort|sed|ls|cat|uniq|find)\b", before)
        return (words[-1] if words else "?") + " " + token
    if token in COMMANDS and re.search(r'(?:"command": "|[;|&]\s*)$', before):
        return ("first command: " if before.endswith('"command": "') else "then: ") + token
    if token in OPERATORS:
        return token
    if token == ".":
        return "search the current folder ( . )"
    return "banner after echo" if re.search(r'echo \\"$', before) else None


def marker_uses(held_calls, layout):
    """({family: {marker: [slice of the layout per use]}}, {"family shell" or "family search": number of calls})."""
    uses, n_calls = {family: {} for family in FAMILY.values()}, Counter()
    for run_set, task, index, call in held_calls:
        row, header = RUN_SETS[run_set], HEADER.match(call)
        if row["teacher"] == LEFT_OUT or header is None or not header[1].startswith(("shell", "KB")):
            continue
        family = FAMILY[row["company"]]
        n_calls[f"{family} {'shell' if header[1] == 'shell' else 'search'}"] += 1
        offset = layout.slice(run_set, task, index).start
        for match in TOKEN.finditer(call):
            label = marker_label(call, match, header[1])
            if label is not None:
                uses[family].setdefault(label, []).append(slice(offset + match.start(), offset + match.end()))
    return uses, dict(n_calls)


def bits_per_use(bits, uses):
    """Mean over the uses of a marker of the bits of its characters (a character without a value counts as 0)."""
    return float(np.mean([np.nansum(bits[use], dtype=np.float64) for use in uses]))


def style_markers(held_calls, layout, weights, mean_bits, models):
    """(rows, counts) for every candidate marker: a token that Claude used at least MIN_USES times.

    models: {group: [bits of each model]} with groups reference (the reference models), claude_students (seeds 3 to 5 of
    Opus 4.7, 4.8 and 5), gpt_students (seeds 3 to 5 of the GPT teachers) and any group of public models released after
    Opus 5, whose name starts with "later"; those report the median over models, the others the mean. share is the share
    of w_T on the characters of the marker, averaged over Opus 4.7, 4.8 and 5.
    """
    uses, n_calls = marker_uses(held_calls, layout)
    scored = [run_set for run_set, row in RUN_SETS.items() if row["teacher"] != LEFT_OUT]
    counted = layout.mask(run_sets=scored) & np.isfinite(mean_bits)
    teachers = [weights[t] for t in RECENT]
    rows = []
    for label, spans in uses["claude"].items():
        if len(spans) < MIN_USES:
            continue
        on = np.zeros(layout.size, bool)
        for span in spans:
            on[span] = True
        on &= counted
        share = np.mean([w[on].sum() / w[counted].sum() for w in teachers])
        row = {
            "label": label,
            "uses_claude": len(spans),
            "uses_gpt": len(uses["gpt"].get(label, [])),
            "characters": int(on.sum()),
            "share": float(share),
        }
        for group, members in models.items():
            middle = statistics.median if group.startswith("later") else statistics.mean
            row[group] = float(middle([bits_per_use(b, spans) for b in members]))
        rows.append(row)
    return rows, {"scored_characters": int(counted.sum()), "calls": n_calls}


def shell_habits(call):
    """Counts for one shell call: the call, grep with r or R among its short flags, grep whose first flags are -ril, and
    whether the command joins commands with ; (loops left out) or with && (quoted text removed in both). A call without
    a command argument is not counted."""
    arguments = json.loads(call[HEADER.match(call).end() :])
    if not isinstance(arguments, dict) or "command" not in arguments:
        return Counter()
    counts = Counter(shell=1)
    for flags in re.findall(r"\bgrep((?: -{1,2}[A-Za-z][\w=\-.*]*)+)", call):
        flags = flags.split()
        short = [f for f in flags if not f.startswith("--")]
        counts.update(lower_r=any("r" in f for f in short), capital_r=any("R" in f for f in short), ril=flags[0] == "-ril")
    bare = re.sub(r"'[^']*'|\"[^\"]*\"", "Q", re.sub(r"\\.", "", arguments["command"]))
    loop = re.search(r"\b(for|while|if)\b.*;\s*(do|then)\b", bare)
    counts.update({"semicolon": bool(re.search(r";(?!;)", bare)) and not loop, "and": "&&" in bare})
    return counts


def shell_counts(held_calls):
    """{teacher: shell_habits summed over the shell calls of its held-out runs}."""
    counts = {}
    for run_set, _, _, call in held_calls:
        header = HEADER.match(call)
        if header and header[1] == "shell":
            counts.setdefault(RUN_SETS[run_set]["teacher"], Counter()).update(shell_habits(call))
    return counts


def write(path, rows):
    """A list of dictionaries with the same keys as a csv file."""
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def score_all(folders, weights, mean_bits, masks):
    """{model: {name of the mask: {teacher: s_T}}} for {model: folder}, reading one file at a time."""
    scores = {}
    for model, folder in folders.items():
        for bits in read_bits(folder, [model]).values():
            scores[model] = {name: teacher_scores(bits, weights, mean_bits, keep) for name, keep in masks.items()}
    return scores


def read_bits(folder, names):
    """{name: bits per character} for the names that have a file <name>.npz in the folder."""
    paths = {name: Path(folder) / f"{name}.npz" for name in names}
    return {name: align.load(path)[0] for name, path in paths.items() if path.exists()}


def later_models(folder):
    """{group: {model: bits}} of the public models in the folder that were released after Opus 5, base models left out."""
    later = [r for r in table("public_models.csv") if r["released"] > TEACHERS["Opus 5"]["released"] and r["base_model"] != "yes"]
    groups = {"later_chinese": "yes", "later_other": "no"}
    return {g: read_bits(folder, [r["model"] for r in later if r["chinese_lab"] == yes]) for g, yes in groups.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", required=True, help="folder of the runs (toolmarks.runs)")
    parser.add_argument("--split", required=True, type=Path, help="split.json (toolmarks.training_sets)")
    parser.add_argument("--students", required=True, type=Path, help="folder with the bits of the students")
    parser.add_argument("--references", required=True, type=Path, help="folder with the bits of the reference models")
    parser.add_argument("--public", type=Path, help="folder with the bits of the public models")
    parser.add_argument("--out", required=True, type=Path, help="folder for the results")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    split = json.loads(args.split.read_text())
    loaded = runs.load(args.runs)
    layout = align.Layout(loaded, split)
    held_calls = list(tool_calls(loaded, split))
    weights, mean_bits = identify.weights(args.students)

    shares = part_shares(layout_parts(held_calls, layout), weights)
    order = ["characters", *(t for t in TEACHERS if t in shares)]
    write(args.out / "weight_shares.csv", [{"teacher": t, **{p: f"{v:.12g}" for p, v in shares[t].items()}} for t in order])

    # the company test on parts of a call and without one task
    parts, tasks = characters_kept(held_calls, layout, sorted(split["held_out"]))
    refs = {c: references(c) for c in COMPANIES}
    folders = {m: args.references for names in refs.values() for m in names}
    folders |= {row["model"]: args.students for row in table("students.csv")}
    if args.public:
        folders |= {m: args.public for models in LATER.values() for m in models if m not in folders}
    scores = score_all(folders, weights, mean_bits, parts | tasks)
    refs = {c: [m for m in names if m in scores] for c, names in refs.items()}
    known = {}
    for row in table("students.csv"):
        if row["model"] in scores:
            known.setdefault(row["group"], []).append((row["model"], row["teacher"], TEACHERS[row["teacher"]]["company"]))
    calibration, held_out = known.pop("calibration", []), known.get("held-out", [])
    new = [student for members in known.values() for student in members]
    columns = zip(("china_based", "other_unstarred", "other_starred"), LATER.values())
    later = {name: [m for m in models if m in scores] for name, models in columns} if args.public else {}
    rows = [{"part": p} | test_counts(test_on(scores, p, refs), {"held_out": held_out}, later) for p in parts]
    write(args.out / "parts_of_a_call.csv", [{("held_out_wrong" if k == "wrong" else k): v for k, v in r.items()} for r in rows])
    groups = {"calibration": calibration, "new_students": new}
    rows = [{"task": t} | test_counts(test_on(scores, t, refs), groups, later) for t in tasks]
    write(args.out / "task_left_out.csv", [{("wrong_company" if k == "wrong" else k): v for k, v in r.items()} for r in rows])

    counts = shell_counts(held_calls)
    columns = ("shell", "lower_r", "capital_r", "ril", "semicolon", "and")
    write(args.out / "shell_calls.csv", [{"teacher": t, **{k: counts[t][k] for k in columns}} for t in TEACHERS if t in counts])

    held_out_students = [(m, c) for m, teacher, c in students(3, 4, 5) if c == "OpenAI" or teacher in RECENT]
    groups = {"reference": read_bits(args.references, references("Anthropic"))}
    for company, family in FAMILY.items():
        groups[f"{family}_students"] = read_bits(args.students, [m for m, c in held_out_students if c == company])
    public = {}
    if args.public:
        groups |= {g: members for g, members in later_models(args.public).items() if members}
        public = read_bits(args.public, GREP_RIL_MODELS)
    members = {group: list(bits.values()) for group, bits in groups.items()}
    rows, found = style_markers(held_calls, layout, weights, mean_bits, members)
    rows.sort(key=lambda r: -r["share"])
    write(args.out / "style_markers.csv", [{k: f"{v:.12g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows])
    found["models"] = {group: len(bits) for group, bits in members.items()}
    (args.out / "style_marker_counts.json").write_text(json.dumps(found, indent=1) + "\n")
    if public:
        spans = marker_uses(held_calls, layout)[0]["claude"]["grep -ril"]
        rows = [{"model": m, "bits_per_use": f"{bits_per_use(b, spans):.2f}"} for m, b in public.items()]
        write(args.out / "grep_ril_by_model.csv", rows)


if __name__ == "__main__":
    main()

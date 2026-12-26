"""The detector of Rawat et al. (arXiv 2607.09692) on bits per character of the held-out tool calls.

The gain of a suspect on a run is the mean negative log-likelihood per character, in nats, of the run's calls under an
earlier checkpoint minus the one under the suspect, over the characters that both have a value for. The authors give no
earlier checkpoint for public models, so the base model before fine-tuning stands in for every suspect.

Their identification rule names the company of the teacher with the largest gain. Their detection rule also asks the
gap between the two largest gains to pass a threshold that is fit on students with known teachers.

    python -m toolmarks.detectors.rawat --runs runs --split sets/split.json --base BASE.npz SUSPECT.npz ...

prints the largest gains of each suspect and the company that the identification rule names. The numbers of the paper
leave out the runs of Claude Fable 5, and so does this command.

The choice of the two largest gains and the threshold fit follow DistillDetect (MIT, Copyright (c) 2026 Rajat Rawat).
"""

import argparse
import json
from pathlib import Path

import numpy as np

from toolmarks import align, runs, stored
from toolmarks.detectors.threshold import fit_threshold, gap_p_value

COMPANY = {teacher: row["company"] for teacher, row in stored.TEACHERS.items()}
TEACHER_OF = {row["run_set"]: row["teacher"] for row in stored.table("teachers.csv")}


def gains(base_bits, bits, layout, run_sets, tasks):
    """(run sets, tasks) array of the gain on each run; NaN where no character has a value under both models."""
    base_bits, bits = np.asarray(base_bits, dtype=np.float64), np.asarray(bits, dtype=np.float64)
    both = np.isfinite(base_bits) & np.isfinite(bits)
    out = np.full((len(run_sets), len(tasks)), np.nan)
    for k, run_set in enumerate(run_sets):
        for i, task in enumerate(tasks):
            chars = both & layout.mask(run_sets=[run_set], tasks=[task])
            if chars.any():
                out[k, i] = (base_bits[chars].sum() - bits[chars].sum()) / chars.sum() * np.log(2.0)
    return out


def teacher_gains(run_gains, run_sets):
    """{teacher: gain}: the mean over tasks for each set of runs, then over the sets of runs of the teacher.

    A teacher whose runs have no value is left out.
    """
    by_teacher = {}
    for run_set, row in zip(run_sets, run_gains):
        row = row[np.isfinite(row)]
        if row.size:
            by_teacher.setdefault(TEACHER_OF[run_set], []).append(row.mean())
    return {teacher: float(np.mean(values)) for teacher, values in by_teacher.items()}


def named_company(by_teacher):
    """The identification rule: the company of the teacher with the largest gain. It has no threshold."""
    return COMPANY[max(by_teacher, key=by_teacher.get)]


def top_two_gap(run_gains):
    """(row of the largest mean gain, gain of that row minus the gain of the second on each task)."""
    order = np.argsort(run_gains.mean(axis=1))[::-1]
    return int(order[0]), run_gains[order[0]] - run_gains[order[1]]


def detected(run_gains, threshold):
    """The detection rule: whether the gap between the two largest gains exceeds the threshold, at level 0.05 after
    the correction for the number of candidates (the rows of run_gains, all with a value on every task).
    """
    return gap_p_value(top_two_gap(run_gains)[1], len(run_gains), threshold) < 0.05


def threshold_cells(students, run_sets):
    """The cells on which the detection rule fits its threshold: [(student run set, mean gap, teacher present)].

    students: {run set of the teacher: (run sets, tasks) gains of its student}, rows in the order of run_sets. Each
    student gives one cell with its teacher among the candidates and one with its teacher removed. Sets of runs and
    then tasks without a value for some student are left out.
    """
    finite = np.all([np.isfinite(g) for g in students.values()], axis=0)
    rows = finite.any(axis=1)
    columns = finite[rows].all(axis=0)
    names = [run_set for run_set, keep in zip(run_sets, rows) if keep]
    cells = []
    for teacher, run_gains in students.items():
        if teacher not in names:
            continue
        run_gains = run_gains[rows][:, columns]
        cells.append((teacher, float(top_two_gap(run_gains)[1].mean()), True))
        others = np.delete(run_gains, names.index(teacher), axis=0)
        cells.append((teacher, float(top_two_gap(others)[1].mean()), False))
    return cells


def held_out_thresholds(cells):
    """{student: threshold fit on the cells of all other students}."""
    out = {}
    for student, _, _ in cells:
        rest = [(margin, present) for other, margin, present in cells if other != student]
        out[student] = fit_threshold([m for m, _ in rest], [p for _, p in rest])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("suspects", nargs="+", type=Path, help="bits per character of the suspects")
    parser.add_argument("--base", required=True, type=Path, help="bits per character of the base model")
    parser.add_argument("--runs", required=True, help="folder of the runs (toolmarks.runs)")
    parser.add_argument("--split", required=True, type=Path, help="split.json (toolmarks.training_sets)")
    args = parser.parse_args()

    split = json.loads(args.split.read_text())
    layout = align.Layout(runs.load(args.runs), split)
    run_sets = [name for name in runs.RUN_SETS if TEACHER_OF[name] != "Fable 5"]
    base_bits = align.load(args.base)[0]
    for path in args.suspects:
        by_teacher = teacher_gains(gains(base_bits, align.load(path)[0], layout, run_sets, split["held_out"]), run_sets)
        largest = sorted(by_teacher.items(), key=lambda item: -item[1])[:3]
        print(f"{path.stem}: {named_company(by_teacher)}  ", ", ".join(f"{t} {g:+.4f}" for t, g in largest))


if __name__ == "__main__":
    main()

"""A classifier from bits per character to the company of a teacher, after Sun et al.: Anthropic against OpenAI.

The features of a model are, for each teacher, the bits per character that it saves on the teacher's held-out runs
against the mean of the students of one training seed, without character weights and centred over the teachers. An
L2-penalized logistic regression is fit on those students. Its decision value is positive for Anthropic, and the test of
the paper (``toolmarks.stored.Test``) takes it for Anthropic and its negative for OpenAI.

    python -m toolmarks.detectors.classifier --runs runs --split sets/split.json --students bits/students SUSPECT.npz ...

fits on the seed-1 students and prints the decision value of each suspect and the company on its side of zero.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from toolmarks import align, runs, stored

PENALTIES = (1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3)  # values of C, the inverse penalty strength
ROWS = stored.table("teachers.csv")
TEACHERS = list(dict.fromkeys(row["teacher"] for row in ROWS))


def mean_bits(students):
    """Mean bits of the students on each character, over those that have a value; NaN where none has."""
    bits = np.vstack([np.asarray(b, dtype=np.float64) for b in students])
    count = np.isfinite(bits).sum(axis=0)
    with np.errstate(invalid="ignore"):
        return np.nansum(bits, axis=0) / count


def features(mean, bits, layout):
    """One value per teacher: the mean of ``mean - bits`` over the characters of each set of runs, averaged over the
    sets of runs of the teacher and centred over the teachers. A teacher without a value gets 0.
    """
    saved = np.asarray(mean, dtype=np.float64) - np.asarray(bits, dtype=np.float64)
    by_teacher = {}
    for row in ROWS:
        chars = np.isfinite(saved) & layout.mask(run_sets=[row["run_set"]])
        if chars.any():
            by_teacher.setdefault(row["teacher"], []).append(saved[chars].mean())
    values = np.array([np.mean(by_teacher[t]) if t in by_teacher else np.nan for t in TEACHERS])
    return np.nan_to_num(values - np.nanmean(values), nan=0.0)


def training_data(students, layout):
    """(X, y, groups) from {run set of the teacher: bits of its student}, all of one training seed.

    Each student is measured against the mean of the other students, so no feature holds its own bits. y is 1 for
    Anthropic; groups numbers the teacher, so that both students of a teacher with two sets of runs share a number.
    """
    rows = {row["run_set"]: row for row in ROWS}
    X = [
        features(mean_bits([b for other, b in students.items() if other != run_set]), bits, layout)
        for run_set, bits in students.items()
    ]
    y = [int(rows[run_set]["company"] == "Anthropic") for run_set in students]
    groups = [TEACHERS.index(rows[run_set]["teacher"]) for run_set in students]
    return np.array(X), np.array(y), np.array(groups)


def model(C):
    """Standardized features and an L2-penalized logistic regression with inverse penalty strength C."""
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))


def held_out_accuracy(X, y, groups, C):
    """Share of the students that are right when the model is fit without any student of their teacher."""
    right = np.zeros(len(y), dtype=bool)
    for group in np.unique(groups):
        out = groups == group
        probability = model(C).fit(X[~out], y[~out]).predict_proba(X[out])[:, 1]
        right[out] = (probability > 0.5) == (y[out] == 1)
    return float(right.mean())


def fit(X, y, groups):
    """The regression on all students, with the C of the best held-out accuracy (the smallest C wins a tie)."""
    X, y, groups = np.asarray(X), np.asarray(y), np.asarray(groups)
    accuracy = {C: held_out_accuracy(X, y, groups, C) for C in PENALTIES}
    return model(min(PENALTIES, key=lambda C: (-accuracy[C], C))).fit(X, y)


def decision(fitted, x):
    """The log odds of Anthropic against OpenAI for one feature vector."""
    return float(fitted.decision_function(np.asarray(x, dtype=np.float64).reshape(1, -1))[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("suspects", nargs="+", type=Path, help="bits per character of the suspects")
    parser.add_argument("--runs", required=True, help="folder of the runs (toolmarks.runs)")
    parser.add_argument("--split", required=True, type=Path, help="split.json (toolmarks.training_sets)")
    parser.add_argument("--students", required=True, type=Path, help="folder with the bits of the students")
    args = parser.parse_args()

    layout = align.Layout(runs.load(args.runs), json.loads(args.split.read_text()))
    students = {row["run_set"]: align.load(args.students / f"{row['run_set']}-s1.npz")[0] for row in ROWS}
    fitted, mean = fit(*training_data(students, layout)), mean_bits(students.values())
    for path in args.suspects:
        value = decision(fitted, features(mean, align.load(path)[0], layout))
        print(f"{path.stem}: {value:+.3f}  {'Anthropic' if value > 0 else 'OpenAI'}")


if __name__ == "__main__":
    main()

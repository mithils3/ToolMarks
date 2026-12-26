"""A classifier on the text of the written commands, after Sun et al.: Anthropic against OpenAI.

TF-IDF of the words and word pairs, then an L2-penalized logistic regression fit on the teachers' own held-out runs
(every trial, every call). The penalty is chosen with one teacher left out. The score of a suspect is the mean decision
value over its written documents, positive for Anthropic; the test of the paper takes it for Anthropic and its negative
for OpenAI.

    python -m toolmarks.detectors.tfidf --runs DIR --split split.json --out tfidf.json WRITTEN.jsonl ...

WRITTEN: the files of ``write_commands``.
"""

import argparse
import json

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from toolmarks import runs as public_runs
from toolmarks import stored
from toolmarks.detectors.write_commands import documents, load_written, run_commands

PENALTIES = (1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3)  # values of C, the inverse penalty strength


def teacher_documents(runs, split):
    """(texts, is Anthropic, teacher) over the held-out runs that have a call. A teacher with two sets of runs is one."""
    held_out = set(split["held_out"])
    teachers = {row["run_set"]: (row["teacher"], row["company"]) for row in stored.table("teachers.csv")}
    rows = [
        ("\n".join(run_commands(r)), teachers[name][1] == "Anthropic", teachers[name][0])
        for name, of_set in runs.items()
        for r in of_set
        if r.task in held_out
    ]
    return tuple(map(list, zip(*[row for row in rows if row[0]])))


def classifier(penalty):
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(C=penalty, max_iter=2000))


def fit(texts, labels, teachers):
    """The classifier at the C with the highest accuracy with one teacher left out; the smallest C wins a tie."""
    texts, labels, teachers = np.array(texts, dtype=object), np.array(labels), np.array(teachers)
    accuracy = {}
    for penalty in PENALTIES:
        hits = []
        for teacher in np.unique(teachers):
            out = teachers == teacher
            hits += list(classifier(penalty).fit(texts[~out], labels[~out]).predict(texts[out]) == labels[out])
        accuracy[penalty] = float(np.mean(hits))
    return classifier(max(PENALTIES, key=accuracy.get)).fit(texts, labels)


def decision_values(model, suspects):
    """{suspect: mean decision value over its documents} for {suspect: written}."""
    return {
        name: float(np.mean(model.decision_function(list(documents(written).values())))) for name, written in suspects.items()
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", required=True, help="folder of toolmarks.runs")
    parser.add_argument("--split", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("written", nargs="+")
    args = parser.parse_args(argv)
    with open(args.split, encoding="utf-8") as f:
        split = json.load(f)
    model = fit(*teacher_documents(public_runs.load(args.runs), split))
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(decision_values(model, load_written(args.written)), f, indent=1)


if __name__ == "__main__":
    main()

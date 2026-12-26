"""Which company's model taught a suspect? The test of the paper on bits per character made by ``toolmarks.read``.

    python -m toolmarks.identify bits/suspects/my-model.npz

uses the character weights and the scores of the reference models that come with this repository. To use students and
reference models that you read yourself:

    python -m toolmarks.identify --students bits/students --references bits/references --runs runs --split sets/split.json \\
        bits/suspects/my-model.npz

``--students`` holds ``<set of runs>-s1.npz`` for the 13 students that set the character weights, and ``--references`` holds
``<model>.npz`` for the models of ``data/reference_models.csv``. A company with fewer reference files than the paper is
tested against the ones that are there. The runs of Claude Fable 5 are left out of the score, as in the main counts.
"""

import argparse
import json
from pathlib import Path

from toolmarks import align, runs, score, significance, stored

LEFT_OUT = "claude-fable-5"


def weights(folder, seed=1):
    """({teacher: weights}, mean bits) from the students of one training seed."""
    teacher_of = {row["run_set"]: row["teacher"] for row in stored.table("teachers.csv")}
    bits = {name: align.load(Path(folder) / f"{name}-s{seed}.npz")[0] for name in teacher_of}
    return score.character_weights(score.average_run_sets(bits, teacher_of))


def company_tests(own, references):
    """{company: (v_c, t, p, number of reference models)} for the scores of a suspect.

    own: {teacher: s_T}; references: {model: {teacher: s_T}} for every reference model that was read.
    """
    out = {}
    for company, teachers in stored.SELECTED.items():
        null = [significance.company_statistic(references[m], teachers) for m in stored.references(company) if m in references]
        value = significance.company_statistic(own, teachers)
        out[company] = (value, *significance.predictive_t(value, null), len(null))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("suspects", nargs="+", type=Path, help="bits per character of the models to test")
    own = parser.add_argument_group("your own students and reference models, all four together")
    own.add_argument("--students", type=Path, help="folder with the bits of the students")
    own.add_argument("--references", type=Path, help="folder with the bits of the reference models")
    own.add_argument("--runs", help="folder of the runs (toolmarks.runs)")
    own.add_argument("--split", type=Path, help="split.json (toolmarks.training_sets)")
    args = parser.parse_args()
    given = [args.students, args.references, args.runs, args.split]
    if any(given) and not all(given):
        parser.error("--students, --references, --runs and --split go together")

    keep = None
    if args.students:
        layout = align.Layout(runs.load(args.runs), json.loads(args.split.read_text()))
        keep = layout.mask(run_sets=[name for name in runs.RUN_SETS if name != LEFT_OUT])
        w, mean_bits = weights(args.students)
    else:
        w, mean_bits = stored.character_weights()

    def scores(path):
        return score.teacher_scores(align.load(path)[0], w, mean_bits, keep)

    if args.students:
        references = {path.stem: scores(path) for path in sorted(args.references.glob("*.npz"))}
    else:
        references = {m: stored.scores(m) for company in stored.COMPANIES for m in stored.references(company)}
    for path in args.suspects:
        by_teacher = scores(path)
        tests = company_tests(by_teacher, {m: s for m, s in references.items() if m != path.stem})
        found = significance.identify({company: test[2] for company, test in tests.items()})
        print(f"{path.stem}: {found or 'no company'}")
        for company, (value, t, p, n) in tests.items():
            print(f"  {company:10} score {value:+.3f}  t {t:6.2f}  p {p:.2e}  ({n} reference models)")
        print("  by teacher:", ", ".join(f"{t} {s:+.3f}" for t, s in sorted(by_teacher.items(), key=lambda x: -x[1])))


if __name__ == "__main__":
    main()

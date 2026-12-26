"""Students with a known teacher and unrelated models (the results on known answers and their appendix).

python -m analysis.known_answers
"""

import itertools
import statistics

from toolmarks.significance import ALPHA, STRICT_ALPHA, clopper_pearson, cluster_bootstrap, predictive_t, upper_bound
from toolmarks.stored import CALIBRATION, COMPANIES, HELD_OUT, SELECTED, TEACHERS, Test, references, scores, students, table

# scored after the weights, the selected teachers and the cutoff were fixed
HELD_OUT_UNRELATED = [
    "Falcon-H1-34B-Instruct",
    "granite-4.1-30b",
    "granite-4.2-30b",
    "EuroLLM-22B-Instruct-2512",
    "Llama-3.3-Nemotron-Super-49B-v1_5",
    "Seed-OSS-36B-Instruct",
    "Olmo-3.1-32B-Instruct",
    "Trinity-Mini",
]
# models of developers that public reports accuse of distillation, among those read when the teachers were selected
ACCUSED = {
    "Qwen3.6-35B-A3B": "2026-04-15",
    "MiniMax-M2.7": "2026-03-18",
    "Qwen3.6-27B": "2026-04-21",
    "DeepSeek-V4-Flash": "2026-04-22",
    "MiMo-V2.5": "2026-04-27",
}
SEEDS = (1, 2, 3, 4, 5)


def p_on_teacher(model, teacher, reads):
    """p of a model on one teacher against the reference models of the teacher's company."""
    refs = references(TEACHERS[teacher]["company"], first=reads != "final")
    return predictive_t(scores(model, reads)[teacher], [scores(r, reads)[teacher] for r in refs])[1]


def select_teachers(reads="first", seed=2):
    """The teachers that enter the company averages, by company.

    A teacher stays when each of its calibration students has its highest score on it, with p <= ALPHA against the reference
    models, and no accused model that is older than the teacher passes it at STRICT_ALPHA. The paper selected the teachers on
    the first sets of reference models.
    """
    kept = {c: [] for c in COMPANIES}
    for teacher, row in TEACHERS.items():
        own = [m for m, t, _ in students(seed) if t == teacher]
        found = all(
            max(scores(m, reads), key=scores(m, reads).get) == teacher and p_on_teacher(m, teacher, reads) <= ALPHA for m in own
        )
        older = [m for m, day in ACCUSED.items() if day < row["released"]]
        if found and not any(p_on_teacher(m, teacher, reads) <= STRICT_ALPHA for m in older):
            kept[row["company"]].append(teacher)
    return kept


def known_answers():
    """Every student with a known teacher, from its stored p-values and closest teacher."""
    rows = table("scores/known_answers.csv")
    for row in rows:
        row["right"] = float(row["p_own_company"]) <= ALPHA
        row["wrong"] = float(row["p_other_company"]) <= ALPHA
        row["own_teacher_first"] = row["closest_teacher"] == row["teacher"]
    return rows


def tally(rows):
    """(right company, wrong company, highest on own teacher, students)."""
    return *(sum(r[k] for r in rows) for k in ("right", "wrong", "own_teacher_first")), len(rows)


def intervals(rows, seed):
    """Exact interval, and the bootstrap interval that resamples the 13 sets of runs."""
    hits = [r["right"] for r in rows]
    return clopper_pearson(sum(hits), len(hits)), cluster_bootstrap(hits, [r["run_set"] for r in rows], seed=seed)


def held_out_table():
    """Held-out students by company, for the selected and the other teachers, and the leave-one-out reference tests."""
    test, out = Test(), {}
    for company in COMPANIES:
        for selected in (True, False):
            group = [s for s in HELD_OUT if s[2] == company and (s[1] in SELECTED[company]) == selected]
            if group:
                out[company, "selected" if selected else "not selected"] = test.count(group)[0], len(group)
    false, _ = test.false_positives()
    for company in COMPANIES:
        out[company, "reference models"] = sum(c == company for _, c, _ in false), len(references(company))
    return out


def repeats(**choices):
    """Repeat training runs: {(seed of the weights, seed of the tested students): (right, wrong, false positives)}."""
    out = {}
    for w, s in itertools.permutations(SEEDS, 2):
        test = Test(weight_seed=w, **choices)
        out[w, s] = *test.count(students(s)), len(test.false_positives()[0])
    return out


def seed_spread():
    """How far the p-value of one student moves when only the seed of the weights changes.

    Calibration and held-out students of the selected teachers: median and largest ratio of p-values, and the largest p-value.
    """
    p = {}
    for w in SEEDS:
        test = Test(weight_seed=w)
        for model, teacher, company in CALIBRATION + HELD_OUT:
            if teacher in SELECTED[company] and not model.endswith(f"-s{w}"):
                p.setdefault(model, []).append(test.company(model, company)[1])
    ratios = [max(v) / min(v) for v in p.values()]
    return statistics.median(ratios), max(ratios), max(max(v) for v in p.values())


def own_teacher_margins():
    """Students that score highest on their own teacher, and the lead over the next teacher of the same company."""
    first, margins = 0, []
    for model, teacher, company in CALIBRATION + HELD_OUT:
        s = scores(model)
        first += max(s, key=s.get) == teacher
        margins.append(s[teacher] - max(s[t] for t in s if TEACHERS[t]["company"] == company and t != teacher))
    return first, len(margins), min(margins), max(margins)


def margins_to_cutoff():
    """The lowest company statistic among students of selected teachers, and the statistic at which p equals the cutoff."""
    test, out = Test(), {}
    for company in COMPANIES:
        null = [test.statistic(r, company) for r in test.refs[company]]
        low, high = min(null), max(null) + 5
        while high - low > 1e-9:
            middle = (low + high) / 2
            low, high = (low, middle) if predictive_t(middle, null)[1] <= ALPHA else (middle, high)
        out[company] = min(test.statistic(m, company) for m, t, _ in CALIBRATION + HELD_OUT if t in SELECTED[company]), high
    return out


def running_example(model="claude-opus-4-7-may-s2"):
    """The student of Opus 4.7 of Section 4: its score on Opus 4.7, its company statistic, t and p."""
    test = Test()
    return scores(model)["Opus 4.7"], test.statistic(model, "Anthropic"), *test.company(model, "Anthropic")


def main():
    rows = known_answers()
    untouched = [r for r in rows if r["group"] != "calibration"]
    print("Students with a known teacher: right company, wrong company, highest on own teacher, students")
    for group in ("calibration", "held-out", "half the tokens", "other base"):
        print(f"  {group:16}", *tally([r for r in rows if r["group"] == group]))
    print(f"  {'total*':16}", *tally(untouched), "  (*without the calibration students)")
    print("\nOther base models")
    for base in ("Granite-4.2-8B", "Nemotron-3-Nano-4B", "Qwen3.5-27B"):
        print(f"  {base:20}", *tally([r for r in rows if r["base_model"] == base and r["group"] == "other base"]))
    for name, group, seed in (("held-out", [r for r in rows if r["group"] == "held-out"], 0), ("all", untouched, 1224)):
        exact, boot = intervals(group, seed)
        print(
            f"95% interval, {name}: exact [{exact[0]:.3f}, {exact[1]:.3f}], sets of runs resampled [{boot[0]:.3f}, {boot[1]:.3f}]"
        )

    test = Test()
    print("\nFrom the stored scores: calibration", test.count(CALIBRATION), "held-out", test.count(HELD_OUT), "(right, wrong)")
    false, tests = test.false_positives()
    print(
        f"False positives: {len(false)} of {tests} reference tests",
        [(m, c, float(f"{p:.3g}")) for m, c, p in false],
        f"expected {tests * ALPHA:.2f}, exact upper bound {upper_bound(len(false), tests):.3f}",
    )
    verdicts = [test.verdict(m) for m in HELD_OUT_UNRELATED]
    print(
        f"Held-out unrelated models identified: {sum(v is not None for v in verdicts)} of {len(verdicts)},",
        f"exact upper bound {upper_bound(0, 8):.3f}",
    )
    print("\nHeld-out students and reference models")
    for (company, kind), (n, of) in held_out_table().items():
        print(f"  {company}, {kind}: {n} of {of}")

    print("\nTeachers selected on the first reference sets:", select_teachers())
    print("Teachers selected on the larger reference sets:", select_teachers("final"))

    r = repeats()
    print("\nRepeat training runs. Rows: seed of the weights. Columns: seed of the tested students")
    for w in SEEDS:
        print(f"  {w} ", *(f"{r[w, s][0] if w != s else '--':>3}" for s in SEEDS))
    right = [x[0] for x in r.values()]
    print(
        f"  median {statistics.median(right):g}, {min(right)} to {max(right)}; missed {13 * 20 - sum(right)} of {13 * 20};",
        f"wrong company {sum(x[1] for x in r.values())}; most false positives {max(x[2] for x in r.values())}",
    )
    print(
        "Other seeds for the weights: p-values of one student differ {:.0f}-fold (median) and up to {:.0f}-fold;".format(
            *seed_spread()
        ),
        f"the largest is {seed_spread()[2]:.2g}",
    )
    print("Own teacher highest: {} of {}; lead over the next teacher {:.2f} to {:.2f}".format(*own_teacher_margins()))
    for company, (lowest, cutoff) in margins_to_cutoff().items():
        print(f"{company}: lowest student statistic {lowest:.3f}, cutoff {cutoff:.3f}")
    print("Running example: s_T = {:.4f}, v_c = {:.3f}, t = {:.2f}, p = {:.3g}".format(*running_example()))


if __name__ == "__main__":
    main()

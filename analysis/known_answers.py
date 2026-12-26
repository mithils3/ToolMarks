"""Students with a known teacher and unrelated models (the results on known answers and their appendix).

python -m analysis.known_answers
"""

import statistics

from toolmarks.significance import ALPHA, STRICT_ALPHA, clopper_pearson, predictive_t, upper_bound
from toolmarks.stored import CALIBRATION, COMPANIES, HELD_OUT, SELECTED, TEACHERS, Test, references, scores, table

# scored after the character weights and the cutoff were fixed
HELD_OUT_UNRELATED = [
    "Falcon-H1-34B-Instruct",
    "granite-4.1-30b",
    "granite-4.2-30b",
    "EuroLLM-22B-Instruct-2512",
    "Llama-3_3-Nemotron-Super-49B-v1_5",
    "Seed-OSS-36B-Instruct",
    "Olmo-3.1-32B-Instruct",
    "Trinity-Mini",
]
# the developers that public reports accuse of distillation
ACCUSED = {"Alibaba", "DeepSeek", "MiniMax", "Moonshot", "StepFun", "Xiaomi", "Zhipu"}
GROUPS = ("calibration", "held-out", "half the tokens", "other base")
SEEDS = (1, 2, 3, 4, 5)


def company_of(teacher):
    return TEACHERS[teacher]["company"]


def known_answers(test=None):
    """Every student with a known teacher, with the result of the test."""
    test, rows = test or Test(), table("students.csv")
    for row in rows:
        own = company_of(row["teacher"])
        s = scores(row["model"])
        row["right"] = test.passes(row["model"], own)
        row["wrong"] = any(test.passes(row["model"], c) for c in COMPANIES if c != own)
        row["own_teacher_first"] = max(s, key=s.get) == row["teacher"]
        z = {t: x for c in COMPANIES for t, x in test.null(c).z_scores(s).items()}
        row["own_teacher_first_z"] = max(z, key=z.get) == row["teacher"]
    return rows


def tally(rows):
    """(right company, wrong company, highest on own teacher, students)."""
    return *(sum(r[k] for r in rows) for k in ("right", "wrong", "own_teacher_first")), len(rows)


def p_on_teacher(model, teacher, reads="final"):
    """p of a model on one teacher. Students and reference models come from ``reads``, public models from the final reads."""
    refs = references(company_of(teacher), first=reads.startswith("first"))
    own = scores(model, reads if model in {m for m, _, _ in CALIBRATION} else "final")[teacher]
    return predictive_t(own, [scores(r, reads)[teacher] for r in refs if r != model])[1]


def select_teachers(reads="final"):
    """{teacher: (stays, smallest p of an earlier accused model, that model)}.

    A teacher stays when each of its calibration students has its highest score on it, with p <= ALPHA against the reference
    models, and no model of an accused developer that is older than the teacher passes on it at STRICT_ALPHA.
    """
    out = {}
    for teacher, row in TEACHERS.items():
        own = [m for m, t, _ in CALIBRATION if t == teacher]
        found = all(
            max(scores(m, reads), key=scores(m, reads).get) == teacher and p_on_teacher(m, teacher, reads) <= ALPHA for m in own
        )
        older = [r["model"] for r in table("public_models.csv") if r["lab"] in ACCUSED and r["released"] < row["released"]]
        p, model = min((p_on_teacher(m, teacher, reads), m) for m in older)
        out[teacher] = found and p > STRICT_ALPHA, p, model
    return out


def held_out_table():
    """Held-out students by company and the leave-one-out tests of the reference models: {(company, kind): (n, of)}."""
    test, out = Test(), {}
    false, _ = test.false_positives()
    for company in COMPANIES:
        group = [s for s in HELD_OUT if s[2] == company]
        out[company, "held-out students"] = test.count(group)[0], len(group)
        out[company, "reference models"] = sum(c == company for _, c, _ in false), len(references(company))
    return out


def repeats(column="p"):
    """Repeat training runs: {(seed of the weights, seed of the tested students): {run set: p for its own company}}.

    The p-values are stored (``data/scores/repeats.csv``), because the losses under the weights of seeds 2 to 5 are not.
    ``column="p_first_references"`` gives them on the first reference sets.
    """
    out = {}
    for row in table("scores/repeats.csv"):
        pair = int(row["seed_of_weights"]), int(row["seed_of_student"])
        out.setdefault(pair, {})[row["run_set"]] = float(row[column])
    return out


def repeat_table():
    """{seed of the weights: stored counts}: right and wrong students of the other seeds, false positives of the 36 reference
    tests, and Claude-like models released after Opus 4.7."""
    return {int(r.pop("seed_of_weights")): {k: int(v) for k, v in r.items()} for r in table("scores/repeats_by_weight_seed.csv")}


def seed_spread():
    """How far the p-value of one student moves when only the seed of the weights changes: median and largest ratio of its
    p-values, and the largest p-value of all."""
    p = {}
    for (_, seed), row in repeats().items():
        for run_set, value in row.items():
            p.setdefault((run_set, seed), []).append(value)
    ratios = [max(v) / min(v) for v in p.values()]
    return statistics.median(ratios), max(ratios), max(max(v) for v in p.values())


def own_teacher_margins():
    """The smallest and largest lead of the 52 Qwen3.5-9B students on their own teacher over the next of the same company."""
    margins = []
    for model, teacher, company in CALIBRATION + HELD_OUT:
        s = scores(model)
        margins.append(s[teacher] - max(s[t] for t in s if company_of(t) == company and t != teacher))
    return min(margins), max(margins)


def margins_to_cutoff():
    """{company: (lowest v_c among its calibration and held-out students, the v_c at which p equals the cutoff)}."""
    test = Test()
    return {
        c: (min(test.company(m, c)[0] for m, _, own in CALIBRATION + HELD_OUT if own == c), test.null(c).null.cutoff())
        for c in COMPANIES
    }


def half_against_full():
    """Mean score on the own teacher of the students of seeds 2 to 5: with all the tokens and with half of them."""
    pairs = [(scores(m)[t], scores(f"{m}-half-tokens")[t]) for m, t, _ in CALIBRATION + HELD_OUT]
    return tuple(statistics.mean(side) for side in zip(*pairs))


def without_fable_5():
    """New students of Fable 5 that stay Claude-like when Fable 5 is left out of the company average: (n, of)."""
    test = Test(teachers=SELECTED | {"Anthropic": [t for t in SELECTED["Anthropic"] if t != "Fable 5"]})
    new = [r["model"] for r in table("students.csv") if r["teacher"] == "Fable 5" and r["group"] != "calibration"]
    return len(test.like(new)), len(new)


def running_example(model="claude-opus-4-7-may-s2"):
    """The student of Opus 4.7 of the method section: s_T and z_T on Opus 4.7, then v_c, t and p for Anthropic."""
    test = Test()
    s = scores(model)
    return s["Opus 4.7"], test.null("Anthropic").z_scores(s)["Opus 4.7"], *test.company(model, "Anthropic")


def main():
    rows = known_answers()
    new = [r for r in rows if r["group"] != "calibration"]
    print("Students with a known teacher: right company, wrong company, highest on own teacher, students")
    for group in GROUPS:
        print(f"  {group:16}", *tally([r for r in rows if r["group"] == group]))
    print(f"  {'total*':16}", *tally(new), "  (*without the calibration students)")
    print(f"  highest z_T on own teacher: {sum(r['own_teacher_first_z'] for r in new)} of {len(new)}")
    print("Other base models")
    for base in ("Granite-4.2-8B", "Nemotron-3-Nano-4B", "Qwen3.5-27B"):
        print(f"  {base:20}", *tally([r for r in rows if r["base_model"] == base]))
    sets = len({r["run_set"] for r in rows})
    exact = clopper_pearson(sum(r["right"] for r in new), len(new))
    print(
        f"95% interval: [{exact[0]:.3f}, {exact[1]:.3f}] on students, [{clopper_pearson(sets, sets)[0]:.3f}, 1.000] on run sets"
    )

    test = Test()
    false, tests = test.false_positives()
    print(
        f"\nFalse positives: {len(false)} of {tests} reference tests",
        [(m, c, float(f"{p:.3g}")) for m, c, p in false],
        f"expected {tests * ALPHA:.2f}, exact upper bound {upper_bound(len(false), tests):.3f}",
        f"({upper_bound(len(false), tests, 0.9):.3f} one-sided, {upper_bound(1, 19):.3f} on the 19 tests for Anthropic)",
    )
    found = [m for m in HELD_OUT_UNRELATED if any(test.passes(m, c) for c in COMPANIES)]
    n = len(HELD_OUT_UNRELATED)
    print(f"Held-out public models identified: {len(found)} of {n}, exact upper bound {upper_bound(len(found), n):.3f}")
    for (company, kind), (k, of) in held_out_table().items():
        print(f"  {company}, {kind}: {k} of {of}")

    print(f"\nTeacher selection: teachers kept, then the smallest p of an earlier accused model (cutoff {STRICT_ALPHA:.2e})")
    names = {"final": "main sets", "first-corrected": "first sets", "first": "first sets, agent's sentences in the prompt"}
    for reads, name in names.items():
        chosen = select_teachers(reads)
        dropped = [t for t, (stays, _, _) in chosen.items() if not stays]
        closest = ", ".join(f"{t} {chosen[t][1]:.2e} ({chosen[t][2]})" for t in ("Opus 4.8", "Fable 5"))
        print(f"  {name}: {len(chosen) - len(dropped)} of {len(chosen)}, dropped {dropped}; {closest}")

    print("\nRepeat training runs, by seed of the weights (stored)")
    for seed, r in repeat_table().items():
        print(
            f"  {seed}: {r['students_right']} of 52 students of the other seeds, wrong company {r['students_wrong']},",
            f"false positives {r['false_positives']} of 36; Claude-like after Opus 4.7: China-based {r['china_based']} of 30,",
            f"other {r['other_unstarred']} of 15, starred {r['other_starred']} of 14",
        )
    right = [sum(p <= ALPHA for p in row.values()) for row in repeats().values()]
    first = [sum(p <= ALPHA for p in row.values()) for row in repeats("p_first_references").values()]
    print(f"  students identified in each of the {len(right)} repeats: {min(right)} to {max(right)} of 13", end="; ")
    print(f"on the first reference sets {min(first)} to {max(first)} of 13")
    print(
        "  p-values of one student differ {:.0f}-fold (median) and up to {:,.0f}-fold; the largest is {:.1e}".format(
            *seed_spread()
        )
    )

    print("\nLead of the own teacher over the next of the same company: {:.2f} to {:.2f}".format(*own_teacher_margins()))
    for company, (lowest, cutoff) in margins_to_cutoff().items():
        print(f"{company}: lowest student v {lowest:.2f}, cutoff {cutoff:.2f}")
    full, half = half_against_full()
    print(f"Mean score on the own teacher: {full:.3f} with all tokens, {half:.3f} with half ({half / full:.0%})")
    print("New Fable 5 students Claude-like without Fable 5 among the teachers: {} of {}".format(*without_fable_5()))
    print("Running example: s_T = {:.4f}, z_T = {:.2f}, v = {:.2f}, t = {:.2f}, p = {:.2g}".format(*running_example()))


if __name__ == "__main__":
    main()

"""The comparison with published detectors on the calibration students and the unrelated models of the first sets.

``python -m analysis.detectors`` prints the detector table, the AUROC table and the counts of the accompanying text.
``data/detectors/`` holds what each detector gave for each model:

- ``rawat.json``: the gain for each teacher, and the gaps on which the detection rule fits its threshold.
- ``atlas.json``: the share of texts given to each family and the mean z-score per company, on all commands and on
  the commands that every model finished.
- ``scout.json``: the distance to each set of teacher runs, the gaps on which the threshold is fit and the set of
  runs that is named, if any.
- ``classifier.json``: the decision value of the classifier on bits per character, and the mean decision value of the
  TF-IDF classifier on written commands. Both are positive for Anthropic.
"""

import json

from toolmarks import stored
from toolmarks.detectors import atlas, rawat

COMPANIES = stored.COMPANIES
RUN_SET_COMPANY = {row["run_set"]: row["company"] for row in stored.table("teachers.csv")}
FIRST = {c: stored.references(c, first=True) for c in COMPANIES}
UNRELATED = sorted(set(FIRST["Anthropic"]) | set(FIRST["OpenAI"]))
OURS = stored.Test(reads="first-corrected")
# The AUROC covers the students of these seven teachers, and the averaged gains of Rawat et al. use the same seven.
SEVEN = {"Anthropic": ["Opus 4.7", "Opus 4.8", "Opus 5"], "OpenAI": ["GPT-5.2", "GPT-5.4", "GPT-5.5", "GPT-5.6 Sol"]}
STUDENTS = {c: [m for m, teacher, company in stored.CALIBRATION if company == c and teacher in SEVEN[c]] for c in COMPANIES}
DETECTORS = ("Rawat et al.", "ATLAS", "SCOUT", "Classifier", "Ours")


def load(name):
    return json.loads((stored.DATA / "detectors" / f"{name}.json").read_text())


RAWAT, ATLAS, SCOUT, CLASSIFIER = (load(n) for n in ("rawat", "atlas", "scout", "classifier"))


def under_our_cutoff(value):
    """The test of the paper on another score. value: model -> {company: score}."""
    return stored.Test(score=value, teachers={c: [c] for c in COMPANIES}, refs=FIRST)


def signed(values):
    """One decision value per model, taken as it is for Anthropic and negated for OpenAI."""
    return lambda model: {"Anthropic": values[model], "OpenAI": -values[model]}


def thresholds(data):
    """The distinct thresholds over the fits that each leave one student out."""
    cells = [(c["student"], c["margin"], c["teacher_present"]) for c in data["threshold_fit"]]
    return sorted(set(rawat.held_out_thresholds(cells).values()))


def rawat_company(model):
    return rawat.named_company(RAWAT["gain"][model])


def atlas_company(model):
    """The company of the family with the largest share of texts; a third family belongs to neither."""
    family = atlas.their_rule(ATLAS[model]["share"])
    return next((c for c, f in atlas.COMPANIES.items() if f == family), family)


def scout_company(model):
    """The company of the set of runs that SCOUT names, or None."""
    return RUN_SET_COMPANY.get(SCOUT["named"][model])


def counts(company_of, unrelated):
    """(correct, wrong, false positives, unrelated models) for a rule: model -> company or None."""
    named = [(company_of(model), company) for model, _, company in stored.CALIBRATION]
    correct = sum(v == c for v, c in named)
    wrong = sum(v not in (None, c) for v, c in named)
    return correct, wrong, sum(company_of(m) is not None for m in unrelated), len(unrelated)


def detector_table():
    """[(detector, correct, wrong, false positives, unrelated models)], each with its own decision rule."""
    ours = (*OURS.count(stored.CALIBRATION), len({model for model, _, _ in OURS.false_positives()[0]}), len(UNRELATED))
    students = {model for model, _, _ in stored.CALIBRATION}
    return [
        ("Rawat et al.", *counts(rawat_company, UNRELATED)),
        ("ATLAS", *counts(atlas_company, sorted(set(ATLAS) - students))),
        ("SCOUT", *counts(scout_company, UNRELATED)),
        ("Ours", *ours),
    ]


def margin(detector, model, company):
    """The score by which a detector ranks a model for a company."""
    other = next(c for c in COMPANIES if c != company)
    if detector == "Rawat et al.":
        gain = RAWAT["gain"][model]
        return max(g for t, g in gain.items() if rawat.COMPANY[t] == company) - max(
            g for t, g in gain.items() if rawat.COMPANY[t] == other
        )
    if detector == "ATLAS":
        share, family = ATLAS[model]["share"], atlas.COMPANIES[company]
        return share[family] - max(s for f, s in share.items() if f != family)
    if detector == "SCOUT":
        distance = SCOUT["distance"][model]
        return min(d for r, d in distance.items() if RUN_SET_COMPANY[r] != company) - min(
            d for r, d in distance.items() if RUN_SET_COMPANY[r] == company
        )
    if detector == "Classifier":
        return signed(CLASSIFIER["bits"])(model)[company]
    return OURS.company(model, company)[0]


def auroc(positives, negatives):
    """Share of (positive, negative) pairs ranked correctly, with half credit for ties."""
    return sum((p > n) + 0.5 * (p == n) for p in positives for n in negatives) / (len(positives) * len(negatives))


def company_auroc(detector, company, unrelated):
    return auroc([margin(detector, m, company) for m in STUDENTS[company]], [margin(detector, m, company) for m in unrelated])


def auroc_table():
    """[(detector, {company: AUROC})]. Positives: the calibration students of the seven teachers. Negatives: the reference
    models of the first Anthropic set, for both companies.
    """
    return [(d, {c: company_auroc(d, c, FIRST["Anthropic"]) for c in COMPANIES}) for d in DETECTORS]


def checks_table():
    """[(detector, OpenAI AUROC without gpt-oss, students identified, students, false positives, tests)].

    The counts put the margin of each detector under our leave-one-out rule, and our own test is as it is.
    """
    students = [row for row in stored.CALIBRATION if row[1] in SEVEN[row[2]]]
    rows = []
    for d in DETECTORS:
        test = OURS if d == "Ours" else under_our_cutoff(lambda m, d=d: {c: margin(d, m, c) for c in COMPANIES})
        false_positives, tests = test.false_positives()
        auroc_value = company_auroc(d, "OpenAI", [m for m in FIRST["Anthropic"] if not m.startswith("gpt-oss")])
        rows.append((d, auroc_value, test.count(students)[0], len(students), len(false_positives), tests))
    return rows


def text_counts():
    """The other counts named in the text about these detectors: {what: value}."""

    def right(value):
        return under_our_cutoff(value).count(stored.CALIBRATION)[0]

    bits = under_our_cutoff(signed(CLASSIFIER["bits"]))
    false_positives, tests = bits.false_positives()
    averaged = stored.Test(score=RAWAT["gain"].get, teachers=SEVEN, refs=FIRST, standardize=False)
    return {
        "Rawat et al., thresholds with one student left out": thresholds(RAWAT),
        "Rawat et al., students identified with gains averaged over the seven teachers": averaged.count(stored.CALIBRATION)[0],
        "SCOUT, thresholds with one teacher left out": thresholds(SCOUT),
        "ATLAS, students identified with our cutoff": right(lambda m: ATLAS[m]["mean_z"]),
        "ATLAS, the same on commands that every model finished": right(lambda m: ATLAS[m]["mean_z_shared_commands"]),
        "Classifier on bits, students identified": bits.count(stored.CALIBRATION)[0],
        "Classifier on bits, false positives": len(false_positives),
        "Classifier on bits, tests of unrelated models": tests,
        "TF-IDF classifier on commands, students identified": right(signed(CLASSIFIER["tfidf"])),
    }


def main():
    students = len(stored.CALIBRATION)
    print(f"{'detector':<14}{'correct':>10}{'wrong':>10}{'false positives':>18}")
    for name, correct, wrong, false_positives, unrelated in detector_table():
        print(
            f"{name:<14}{f'{correct} of {students}':>10}{f'{wrong} of {students}':>10}{f'{false_positives} of {unrelated}':>18}"
        )
    print(f"\n{'AUROC':<14}" + "".join(f"{c:>12}" for c in COMPANIES))
    for name, values in auroc_table():
        print(f"{name:<14}" + "".join(f"{values[c]:>12.2f}" for c in COMPANIES))
    print("\nOpenAI AUROC without gpt-oss, then students and false positives with each margin under our rule")
    for name, value, right, n, false_positives, tests in checks_table():
        print(f"{name:<14}{value:>12.2f}{f'{right} of {n}':>12}{f'{false_positives} of {tests}':>12}")
    print()
    for what, value in text_counts().items():
        print(f"{what}: {value}")


if __name__ == "__main__":
    main()

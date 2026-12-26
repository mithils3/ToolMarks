"""SCOUT (Jang et al., arXiv 2609.32749): which teacher's part-of-speech n-grams are closest to the suspect's.

Each response is cut to its first 2,000 characters and reduced to its part-of-speech tags; the features are the counts
of the tag 3-, 4- and 5-grams. A candidate teacher is its mean feature vector over the held-out tasks (the first 8 calls
of its run 0), and the features that differ least between the candidates are dropped. The distance of a suspect to a
candidate is one minus the cosine, standardized by the distances of the other candidates (lower is closer). The nearest
teacher is named if the gap to the next one passes a threshold that is fit with one teacher left out.

    python -m toolmarks.detectors.scout --runs DIR --split split.json --out scout.json WRITTEN.jsonl ...

WRITTEN: the files of ``write_commands``. Those named ``<run set>-s<seed>`` are the students that the threshold is fit
on. Tagging needs NLTK 3.9.1 with its punkt_tab and averaged_perceptron_tagger_eng data.
"""

import argparse
import json
import re
from collections import Counter

import numpy as np

from toolmarks import runs as public_runs
from toolmarks.detectors.threshold import fit_threshold, gap_p_value
from toolmarks.detectors.write_commands import N_COMMANDS, documents, load_written, run_commands

WINDOW = 2000
NGRAMS = (3, 4, 5)
DROPPED_QUANTILE = 0.15
ALPHA = 0.05


def pos_tags(text):
    import nltk  # only tagging needs it

    return [tag for _, tag in nltk.pos_tag(nltk.word_tokenize(text))]


def features(text, tagger=pos_tags):
    """Counts of the tag n-grams of the first 2,000 characters."""
    tags = tagger(text[:WINDOW])
    return Counter(" ".join(tags[i : i + n]) for n in NGRAMS for i in range(len(tags) - n + 1))


def contrast_weights(profiles):
    """1 for a feature to keep, 0 for one of those that differ least between the candidates.

    profiles: (candidates, features) mean counts. The difference is the standard deviation over the mean of the share of
    the feature in each profile. A feature that no candidate has keeps weight 1.
    """
    totals = profiles.sum(axis=1, keepdims=True)
    shares = np.divide(profiles, totals, out=np.zeros_like(profiles), where=totals > 0)
    seen = profiles.sum(axis=0) > 0
    weights = np.ones(profiles.shape[1])
    if seen.any():
        spread = shares[:, seen].std(axis=0) / shares[:, seen].mean(axis=0)
        weights[seen] = spread >= np.quantile(spread, DROPPED_QUANTILE)
    return weights


class Pool:
    """The candidate teachers. responses[c][i]: the features of candidate c on prompt i."""

    def __init__(self, responses, names):
        self.responses, self.names = responses, list(names)
        vocabulary = sorted(set().union(*(r for candidate in responses for r in candidate)))
        self.index = {gram: j for j, gram in enumerate(vocabulary)}
        counts = np.array([[self._vector(r)[0] for r in candidate] for candidate in responses])
        mean = counts.mean(axis=1)
        self.weights = contrast_weights(mean)
        self.profiles = mean * self.weights
        self.norms = np.linalg.norm(self.profiles, axis=1)
        own = np.stack([self._distances(c, np.zeros(len(c))) for c in counts], axis=1)  # (prompts, of, to)
        others = ~np.eye(len(self.names), dtype=bool)
        self.mu = np.stack([own[:, others[:, c], c].mean(axis=1) for c in range(len(self.names))], axis=1)
        self.sigma = np.array([own[:, others[:, c], c].std() for c in range(len(self.names))])

    def _vector(self, response):
        """(counts over the vocabulary, sum of the squared counts of the n-grams outside it)."""
        vector, outside = np.zeros(len(self.index)), 0.0
        for gram, count in response.items():
            j = self.index.get(gram)
            if j is None:
                outside += float(count) ** 2
            else:
                vector[j] = count
        return vector, outside

    def _distances(self, vectors, outside):
        """(responses, candidates) one minus the cosine; n-grams outside the vocabulary count in the norm."""
        kept = vectors * self.weights
        dot = kept @ self.profiles.T
        norm = np.sqrt((kept**2).sum(axis=1) + outside)[:, None] * self.norms[None, :]
        return 1.0 - np.divide(dot, norm, out=np.zeros_like(dot), where=norm > 0)

    def score(self, suspect):
        """suspect[i]: the features of each response of the suspect to prompt i.

        Returns (distance per candidate, (prompts, candidates) distances), both standardized.
        """
        rows = []
        for replicates in suspect:
            vectors, outside = zip(*[self._vector(r) for r in replicates])
            rows.append(self._distances(np.array(vectors), np.array(outside)).mean(axis=0))
        per_prompt = np.array(rows) - self.mu
        return per_prompt.mean(axis=0) / self.sigma, per_prompt / self.sigma

    def without(self, name):
        """The pool built again without one candidate."""
        keep = [c for c, other in enumerate(self.names) if other != name]
        return Pool([self.responses[c] for c in keep], [self.names[c] for c in keep])


def gap(distance):
    """The second smallest distance minus the smallest."""
    first, second = np.sort(distance)[:2]
    return float(second - first)


def named_teacher(per_prompt, names, threshold):
    """The nearest candidate, or None if its lead over the next one does not pass the threshold at 0.05."""
    nearest, second = np.argsort((-per_prompt).mean(axis=0))[::-1][:2]
    gaps = per_prompt[:, second] - per_prompt[:, nearest]
    accepted = gaps.mean() >= threshold and gap_p_value(gaps, len(names), threshold) < ALPHA
    return names[nearest] if accepted else None


def teacher_of(suspect, run_sets):
    """The run set that a student was trained on, or None for a model that is not a student."""
    match = re.fullmatch(r"(.+)-s\d+", suspect)
    return match[1] if match and match[1] in run_sets else None


def detect(pool, suspects):
    """suspects: {name: per-prompt responses}. The distances, the cases of the threshold fit and who is named."""
    scored = {name: pool.score(responses) for name, responses in suspects.items()}
    cells = []
    for name, responses in suspects.items():
        teacher = teacher_of(name, pool.names)
        if teacher:
            removed = pool.without(teacher).score(responses)[0]
            cells.append({"student": name, "margin": gap(scored[name][0]), "teacher_present": True})
            cells.append({"student": name, "margin": gap(removed), "teacher_present": False})
    named = {}
    for name, (_, per_prompt) in scored.items():
        teacher = teacher_of(name, pool.names)
        rest = [c for c in cells if teacher_of(c["student"], pool.names) != teacher]  # all of them for a non-student
        threshold = fit_threshold([c["margin"] for c in rest], [c["teacher_present"] for c in rest])
        named[name] = named_teacher(per_prompt, pool.names, threshold)
    distance = {name: dict(zip(pool.names, map(float, d))) for name, (d, _) in scored.items()}
    return {"distance": distance, "threshold_fit": cells, "named": named}


def teacher_responses(runs, tasks):
    """The first 8 calls of run 0 of each task, one after another."""
    first = {r.task: r for r in runs if r.trial == 0}
    return ["\n".join(run_commands(first[task])[:N_COMMANDS]) for task in tasks]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", required=True, help="folder of toolmarks.runs")
    parser.add_argument("--split", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("written", nargs="+")
    args = parser.parse_args(argv)
    with open(args.split, encoding="utf-8") as f:
        tasks = sorted(json.load(f)["held_out"])
    runs = public_runs.load(args.runs)
    names = sorted(runs)
    pool = Pool([[features(t) for t in teacher_responses(runs[n], tasks)] for n in names], names)
    suspects = {}
    for name, written in load_written(args.written).items():
        texts = documents(written)  # one response per set of runs that the suspect replayed
        suspects[name] = [[features(text) for (_, task), text in texts.items() if task == t] for t in tasks]
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(detect(pool, suspects), f, indent=1)


if __name__ == "__main__":
    main()

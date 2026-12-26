"""Tokens -> characters: which characters of a tool call a token covers, and the bits per character of a model.

The bits of a token, -log2 p, are shared equally by its characters in the text that the model read. Tokens differ from
model to model and characters do not, so every model gets one array over the same characters, with NaN where the model
has no value. ``toolmarks.rows`` stores the characters of each token in the row, so the reader only adds log-probabilities.
"""

import json
from bisect import bisect_left, bisect_right
from itertools import groupby

import numpy as np

# How a template can write a string.
SPELLINGS = (
    str,
    lambda s: json.dumps(s, ensure_ascii=False)[1:-1],
    lambda s: json.dumps(s)[1:-1],
    lambda s: repr(s)[1:-1],
)


def calls(messages):
    """The string of every tool call of a run, in order."""
    return [call["function"]["arguments"]["command"] for message in messages for call in message.get("tool_calls") or []]


def spelled_lengths(command, written):
    """The length of each character of the command in ``written``, the command as the template wrote it. None if it is
    written in no known way."""
    for spell in SPELLINGS:
        if spell(command) == written:
            length = {c: len(spell(command + c)) - len(written) for c in set(command)}
            return [length[c] for c in command]
    return None


def covered_characters(call, lengths, start, offsets, first):
    """[token index, call, first character, end, share] for the tokens from ``first`` on that start in the call.

    share is the part of the bits of the token that each of these characters gets: its length in the token over the
    length of the token, both in characters of the text. A token has a second entry where the share changes.
    """
    edges = np.concatenate([[start], start + np.cumsum(lengths)]).tolist()
    out = []
    for token in range(first, len(offsets)):
        a, b = offsets[token]
        if a >= edges[-1]:
            break
        inside = range(bisect_right(edges, a) - 1, min(bisect_left(edges, b), len(lengths)))
        for length, group in groupby(inside, key=lambda c: min(b, edges[c + 1]) - max(a, edges[c])):
            group = list(group)
            out.append([token, call, group[0], group[-1] + 1, length / (b - a)])
    return out


def byte_offsets(pieces):
    """The (start, end) characters of each token from its bytes. A token covers every character it has a byte of."""
    raw = np.frombuffer(b"".join(pieces), dtype=np.uint8)
    character = np.cumsum((raw & 0xC0) != 0x80) - 1  # continuation bytes stay with their character
    ends = np.cumsum([len(piece) for piece in pieces])
    starts = ends - [len(piece) for piece in pieces]
    return list(zip(character[starts].tolist(), (character[ends - 1] + 1).tolist()))


def held_out_runs(runs, split):
    """The first run (trial 0) of every held-out task: set of runs by set of runs, the tasks sorted."""
    for own in runs.values():
        first = {run.task: run for run in own if run.trial == 0}
        yield from (first[task] for task in sorted(split["held_out"]))


class Layout:
    """The characters of all held-out tool calls, numbered in the order set of runs, task (sorted), call."""

    def __init__(self, runs, split):
        self._places, self.size = {}, 0
        for run in held_out_runs(runs, split):
            for call, text in enumerate(calls(run.messages)):
                self._places[run.run_set, run.task, call] = slice(self.size, self.size + len(text))
                self.size += len(text)

    def slice(self, run_set, task, call):
        """The characters of one call, as a slice into an array of bits per character."""
        return self._places[run_set, task, call]

    def mask(self, run_sets=None, tasks=None):
        """True on the characters of these sets of runs and tasks. None stands for all of them."""
        out = np.zeros(self.size, dtype=bool)
        for (run_set, task, _), place in self._places.items():
            out[place] = (run_sets is None or run_set in run_sets) and (tasks is None or task in tasks)
        return out


def character_bits(rows, logprobs, layout):
    """Bits per character of one model, a float32 array of ``layout.size`` with NaN where the model has no value.

    rows: held-out rows of ``toolmarks.rows``. logprobs: for each row, the log-probability (nats) of the token of each
    entry of ``row["chars"]``. A character that several tokens touch (a multi-byte character, or one that the chat
    template writes as an escape) gets a share of each of them.
    """
    bits, covered = np.zeros(layout.size), np.zeros(layout.size, dtype=bool)
    for row, lp in zip(rows, logprobs, strict=True):
        if not row["chars"]:
            continue
        _, call, start, end, share = np.array(row["chars"], dtype=np.float64).T
        first = np.array([layout.slice(row["run_set"], row["task"], int(c)).start for c in call]) + start.astype(int)
        n = (end - start).astype(int)
        at = np.arange(n.sum()) + np.repeat(first - (np.cumsum(n) - n), n)
        np.add.at(bits, at, np.repeat(-np.asarray(lp, dtype=np.float64) / np.log(2) * share, n))
        covered[at] = True
    return np.where(covered, bits, np.nan).astype(np.float32)


def save(path, bits, model, run_sets):
    """Write the bits per character of a model, its name and the sets of runs it read to an npz file."""
    np.savez_compressed(path, bits=bits, model=model, run_sets=run_sets)


def load(path):
    """(bits per character, model, sets of runs) from an npz file of ``save``."""
    with np.load(path) as f:
        return f["bits"], str(f["model"]), f["run_sets"].tolist()

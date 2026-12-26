import json

import numpy as np
import pytest

from toolmarks import align
from toolmarks.runs import Run, chat


def runs_and_split():
    texts = {"a": {"t2": ["ls -la", "pwd"], "t1": ["cat x"]}, "b": {"t2": ["id"], "t1": []}}
    runs = {
        name: [
            Run(name, task, trial, chat("task", [(c + "!" * trial, "") for c in own]))
            for trial in (1, 0)
            for task, own in tasks.items()
        ]
        for name, tasks in texts.items()
    }
    return runs, {"train": [], "held_out": ["t2", "t1"]}


def test_layout_takes_the_first_runs_with_the_tasks_sorted():
    layout = align.Layout(*runs_and_split())
    assert layout.size == 5 + 6 + 3 + 2
    assert layout.slice("a", "t1", 0) == slice(0, 5)
    assert layout.slice("a", "t2", 1) == slice(11, 14)
    assert layout.mask(run_sets=["b"]).nonzero()[0].tolist() == [14, 15]
    assert layout.mask(run_sets=["a"], tasks=["t1"]).sum() == 5
    assert layout.mask().all()


@pytest.mark.parametrize(
    "command, written, lengths",
    [
        ('a"\n', 'a"\n', [1, 1, 1]),
        ('a"\né', 'a\\"\\né', [1, 2, 2, 1]),
        ("é\n", "\\u00e9\\n", [6, 2]),
        ("\"'\n", "\"\\'\\n", [1, 2, 2]),
        ("a b", "a_b", None),
    ],
)
def test_spelled_lengths(command, written, lengths):
    assert align.spelled_lengths(command, written) == lengths


def test_a_token_shares_its_bits_by_length():
    # the text: 5 characters, then a"b as a JSON string, then "}
    offsets = [(0, 5), (5, 7), (7, 10), (10, 11)]
    assert align.covered_characters(0, [1, 2, 1], 5, offsets, 1) == [[1, 0, 0, 2, 1 / 2], [2, 0, 1, 3, 1 / 3]]
    assert align.covered_characters(0, [1, 2, 1], 5, [(5, 8)], 0) == [[0, 0, 0, 1, 1 / 3], [0, 0, 1, 2, 2 / 3]]


def test_byte_offsets_give_a_split_character_to_each_of_its_tokens():
    assert align.byte_offsets([b"a", "é".encode()[:1], "é".encode()[1:] + b"b"]) == [(0, 1), (1, 2), (1, 3)]


def test_character_bits(tmp_path):
    layout = align.Layout(*runs_and_split())
    row = {"run_set": "a", "task": "t2", "chars": [[7, 0, 0, 2, 0.5], [8, 0, 1, 2, 1.0], [12, 1, 0, 3, 0.25]]}
    empty = {"run_set": "b", "task": "t1", "chars": []}
    bits = align.character_bits([json.loads(json.dumps(row)), empty], [-np.log(2) * np.array([1, 2, 4]), np.zeros(0)], layout)
    want = np.full(layout.size, np.nan)
    want[5:7], want[11:14] = [0.5, 2.5], 1
    np.testing.assert_allclose(bits, want, rtol=1e-6)
    assert bits.dtype == np.float32
    align.save(tmp_path / "m.npz", bits, "m", ["a", "b"])
    back, model, run_sets = align.load(tmp_path / "m.npz")
    np.testing.assert_array_equal(back, bits)
    assert (model, run_sets) == ("m", ["a", "b"])

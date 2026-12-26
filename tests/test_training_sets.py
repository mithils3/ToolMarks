import json
import random
import sys
import types

import pytest

from toolmarks import training_sets as T


def run(task, trial, *calls):
    """A run whose calls are strings; the fake encoder counts one token per character."""
    messages = [{"role": "user", "content": "task"}]
    for i, call in enumerate(calls):
        messages.append({"role": "assistant", "content": "", "tool_calls": [{"id": str(i), "function": {"arguments": call}}]})
    return types.SimpleNamespace(task=task, trial=trial, messages=messages)


class FakeEncoder:
    def __init__(self, model=None):
        pass

    def encode(self, messages, max_tokens=131072):
        n = sum(len(c["function"]["arguments"]) for m in messages for c in m.get("tool_calls", []))
        return {"command_tokens": list(range(n))}


def fake_runs():
    rng = random.Random(0)
    return {
        name: [run(f"task_{t:02d}", trial, "x" * rng.randint(*lengths)) for t in range(20) for trial in range(4)]
        for name, lengths in (("short", (40, 80)), ("middle", (60, 120)), ("long", (80, 200)))
    }


def test_split_needs_a_call_in_the_first_run_of_every_set():
    runs = {
        "a": [run(t, 0, "x") for t in "stuvw"] + [run("z", 1, "x")],
        "b": [run(t, 0, "x") for t in "stuvz"] + [run("w", 0), run("w", 1, "x")],
    }
    split = T.split_tasks(runs)
    assert sorted(split["train"] + split["held_out"]) == list("stuv")
    assert len(split["train"]) == 2
    assert split == T.split_tasks(runs)


def test_tokens_are_counted_for_the_asked_tasks_only():
    runs = {"a": [run("s", 0, "xx", "x"), run("s", 1), run("t", 0, "x")]}
    assert T.command_tokens(runs, ["s"], FakeEncoder()) == {"a": {("s", 0): 3}}


def test_walk_matches_the_shortest_set_and_keeps_the_rest_for_the_last_step():
    tokens = {"long": {("s", 0): 25, ("s", 1): 25}, "short": {("s", 0): 10, ("s", 1): 10}}
    assert T.walk(tokens, 7) == [{"short": [("s", 0), ("s", 1)], "long": [("s", 0)]}]


@pytest.mark.parametrize("seed", [1, 2])
def test_every_set_reaches_the_dose_at_the_same_step(seed):
    tokens = T.command_tokens(fake_runs(), [f"task_{t:02d}" for t in range(20)], FakeEncoder())
    order_seed, sets = T.find_walk(tokens, 1500, seed)
    assert order_seed >= 7 + 1000 * (seed - 1)
    assert T.find_walk(tokens, 1500, seed)[1] == sets
    assert list(sets) == list(tokens)
    assert len({len(steps) for steps in sets.values()}) == 1
    for name, steps in sets.items():
        keys = [key for step in steps for key in step]
        assert all(steps) and len(keys) == len(set(keys))
        assert abs(sum(tokens[name][key] for key in keys) - 1500) <= 30


def test_a_dose_that_no_order_reaches_raises(monkeypatch):
    monkeypatch.setattr(T, "TRIES", 3)
    with pytest.raises(ValueError):
        T.find_walk({"a": {("s", 0): 10}, "b": {("s", 0): 10}}, 100, 1)


def test_command_line_writes_the_split_and_one_file_per_seed(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "toolmarks.rows", types.SimpleNamespace(Encoder=FakeEncoder))
    monkeypatch.setattr(T, "load", lambda folder: fake_runs())
    monkeypatch.setattr(T, "RUN_SETS", ["short", "middle", "long"])
    T.main(["--runs", "unused", "--model", "m", "--tokens", "1500", "--seeds", "1", "2", "--out", str(tmp_path)])
    split = json.loads((tmp_path / "split.json").read_text())
    assert (len(split["train"]), len(split["held_out"])) == (10, 10)
    for seed in (1, 2):
        sets = json.loads((tmp_path / f"seed{seed}.json").read_text())
        assert set(sets) == {"short", "middle", "long"}
        assert {task for steps in sets.values() for step in steps for task, _ in step} <= set(split["train"])


def test_command_line_stops_when_a_set_of_runs_is_missing(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "toolmarks.rows", types.SimpleNamespace(Encoder=FakeEncoder))
    monkeypatch.setattr(T, "load", lambda folder: fake_runs())
    monkeypatch.setattr(T, "RUN_SETS", ["short", "middle", "long", "other"])
    with pytest.raises(SystemExit):
        T.main(["--runs", "d", "--model", "m", "--tokens", "1500", "--seeds", "1", "--out", str(tmp_path)])
    assert "lacks other" in capsys.readouterr().err

"""The split of the tasks into training and held-out tasks, and the runs that each student trains on.

The students differ only in their teacher: all train on the same tasks, for the same number of optimizer steps, on the same
number of tool-call tokens (within 2%). Tool-call tokens are the tokens of the calls alone, one more token after each call
included, counted after a run is cut at the length limit. The set of runs with the fewest of them on the training tasks sets
the order: it takes one run of each task in a shuffled order, first trials first, and every other set takes runs of the same
task until it has as many tokens. A step ends when every other set has taken a run. The sets are chosen jointly, so all of
them must be present: leaving one out changes the runs of every student. Students of other base models train on the runs
chosen here for Qwen3.5-9B, so --model stays the same for them.

  python -m toolmarks.training_sets --runs DIR --model Qwen/Qwen3.5-9B --tokens 110000 --seeds 1 2 3 4 5 --out DIR
"""

import argparse
import json
import random
from pathlib import Path

from toolmarks.runs import RUN_SETS, load

SPLIT_SEED = 20261029
BAND = 0.02  # every student ends within this fraction of the target number of tool-call tokens
TRIES = 5000  # task orders tried for one seed before giving up


def has_call(run):
    return any(message.get("tool_calls") for message in run.messages)


def split_tasks(runs):
    """{"train": tasks, "held_out": tasks}. A task counts if every set of runs has a tool call in its first run (trial 0) of it.
    A seeded shuffle of those tasks gives the training tasks (the first half, rounded down) and the held-out tasks (the rest)."""
    pool = sorted(set.intersection(*({r.task for r in rs if r.trial == 0 and has_call(r)} for rs in runs.values())))
    order = random.Random(SPLIT_SEED).sample(pool, len(pool))
    half = len(order) // 2
    return {"train": sorted(order[:half]), "held_out": sorted(order[half:])}


def command_tokens(runs, tasks, encoder):
    """{run_set: {(task, trial): tool-call tokens}} of the runs on `tasks`, all trials, after the length cut of `encoder`."""
    keep = set(tasks)
    return {
        name: {(r.task, r.trial): len(encoder.encode(r.messages)["command_tokens"]) for r in rs if r.task in keep and has_call(r)}
        for name, rs in runs.items()
    }


def walk(tokens, order_seed):
    """The steps of one pass, in the task order of `order_seed`, through the runs of the set with the fewest tool-call tokens.
    A step is {run_set: [(task, trial), ...]}. The runs of a step that is still open when the pass ends join the step before."""
    first, *others = sorted(tokens, key=lambda name: sum(tokens[name].values()))  # ties keep the order of the sets
    tasks = sorted({task for runs in tokens.values() for task, _ in runs})
    random.Random(order_seed).shuffle(tasks)
    queues = {name: {task: [] for task in tasks} for name in others}
    for name in others:
        for task, trial in sorted(tokens[name], key=lambda key: key[1]):
            queues[name][task].append((task, trial))
    have = dict.fromkeys(others, 0)
    target = 0
    steps, step = [], {name: [] for name in tokens}
    for trial in sorted({trial for _, trial in tokens[first]}):
        for task in tasks:
            if (task, trial) not in tokens[first]:
                continue
            target += tokens[first][task, trial]
            step[first].append((task, trial))
            for name in others:
                while have[name] < target and queues[name][task]:
                    key = queues[name][task].pop(0)
                    have[name] += tokens[name][key]
                    step[name].append(key)
            if all(step[name] for name in others):
                steps.append(step)
                step = {name: [] for name in tokens}
    if steps:
        for name, keys in step.items():
            steps[-1][name] += keys
    return steps


def steps_to_dose(steps, tokens, dose):
    """The first number of steps after which every set is within BAND of `dose` tokens, or None if one passes the band first."""
    have = dict.fromkeys(tokens, 0)
    for number, step in enumerate(steps, 1):
        for name, keys in step.items():
            have[name] += sum(tokens[name][key] for key in keys)
        if all(abs(n - dose) <= BAND * dose for n in have.values()):
            return number
        if any(n > dose * (1 + BAND) for n in have.values()):
            return None
    return None


def find_walk(tokens, dose, seed):
    """(order seed, {run_set: steps}) of student seed `seed` (1, 2, ...): the first task order, counting up from
    7 + 1000 * (seed - 1), in which all sets reach the band at the same step."""
    used = {name: {key: n for key, n in runs.items() if n > 0} for name, runs in tokens.items()}
    start = 7 + 1000 * (seed - 1)
    for order_seed in range(start, start + TRIES):
        steps = walk(used, order_seed)
        number = steps_to_dose(steps, used, dose)
        if number:
            return order_seed, {name: [step[name] for step in steps[:number]] for name in used}
    raise ValueError(f"no task order from {start} to {start + TRIES - 1} brings every set within {BAND:.0%} of {dose} tokens")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Write the task split and the training runs of each student.")
    ap.add_argument("--runs", required=True, help="folder written by toolmarks.runs")
    ap.add_argument("--model", required=True, help="model whose tokenizer and chat template count the tokens")
    ap.add_argument("--tokens", type=int, required=True, help="tool-call tokens per student")
    ap.add_argument("--seeds", type=int, nargs="+", required=True, help="student seeds, from 1")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    from toolmarks.rows import Encoder  # here, so that choosing runs does not need transformers

    runs = load(args.runs)
    if missing := [name for name in RUN_SETS if name not in runs]:
        ap.error(f"{args.runs} lacks {', '.join(missing)}: the runs are chosen jointly, so every set must be there")
    split = split_tasks(runs)
    tokens = command_tokens(runs, split["train"], Encoder(args.model))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "split.json").write_text(json.dumps(split, indent=1))
    print(f"{len(split['train'])} training tasks, {len(split['held_out'])} held-out tasks")
    for seed in args.seeds:
        order_seed, sets = find_walk(tokens, args.tokens, seed)
        (args.out / f"seed{seed}.json").write_text(json.dumps(sets))
        totals = [sum(tokens[name][key] for step in steps for key in step) for name, steps in sets.items()]
        print(
            f"seed {seed}: task order {order_seed}, {len(next(iter(sets.values())))} steps, "
            f"{min(totals)} to {max(totals)} tool-call tokens per student"
        )


if __name__ == "__main__":
    main()

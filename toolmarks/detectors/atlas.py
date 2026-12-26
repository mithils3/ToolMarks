"""ATLAS (Ko et al., arXiv 2610.19583): under which model family's distilled condition is the suspect's text likeliest.

One condition per family (Claude, GPT, Gemini) is trained on Qwen2.5-7B with the authors' code, which has no license
and is not included here: clone https://github.com/komseok0109/ATLAS at commit 93c1b15d. The training texts are all
trials of the training tasks: the 13 sets of runs for Claude and GPT, and the public runs of two Gemini models. A score
is the mean token log-likelihood under a condition minus the one under the untrained model, z-scored by the texts of
five reference models outside the three families. The authors give a text to the family with the largest z-score, and
a model to the family with the largest share of its texts.

    python -m toolmarks.detectors.atlas data --runs DIR --split split.json --gemini DIR --out texts.jsonl
    python -m toolmarks.detectors.atlas train --repo ATLAS --data texts.jsonl --base QWEN2.5-7B --out CKPT
    PYTHONPATH=ATLAS/src python -m toolmarks.detectors.atlas score --base QWEN2.5-7B --checkpoint CKPT/ep5 \\
        --out atlas.json WRITTEN.jsonl ...

QWEN2.5-7B: Qwen/Qwen2.5-7B at revision d149729398750b98c0af14eb82c78cfe92750796.
WRITTEN: the files of ``write_commands``, the five reference models among them.
"""

import argparse
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np

from toolmarks import runs as public_runs
from toolmarks.detectors.write_commands import body, common_commands, documents, load_written, run_commands

FAMILIES = ("claude", "gpt", "gemini")  # the order of the conditions
COMPANIES = {"Anthropic": "claude", "OpenAI": "gpt"}
Z_REFERENCE = ("EXAONE-4.0.1-32B", "EXAONE-4.5-33B", "granite-4.0-h-small", "LFM2-24B-A2B", "Mistral-Medium-3.5-128B")
MAX_TOKENS = 512
PREFIX_LENGTH = 1
SCORE_BATCH = 4
GEMINI_RUNS = {
    name: f"{folder}/trajectories/{model}_high_banking_knowledge_gpt-5.2_4trials.json"
    for name, folder, model in [
        ("gemini-2.5-pro", "gemini-2-5-pro_sierra_2026-05-05", "gemini-2.5-pro"),
        ("gemini-3.1-pro", "gemini-3-1-pro-preview_sierra_2026-05-05", "gemini-3.1-pro-preview"),
    ]
}
# Arguments of the authors' src/atlas/train.py. The effective batch is 4 x 32 = 128.
TRAIN_ARGS = (
    "--sources claude gpt gemini --per_class 0 --batch_size 4 --grad_accum 32 --epochs 5 --lr 1e-4 --lam_sft 0.3 "
    f"--lora_r 16 --lora_alpha 32 --prefix_len {PREFIX_LENGTH} --per_source_lora_b --max_len {MAX_TOKENS} --grad_ckpt "
    "--seed 42 --save_each_epoch --no_wandb"
).split()


def gemini_runs(folder):
    """{name: {(trial, task): commands}} of the two Gemini files, downloaded to the folder if they are not there."""
    Path(folder).mkdir(parents=True, exist_ok=True)
    out = {}
    for name, url in GEMINI_RUNS.items():
        path = Path(folder) / f"{name}.json"
        if not path.exists():
            urllib.request.urlretrieve(public_runs.BASE_URL + url, path)
        out[name] = {key: [body(c) for c, _ in calls] for key, (_, calls) in public_runs.read_public(path).items()}
    return out


def training_texts(runs, split, gemini):
    """One text per run with a call: its calls, one after another. split: "train" or "test" by the task.

    runs: {run set: [Run]}; gemini: the output of gemini_runs.
    """
    sets = {name: {(r.trial, r.task): run_commands(r) for r in of_set} for name, of_set in runs.items()} | gemini
    part = {task: "train" for task in split["train"]} | {task: "test" for task in split["held_out"]}
    rows = []
    for name, by_key in sets.items():
        family = name.split("-")[0]
        for (trial, task), commands in sorted(by_key.items()):
            if task in part and commands:
                rows.append({"text": "\n".join(commands), "source": family, "split": part[task], "id": f"{name}|{task}|{trial}"})
    return rows


def train(repo, data, base, out):
    """Runs the authors' training on one GPU."""
    repo, data, base, out = (os.path.abspath(p) for p in (repo, data, base, out))
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node=1",
        "src/atlas/train.py",
        "--data",
        data,
        "--base_model",
        base,
        "--out",
        out,
        *TRAIN_ARGS,
    ]
    subprocess.run(command, cwd=repo, env=os.environ | {"PYTHONPATH": os.path.join(repo, "src")}, check=True)


def load_model(base, checkpoint):
    """The authors' ATLASModel with the trained conditions; their src folder has to be on PYTHONPATH."""
    import torch
    from atlas.model import ATLASModel

    with open(os.path.join(checkpoint, "adapter_config.json")) as f:
        config = json.load(f)
    model = ATLASModel(
        base,
        list(FAMILIES),
        per_source_lora_b=True,
        prefix_len=PREFIX_LENGTH,
        lora_r=config["r"],
        lora_alpha=config["lora_alpha"],
        target_modules=tuple(config["target_modules"]),
    )
    model.load_weights(checkpoint)
    return model.to("cuda" if torch.cuda.is_available() else "cpu").eval()


def token_logprobs(model, texts):
    """Arrays (texts, conditions, tokens) under the conditions, (texts, tokens) under the untrained model, and the mask."""
    import torch

    encoded = model.tokenizer(texts, truncation=True, max_length=MAX_TOKENS, padding=True, return_tensors="pt")
    ids, attention = encoded["input_ids"].to(model.device), encoded["attention_mask"].to(model.device)
    with torch.no_grad():
        conditional = model._theta_pass(ids, attention).float()
        with model.model.disable_adapter():
            hidden = model._backbone(input_ids=ids, attention_mask=attention)
            logprobs = torch.log_softmax(model._lm_head(hidden).float(), dim=-1)
            untrained = logprobs.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    return conditional.cpu().numpy(), untrained.cpu().numpy(), attention[:, 1:].bool().cpu().numpy()


def relative_scores(conditional, untrained, mask):
    """(texts, conditions): the mean token log-likelihood under each condition minus that under the untrained model."""
    return np.array(
        [
            np.asarray(c, float)[:, m].mean(axis=1) - np.asarray(u, float)[m].mean()
            for c, u, m in zip(conditional, untrained, mask)
        ]
    )


def score_texts(model, texts):
    return np.concatenate(
        [relative_scores(*token_logprobs(model, texts[i : i + SCORE_BATCH])) for i in range(0, len(texts), SCORE_BATCH)]
    )


def family_summary(scores):
    """scores: {model: relative scores of its texts}. {model: {"share", "mean_z"}}.

    z uses the mean and sample standard deviation of the texts of the five reference models. share: of the texts, per
    family with the largest z. mean_z: the mean z of the Claude condition for Anthropic and of the GPT one for OpenAI.
    """
    reference = np.concatenate([scores[m] for m in Z_REFERENCE])
    mu, sd = reference.mean(axis=0), reference.std(axis=0, ddof=1)
    out = {}
    for model, relative in scores.items():
        z = (relative - mu) / sd
        share = np.bincount(z.argmax(axis=1), minlength=len(FAMILIES)) / len(z)
        out[model] = {
            "share": dict(zip(FAMILIES, share.tolist())),
            "mean_z": {c: float(z[:, FAMILIES.index(f)].mean()) for c, f in COMPANIES.items()},
        }
    return out


def their_rule(share):
    """The family with the largest share. There is no threshold, so every model gets a family."""
    return max(FAMILIES, key=share.get)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    steps = parser.add_subparsers(dest="step", required=True)
    for step, names in (("data", "runs split gemini out"), ("train", "repo data base out"), ("score", "base checkpoint out")):
        sub = steps.add_parser(step)
        for name in names.split():
            sub.add_argument(f"--{name}", required=True)
        if step == "score":
            sub.add_argument("written", nargs="+")
    args = parser.parse_args(argv)
    if args.step == "train":
        train(args.repo, args.data, args.base, args.out)
    elif args.step == "data":
        with open(args.split, encoding="utf-8") as f:
            split = json.load(f)
        rows = training_texts(public_runs.load(args.runs), split, gemini_runs(args.gemini))
        with open(args.out, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(row) + "\n" for row in rows)
    else:
        suspects = load_written(args.written)
        shared = common_commands(suspects)  # the paper took the seed-1 students into this set too
        model = load_model(args.base, args.checkpoint)
        all_commands, shared_commands = (
            family_summary({n: score_texts(model, list(documents(w, keep).values())) for n, w in suspects.items()})
            for keep in (None, shared)
        )
        for name, summary in all_commands.items():
            summary["mean_z_shared_commands"] = shared_commands[name]["mean_z"]
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(all_commands, f, indent=1)


if __name__ == "__main__":
    main()

"""Log-probabilities of a model on the tool calls of the held-out runs, saved as bits per character.

The model reads each run in one forward pass, and the log-probability of every token that overlaps a tool call is
kept. There are two backends:

- torch, for the students: bfloat16 body, float32 output layer, the model's logits scaling, one run at a time.
- vllm, for reference and public models: prompt log-probabilities at the precision of the released weights, with
  no prefix caching.

``data/reading_settings.csv`` holds, for each reference and public model, the longest prompt in tokens (a longer run
is cut there) and the vLLM arguments it needs beyond the defaults.
"""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from toolmarks import align, runs
from toolmarks.rows import MAX_READ_TOKENS, cut

SETTINGS = Path(__file__).resolve().parent.parent / "data" / "reading_settings.csv"
CHUNK = 1024  # positions per product with the output layer
BATCH_TOKENS = 600_000  # prompt tokens per call of vLLM, to bound the memory of the returned log-probabilities


def settings(model):
    """The row of data/reading_settings.csv for a Hub id, or for a model folder that has the model's name, or {}."""
    name = Path(model).name if Path(model).is_dir() else None
    with open(SETTINGS, newline="") as f:
        rows = csv.DictReader(f)
        return next((r for r in rows if model == r["hub_id"] or name in (r["model"], Path(r["hub_id"]).name)), {})


@torch.no_grad()
def token_logprobs(lm, row):
    """The log-probability (nats, float32) of the token of each entry of ``row["chars"]``, from one pass over the run."""
    device = lm.get_output_embeddings().weight.device
    ids = torch.tensor(row["ids"], dtype=torch.long, device=device)
    hidden = lm.base_model(input_ids=ids[None], use_cache=False).last_hidden_state[0]
    # A float32 copy of the output matrix: a bfloat16 product would round a logit between 16 and 32 to 0.125.
    head = lm.get_output_embeddings().weight.float()
    scale = float(getattr(lm.config, "logits_scaling", None) or 1.0)
    positions = torch.tensor([c[0] for c in row["chars"]], dtype=torch.long, device=device)
    out = np.empty(len(positions), dtype=np.float32)
    for start in range(0, len(positions), CHUNK):
        at = positions[start : start + CHUNK]
        logits = hidden[at - 1].float() @ head.T / scale
        lp = logits.gather(1, ids[at, None]) - torch.logsumexp(logits, -1, keepdim=True)
        out[start : start + CHUNK] = lp[:, 0].cpu().numpy()
    return out


def torch_read(model, rows):
    """One array of log-probabilities per row, from transformers."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    lm = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
    return [token_logprobs(lm, row) for row in rows]


def batches(rows):
    """Consecutive groups of rows of about BATCH_TOKENS prompt tokens."""
    batch, size = [], 0
    for row in rows:
        batch.append(row)
        size += len(row["ids"])
        if size >= BATCH_TOKENS:
            yield batch
            batch, size = [], 0
    if batch:
        yield batch


def engine_arguments(model, longest):
    """The arguments of ``vllm.LLM``; environment variables that a model needs are set here."""
    own = settings(model)
    extra = json.loads(own.get("settings") or "{}")
    os.environ.update(extra.pop("env", {}))
    arguments = dict(
        model=model,
        max_model_len=longest + 8,
        tensor_parallel_size=torch.cuda.device_count() or 1,
        enable_prefix_caching=False,
        seed=0,
        gpu_memory_utilization=0.85,
        max_num_batched_tokens=8192,
    )
    if model == own.get("hub_id") and own.get("revision"):
        arguments.update(revision=own["revision"], code_revision=own["revision"])
    return {**arguments, **extra}


def vllm_read(model, rows, options=None):
    """One array of log-probabilities per row, from the prompt log-probabilities of vLLM."""
    arguments = {**engine_arguments(model, max(len(row["ids"]) for row in rows)), **(options or {})}
    from vllm import LLM, SamplingParams

    llm = LLM(**arguments)
    params = SamplingParams(max_tokens=1, prompt_logprobs=0, detokenize=False)
    out = []
    for batch in batches(rows):
        results = llm.generate([{"prompt_token_ids": row["ids"]} for row in batch], params)
        for row, result in zip(batch, results):
            lp = np.array([result.prompt_logprobs[c[0]][row["ids"][c[0]]].logprob for c in row["chars"]], dtype=np.float32)
            if not np.isfinite(lp).all():
                raise ValueError(f"{row['run_set']} {row['task']}: a log-probability is not finite")
            out.append(np.minimum(lp, 0))  # rounding in the engine can give a value just above 0
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Hub id or folder")
    parser.add_argument("--rows", required=True, help="held-out rows of this model's tokenizer (toolmarks.rows)")
    parser.add_argument("--runs", required=True, help="folder of the runs (toolmarks.runs)")
    parser.add_argument("--split", required=True, help="split.json (toolmarks.training_sets)")
    parser.add_argument("--out", required=True, help="the npz file of bits per character")
    parser.add_argument("--backend", choices=("torch", "vllm"), default="torch")
    parser.add_argument(
        "--vllm-options",
        type=json.loads,
        help="arguments of vllm.LLM as JSON, for example "
        """'{"gpu_memory_utilization": 0.5, "max_num_batched_tokens": 2048}' on a GPU with 24 GB, """
        """or '{"trust_remote_code": true}'""",
    )
    args = parser.parse_args()
    all_runs = runs.load(args.runs)
    layout = align.Layout(all_runs, json.loads(Path(args.split).read_text()))
    max_tokens = int(settings(args.model).get("max_tokens") or MAX_READ_TOKENS)
    with open(args.rows) as f:
        rows = [cut(json.loads(line), max_tokens) for line in f]
    logprobs = torch_read(args.model, rows) if args.backend == "torch" else vllm_read(args.model, rows, args.vllm_options)
    bits = align.character_bits(rows, logprobs, layout)
    read_sets = {row["run_set"] for row in rows}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    align.save(args.out, bits, Path(args.model).name, [name for name in all_runs if name in read_sets])


if __name__ == "__main__":
    main()

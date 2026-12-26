"""Fine-tune one student on the tool calls of one teacher.

    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -m toolmarks.train --model Qwen/Qwen3.5-9B \\
        --rows rows/claude-opus-5.jsonl --seed 1 --out students/claude-opus-5-s1

The variable, set as in the paper, lets PyTorch reuse GPU memory between runs of different lengths.

All weights train, for one pass over the rows of ``toolmarks.rows``. One optimizer step takes the runs that share a
``step``: each run is a batch of its own, the gradients add up, and the loss is the mean over all tokens of the step that
carry a loss. These are the tokens of the tool calls, so the prompt and the tool results only serve as context.

The optimizer is the 8-bit AdamW of torchao at a constant learning rate. The weights are bf16, and after each update
torchao rounds them stochastically, up or down in proportion to the distance. This rounding is the only random part of
the training, and ``--seed k`` seeds it with 41 + k.

The same script trains Qwen3.5-9B, Granite-4.2-8B and Nemotron-3-Nano-4B on one GPU. Install flash-linear-attention for
Qwen3.5 and mamba-ssm for Nemotron: without them transformers falls back to PyTorch versions of the recurrent layers,
which are slow, and Nemotron's does not fit the longest runs in memory.

Simplified from the training code of the paper, with the same update up to floating-point rounding:

- Gradient checkpointing is that of transformers, and ``save_on_cpu`` of PyTorch keeps the layer inputs in host memory. For
  Granite, the paper's code moved only as many layers as the length of the run required, and it kept the attention outputs
  for the backward pass.
- The MLPs see the whole run at once. The paper's code applied them to 8,192 tokens at a time, which lowers the peak memory.
- flash-linear-attention tunes its kernels again for each new run length, which costs time. The paper's code tuned them once.
- The student is saved with ``save_pretrained``, as a text model. The paper's code wrote the weights back into the files of the
  base model, next to the unused vision weights of Qwen3.5.

The Qwen3.5-27B students do not fit on one GPU, and this script does not train them. The paper split the model over 4 GPUs
with the ``fully_shard`` of PyTorch (FSDP2), divided the runs of a step among the GPUs, took the gradient norm over all of
them, and let each GPU update its own part of the weights with the same optimizer.
"""

import argparse
import json
import sys

import torch
from torch.autograd.graph import save_on_cpu
from torch.nn.functional import cross_entropy
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CHUNK = 2048  # tokens that go through the output layer at a time, so that the logits of a run are never all in memory


def read_steps(path):
    """The rows of a training file as a list of optimizer steps, each the list of its runs."""
    steps = {}
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            steps.setdefault(row["step"], []).append(row)
    return [steps[step] for step in sorted(steps)]


def load_model(name):
    """The base model in bf16, ready to train.

    A model class that does not recognize the names in the weight files starts from random weights with only a warning, so a
    missing weight is an error here.
    """
    model, info = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, output_loading_info=True)
    if info["missing_keys"]:
        raise ValueError(f"{name}: no weights for {sorted(info['missing_keys'])}")
    use_long_mamba_scan(model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model.to(DEVICE).train()


def use_long_mamba_scan(model):
    """Make the Mamba layers of Nemotron train on long runs with the kernels of mamba-ssm. Other models stay as they are.

    The scan multiplies positions by the memory stride of ``dt`` in 32-bit integers. transformers passes a slice with a wide
    stride, which overflows after about 122,700 tokens, so ``dt`` is copied to contiguous memory first. The fused kernel,
    which would bypass this scan and also needs causal-conv1d, is switched off.
    """
    module = sys.modules[type(model).__module__]
    if hasattr(module, "mamba2_split_conv1d_scan_combined"):
        scan = module.mamba2_chunk_scan
        module.mamba2_split_conv1d_scan_combined = lambda *args, **kwargs: None
        module.mamba2_chunk_scan = lambda states, dt, *args, **kwargs: scan(states, dt.contiguous(), *args, **kwargs)


def loss_tokens(rows):
    return sum(end - start for row in rows for start, end in row["loss"])


def add_gradients(model, row, n_tokens):
    """Add the gradients of one run to those in memory, and return its summed loss in nats.

    The loss is divided by ``n_tokens``, the loss tokens of the whole step. A token is predicted from the position before it.
    """
    ids = torch.tensor([row["ids"]], device=DEVICE)
    predicted = torch.tensor([i for start, end in row["loss"] for i in range(start, end)], device=DEVICE)
    with save_on_cpu(pin_memory=DEVICE == "cuda"):
        hidden = model.base_model(input_ids=ids, use_cache=False).last_hidden_state[:, predicted - 1]
    head, scale = model.get_output_embeddings(), getattr(model.config, "logits_scaling", 1.0)  # only Granite scales its logits
    inputs, total = hidden.detach().requires_grad_(), 0.0
    for chunk, targets in zip(inputs.split(CHUNK, dim=1), ids[0, predicted].split(CHUNK)):
        nats = cross_entropy(head(chunk)[0].float() / scale, targets, reduction="sum")
        (nats / n_tokens).backward()
        total += nats.item()
    hidden.backward(inputs.grad)
    return total


def train(model, steps, optimizer):
    """One pass over the steps, with the global gradient norm clipped at 1. Prints the mean loss of each step."""
    parameters = list(model.parameters())
    for number, rows in enumerate(steps, start=1):
        n_tokens = loss_tokens(rows)
        nats = sum(add_gradients(model, row, n_tokens) for row in rows if row["loss"])
        norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad()
        print(
            f"step {number}/{len(steps)}: {len(rows)} runs, {n_tokens} tokens, "
            f"loss {nats / n_tokens:.4f}, gradient norm {norm:.3f}",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Hub id or folder of the base model")
    parser.add_argument("--rows", required=True, help="training rows of one set of runs")
    parser.add_argument("--seed", type=int, required=True, help="seed of the student, 1 to 5 in the paper")
    parser.add_argument("--out", required=True, help="folder for the student")
    args = parser.parse_args()

    from torchao.optim import AdamW8bit

    torch.manual_seed(41 + args.seed)
    model = load_model(args.model)
    optimizer = AdamW8bit(model.parameters(), lr=1e-5, betas=(0.9, 0.95), weight_decay=0.01, bf16_stochastic_round=True)
    train(model, read_steps(args.rows), optimizer)
    model.save_pretrained(args.out)
    AutoTokenizer.from_pretrained(args.model).save_pretrained(args.out)


if __name__ == "__main__":
    main()

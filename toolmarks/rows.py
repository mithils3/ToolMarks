"""Runs -> token rows for training and for reading.

    python -m toolmarks.rows training --runs DIR --sets DIR/seed1.json --model M --out DIR
    python -m toolmarks.rows held-out --runs DIR --split DIR/split.json --model M --out FILE.jsonl

A run is written with the chat template of the model, with one tool, ``bash``, whose ``command`` is the string of the
tool call. Two renders, one with the calls and one with a marker in the place of each, give the place of every call in
the text, whatever the template puts around it. A base model reads the rows of the model released from it, so ``--model``
is then the released model.

Chat formats covered:

- templates that write a call as it is (Qwen3.5, Granite 4.2, Gemma 4, GLM, ...), as a JSON string (gpt-oss, EXAONE,
  Llama, Mistral, ...) or as a Python string (LFM2);
- templates that leave tool calls out or refuse them (Qwen2, Gemma 3, DeepSeek-V2): the call is written into the reply
  in the format of Qwen3.5, and its result is a user message;
- templates that take a flat tool description and the arguments as JSON (Apertus);
- Kimi K2, which gets the arguments as a JSON string;
- models without a template that ship a Python encoder instead (DeepSeek-V4 and V4.1);
- tokenizers with their own code and no tokenizer.json (Kimi, Qwen4), whose token bytes give the characters.

The last two run code from the model's repository and need ``--trust-remote-code``. A repository with only a Mistral
tekken.json has to be converted to tokenizer.json and a chat template first.
"""

import argparse
import copy
import importlib.util
import json
from bisect import bisect_left, bisect_right
from pathlib import Path

from huggingface_hub import snapshot_download
from jinja2.exceptions import TemplateError
from tokenizers import Tokenizer
from transformers import AutoTokenizer, PreTrainedTokenizerFast
from transformers.utils import cached_file

from toolmarks import runs as run_files
from toolmarks.align import byte_offsets, calls, covered_characters, held_out_runs, spelled_lengths

MAX_TOKENS = 131_072  # a longer run loses whole steps (a call and its result) from its end
MAX_READ_TOKENS = 100_000  # a held-out run is cut here, also inside a call
BASH = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Execute a bash command",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string", "description": "The bash command to execute"}},
            "required": ["command"],
        },
    },
}
MARK = "ZQXCMD%05dZQX"


def _bash(call_id, command):
    call = {"id": call_id, "type": "function", "function": {"name": "bash", "arguments": {"command": command}}}
    return {"role": "assistant", "content": "", "tool_calls": [call]}


PROBE = [
    {"role": "system", "content": "s"},
    {"role": "user", "content": "u"},
    _bash("c0", "echo \"a b\" \\ x\nls \u00e9 <&>'q'"),
    {"role": "tool", "tool_call_id": "c0", "name": "bash", "content": "a"},
    _bash("c1", "pwd"),
    {"role": "tool", "tool_call_id": "c1", "name": "bash", "content": "b"},
]


def plain_calls(messages):
    """The messages with each call as text in the format of Qwen3.5, and each result as a user message."""
    out = []
    for m in messages:
        if m["role"] == "tool":
            m = {"role": "user", "content": m["content"]}
        elif m["role"] == "assistant":
            text = "<tool_call>\n<function=bash>\n<parameter=command>\n%s\n</parameter>\n</function>\n</tool_call>"
            m = {"role": "assistant", "content": "\n".join(text % command for command in calls([m]))}
        out.append(m)
    return out


def json_arguments(messages):
    """The messages with the arguments of each call as a JSON string."""
    messages = copy.deepcopy(messages)
    for m in messages:
        for call in m.get("tool_calls") or []:
            call["function"]["arguments"] = json.dumps(call["function"]["arguments"], ensure_ascii=False)
    return messages


# (tool description, change to the messages): a model gets the first form in which its template writes the calls.
FORMS = ((BASH, list), (BASH, plain_calls), (BASH["function"], json_arguments))


def forms(model):
    """The forms to try for a model. Kimi K2 gets the arguments of a call as a JSON string: given them as a mapping, its
    template may escape them."""
    return ((BASH, json_arguments),) if "kimi-k2" in str(model).lower() else FORMS


def find_calls(text, marked, n):
    """The (start, end) in ``text`` of the n calls, from the same text with a marker in the place of each."""
    between = []
    for i in range(n):
        before, found, marked = marked.partition(MARK % i)
        if not found:
            raise ValueError(f"call {i} is not in the text of the chat template")
        between.append(before)
    places, start = [], len(between[0])
    for i in range(n):
        end = text.index(between[i + 1], start) if i + 1 < n else len(text) - len(marked)
        places.append((start, end))
        start = end + (len(between[i + 1]) if i + 1 < n else 0)
    return places


def deepseek_encoder(model):
    """The module ``encoding/encoding*.py`` of a DeepSeek repository."""
    folder = model if Path(model).is_dir() else snapshot_download(model, allow_patterns="encoding/*.py")
    paths = list(Path(folder).glob("encoding/encoding*.py"))
    if not paths:
        raise ValueError(f"{model} has no encoding/*.py: give the released model, whose rows its base model reads too")
    path = max(paths)  # encoding_dsv*.py before encoding.py
    spec = importlib.util.spec_from_file_location("deepseek_encoding", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Encoder:
    """The tokenizer and the chat template of a model, by Hub id or folder.

    Token ids come from tokenizer.json itself, because versions of transformers differ in how they rebuild a tokenizer.
    """

    def __init__(self, model, trust_remote_code=False):
        # Without this option, transformers 5 loads a Mistral tokenizer that has no Jinja template.
        mistral = {"fix_mistral_regex": True} if "mistral" in str(model).lower() else {}
        try:
            self.tok = AutoTokenizer.from_pretrained(model, trust_remote_code=trust_remote_code, **mistral)
        except Exception as e:  # transformers 5 rejects some config.json files; the tokenizer needs none
            if not type(e).__name__.startswith("StrictDataclass"):
                raise
            self.tok = PreTrainedTokenizerFast.from_pretrained(model)
        path = cached_file(model, "tokenizer.json", _raise_exceptions_for_missing_entries=False)
        self.fast = Tokenizer.from_file(path) if path else getattr(self.tok, "backend_tokenizer", None)
        self.deepseek = None
        if "deepseek-v4" in str(model).lower():  # also where the repository has a template, which writes calls in another way
            if not trust_remote_code:
                raise ValueError(
                    "DeepSeek-V4 writes its prompts with code from its repository: allow it with --trust-remote-code"
                )
            self.deepseek = deepseek_encoder(model)
        self.form = self._find_form(forms(model))
        self.turn = self._find_turn()

    def render(self, messages, **options):
        """The text of the messages."""
        if self.deepseek:
            system, *rest = json_arguments(messages)
            return self.deepseek.encode_messages([{**system, "tools": [BASH]}, *rest], thinking_mode="chat")
        tool, change = self.form
        options = {"add_generation_prompt": False, **options}  # some tokenizers with their own code add one by default
        return self.tok.apply_chat_template(change(messages), tools=[tool], tokenize=False, **options)

    def example_call(self):
        """A short tool call with the text around it, to see which format was chosen."""
        text = self.render(PROBE)
        start, end = self._places(PROBE, text)[0]
        return text[max(0, start - 60) : end + 40]

    def _places(self, messages, text):
        marked, n = copy.deepcopy(messages), 0
        for m in marked:
            for call in m.get("tool_calls") or []:
                call["function"]["arguments"]["command"] = MARK % n
                n += 1
        return find_calls(text, self.render(marked), n) if n else []

    def _find_form(self, candidates):
        for form in candidates:
            self.form = form
            try:
                text = self.render(PROBE)
                places = self._places(PROBE, text)
            except (TemplateError, TypeError, ValueError):
                continue
            if all(spelled_lengths(command, text[a:b]) for command, (a, b) in zip(calls(PROBE), places)):
                return form
        raise ValueError("the chat template writes tool calls in no known form")

    def _find_turn(self):
        """(characters before a call, characters after it) that belong to the turn of the agent: from the end of the
        generation prompt, with thinking off, to the mark that ends the turn. None if the template writes past turns
        in another way than the turn it asks for; the model can then be read but not trained."""
        if self.deepseek:
            return None
        text, turns = self.render(PROBE), set()
        for i, (start, end) in zip((2, 4), self._places(PROBE, text)):
            try:
                before = self.render(PROBE[:i], add_generation_prompt=True, enable_thinking=False)
            except TemplateError:  # Qwen3.8 refuses to turn thinking off
                return None
            through = self.render(PROBE[: i + 1]).rstrip("\n")
            if not (text.startswith(before) and text.startswith(through)):
                return None
            turns.add((start - len(before), len(through) - end))
        return turns.pop() if len(turns) == 1 else None

    def _tokenize(self, messages):
        """(text, token ids, (start, end) of each token in the text)."""
        text = self.render(messages)
        if self.fast:
            encoded = self.fast.encode(text, add_special_tokens=False)
            return text, encoded.ids, encoded.offsets
        if hasattr(self.tok, "_encode_chat_segments"):  # Kimi K3 and Qwen4 tokenize each part of a message by itself
            tool, change = self.form
            ids = self.tok.apply_chat_template(change(messages), tools=[tool], tokenize=True, add_generation_prompt=False)
            ids = list(ids["input_ids"] if hasattr(ids, "keys") else ids)
        else:
            ids = self.tok.encode(text)
        return text, ids, byte_offsets([self.tok.model.decode_single_token_bytes(i) for i in ids])

    def encode(self, messages, max_tokens=MAX_TOKENS):
        """The token row of a run, after whole steps are cut from its end to fit ``max_tokens``:

        ids             the token ids
        loss            [first, end) token ranges with a loss in training: the whole turn of each call
        command_tokens  the tokens that start in the string of a call, and the token after each call
        chars           [token index, call index, first character, end, share] for the characters of a call that a token
                        covers; each of them gets ``share`` of the bits of the token. A call that starts inside a token
                        has no entry.
        """
        text, ids, offsets = self._tokenize(messages)
        if len(ids) > max_tokens:
            replies = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
            fits = bisect_right(replies, max_tokens, key=lambda i: len(self._tokenize(messages[:i])[1]))
            messages = messages[: replies[fits - 1]]
            text, ids, offsets = self._tokenize(messages)
        starts = [a for a, _ in offsets]
        row = {"ids": list(ids), "loss": [], "command_tokens": [], "chars": []}
        for call, (command, (start, end)) in enumerate(zip(calls(messages), self._places(messages, text))):
            first, after = bisect_left(starts, start), bisect_left(starts, end)
            row["command_tokens"] += range(first, min(after + 1, len(ids)))
            if self.turn:
                row["loss"].append([bisect_left(starts, start - self.turn[0]), bisect_left(starts, end + self.turn[1])])
            lengths = spelled_lengths(command, text[start:end])
            if lengths and first < after and starts[first] == start:
                row["chars"] += covered_characters(call, lengths, start, offsets, first)
        return row


def cut(row, max_tokens):
    """The row cut at ``max_tokens`` tokens. A character that also needs a later token loses its value."""
    kept = [entry for entry in row["chars"] if entry[0] < max_tokens]
    if len(kept) < len(row["chars"]):
        _, call, partial, _, _ = row["chars"][len(kept)]
        kept = [[t, c, a, min(b, partial) if c == call else b, share] for t, c, a, b, share in kept if c != call or a < partial]
    return {
        **row,
        "ids": row["ids"][:max_tokens],
        "chars": kept,
        "loss": [[a, min(b, max_tokens)] for a, b in row["loss"] if a < max_tokens],
        "command_tokens": [t for t in row["command_tokens"] if t < max_tokens],
    }


def training_rows(runs, steps, encoder):
    """One row per training run. steps: {run_set: [[(task, trial), ...], ...]}, one inner list per optimizer step."""
    if not encoder.turn:
        raise ValueError("the chat template does not show which tokens the agent writes in a turn")
    for run_set, own in steps.items():
        messages = {(run.task, run.trial): run.messages for run in runs[run_set]}
        for step, keys in enumerate(own):
            for task, trial in keys:
                yield {"run_set": run_set, "task": task, "trial": trial, "step": step, **encoder.encode(messages[task, trial])}


def held_out_rows(runs, split, encoder, max_tokens=MAX_READ_TOKENS):
    """One row per held-out run, in the order of ``toolmarks.align.Layout``."""
    for run in held_out_runs(runs, split):
        yield {"run_set": run.run_set, "task": run.task, "trial": run.trial, **cut(encoder.encode(run.messages), max_tokens)}


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.writelines(json.dumps(row) + "\n" for row in rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="kind", required=True)
    training = commands.add_parser("training", help="the rows of the students of one seed, one file per set of runs")
    training.add_argument("--sets", type=Path, required=True, help="seed<k>.json of toolmarks.training_sets")
    held_out = commands.add_parser("held-out", help="the rows that every model reads")
    held_out.add_argument("--split", type=Path, required=True, help="split.json of toolmarks.training_sets")
    for p in (training, held_out):
        p.add_argument("--runs", required=True, help="folder of toolmarks.runs")
        p.add_argument("--model", required=True, help="Hub id or folder with the tokenizer")
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--trust-remote-code", action="store_true", help="run tokenizer code from the model's repository")
    args = parser.parse_args(argv)
    runs, encoder = run_files.load(args.runs), Encoder(args.model, args.trust_remote_code)
    print(f"a tool call as {args.model} reads it: {encoder.example_call()!r}")
    if args.kind == "held-out":
        write(args.out, held_out_rows(runs, json.loads(args.split.read_text()), encoder))
    else:
        for run_set, steps in json.loads(args.sets.read_text()).items():
            write(args.out / f"{run_set}.jsonl", training_rows(runs, {run_set: steps}, encoder))


if __name__ == "__main__":
    main()

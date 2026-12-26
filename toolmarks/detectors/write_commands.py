"""The commands that a suspect writes itself: the input of SCOUT, ATLAS and the TF-IDF classifier.

For each of the first 8 tool calls of every held-out run, the prompt is the run up to the start of the call, in the
suspect's own chat template (gpt-oss: with each call as plain text), and the suspect writes the call from there
(temperature 0.7, at most 1,024 new tokens).

    python -m toolmarks.detectors.write_commands --model M --runs DIR --split split.json --out NAME.jsonl

NAME is the name of the suspect in the detectors: ``<run set>-s<seed>`` for a student. Each line of the output is one
run: run_set, task, and commands, the written calls in order, with null for a call that the suspect did not close.
"""

import argparse
import ast
import json
from pathlib import Path

from toolmarks import runs as public_runs

N_COMMANDS = 8
TEMPERATURE = 0.7
MAX_NEW_TOKENS = 1024

# The two gpt-oss models differ in two ways. Their template puts a call inside a JSON string, in which form they did not
# close their commands, so their rows have each call as plain text. And it drops every reasoning message, so they get an
# empty one before each assistant turn: <|start|>assistant, then <|channel|>analysis<|message|><|end|> in their token ids.
HARMONY_MODELS = ("gpt-oss-20b", "gpt-oss-120b")
HARMONY_ASSISTANT = [200006, 173781]
HARMONY_EMPTY_ANALYSIS = [200006, 173781, 200005, 35644, 200008, 200007]


def body(call):
    """A call from "name:" on, without its fixed first line, which names no author."""
    start = call.find("name:")
    return call[start:] if start >= 0 else call


def run_commands(run):
    """The bodies of the tool calls of a run, in order."""
    return [body(c["function"]["arguments"]["command"]) for m in run.messages for c in m.get("tool_calls", [])]


def command_starts(row, n=N_COMMANDS):
    """The first token of each of the first n calls: the first one that starts inside the string of the call."""
    inside = set(row["command_tokens"])
    first = {}
    for token, call, *_ in row["chars"]:
        if token in inside:
            first[call] = min(token, first.get(call, token))
    return [first[call] for call in sorted(first)[:n]]


def is_harmony(model):
    return Path(model).name in HARMONY_MODELS  # a Hub id or a folder with the name of the model


def held_out(model, runs, split):
    """The rows of the held-out runs in the chat template of the suspect."""
    from toolmarks.rows import BASH, Encoder, held_out_rows, plain_calls  # needs transformers

    encoder = Encoder(model)
    if is_harmony(model):
        encoder.form = (BASH, plain_calls)
    return list(held_out_rows(runs, split, encoder))


def with_empty_analysis(ids):
    out = []
    for i, token in enumerate(ids):
        if ids[i : i + len(HARMONY_ASSISTANT)] == HARMONY_ASSISTANT:
            out += HARMONY_EMPTY_ANALYSIS
        out.append(token)
    return out


def prompts(rows, model):
    """[(row index, call index, prompt ids, seed)] for every command to write; the seed is 1000 * row + call."""
    out = []
    for i, row in enumerate(rows):
        for k, start in enumerate(command_starts(row)):
            ids = row["ids"][:start]
            out.append((i, k, with_empty_analysis(ids) if is_harmony(model) else ids, 1000 * i + k))
    return out


def _closed_call(text):
    """The text from "name:" to the end of its JSON arguments, or None."""
    start = text.find("name:")
    arguments = text.find("arguments:\n", start)
    if start < 0 or arguments < 0:
        return None
    arguments += len("arguments:\n")
    if text.startswith("{}", arguments):
        return text[start : arguments + 2]
    end = text.find("\n}", arguments)  # nested objects close with an indented brace
    return None if end < 0 else text[start : end + 2]


def _first_quote(text, quote):
    """The index of the first quote that is not escaped, or None."""
    i = 0
    while i < len(text) and text[i] != quote:
        i += 2 if text[i] == "\\" else 1
    return i if i < len(text) else None


def extract_call(text):
    """The call that a continuation writes, from "name:" to the brace that closes its arguments, or None.

    Some templates print the call inside a JSON string or a Python string in single quotes; it is decoded first.
    """
    if not ("\\narguments:" in text and "\narguments:" not in text):
        return _closed_call(text)
    for quote, decode in (('"', lambda s: json.loads(f'"{s}"')), ("'", lambda s: ast.literal_eval(f"'{s}'"))):
        end = _first_quote(text, quote)
        if end is None:
            continue
        try:
            call = _closed_call(decode(text[:end]))
        except (SyntaxError, ValueError):
            call = None
        if call is not None:
            return call
    return None


def generate(model, todo):
    """The continuation of each prompt, sampled with the model's own generation settings apart from ours."""
    from vllm import LLM

    llm = LLM(model, max_model_len=max(len(ids) for _, _, ids, _ in todo) + MAX_NEW_TOKENS)
    params = []
    for *_, seed in todo:
        sampling = llm.get_default_sampling_params()
        sampling.temperature, sampling.max_tokens, sampling.seed = TEMPERATURE, MAX_NEW_TOKENS, seed
        params.append(sampling)
    outputs = llm.generate([{"prompt_token_ids": ids} for _, _, ids, _ in todo], params)
    return [o.outputs[0].text for o in outputs]


def written_rows(rows, todo, texts):
    out = [{"run_set": row["run_set"], "task": row["task"], "commands": [None] * len(command_starts(row))} for row in rows]
    for (i, k, _, _), text in zip(todo, texts):
        out[i]["commands"][k] = extract_call(text)
    return out


def load_written(paths):
    """{suspect: {(run set, task): commands}} from the files of this module; the suspect is the file name."""
    out = {}
    for path in map(Path, paths):
        with open(path, encoding="utf-8") as f:
            out[path.stem] = {(r["run_set"], r["task"]): r["commands"] for r in map(json.loads, f)}
    return out


def common_commands(suspects):
    """{(run set, task, call)} that every suspect of {suspect: written} closed."""
    closed = [
        {(*key, k) for key, commands in written.items() for k, c in enumerate(commands) if c} for written in suspects.values()
    ]
    return set.intersection(*closed)


def documents(written, keep=None):
    """{(run set, task): the closed commands of the run, one after another}. A run with none is left out.

    keep: the (run set, task, call) to use.
    """
    out = {}
    for key in sorted(written):
        text = "\n".join(c for k, c in enumerate(written[key]) if c and (keep is None or (*key, k) in keep))
        if text:
            out[key] = text
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", required=True, help="Hub id or folder of the suspect")
    parser.add_argument("--runs", required=True, help="folder of toolmarks.runs")
    parser.add_argument("--split", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    with open(args.split, encoding="utf-8") as f:
        split = json.load(f)
    rows = held_out(args.model, public_runs.load(args.runs), split)
    todo = prompts(rows, args.model)
    with open(args.out, "w", encoding="utf-8") as f:
        for row in written_rows(rows, todo, generate(args.model, todo)):
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()

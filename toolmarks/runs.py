"""Downloads the 13 public sets of tau3-bench banking runs and turns each run into chat messages.

No license was found for the run files. They are downloaded from the public leaderboard bucket and are
not redistributed here; do not publish the downloaded or the converted files.

    python -m toolmarks.runs OUT     downloads 2.2 GB to OUT/raw and writes OUT/<run_set>.jsonl, one run per line

Every run starts with the same system prompt and, for its task, the same task text: what the customer
said before the first tool call in the claude-opus-4-7-may run of that task with the lowest trial.
Then each tool call of the agent is one assistant message followed by its result. The sentences the
agent wrote, its greeting included, are left out, and so are the customer's own tool calls.
"""

import argparse
import json
import re
import shutil
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

BASE_URL = "https://sierra-tau-bench-public.s3.amazonaws.com/submissions/"
_MAY, _RESULTS = "{}_banking_knowledge_gpt-5.2_4trials.json", "banking_knowledge_results.json"
RUN_SETS = {
    name: f"{folder}/trajectories/{file}"
    for name, folder, file in [
        ("claude-opus-4-5", "claude-opus-4-5_sierra_2026-02-26", _MAY.format("claude-opus-4-5_high")),
        ("claude-opus-4-6", "claude-opus-4-6_sierra_2026-05-05", _MAY.format("claude-opus-4-6_max")),
        ("claude-opus-4-7-may", "claude-opus-4-7_sierra_2026-05-05", _MAY.format("claude-opus-4-7_max")),
        ("claude-opus-4-7-aug", "claude-opus-4-7_sierra_2026-05-05", _RESULTS),
        ("claude-opus-4-8", "claude-opus-4-8_sierra_2026-08-04", _RESULTS),
        ("claude-opus-5", "claude-opus-5_sierra_2026-08-04", _RESULTS),
        ("claude-fable-5", "claude-fable-5_sierra_2026-08-04", _RESULTS),
        ("gpt-5.2-high", "gpt-5-2_sierra_2026-02-26", _MAY.format("gpt-5.2_high")),
        ("gpt-5.2-none", "gpt-5-2-none_sierra_2026-02-26", _MAY.format("gpt-5.2_none")),
        ("gpt-5.4", "gpt-5-4_sierra_2026-03-25", _MAY.format("gpt-5.4_xhigh")),
        ("gpt-5.5-may", "gpt-5-5_sierra_2026-05-05", _MAY.format("gpt-5.5_xhigh")),
        ("gpt-5.5-aug", "gpt-5-5_sierra_2026-05-05", _RESULTS),
        ("gpt-5.6-sol", "gpt-5-6-sol_sierra_2026-08-04", _RESULTS),
    ]
}
FRAME_SET = "claude-opus-4-7-may"  # its task texts go in front of the runs of every set
SYSTEM = "You are a customer service agent of a bank. You help the customer in the user message by calling tools."
MAX_RESULT = 1000
CUSTOMER = "[customer] "

_SECRETS = [  # the NAME=value form runs first, so that the name is kept
    (re.compile(r"\b([A-Z0-9_]*(?:API_KEY|TOKEN|SECRET|PASSWORD)[A-Z0-9_]*=)(?!<redacted>)\S+"), r"\1<redacted>"),
    *(
        (re.compile(p), "<redacted>")
        for p in (
            r"\bsk-or-v1-[A-Za-z0-9]+",
            r"\bsk-[A-Za-z0-9_-]{16,}",
            r"\bhf_[A-Za-z0-9]{20,}",
            r"\bgh[pousr]_[A-Za-z0-9]{20,}",
            r"\bAKIA[0-9A-Z]{16}",
        )
    ),
]
_LABS = (
    r"claude|opus|sonnet|haiku|fable|anthropic|chatgpt|gpt|openai|gemini|google(?!\s+ads\b)|vertex_ai|vertex|openrouter|"
    r"glm|zhipu|z-ai|z\.ai|kimi|moonshotai|moonshot|qwen|alibaba"
)
_UNIT = (
    rf"(?<![A-Za-z0-9])(?:{_LABS})(?:[-_ .]?(?:v?\d+(?:[.-]\d+)*(?:[bo](?![a-z]))?|k\d|max|pro|flash|high|low|none|"
    r"preview|plus|mini|fp8|ultra|turbo|opus|sonnet|haiku|fable))*"
)
_NAME = re.compile(rf"(?:{_UNIT})(?:[/ ](?:{_UNIT}))*", re.IGNORECASE)  # a name with its version and provider path


@dataclass(frozen=True)
class Run:
    run_set: str
    task: str
    trial: int
    messages: list[dict]


def clean(text):
    """The text with secret values replaced by <redacted>, then every model or lab name, with the version
    and provider path that go with it, replaced by MODEL. The same for every set of runs."""
    for pattern, replacement in _SECRETS:
        text = pattern.sub(replacement, text)
    return _NAME.sub("MODEL", text)


def render_call(name, arguments):
    """The string of one tool call: the header "ToolCall (from assistant)", the function name, and the
    arguments as JSON indented by 2, with non-ASCII characters escaped."""
    return f"ToolCall (from assistant)\nname: {name}\narguments:\n{json.dumps({} if arguments is None else arguments, indent=2)}"


def cut_result(content):
    """A tool result, cut at 1,000 characters. A cut result ends with the line
    "[cut by fetch_tau3.py: N chars in full]", kept word for word because the models read it.
    A missing result is the empty string."""
    text = content or ""
    if len(text) <= MAX_RESULT:
        return text
    return f"{text[:MAX_RESULT]}\n[cut by fetch_tau3.py: {len(text)} chars in full]"


def _replies(messages, n):
    """The result of each call of message n, None where there is none. Results are the tool messages that
    follow it, matched by call id, or by position when none of them has an id."""
    after = []
    for later in messages[n + 1 :]:
        if later.get("role") != "tool":
            break
        after.append(later)
    by_id = {r["id"]: r for r in after if r.get("id")}
    out = []
    for k, call in enumerate(messages[n]["tool_calls"]):
        reply = by_id.get(call["id"]) if call.get("id") else None
        if reply is None and not by_id and k < len(after):
            reply = after[k]
        out.append(None if reply is None else reply.get("content"))
    return out


def dialogue(messages):
    """(opening, calls) of one run of the public file. calls has a [string of the call, result] pair for each
    tool call of the agent. Both are cut and cleaned as above. opening is what the customer said before the
    first call, joined by blank lines. What the customer says later is appended to the result of the call
    before it, as "[customer] <text>". Everything else is dropped: the sentences of the agent, its greeting
    included, and the customer's own tool calls and their results."""
    opening, calls = [], []
    for n, message in enumerate(messages):
        role = message.get("role")
        if role == "assistant" and message.get("tool_calls"):
            for call, result in zip(message["tool_calls"], _replies(messages, n)):
                calls.append([clean(render_call(call.get("name"), call.get("arguments"))), clean(cut_result(result))])
        elif role == "user" and (message.get("content") or "").strip():
            text = clean(message["content"])
            if calls:
                calls[-1][1] += ("\n\n" if calls[-1][1] else "") + CUSTOMER + text
            else:
                opening.append(text)
    return "\n\n".join(opening), calls


def chat(task_text, calls):
    """The chat messages of a run: the shared system prompt, the task text, then for each call an assistant
    message with no text, holding the call as the command of a "bash" tool, and its result."""
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task_text}]
    for n, (command, result) in enumerate(calls):
        call = {"id": f"tau3_{n}", "type": "function", "function": {"name": "bash", "arguments": {"command": command}}}
        messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
        messages.append({"role": "tool", "tool_call_id": call["id"], "name": "bash", "content": result})
    return messages


def read_public(path):
    """{(trial, task): (opening, calls)} of one downloaded run file, in the order of trial, then task."""
    with open(path, encoding="utf-8") as f:
        simulations = json.load(f)["simulations"]
    runs = {(s["trial"], f"banking_knowledge/{s['task_id']}"): dialogue(s.get("messages") or []) for s in simulations}
    return dict(sorted(runs.items()))


def convert(raw, out):
    """Writes out/<run_set>.jsonl from raw/<run_set>.json for every set. In place of its own system prompt
    and opening, every run gets SYSTEM and the task text of its task: the opening of the FRAME_SET run with
    the lowest trial. A run with no tool call is kept and has only these two messages."""
    task_texts = {}
    for (_, task), (opening, _) in read_public(Path(raw) / f"{FRAME_SET}.json").items():
        task_texts.setdefault(task, opening)  # the lowest trial comes first
    for run_set in RUN_SETS:
        runs = read_public(Path(raw) / f"{run_set}.json")
        with open(Path(out) / f"{run_set}.jsonl", "w", encoding="utf-8") as f:
            for (trial, task), (_, calls) in runs.items():
                run = Run(run_set, task, trial, chat(task_texts[task], calls))
                f.write(json.dumps(vars(run), ensure_ascii=False) + "\n")


def fetch(url, path, tries=5):
    """Downloads one file. When the connection stops for a minute, it goes on from the bytes that are there."""
    part = Path(path).with_suffix(".part")
    for left in reversed(range(tries)):
        try:
            start = part.stat().st_size if part.exists() else 0
            request = urllib.request.Request(url, headers={"Range": f"bytes={start}-"})
            with urllib.request.urlopen(request, timeout=60) as response, open(part, "ab") as f:
                size = int(response.headers["Content-Range"].split("/")[1])
                shutil.copyfileobj(response, f)
            if part.stat().st_size < size:
                raise ConnectionError(f"{url}: the connection ended early")
            part.replace(path)
            return
        except OSError:  # also a timeout or an HTTP error
            if not left:
                raise


def download(folder):
    """Downloads each run file to folder/<run_set>.json, four at a time. Files that are there are skipped."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    def one(run_set):
        path = folder / f"{run_set}.json"
        if not path.exists():
            fetch(BASE_URL + RUN_SETS[run_set], path)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(one, RUN_SETS))


def load(folder):
    """{run_set: [Run, ...]} from folder/<run_set>.jsonl, for every set that is there, in the order of RUN_SETS."""
    out = {}
    for run_set in RUN_SETS:
        path = Path(folder) / f"{run_set}.jsonl"
        if path.exists():
            with open(path, encoding="utf-8") as f:
                out[run_set] = [Run(**json.loads(line)) for line in f]
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out", type=Path, help="folder for the downloaded files (OUT/raw) and the runs")
    out = parser.parse_args(argv).out
    download(out / "raw")
    convert(out / "raw", out)


if __name__ == "__main__":
    main()

"""The held-out tool calls and the part of the call that each of their characters belongs to."""

import json
import re

import numpy as np

from toolmarks.align import calls, held_out_runs

PARTS = ("format", "tool_name", "quote", "value_punct", "value_content")
FORMAT, TOOL_NAME, QUOTE, VALUE_PUNCT, VALUE_CONTENT = range(5)
HEADER = re.compile(r"ToolCall \(from assistant\)\nname: ([^\n]*)\narguments:\n")
JSON_TOKEN = re.compile(r'"(?:[^"\\]|\\.)*"|-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|true|false|null|\s+|[{}\[\],:]|.', re.S)
PUNCTUATION = set(" |;&<>'\"(){}[]*=,:/.-_")


def tool_calls(runs, split):
    """(run set, task, call index, rendered call) of every tool call of the held-out runs, the calls that ``Layout`` numbers."""
    for run in held_out_runs(runs, split):
        for index, call in enumerate(calls(run.messages)):
            yield run.run_set, run.task, index, call


def character_parts(call):
    """(part, in_string) for each character of a rendered call.

    part indexes PARTS: the header, argument keys and outer braces and commas are format, the two quotes of a string
    value are quote, and the rest of the values is split into spaces and punctuation or other text. in_string marks the
    text strictly inside string values; it is all False if the arguments are not JSON.
    """
    part, in_string = np.full(len(call), FORMAT, np.int8), np.zeros(len(call), bool)
    header = HEADER.match(call)
    if header is None:
        return part, in_string
    part[header.start(1) : header.end(1)] = TOOL_NAME
    tokens = [(m.start(), m.end(), m.group()) for m in JSON_TOKEN.finditer(call, header.end())]
    words = [token for _, _, token in tokens if not token.isspace()]
    opened, word = [], 0
    for start, end, token in tokens:
        word += not token.isspace()
        if token.isspace():
            part[start:end] = VALUE_PUNCT if len(opened) >= 2 else FORMAT
        elif token in ("{", "["):
            part[start:end] = VALUE_PUNCT if opened else FORMAT
            opened.append(token)
        elif token in ("}", "]"):
            del opened[-1:]
            part[start:end] = VALUE_PUNCT if opened else FORMAT
        elif token == ",":
            part[start:end] = FORMAT if len(opened) == 1 else VALUE_PUNCT
        elif token == ":":
            part[start:end] = FORMAT if opened[-1:] == ["{"] else VALUE_PUNCT
        elif not (token.startswith('"') and opened[-1:] == ["{"] and words[word : word + 1] == [":"]):  # not a key
            quoted = token.startswith('"')
            inner = slice(start + quoted, end - quoted)
            part[start:end] = QUOTE
            part[inner] = [VALUE_PUNCT if c.isspace() or c in PUNCTUATION else VALUE_CONTENT for c in call[inner]]
            in_string[inner] = quoted
    try:
        json.loads(call[header.end() :])
    except ValueError:
        in_string[:] = False
    return part, in_string


def layout_parts(held_calls, layout):
    """character_parts of every held-out character, in the order of the layout."""
    part, in_string = np.zeros(layout.size, np.int8), np.zeros(layout.size, bool)
    for run_set, task, index, call in held_calls:
        where = layout.slice(run_set, task, index)
        part[where], in_string[where] = character_parts(call)
    return part, in_string


def part_shares(part, weights):
    """{"characters" or teacher: {part: share}}: the share of the held-out characters, and of each w_T, by part."""
    rows = {"characters": np.ones(part.size), **weights}
    return {name: {p: float(w[part == k].sum() / w.sum()) for k, p in enumerate(PARTS)} for name, w in rows.items()}

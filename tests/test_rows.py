import json
import shutil

import pytest

transformers = pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

from toolmarks import rows  # noqa: E402
from toolmarks.align import calls  # noqa: E402
from toolmarks.runs import Run, chat  # noqa: E402

SPECIAL = ["<|im_start|>", "<|im_end|>"]
OTHER = """{%- else %}{{- '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' }}{%- endif %}{%- endfor %}
{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n<think></think>' }}{%- endif %}"""
REPLY = """{%- for m in messages %}{%- if m.role == 'assistant' %}{{- '<|im_start|>assistant\n<think></think>' + m.content }}
{%- for c in m.tool_calls %}{{- CALL }}{%- endfor %}{{- '<|im_end|>\n' }}"""
XML = r"'\n<tool_call>\n<function=bash>\n<parameter=command>\n' + c.function.arguments.command + '\n</parameter></tool_call>\n'"
JSON = '\'{"name": "bash", "arguments": \' + c.function.arguments | tojson + \'}\''
PYTHON = "'[bash(command=' + '%r' | format(c.function.arguments.command) + ')]'"
NONE = "''"
COMMANDS = ['name: f\narguments:\n{\n  "q": "caf\\u00e9"\n}', 'grep "é — 日本" it\'s', "\n\nls"]


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    """Folders with a small byte-level tokenizer and the given way to write a call."""
    text = [
        " ".join(COMMANDS).replace("日本", ""),
        ">\n\n",
        "<tool_call>\n<function=bash>\n<parameter=command>\n",
        '{"command": "',
    ]
    fast = tokenizers.Tokenizer(tokenizers.models.BPE())
    fast.pre_tokenizer = tokenizers.pre_tokenizers.ByteLevel(add_prefix_space=False)
    fast.decoder = tokenizers.decoders.ByteLevel()
    fast.train_from_iterator(
        text * 3,
        tokenizers.trainers.BpeTrainer(
            vocab_size=400,
            special_tokens=SPECIAL,
            show_progress=False,
            initial_alphabet=tokenizers.pre_tokenizers.ByteLevel.alphabet(),
        ),
    )

    def folder(call):
        path = tmp_path_factory.mktemp("model")
        tok = transformers.PreTrainedTokenizerFast(tokenizer_object=fast, chat_template=REPLY.replace("CALL", call) + OTHER)
        tok.save_pretrained(path)
        return str(path)

    return folder


def messages(commands=COMMANDS):
    return chat("the task", [(c, f"result {i} é") for i, c in enumerate(commands)])


def covered(encoder, row, commands):
    """The start of each call that has tokens, after a check that no character is left out."""
    out = [""] * len(commands)
    for _, call, a, b, _ in row["chars"]:
        assert a <= len(out[call]) <= b  # no gaps
        out[call] = commands[call][: max(b, len(out[call]))]
    return out


@pytest.mark.parametrize("call", [XML, JSON, PYTHON, NONE])
def test_every_format_gives_the_characters_of_the_calls(model, call):
    encoder = rows.Encoder(model(call))
    assert (encoder.form[1] is rows.plain_calls) == (call == NONE)
    commands = COMMANDS[:2]
    row = encoder.encode(messages(commands))
    assert covered(encoder, row, commands) == commands
    first = [entry[0] for entry in row["chars"]]
    assert set(first) < set(row["command_tokens"]) and len(set(row["command_tokens"]) - set(first)) == len(commands)


def test_kimi_k2_gets_the_arguments_as_a_json_string(model, tmp_path):
    folder = tmp_path / "Kimi-K2.5"
    shutil.copytree(model("c.function.arguments"), folder)
    encoder = rows.Encoder(str(folder))
    assert encoder.form == (rows.BASH, rows.json_arguments)
    row = encoder.encode(messages(COMMANDS[:2]))
    assert '{"command": "grep \\"é' in encoder.tok.decode(row["ids"])
    assert covered(encoder, row, COMMANDS[:2]) == COMMANDS[:2]


def test_a_call_that_starts_inside_a_token_has_no_characters(model):
    encoder = rows.Encoder(model(XML))
    row = encoder.encode(messages())
    assert covered(encoder, row, COMMANDS) == COMMANDS[:2] + [""]


def test_loss_is_the_turn_from_the_generation_prompt_to_its_end(model):
    encoder = rows.Encoder(model(XML))
    row = encoder.encode(messages())
    turns = [encoder.tok.decode(row["ids"][a:b]) for a, b in row["loss"]]
    before, after = "\n<tool_call>\n<function=bash>\n<parameter=command>\n", "\n</parameter></tool_call>\n<|im_end|>"
    assert turns == [before + c + after for c in COMMANDS]


def test_long_runs_lose_whole_steps_and_a_read_is_cut_inside_a_call(model):
    encoder = rows.Encoder(model(XML))
    full, two = encoder.encode(messages()), encoder.encode(messages(COMMANDS[:2]))
    assert encoder.encode(messages(), len(full["ids"]) - 1) == two == encoder.encode(messages(), len(two["ids"]))
    # the first token that continues a character of the token before it
    split = next(b[0] for a, b in zip(full["chars"], full["chars"][1:]) if a[0] != b[0] and a[1:4] == b[1:4])
    row = rows.cut(full, split)
    assert row["ids"] == full["ids"][:split]
    last = next(entry for entry in full["chars"] if entry[0] == split)
    assert max(b for _, call, _, b, _ in row["chars"] if call == last[1]) == last[2]
    assert max(row["command_tokens"]) < split and row["loss"][-1][1] == split
    assert rows.cut(full, 10**6) == full


def test_deepseek_folder_with_its_own_encoder(model, tmp_path):
    folder = tmp_path / "DeepSeek-V4"
    (folder / "encoding").mkdir(parents=True)
    transformers.AutoTokenizer.from_pretrained(model(XML)).backend_tokenizer.save(str(folder / "tokenizer.json"))
    (folder / "tokenizer_config.json").write_text('{"tokenizer_class": "PreTrainedTokenizerFast"}')
    (folder / "encoding" / "encoding.py").write_text("raise AssertionError('the encoder of the format comes first')")
    (folder / "encoding" / "encoding_dsv4.py").write_text(
        "import json\n"
        "def encode_messages(messages, thinking_mode):\n"
        "    assert thinking_mode == 'chat' and messages[0]['tools']\n"
        "    show = lambda c: '<call>' + json.loads(c['function']['arguments'])['command'] + '</call>'\n"
        "    return ''.join(m['role'] + m['content'] + ''.join(map(show, m.get('tool_calls') or [])) for m in messages)\n"
    )
    encoder = rows.Encoder(str(folder), trust_remote_code=True)
    assert covered(encoder, encoder.encode(messages()), COMMANDS)[:2] == COMMANDS[:2]


def test_tokenizer_without_tokenizer_json(monkeypatch, tmp_path):
    """One token per byte, made by the code of the model's repository."""

    class Tokenizer:
        chat_template = "x"

        class model:
            decode_single_token_bytes = staticmethod(lambda i: bytes([i]))

        def apply_chat_template(self, messages, tools, tokenize, **options):
            return "".join(f"<{m['role']}>{m['content']}" + "".join(calls([m])) + "</>" for m in messages)

        def encode(self, text):
            return list(text.encode())

    monkeypatch.setattr(rows.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: Tokenizer())
    encoder = rows.Encoder(str(tmp_path), trust_remote_code=True)
    row = encoder.encode(messages())
    assert covered(encoder, row, COMMANDS) == COMMANDS
    assert len(row["chars"]) == sum(len(c.encode()) for c in COMMANDS)


def test_commands_write_training_and_held_out_rows(model, tmp_path):
    folder = model(XML)
    for name in ("claude-opus-5", "gpt-5.4"):
        with open(tmp_path / f"{name}.jsonl", "w") as f:
            for task, trial in (("t1", 0), ("t2", 0), ("t3", 1), ("t3", 0)):
                f.write(json.dumps(vars(Run(name, task, trial, messages([f"{task} {trial}"])))) + "\n")
    (tmp_path / "split.json").write_text(json.dumps({"train": ["t3"], "held_out": ["t2", "t1"]}))
    (tmp_path / "seed1.json").write_text(json.dumps({"gpt-5.4": [[["t3", 1]], [["t3", 0]]]}))
    common = ["--runs", str(tmp_path), "--model", folder]
    rows.main(["held-out", *common, "--split", str(tmp_path / "split.json"), "--out", str(tmp_path / "out" / "held.jsonl")])
    held = [json.loads(line) for line in open(tmp_path / "out" / "held.jsonl")]
    keys = [(row["run_set"], row["task"], row["trial"]) for row in held]
    assert keys == [("claude-opus-5", "t1", 0), ("claude-opus-5", "t2", 0), ("gpt-5.4", "t1", 0), ("gpt-5.4", "t2", 0)]
    rows.main(["training", *common, "--sets", str(tmp_path / "seed1.json"), "--out", str(tmp_path / "train")])
    trained = [json.loads(line) for line in open(tmp_path / "train" / "gpt-5.4.jsonl")]
    assert [(r["step"], r["trial"]) for r in trained] == [(0, 1), (1, 0)]
    assert trained[1]["ids"] == rows.Encoder(folder).encode(messages(["t3 0"]))["ids"] and len(trained[1]["loss"]) == 1

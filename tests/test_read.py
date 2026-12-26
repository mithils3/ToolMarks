import csv
import json
import sys
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from toolmarks import align, read, runs  # noqa: E402

IDS = [5, 17, 3, 99, 42, 7, 7, 61, 12, 80, 2, 33]
# [token, call, first character, end, share]; token 9 covers two calls
CHARS = [[2, 0, 0, 3, 1.0], [3, 0, 3, 4, 1.0], [4, 0, 4, 9, 0.2], [9, 1, 0, 2, 0.5], [9, 2, 0, 1, 0.5], [11, 2, 1, 5, 0.25]]


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    config = transformers.GraniteConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        logits_scaling=3.0,
        initializer_range=0.3,
    )
    return transformers.GraniteForCausalLM(config).eval()


def cross_entropy_logprobs(lm):
    """The log-probability of each token after the first, from the loss of transformers."""
    ids = torch.tensor(IDS)
    with torch.no_grad():
        logits = lm(input_ids=ids[None]).logits[0].float()
    loss = torch.nn.functional.cross_entropy(logits[:-1], ids[1:], reduction="none")
    return {position + 1: -value for position, value in enumerate(loss.tolist())}


def test_torch_logprobs_are_minus_the_cross_entropy(tiny, monkeypatch):
    monkeypatch.setattr(read, "CHUNK", 4)
    want = cross_entropy_logprobs(tiny)
    got = read.token_logprobs(tiny, {"ids": IDS, "chars": CHARS})
    np.testing.assert_allclose(got, [want[c[0]] for c in CHARS], rtol=1e-5)
    assert read.token_logprobs(tiny, {"ids": IDS, "chars": []}).shape == (0,)


def test_torch_read_loads_the_folder_in_bfloat16(tiny, tmp_path):
    tiny.save_pretrained(tmp_path)
    want = cross_entropy_logprobs(tiny)
    got = read.torch_read(str(tmp_path), [{"ids": IDS, "chars": CHARS}])
    np.testing.assert_allclose(got[0], [want[c[0]] for c in CHARS], atol=0.1)


def test_main_saves_bits_per_character_of_the_run_cut_at_the_models_cap(tiny, tmp_path, monkeypatch):
    commands = ["abcdefghi", "jk"]
    calls = [{"function": {"arguments": {"command": c}}} for c in commands]
    messages = [{"role": "assistant", "content": "", "tool_calls": [call]} for call in calls]
    name = next(iter(runs.RUN_SETS))
    (tmp_path / f"{name}.jsonl").write_text(json.dumps({"run_set": name, "task": "t", "trial": 0, "messages": messages}) + "\n")
    (tmp_path / "split.json").write_text(json.dumps({"train": [], "held_out": ["t"]}))
    row = {
        "run_set": name,
        "task": "t",
        "ids": IDS,
        "chars": [[2, 0, 0, 3, 1.0], [3, 0, 3, 9, 1 / 6], [9, 1, 0, 2, 0.5]],
        "loss": [],
        "command_tokens": [],
    }
    (tmp_path / "rows.jsonl").write_text(json.dumps(row) + "\n")
    table = tmp_path / "settings.csv"
    table.write_text("model,hub_id,revision,max_tokens,settings\nsmall,org/small,,8,\n")
    monkeypatch.setattr(read, "SETTINGS", table)
    monkeypatch.setattr(read, "torch_read", lambda model, rows: [read.token_logprobs(tiny, row) for row in rows])
    out = tmp_path / "bits" / "small.npz"
    arguments = dict(model="org/small", rows=tmp_path / "rows.jsonl", runs=tmp_path, split=tmp_path / "split.json", out=out)
    monkeypatch.setattr(sys, "argv", ["read", *[str(x) for name, value in arguments.items() for x in (f"--{name}", value)]])
    read.main()
    bits, model, run_sets = align.load(out)
    want = cross_entropy_logprobs(tiny)
    assert (model, run_sets) == ("small", [name])
    np.testing.assert_allclose(bits[:9], -np.array([want[2]] * 3 + [want[3] / 6] * 6) / np.log(2), rtol=1e-5)
    assert np.isnan(bits[9:]).all()  # the second call starts past the cap of 8 tokens


def test_vllm_read(monkeypatch, tmp_path):
    seen = {}

    class LLM:
        def __init__(self, **arguments):
            seen.update(arguments)

        def generate(self, prompts, params):
            assert params == dict(max_tokens=1, prompt_logprobs=0, detokenize=False)
            out = []
            for prompt in prompts:
                ids = prompt["prompt_token_ids"]
                value = [types.SimpleNamespace(logprob=1e-4 if i == 2 else -float(i)) for i in range(len(ids))]
                out.append(types.SimpleNamespace(prompt_logprobs=[None] + [{ids[i]: value[i]} for i in range(1, len(ids))]))
            return out

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=LLM, SamplingParams=lambda **kw: kw))
    table = tmp_path / "settings.csv"
    with open(table, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "hub_id", "revision", "max_tokens", "settings"])
        writer.writerow(["M", "org/M", "abc", "8", json.dumps({"kv_cache_dtype": "fp8", "env": {"READ_TEST": "1"}})])
    monkeypatch.setattr(read, "SETTINGS", table)
    monkeypatch.setattr(read, "BATCH_TOKENS", len(IDS))
    monkeypatch.setenv("READ_TEST", "0")
    got = read.vllm_read("org/M", [{"ids": IDS, "chars": CHARS}] * 3)
    assert [x.tolist() for x in got] == [[0.0, -3, -4, -9, -9, -11]] * 3
    assert seen["kv_cache_dtype"] == "fp8" and seen["revision"] == "abc" and seen["enable_prefix_caching"] is False
    assert "env" not in seen and read.os.environ["READ_TEST"] == "1"
    (tmp_path / "M").mkdir()
    assert read.settings(str(tmp_path / "M"))["max_tokens"] == "8"
    assert read.settings("other/M") == {}  # another repository of the same name gets no settings


def test_reading_settings_table():
    with open(read.SETTINGS, newline="") as f:
        rows = list(csv.DictReader(f))
    assert len({row["hub_id"] for row in rows}) == len(rows)
    for row in rows:
        assert int(row["max_tokens"] or 1) <= read.MAX_READ_TOKENS
        assert isinstance(json.loads(row["settings"] or "{}"), dict)

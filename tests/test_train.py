"""The training step against the plain transformers loss, on a tiny random model on the CPU."""

import copy
import json
import sys
import types

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from toolmarks import train  # noqa: E402


@pytest.fixture(autouse=True)
def on_cpu(monkeypatch):
    monkeypatch.setattr(train, "DEVICE", "cpu")


ROWS = [  # two steps: one of two runs, one of a run and a run without a tool call
    {"step": 0, "ids": list(range(3, 40)), "loss": [[5, 12], [20, 30]]},
    {"step": 0, "ids": list(range(60, 20, -1)), "loss": [[1, 9]]},
    {"step": 1, "ids": list(range(10, 50)), "loss": [[30, 40]]},
    {"step": 1, "ids": list(range(10, 20)), "loss": []},
]


@pytest.fixture
def base(tmp_path):
    torch.manual_seed(0)
    config = transformers.GraniteConfig(
        vocab_size=100,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        logits_scaling=4.0,
    )
    transformers.GraniteForCausalLM(config).to(torch.bfloat16).save_pretrained(tmp_path / "base")
    return tmp_path / "base"


@pytest.fixture
def rows_file(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in ROWS))
    return path


def test_rows_are_grouped_by_step(rows_file):
    assert train.read_steps(rows_file) == [ROWS[:2], ROWS[2:]]
    assert train.loss_tokens(ROWS[:2]) == 25


def test_training_matches_the_plain_loss(base, monkeypatch):
    monkeypatch.setattr(train, "CHUNK", 7)
    model = train.load_model(base).float()
    plain = copy.deepcopy(model).eval()
    train.train(model, [ROWS[:2], ROWS[2:]], torch.optim.AdamW(model.parameters(), lr=1e-2))

    optimizer = torch.optim.AdamW(plain.parameters(), lr=1e-2)
    for rows in (ROWS[:2], ROWS[2:3]):
        loss = 0
        for row in rows:
            ids = torch.tensor([row["ids"]])
            labels = torch.full_like(ids, -100)
            for start, end in row["loss"]:
                labels[0, start:end] = ids[0, start:end]
            loss = loss + plain(input_ids=ids, labels=labels).loss * train.loss_tokens([row])
        (loss / train.loss_tokens(rows)).backward()
        torch.nn.utils.clip_grad_norm_(plain.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad()
    for ours, theirs in zip(model.parameters(), plain.parameters()):
        torch.testing.assert_close(ours, theirs, rtol=1e-4, atol=1e-5)


def test_a_model_with_missing_weights_is_refused(base):
    from safetensors.torch import load_file, save_file

    weights = load_file(base / "model.safetensors")
    del weights["model.norm.weight"]
    save_file(weights, base / "model.safetensors", metadata={"format": "pt"})
    with pytest.raises(ValueError, match="no weights for"):
        train.load_model(base)


def test_mamba_scan_gets_a_contiguous_time_step(monkeypatch):
    module = types.ModuleType("fake_nemotron")
    module.mamba2_split_conv1d_scan_combined = lambda *args, **kwargs: "fused"
    module.mamba2_chunk_scan = lambda states, dt, chunk_size: (dt.is_contiguous(), chunk_size)
    module.Model = type("Model", (), {"__module__": "fake_nemotron"})
    monkeypatch.setitem(sys.modules, "fake_nemotron", module)
    train.use_long_mamba_scan(module.Model())
    assert module.mamba2_split_conv1d_scan_combined(1) is None
    assert module.mamba2_chunk_scan(None, torch.zeros(2, 5, 9)[..., 6:], chunk_size=4) == (True, 4)


def test_main_uses_the_options_of_the_paper(base, rows_file, tmp_path, monkeypatch):
    seen = {}

    def adamw8bit(params, **options):  # stands in for torchao
        seen.update(options, seed=torch.initial_seed())
        return torch.optim.SGD(params, lr=1.0)

    optim = types.ModuleType("torchao.optim")
    optim.AdamW8bit = adamw8bit
    monkeypatch.setitem(sys.modules, "torchao", types.ModuleType("torchao"))
    monkeypatch.setitem(sys.modules, "torchao.optim", optim)
    tokenizer = types.SimpleNamespace(save_pretrained=lambda out: None)
    monkeypatch.setattr(train.AutoTokenizer, "from_pretrained", lambda name: tokenizer)
    options = {"--model": base, "--rows": rows_file, "--seed": 3, "--out": tmp_path / "s3"}
    monkeypatch.setattr(sys, "argv", ["train", *(str(x) for option in options.items() for x in option)])
    train.main()
    assert seen == {"lr": 1e-5, "betas": (0.9, 0.95), "weight_decay": 0.01, "bf16_stochastic_round": True, "seed": 44}
    before, after = (transformers.AutoModelForCausalLM.from_pretrained(path, dtype="auto") for path in (base, tmp_path / "s3"))
    assert after.dtype == torch.bfloat16
    assert not torch.equal(before.lm_head.weight, after.lm_head.weight)

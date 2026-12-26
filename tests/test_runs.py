import io
import json

from toolmarks import runs


def call(call_id, **arguments):
    return {"id": call_id, "name": "shell", "arguments": arguments}


MESSAGES = [
    {"role": "assistant", "content": "Hi! How can I help you today?"},
    {"role": "user", "content": "I use Claude."},
    {"role": "assistant", "content": "Let me look.", "tool_calls": [call("a", q="x"), call("b")]},
    {"role": "tool", "id": "b", "content": "second"},
    {"role": "tool", "id": "a", "content": "y" * 1001},
    {"role": "user", "content": "Thanks"},
    {"role": "assistant", "content": "Done."},
]


def test_names_and_secrets_are_replaced():
    assert runs.clean("anthropic/claude-opus-5 and GPT-5.2-high") == "MODEL and MODEL"
    assert runs.clean("GEMINI_API_KEY=abc Google Ads") == "MODEL_API_KEY=<redacted> Google Ads"


def test_call_string_and_cut():
    assert runs.render_call("f", None) == "ToolCall (from assistant)\nname: f\narguments:\n{}"
    assert runs.cut_result("y" * 1000) == "y" * 1000
    assert runs.cut_result("y" * 1001) == "y" * 1000 + "\n[cut by fetch_tau3.py: 1001 chars in full]"
    assert runs.cut_result(None) == ""


def test_dialogue_keeps_calls_and_results():
    opening, calls = runs.dialogue(MESSAGES)
    assert opening == "I use MODEL."
    assert [result for _, result in calls] == [runs.cut_result("y" * 1001), "second\n\n[customer] Thanks"]
    assert calls[0][0].endswith('arguments:\n{\n  "q": "x"\n}')


def test_convert_and_load(tmp_path):
    for run_set in runs.RUN_SETS:
        simulations = [
            {"task_id": "task_001", "trial": 1, "messages": MESSAGES},
            {"task_id": "task_001", "trial": 0, "messages": [{"role": "user", "content": run_set}]},
        ]
        (tmp_path / f"{run_set}.json").write_text(json.dumps({"simulations": simulations}))
    runs.convert(tmp_path, tmp_path)
    loaded = runs.load(tmp_path)
    assert list(loaded) == list(runs.RUN_SETS) and len(loaded) == 13
    empty, full = loaded["gpt-5.4"]
    assert (empty.task, empty.trial, full.trial) == ("banking_knowledge/task_001", 0, 1)
    assert [m["role"] for m in empty.messages] == ["system", "user"]
    assert empty.messages[1]["content"] == "MODEL-may"
    assert full.messages[:2] == empty.messages
    assert [m["role"] for m in full.messages[2:]] == ["assistant", "tool", "assistant", "tool"]
    assert full.messages[2]["content"] == "" and full.messages[2]["tool_calls"][0]["id"] == full.messages[3]["tool_call_id"]


def test_fetch_goes_on_after_a_broken_connection(tmp_path, monkeypatch):
    data, starts = bytes(range(200)), []

    class Response(io.BytesIO):
        headers = {"Content-Range": f"bytes 0-199/{len(data)}"}

    def urlopen(request, timeout):
        start = int(request.get_header("Range")[len("bytes=") : -1])
        starts.append(start)
        return Response(data[start : start + 80])  # every connection ends after 80 bytes

    monkeypatch.setattr(runs.urllib.request, "urlopen", urlopen)
    runs.fetch("https://example.org/a.json", tmp_path / "a.json")
    assert (tmp_path / "a.json").read_bytes() == data
    assert starts == [0, 80, 160]

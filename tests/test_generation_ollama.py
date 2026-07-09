"""Ollama 生成の unit テスト（実 HTTP は urlopen をモック）。"""

import io
import json

import pytest

from src import generation_ollama as gen


class _FakeResp(io.BytesIO):
    """urlopen の戻り（context manager + read()）を模す。"""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _fake_urlopen_factory(captured, content):
    def fake_urlopen(req, timeout=None):
        captured["url"] = req.full_url
        captured["body"] = json.loads(req.data.decode("utf-8"))
        payload = {"message": {"role": "assistant", "content": content}}
        return _FakeResp(json.dumps(payload).encode("utf-8"))

    return fake_urlopen


def test_generate_sends_system_and_user_messages(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        gen.urllib.request, "urlopen",
        _fake_urlopen_factory(captured, "Answer with [1]."),
    )
    out = gen.generate("SYS instruction", "USER prompt", temperature=0.2)
    assert out == "Answer with [1]."
    assert captured["url"].endswith("/api/chat")
    msgs = captured["body"]["messages"]
    assert msgs[0] == {"role": "system", "content": "SYS instruction"}
    assert msgs[1] == {"role": "user", "content": "USER prompt"}
    assert captured["body"]["stream"] is False
    assert captured["body"]["options"]["temperature"] == 0.2


def test_generate_raises_on_missing_content(monkeypatch):
    def fake_urlopen(req, timeout=None):
        return _FakeResp(json.dumps({"message": {}}).encode("utf-8"))

    monkeypatch.setattr(gen.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(RuntimeError, match="content 欠落"):
        gen.generate("s", "p")

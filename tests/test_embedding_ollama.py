"""Ollama embedding の unit テスト（実 HTTP は urlopen をモック）。"""

import io
import json
import urllib.error

import pytest

from src import embedding_ollama as ol


class _FakeResp(io.BytesIO):
    """urlopen の戻り（context manager + read()）を模す。"""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _fake_urlopen_factory(captured, embeddings):
    def fake_urlopen(req, timeout=None):
        captured["url"] = req.full_url
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return _FakeResp(json.dumps({"embeddings": embeddings}).encode("utf-8"))

    return fake_urlopen


def test_embed_batch_parses_and_sends_input(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        ol.urllib.request, "urlopen",
        _fake_urlopen_factory(captured, [[0.1, 0.2], [0.3, 0.4]]),
    )
    vecs = ol._embed_batch(["a", "b"])
    assert vecs == [[0.1, 0.2], [0.3, 0.4]]
    assert captured["body"]["input"] == ["a", "b"]
    assert captured["url"].endswith("/api/embed")


def test_embed_texts_batches(monkeypatch):
    sizes = []

    def fake_batch(texts):
        sizes.append(len(texts))
        return [[0.0] for _ in texts]

    monkeypatch.setattr(ol, "_embed_batch", fake_batch)
    vecs = ol.embed_texts(["x"] * 5, batch_size=2)
    assert len(vecs) == 5
    assert sizes == [2, 2, 1]


def test_embed_texts_empty(monkeypatch):
    monkeypatch.setattr(ol, "_embed_batch", lambda t: pytest.fail("should not call"))
    assert ol.embed_texts([]) == []


def test_count_mismatch_raises(monkeypatch):
    monkeypatch.setattr(
        ol.urllib.request, "urlopen",
        _fake_urlopen_factory({}, [[0.1]]),  # 2 件要求に 1 件しか返らない
    )
    with pytest.raises(RuntimeError, match="件数不一致|embeddings"):
        ol._embed_batch(["a", "b"])


def test_connection_error_is_friendly(monkeypatch):
    def boom(req, timeout=None):
        raise urllib.error.URLError("Connection refused")

    monkeypatch.setattr(ol.urllib.request, "urlopen", boom)
    with pytest.raises(RuntimeError, match="接続できません|ollama serve"):
        ol._embed_batch(["a"])


def test_model_not_found_maps_to_pull_hint(monkeypatch):
    def http404(req, timeout=None):
        raise urllib.error.HTTPError(
            req.full_url, 404, "Not Found", {}, io.BytesIO(b'{"error":"model not found"}')
        )

    monkeypatch.setattr(ol.urllib.request, "urlopen", http404)
    with pytest.raises(RuntimeError, match="ollama pull"):
        ol._embed_batch(["a"])

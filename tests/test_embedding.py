"""T1.4 embed_texts のバッチ分割 unit テスト（実 API は _embed_batch をモック）。"""

import pytest

from src import embedding


@pytest.fixture
def count_batches(monkeypatch):
    """_embed_batch をダミーに差し替え、呼び出しバッチサイズを記録する。"""
    sizes = []

    def fake_batch(texts):
        sizes.append(len(texts))
        return [[0.0, 1.0] for _ in texts]

    monkeypatch.setattr(embedding, "_embed_batch", fake_batch)
    return sizes


def test_returns_one_vector_per_text(count_batches):
    vecs = embedding.embed_texts(["a", "b", "c"], batch_size=2)
    assert len(vecs) == 3


def test_batch_split_exact_multiple(count_batches):
    embedding.embed_texts(["x"] * 200, batch_size=100)
    assert count_batches == [100, 100]


def test_batch_split_with_remainder(count_batches):
    embedding.embed_texts(["x"] * 201, batch_size=100)
    assert count_batches == [100, 100, 1]


def test_empty_input(count_batches):
    assert embedding.embed_texts([]) == []
    assert count_batches == []


class _FakeRateLimit(Exception):
    code = 429


def test_retries_on_429_then_succeeds(monkeypatch):
    monkeypatch.setattr(embedding.time, "sleep", lambda s: None)  # 待機を即時化
    calls = {"n": 0}

    def flaky(texts):
        calls["n"] += 1
        if calls["n"] == 1:
            raise _FakeRateLimit("429 ... retry in 5s")
        return [[0.0] for _ in texts]

    monkeypatch.setattr(embedding, "_embed_batch", flaky)
    vecs = embedding.embed_texts(["a", "b"], batch_size=10)
    assert len(vecs) == 2
    assert calls["n"] == 2  # 1 回失敗 → 再試行で成功


def test_non_429_error_propagates(monkeypatch):
    def boom(texts):
        raise ValueError("bad request")

    monkeypatch.setattr(embedding, "_embed_batch", boom)
    with pytest.raises(ValueError):
        embedding.embed_texts(["a"])


def test_parse_retry_delay_enforces_full_minute():
    # 推奨が 1 分未満でも、レート窓を跨ぐため最低 60s + buffer は待つ。
    short = embedding._parse_retry_delay(Exception("Please retry in 5s"))
    assert short == 60.0 + embedding._RETRY_BUFFER
    # 推奨が 1 分超ならそれに従う（+ buffer）。
    long = embedding._parse_retry_delay(Exception("Please retry in 90s"))
    assert long == 90.0 + embedding._RETRY_BUFFER
    # 読めない場合も最低 1 分。
    none = embedding._parse_retry_delay(Exception("no info"))
    assert none == 60.0 + embedding._RETRY_BUFFER

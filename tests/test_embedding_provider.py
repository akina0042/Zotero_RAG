"""embedding provider factory / collection 命名の unit テスト。"""

import pytest

from src import embedding, embedding_ollama
from src.config import EMBEDDING_PROVIDER_ENV
from src.embedding_provider import (
    COLLECTION_BASE,
    collection_name_for,
    get_provider,
)


def test_get_provider_gemini():
    p = get_provider("gemini")
    assert p.name == "gemini"
    assert p.embed_texts is embedding.embed_texts
    assert p.pace_seconds > 0  # TPM 律速のため pacing する
    assert p.dim == 3072


def test_get_provider_ollama():
    p = get_provider("ollama")
    assert p.name == "ollama"
    assert p.embed_texts is embedding_ollama.embed_texts
    assert p.pace_seconds == 0.0  # ローカルは pacing 不要
    assert p.dim == embedding_ollama.DIM


def test_get_provider_is_case_insensitive():
    assert get_provider("OLLAMA").name == "ollama"


def test_unknown_provider_raises():
    with pytest.raises(RuntimeError, match="未知の EMBEDDING_PROVIDER"):
        get_provider("openai")


def test_get_provider_reads_env(monkeypatch):
    monkeypatch.setenv(EMBEDDING_PROVIDER_ENV, "ollama")
    assert get_provider().name == "ollama"


def test_get_provider_default_is_gemini(monkeypatch):
    monkeypatch.delenv(EMBEDDING_PROVIDER_ENV, raising=False)
    assert get_provider().name == "gemini"


def test_collection_name_separates_by_provider():
    # gemini は後方互換でサフィックス無し、ollama は分離。
    assert collection_name_for(get_provider("gemini")) == COLLECTION_BASE
    assert collection_name_for(get_provider("ollama")) == f"{COLLECTION_BASE}_ollama"

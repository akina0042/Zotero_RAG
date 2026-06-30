"""Ollama embedding の integration テスト（実 Ollama サーバ）。

実行: uv run pytest -m integration
前提: `ollama serve` 起動 + `ollama pull qwen3-embedding:0.6b`。
既定の `uv run pytest` では除外される。
"""

import pytest

from src.config import load_env
from src.embedding_ollama import DIM, embed_texts


@pytest.mark.integration
def test_ollama_embed_real_returns_vectors():
    load_env()
    vecs = embed_texts(["semantic search over my Zotero library", "another passage"])
    assert len(vecs) == 2
    assert all(len(v) == DIM for v in vecs)  # qwen3-embedding:0.6b は 1024 次元
    assert all(isinstance(x, float) for x in vecs[0])

"""T1.4 embedding の integration テスト（実 Gemini API）。

実行: uv run pytest -m integration
GEMINI_API_KEY と疎通が必要。既定の `uv run pytest` では除外される。
"""

import pytest

from src.config import load_env
from src.embedding import embed_texts


@pytest.mark.integration
def test_embed_real_returns_vectors():
    load_env()
    vecs = embed_texts(["semantic search over my Zotero library"])
    assert len(vecs) == 1
    # text-embedding-004 は固定次元のベクトルを返す（次元 > 0 を確認）。
    assert len(vecs[0]) > 0
    assert all(isinstance(x, float) for x in vecs[0])

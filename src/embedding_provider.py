"""embedding provider の抽象。env の EMBEDDING_PROVIDER で gemini/ollama を切替える。

provider ごとに「embed 関数・ingest のバッチ/pacing 設定・collection 名・次元」を束ねる。
次元が違う（gemini 3072d / ollama 1024d）ため collection は provider 別に分離する
（gemini は後方互換のためサフィックス無し = 既存の "zotero_chunks" を維持）。

依存方向: embedding_provider → {embedding, embedding_ollama, config}。
ingest / search はこのモジュール経由で provider を解決する（循環依存を避ける）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from src import embedding as _gemini
from src import embedding_ollama as _ollama
from src.config import get_embedding_provider

# 全 provider 共通の collection 名ベース。
COLLECTION_BASE = "zotero_chunks"


@dataclass(frozen=True)
class Provider:
    """1 つの embedding provider の設定一式。"""
    name: str
    embed_texts: Callable[[list[str]], list[list[float]]]
    batch_size: int          # 1 リクエストあたりの最大 chunk 数
    token_budget: int        # ingest の token ベースバッチ予算（TPM 制約用）
    pace_seconds: float      # ingest のバッチ間待機（per-minute 制限の proactive 律速）
    collection_suffix: str   # collection 名のサフィックス（gemini は ""）
    dim: int                 # 出力次元（ドキュメント用）


# Gemini: 既存 reindex の挙動を踏襲（無料枠 TPM=30K に対し予算 24K・バッチ後 61s 待ち）。
_GEMINI = Provider(
    name="gemini",
    embed_texts=_gemini.embed_texts,
    batch_size=_gemini.BATCH_SIZE,
    token_budget=24000,
    pace_seconds=61.0,
    collection_suffix="",
    dim=3072,
)
# Ollama: ローカルでレート制限なし → pacing 不要、token 予算は実質無制限（件数のみで律速）。
_OLLAMA = Provider(
    name="ollama",
    embed_texts=_ollama.embed_texts,
    batch_size=_ollama.BATCH_SIZE,
    token_budget=10_000_000,
    pace_seconds=0.0,
    collection_suffix="ollama",
    dim=_ollama.DIM,
)

_PROVIDERS = {p.name: p for p in (_GEMINI, _OLLAMA)}


def get_provider(name: str | None = None) -> Provider:
    """provider を解決する。name 未指定なら env（EMBEDDING_PROVIDER）から。"""
    resolved = (name or get_embedding_provider()).strip().lower()
    try:
        return _PROVIDERS[resolved]
    except KeyError:
        raise RuntimeError(
            f"未知の EMBEDDING_PROVIDER: {resolved!r}（gemini | ollama のいずれか）"
        ) from None


def collection_name_for(provider: Provider) -> str:
    """provider に対応する Chroma collection 名（次元混在を防ぐため分離）。"""
    suffix = provider.collection_suffix
    return f"{COLLECTION_BASE}_{suffix}" if suffix else COLLECTION_BASE

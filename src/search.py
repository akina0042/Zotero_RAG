"""
search: query → top-k → deep link 出力（T1.5）。

M1 はここまで（LLM 生成なし）。CLI で query を受けて結果を表示する。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from src.config import load_env
from src.embedding import embed_texts
from src.ingest import get_collection


@dataclass
class Hit:
    """検索ヒット 1 件。deep_link は parent 欠落（standalone）時 None。"""
    text: str
    title: str
    parent_item_key: str
    deep_link: str | None
    distance: float


def to_deep_link(parent_item_key: str) -> str:
    """parent item key から Zotero deep link を組み立てる。

    -> "zotero://select/library/items/<parentItemKey>"
    ⚠️ attachment key ではなく parent item key を渡すこと。
    parent_item_key が None/空 のときは ValueError（standalone PDF は呼び出し側で除外）。
    """
    if not parent_item_key:
        raise ValueError(
            "parent_item_key is required (standalone PDF は呼び出し側で除外すること)"
        )
    return f"zotero://select/library/items/{parent_item_key}"


def search(
    query: str,
    k: int = 5,
    collection=None,
    embed_fn: Callable[[list[str]], list[list[float]]] = embed_texts,
) -> list[Hit]:
    """query を embed → top-k cosine 検索 → Hit のリスト（距離昇順）。"""
    if collection is None:
        collection = get_collection()
    query_vec = embed_fn([query])[0]
    res = collection.query(query_embeddings=[query_vec], n_results=k)

    # Chroma は各キーを [[...]]（クエリごと）でネストして返す。先頭クエリ分を取る。
    documents = res["documents"][0]
    metadatas = res["metadatas"][0]
    distances = res["distances"][0]

    hits: list[Hit] = []
    for text, meta, dist in zip(documents, metadatas, distances):
        parent = meta.get("parent_item_key") or ""
        hits.append(
            Hit(
                text=text,
                title=meta.get("title", ""),
                parent_item_key=parent,
                deep_link=to_deep_link(parent) if parent else None,
                distance=dist,
            )
        )
    return hits


def _format_hit(rank: int, hit: Hit) -> str:
    snippet = " ".join(hit.text.split())[:200]
    link = hit.deep_link or "(standalone PDF — deep link 不可)"
    return (
        f"#{rank} [dist={hit.distance:.4f}] {hit.title or '(no title)'}\n"
        f"    {link}\n"
        f"    {snippet}…"
    )


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print('usage: python -m src.search "your query"')
        sys.exit(1)
    load_env()
    query = " ".join(sys.argv[1:])
    results = search(query)
    if not results:
        print("ヒットなし（先に reindex したか確認してください）")
    for i, h in enumerate(results, 1):
        print(_format_hit(i, h))

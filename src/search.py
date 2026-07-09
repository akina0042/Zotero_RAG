"""
search: query → top-k → deep link 出力（T1.5）。

M1 はここまで（LLM 生成なし）。CLI で query を受けて結果を表示する。
"""

from __future__ import annotations

import os
import webbrowser
from dataclasses import dataclass
from typing import Callable

from src.config import load_env
from src.embedding_provider import get_provider
from src.ingest import get_collection

# OSC 8 ハイパーリンク。対応端末ではクリック可能になり、非対応端末ではラベル
# (=URL) がそのまま表示されコピー可能。
_OSC8 = "\033]8;;"
_ST = "\033\\"


def to_osc8_link(url: str, label: str) -> str:
    """テキストを OSC 8 ハイパーリンクで包む。"""
    return f"{_OSC8}{url}{_ST}{label}{_OSC8}{_ST}"


def _default_opener(url: str) -> None:
    """OS の登録プロトコルハンドラで URL を開く（Windows は Zotero が起動）。"""
    if hasattr(os, "startfile"):
        os.startfile(url)  # type: ignore[attr-defined]  # Windows 専用
    else:
        webbrowser.open(url)


def open_in_zotero(url: str, opener: Callable[[str], None] = _default_opener) -> None:
    """deep link を Zotero で開く。standalone PDF（URL 無し）は ValueError。"""
    if not url:
        raise ValueError("deep link がありません（standalone PDF）")
    opener(url)


@dataclass
class Hit:
    """検索ヒット 1 件。deep_link は parent 欠落（standalone）時 None。"""
    text: str
    title: str
    parent_item_key: str
    attachment_key: str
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


def _dedupe_key(hit: Hit) -> str:
    """論文単位の dedupe キー。standalone PDF は attachment 単位で区別する。"""
    return hit.parent_item_key or f"att:{hit.attachment_key}"


def search(
    query: str,
    k: int = 5,
    collection=None,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    per_paper: bool = True,
    provider: str | None = None,
) -> list[Hit]:
    """query を embed → cosine 検索 → Hit のリスト（距離昇順）。

    embed_fn / collection を渡さない場合は provider（gemini|ollama）から解決する。
    ⚠️ query の embedding と検索対象 collection は同じ provider で揃える必要がある
    （次元が違うと一致しない）。CLI は --provider / EMBEDDING_PROVIDER で両者を揃える。

    per_paper=True（既定）なら、論文（parent item）ごとに最良 chunk だけ残して
    上位 k 件返す。多めに取得してから dedupe するため、同じ論文で上位が埋まらない。
    per_paper=False なら chunk 単位の素の top-k。
    """
    if embed_fn is None or collection is None:
        prov = get_provider(provider)
        if embed_fn is None:
            embed_fn = prov.embed_texts
        if collection is None:
            collection = get_collection(provider=prov.name)
    query_vec = embed_fn([query])[0]
    # 論文単位 dedupe 用に多めに取得（k 本の異なる論文を確保するため）。
    fetch_n = max(k * 8, 40) if per_paper else k
    res = collection.query(query_embeddings=[query_vec], n_results=fetch_n)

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
                attachment_key=meta.get("attachment_key", ""),
                deep_link=to_deep_link(parent) if parent else None,
                distance=dist,
            )
        )

    if not per_paper:
        return hits[:k]

    # 距離昇順（Chroma が既に昇順）で、各論文の最初（=最良）の chunk だけ残す。
    seen: set[str] = set()
    deduped: list[Hit] = []
    for h in hits:
        key = _dedupe_key(h)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(h)
        if len(deduped) >= k:
            break
    return deduped


def _format_hit(rank: int, hit: Hit) -> str:
    snippet = " ".join(hit.text.split())[:200]
    title = hit.title or "(no title)"
    if hit.deep_link:
        # タイトルと URL の両方をクリック可能リンクにする（URL はコピー用にも残る）。
        title_line = to_osc8_link(hit.deep_link, title)
        link_line = to_osc8_link(hit.deep_link, hit.deep_link)
    else:
        title_line = title
        link_line = "(standalone PDF — deep link 不可)"
    return (
        f"#{rank} [dist={hit.distance:.4f}] {title_line}\n"
        f"    {link_line}\n"
        f"    {snippet}…"
    )


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m src.search",
        description="Zotero 蔵書を semantic 検索し、deep link を出力する（M1）。",
    )
    parser.add_argument("query", nargs="+", help="検索クエリ")
    parser.add_argument("-k", "--top-k", type=int, default=5, help="取得件数（既定 5）")
    parser.add_argument(
        "--open", type=int, metavar="N", dest="open_rank",
        help="N 位の結果を Zotero で直接開く（1 始まり）",
    )
    parser.add_argument(
        "--all-chunks", action="store_true",
        help="論文単位の重複排除をせず chunk 単位で表示する",
    )
    parser.add_argument(
        "--provider", choices=["gemini", "ollama"], default=None,
        help="embedding provider を上書き（既定は EMBEDDING_PROVIDER / gemini）",
    )
    args = parser.parse_args(argv)

    load_env()
    results = search(
        " ".join(args.query), k=args.top_k,
        per_paper=not args.all_chunks, provider=args.provider,
    )
    if not results:
        print("ヒットなし（先に `python -m src.ingest` で index したか確認）")
        return 0
    for i, h in enumerate(results, 1):
        print(_format_hit(i, h))

    if args.open_rank is not None:
        if not (1 <= args.open_rank <= len(results)):
            print(f"--open {args.open_rank}: 範囲外（1〜{len(results)}）")
            return 1
        hit = results[args.open_rank - 1]
        if not hit.deep_link:
            print(f"#{args.open_rank} は standalone PDF のため Zotero で開けません")
            return 1
        open_in_zotero(hit.deep_link)
        print(f"opened #{args.open_rank} in Zotero")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

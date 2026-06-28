"""
ingest: Zotero から取得 → chunk → embed → ChromaDB 投入。

M1 は全件再 index でよい（incremental は M2）。

TODO(T1.1) items / attachment 取得 + fulltext 取得
    - /items（書誌一覧）, /items?itemType=attachment（添付一覧）をページネーション取得
    - PDF attachment（data.contentType == "application/pdf"）に /items/<key>/fulltext
    - fulltext が空/404 の item は skip し、必ず log 出力（無言で欠落させない）

TODO(T1.2) attachment → parent mapping
    - data.parentItem を保持。parent 欠落（standalone PDF）は別扱いで log
    - itemKey ≠ attachmentKey に注意（deep link は parent へ）

TODO(T1.3) chunking
    - naive recursive character split、目安 ~800 tokens / overlap ~15%

TODO(T1.4) embedding + Chroma 投入
    - 各 chunk を text-embedding-004 で embed（GEMINI_API_KEY 必須）
    - ChromaDB（data/chroma/）に投入。metadata に parent itemKey・論文タイトル・
      （あれば）section/offset を保持（検索結果→deep link の生命線）
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Callable, Iterator

from src.config import load_env
from src.embedding import BATCH_SIZE as EMBED_BATCH
from src.embedding import embed_texts
from src.zotero_client import get_fulltext, iter_items

logger = logging.getLogger(__name__)

CHROMA_DIR = "data/chroma"
COLLECTION_NAME = "zotero_chunks"
# 実測で確定した無料枠の律速は TPM=30K input tokens/分（1 リクエストでも 30K 超で
# 429）。1 バッチのトークン合計をこの予算未満に抑える（chars/CHARS_PER_TOKEN で概算、
# 30K に対し余裕をもって 24K）。RPM(100)・RPD(1000) はこの粒度なら自動的に収まる。
TPM_TOKEN_BUDGET = 24000

# token をざっくり文字数換算する係数（naive chunking 用）。
# 厳密なトークナイザは M1 では使わない（§1 non-goals の精度志向を避ける）。
CHARS_PER_TOKEN = 4


@dataclass
class Chunk:
    """1 つの chunk。start/end は元テキストへの [start, end) インデックス。"""
    text: str
    index: int  # 同一文書内の通し番号（0 始まり・単調増加）
    start: int
    end: int


@dataclass
class Document:
    """1 つの PDF attachment 由来の本文 + deep link 用 metadata。"""
    attachment_key: str
    parent_key: str | None  # deep link 先（None は standalone PDF）
    title: str | None
    text: str


def _build_title_map() -> dict[str, str]:
    """書誌 item（非 attachment）の key -> title マップを作る。

    deep link 先（parent item）のタイトルを metadata に載せるため。
    """
    titles: dict[str, str] = {}
    for item in iter_items():
        data = item.get("data") or {}
        if data.get("itemType") == "attachment":
            continue
        key = data.get("key")
        title = data.get("title")
        if key and title:
            titles[key] = title
    return titles


def collect_documents() -> Iterator[Document]:
    """全 PDF attachment を走査し、本文付きの Document を yield する（T1.1+T1.2）。

    - 非 PDF attachment は対象外
    - fulltext が空/404 の item は skip し log（無言で欠落させない）
    - parent 欠落（standalone PDF）は yield するが log（deep link 不可を明示）
    """
    titles = _build_title_map()
    for att in iter_items(item_type="attachment"):
        data = att.get("data") or {}
        if data.get("contentType") != "application/pdf":
            continue
        key = data.get("key")
        parent = resolve_parent(att)
        text = get_fulltext(key)
        if not text:
            logger.warning("skip (no fulltext): attachment=%s parent=%s", key, parent)
            continue
        if not parent:
            logger.warning(
                "standalone PDF (no parent, deep link unavailable): attachment=%s", key
            )
        title = (titles.get(parent) if parent else None) or data.get("title")
        yield Document(attachment_key=key, parent_key=parent, title=title, text=text)


def resolve_parent(item: dict) -> str | None:
    """attachment item から parent item（論文本体）の key を返す。

    standalone PDF など parentItem が無い場合は None（呼び出し側で別扱い・log）。
    ⚠️ 返すのは parent の key であって attachment 自身の key ではない。
    """
    data = item.get("data") or {}
    # 空文字も「無し」として正規化する。
    return data.get("parentItem") or None


def chunk_text(
    text: str,
    target_tokens: int = 800,
    overlap_ratio: float = 0.15,
) -> list[Chunk]:
    """naive char split。各 chunk は概ね target_tokens 以下、隣接で overlap。

    契約:
      - 空/空白のみ -> []
      - target 未満 -> 1 chunk（text 全体）
      - chunk.text == text[chunk.start:chunk.end]
      - 先頭 chunk.start == 0 / 末尾 chunk.end == len(text)
      - overlap を除けば元テキストを取りこぼしなくカバーする
    """
    if not text.strip():
        return []

    target_chars = target_tokens * CHARS_PER_TOKEN
    if len(text) <= target_chars:
        return [Chunk(text=text, index=0, start=0, end=len(text))]

    overlap_chars = int(target_chars * overlap_ratio)
    stride = max(target_chars - overlap_chars, 1)  # overlap_ratio>=1 でも前進を保証

    chunks: list[Chunk] = []
    start = 0
    index = 0
    while start < len(text):
        end = min(start + target_chars, len(text))
        chunks.append(Chunk(text=text[start:end], index=index, start=start, end=end))
        if end == len(text):
            break
        start += stride
        index += 1
    return chunks


def build_records(
    documents: Iterator[Document],
) -> tuple[list[str], list[str], list[dict]]:
    """Document 群を chunk 化し、Chroma 投入用の (ids, texts, metadatas) を作る。

    - id は "<attachment_key>:<chunk_index>"（文書横断で一意）
    - metadata に parent_item_key・title を保持（検索結果→deep link の生命線）。
      Chroma は None を許さないので、欠落は "" に正規化する。
    """
    ids: list[str] = []
    texts: list[str] = []
    metadatas: list[dict] = []
    for doc in documents:
        for ch in chunk_text(doc.text):
            ids.append(f"{doc.attachment_key}:{ch.index}")
            texts.append(ch.text)
            metadatas.append(
                {
                    "attachment_key": doc.attachment_key,
                    "parent_item_key": doc.parent_key or "",
                    "title": doc.title or "",
                    "chunk_index": ch.index,
                    "start": ch.start,
                    "end": ch.end,
                }
            )
    return ids, texts, metadatas


def get_collection(
    persist_dir: str = CHROMA_DIR,
    name: str = COLLECTION_NAME,
    reset: bool = False,
):
    """ChromaDB の persistent collection を返す（cosine 距離）。

    reset=True で既存を削除してから作り直す（M1 は全件再 index 前提）。
    """
    import chromadb

    client = chromadb.PersistentClient(path=persist_dir)
    if reset:
        try:
            client.delete_collection(name)
        except Exception:  # noqa: BLE001 — 未作成なら無視
            pass
    return client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})


def _batch_by_tokens(
    texts: list[str],
    token_budget: int = TPM_TOKEN_BUDGET,
    max_count: int = EMBED_BATCH,
) -> list[list[int]]:
    """texts を「合計推定トークン <= token_budget かつ 件数 <= max_count」の
    バッチ（index のリスト）に分割する。TPM 超過を未然に防ぐ。
    """
    batches: list[list[int]] = []
    cur: list[int] = []
    cur_tokens = 0
    for i, t in enumerate(texts):
        tok = max(len(t) // CHARS_PER_TOKEN, 1)
        if cur and (cur_tokens + tok > token_budget or len(cur) >= max_count):
            batches.append(cur)
            cur, cur_tokens = [], 0
        cur.append(i)
        cur_tokens += tok
    if cur:
        batches.append(cur)
    return batches


def index_documents(
    collection,
    documents: Iterator[Document],
    embed_fn: Callable[[list[str]], list[list[float]]] = embed_texts,
    batch_size: int = EMBED_BATCH,
    token_budget: int = TPM_TOKEN_BUDGET,
    skip_existing: bool = False,
    pace_seconds: float = 0.0,
) -> int:
    """Document 群を chunk→embed→Chroma upsert する。投入した chunk 数を返す。

    バッチ単位で embed→即 upsert するため、途中で失敗しても成功分は永続化される。
    バッチは「合計トークン <= token_budget かつ 件数 <= batch_size」で区切る
    （無料枠の TPM=30K/分 を超えないため）。
    skip_existing=True なら、すでに collection にある id を embed せずに飛ばす
    （クォータ制約下での resume 用）。
    pace_seconds>0 なら各バッチ後に待機し、per-minute 制限を proactive に律速する。
    """
    ids, texts, metadatas = build_records(documents)

    if skip_existing and ids:
        existing = set(collection.get(ids=ids).get("ids", []))
        kept = [i for i, _id in enumerate(ids) if _id not in existing]
        ids = [ids[i] for i in kept]
        texts = [texts[i] for i in kept]
        metadatas = [metadatas[i] for i in kept]
        if existing:
            logger.info("resume: %d chunks already indexed, skipping", len(existing))

    batches = _batch_by_tokens(texts, token_budget, batch_size)
    total = 0
    for n, idxs in enumerate(batches):
        b_ids = [ids[i] for i in idxs]
        b_texts = [texts[i] for i in idxs]
        b_metas = [metadatas[i] for i in idxs]
        embeddings = embed_fn(b_texts)
        collection.upsert(
            ids=b_ids, embeddings=embeddings, documents=b_texts, metadatas=b_metas
        )
        total += len(b_ids)
        logger.info("indexed batch: +%d (total %d/%d)", len(b_ids), total, len(ids))
        if pace_seconds and n < len(batches) - 1:
            time.sleep(pace_seconds)
    return total


def reindex(persist_dir: str = CHROMA_DIR, reset: bool = False) -> int:
    """index のエントリポイント（T1.4）。投入 chunk 数を返す。

    既定は resume モード（reset=False + skip_existing）。クォータで途中失敗しても
    再実行すれば続きから埋められる。reset=True で作り直す。
    """
    load_env()
    collection = get_collection(persist_dir, reset=reset)
    # 無料枠は embed 100 contents/分。バッチ(=100)後に 61s 待ち、429 を未然に防ぐ。
    n = index_documents(
        collection, collect_documents(), skip_existing=True, pace_seconds=61.0
    )
    logger.info("indexed %d new chunks into %s", n, persist_dir)
    return n


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    do_reset = "--reset" in sys.argv
    count = reindex(reset=do_reset)
    print(f"done: {count} new chunks indexed")

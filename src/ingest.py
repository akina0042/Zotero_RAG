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
import re
import time
from dataclasses import dataclass
from typing import Callable, Iterator

from src.config import load_env
from src.embedding import BATCH_SIZE as EMBED_BATCH
from src.embedding import embed_texts
from src.embedding_provider import collection_name_for, get_provider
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
        cleaned = strip_references(text)
        if len(cleaned) < len(text):
            logger.info(
                "stripped references: attachment=%s (-%d chars)",
                key, len(text) - len(cleaned),
            )
        text = cleaned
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


# 文の終端（. ! ?・連続も可）が空白/閉じ括弧/引用符/行末で終わる位置、または
# 1 つ以上の改行を「区切り」とみなす。区切り直後で segment を切る（前処理は強制しない）。
# 略語（e.g., et al., Fig. など）で過剰分割しても、後段の greedy パックで target まで
# 再結合されるため無害。
_BOUNDARY_RE = re.compile(r"[.!?]+(?=[\s\"')\]]|$)|[\r\n]+")

# References / Bibliography 見出し（行全体がそれ）。番号付き（"7. References" 等）も許容。
_REF_HEADING_RE = re.compile(
    r"^[ \t]*(?:\d+\.?[ \t]+|[IVXLC]+\.?[ \t]+)?"
    r"(?:references|bibliography|works cited|literature cited|参考文献)"
    r"[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)


def strip_references(text: str, min_position_ratio: float = 0.5) -> str:
    """References / Bibliography 見出し以降を除去する（best-effort 前処理）。

    本文中の "references" 言及で誤爆しないよう、文書後半（min_position_ratio 以降）に
    現れる見出しのうち最後のものから末尾までを切り落とす。見出しが（行構造の無い
    fulltext などで）見つからなければ text をそのまま返す。
    """
    cut = None
    for m in _REF_HEADING_RE.finditer(text):
        if m.start() >= len(text) * min_position_ratio:
            cut = m.start()  # 後半の最後の見出しを採用
    if cut is None:
        return text
    return text[:cut].rstrip()


def _atomic_spans(
    start: int, end: int, max_chars: int, overlap_chars: int
) -> list[tuple[int, int]]:
    """文境界の無い長大 span を、max_chars 上限・overlap 付きで char 分割する fallback。"""
    spans: list[tuple[int, int]] = []
    stride = max(max_chars - overlap_chars, 1)  # overlap>=max でも前進を保証
    s = start
    while s < end:
        e = min(s + max_chars, end)
        spans.append((s, e))
        if e == end:
            break
        s += stride
    return spans


def _segment_spans(
    text: str, max_chars: int, overlap_chars: int
) -> list[tuple[int, int]]:
    """text を区切り（文末・改行）で contiguous な segment span 群に分ける。

    各 segment は [start, end)。max_chars を超える segment（巨大段落・改行無し
    fulltext 等）は _atomic_spans で overlap 付き char 分割する。
    """
    spans: list[tuple[int, int]] = []
    prev = 0
    for m in _BOUNDARY_RE.finditer(text):
        cut = m.end()
        if cut <= prev:
            continue
        if cut - prev > max_chars:
            spans.extend(_atomic_spans(prev, cut, max_chars, overlap_chars))
        else:
            spans.append((prev, cut))
        prev = cut
    if prev < len(text):
        if len(text) - prev > max_chars:
            spans.extend(_atomic_spans(prev, len(text), max_chars, overlap_chars))
        else:
            spans.append((prev, len(text)))
    return spans


def chunk_text(
    text: str,
    target_tokens: int = 800,
    overlap_ratio: float = 0.15,
) -> list[Chunk]:
    """文・段落境界を尊重した chunk 化。target_tokens は各 chunk の「上限」。

    ピリオド/改行で区切った segment を、合計が target を超えない範囲で greedy に
    1 chunk へ詰める。隣接 chunk は末尾 segment を再掲して overlap させる。文境界の
    無い長大 segment のみ従来の char split に fallback する。

    契約:
      - 空/空白のみ -> []
      - target 未満 -> 1 chunk（text 全体）
      - chunk.text == text[chunk.start:chunk.end]（連続スライス）
      - 先頭 chunk.start == 0 / 末尾 chunk.end == len(text)
      - overlap を除けば元テキストを取りこぼしなくカバーする（nxt.start <= prev.end）
      - 各 chunk.text の長さ <= target_tokens * CHARS_PER_TOKEN
    """
    if not text.strip():
        return []

    target_chars = target_tokens * CHARS_PER_TOKEN
    if len(text) <= target_chars:
        return [Chunk(text=text, index=0, start=0, end=len(text))]

    overlap_chars = int(target_chars * overlap_ratio)
    segments = _segment_spans(text, target_chars, overlap_chars)

    chunks: list[Chunk] = []
    n = len(segments)
    i = 0
    index = 0
    while i < n:
        start = segments[i][0]
        # target を超えない範囲で後続 segment を詰める（最低 1 つは入る）。
        j = i
        while j < n and (segments[j][1] - start) <= target_chars:
            j += 1
        end = segments[j - 1][1]
        chunks.append(Chunk(text=text[start:end], index=index, start=start, end=end))
        index += 1
        if end >= len(text):
            break
        # overlap: 次 chunk の開始を end - overlap_chars 以降の最初の segment 境界に戻す。
        next_i = j
        for k in range(i + 1, j):
            if segments[k][0] >= end - overlap_chars:
                next_i = k
                break
        i = next_i  # j >= i+1 なので必ず前進する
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
    name: str | None = None,
    reset: bool = False,
    provider: str | None = None,
):
    """ChromaDB の persistent collection を返す（cosine 距離）。

    name 未指定時は provider 別の collection 名を解決する（次元混在を防ぐため、
    gemini と ollama は別 collection。gemini は後方互換で "zotero_chunks"）。
    reset=True で既存を削除してから作り直す（M1 は全件再 index 前提）。
    """
    import chromadb

    if name is None:
        name = collection_name_for(get_provider(provider))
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
    progress_callback: Callable[[int, int], None] | None = None,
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

    if progress_callback:
        progress_callback(0, len(ids))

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
        if progress_callback:
            progress_callback(total, len(ids))
        if pace_seconds and n < len(batches) - 1:
            time.sleep(pace_seconds)
    return total


def reindex(
    persist_dir: str = CHROMA_DIR,
    reset: bool = False,
    progress_callback: Callable[[int, int], None] | None = None,
    provider: str | None = None,
) -> int:
    """index のエントリポイント（T1.4）。投入 chunk 数を返す。

    provider（gemini|ollama）ごとに別 collection へ投入し、バッチ/pacing 設定も
    provider から取る（Gemini は TPM 律速で 61s pacing、Ollama はローカルで pacing 不要）。
    既定は resume モード（reset=False + skip_existing）。途中失敗しても再実行で続きから。
    reset=True で作り直す。
    """
    load_env()
    prov = get_provider(provider)
    collection = get_collection(persist_dir, reset=reset, provider=prov.name)
    # reset=True の場合は skip_existing=False にして最初から入れ直す。
    n = index_documents(
        collection,
        collect_documents(),
        embed_fn=prov.embed_texts,
        batch_size=prov.batch_size,
        token_budget=prov.token_budget,
        skip_existing=not reset,
        pace_seconds=prov.pace_seconds,
        progress_callback=progress_callback,
    )
    logger.info(
        "indexed %d new chunks into %s [provider=%s]", n, persist_dir, prov.name
    )
    return n


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(
        prog="python -m src.ingest",
        description="Zotero fulltext を chunk→embed→Chroma 投入する（T1.4）。",
    )
    parser.add_argument(
        "--reset", action="store_true", help="既存 collection を削除して作り直す"
    )
    parser.add_argument(
        "--provider", choices=["gemini", "ollama"], default=None,
        help="embedding provider を上書き（既定は EMBEDDING_PROVIDER / gemini）",
    )
    args = parser.parse_args()
    count = reindex(reset=args.reset, provider=args.provider)
    print(f"done: {count} new chunks indexed")

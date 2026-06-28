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

from dataclasses import dataclass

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

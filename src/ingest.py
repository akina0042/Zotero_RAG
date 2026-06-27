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

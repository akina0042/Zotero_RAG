"""
search: query → top-k → deep link 出力。

M1 はここまで（LLM 生成なし）。CLI で query を受けて結果を表示する形でよい。

TODO(T1.5)
    - query を text-embedding-004 で embed → ChromaDB で top-k cosine 検索
    - 出力: ヒット chunk のテキスト + 出典タイトル
      + zotero://select/library/items/<parentItemKey>
"""

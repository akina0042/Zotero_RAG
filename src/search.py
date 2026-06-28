"""
search: query → top-k → deep link 出力。

M1 はここまで（LLM 生成なし）。CLI で query を受けて結果を表示する形でよい。

TODO(T1.5)
    - query を text-embedding-004 で embed → ChromaDB で top-k cosine 検索
    - 出力: ヒット chunk のテキスト + 出典タイトル
      + zotero://select/library/items/<parentItemKey>
"""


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

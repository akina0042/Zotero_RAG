"""T1.5 search の unit テスト（Chroma collection と embed をモック）。"""

import pytest

from src.search import Hit, open_in_zotero, search, to_osc8_link


class FakeCollection:
    """Chroma の query 戻り値形（各キー [[...]] ネスト）を模す。"""

    def __init__(self, result):
        self._result = result
        self.last_query = None

    def query(self, query_embeddings, n_results):
        self.last_query = {"emb": query_embeddings, "k": n_results}
        return self._result


def _result(rows):
    return {
        "documents": [[r["text"] for r in rows]],
        "metadatas": [[r["meta"] for r in rows]],
        "distances": [[r["dist"] for r in rows]],
    }


def test_maps_rows_to_hits_in_order():
    col = FakeCollection(
        _result([
            {"text": "chunk A", "meta": {"parent_item_key": "P1", "title": "Paper A"},
             "dist": 0.1},
            {"text": "chunk B", "meta": {"parent_item_key": "P2", "title": "Paper B"},
             "dist": 0.3},
        ])
    )
    hits = search("q", k=2, collection=col, embed_fn=lambda t: [[0.0, 1.0]])
    assert [h.title for h in hits] == ["Paper A", "Paper B"]
    assert hits[0].distance == 0.1
    assert isinstance(hits[0], Hit)


def test_builds_deep_link_for_parent():
    col = FakeCollection(
        _result([
            {"text": "c", "meta": {"parent_item_key": "P1", "title": "t"}, "dist": 0.2}
        ])
    )
    hits = search("q", collection=col, embed_fn=lambda t: [[0.0]])
    assert hits[0].deep_link == "zotero://select/library/items/P1"


def test_standalone_pdf_has_no_deep_link():
    col = FakeCollection(
        _result([
            {"text": "c", "meta": {"parent_item_key": "", "title": "orphan"}, "dist": 0.2}
        ])
    )
    hits = search("q", collection=col, embed_fn=lambda t: [[0.0]])
    assert hits[0].deep_link is None


def test_query_is_embedded_and_k_passed():
    col = FakeCollection(_result([]))
    calls = []
    search(
        "hello", k=7, collection=col,
        embed_fn=lambda t: calls.append(t) or [[0.5]], per_paper=False,
    )
    assert calls == [["hello"]]  # query を 1 回 embed
    assert col.last_query["k"] == 7  # per_paper=False なら k をそのまま渡す


def test_per_paper_dedupes_same_paper():
    rows = [
        {"text": "c1", "meta": {"parent_item_key": "P1", "title": "A",
                                "attachment_key": "AT1"}, "dist": 0.1},
        {"text": "c2", "meta": {"parent_item_key": "P1", "title": "A",
                                "attachment_key": "AT1"}, "dist": 0.2},
        {"text": "c3", "meta": {"parent_item_key": "P2", "title": "B",
                                "attachment_key": "AT2"}, "dist": 0.3},
    ]
    hits = search("q", k=2, collection=FakeCollection(_result(rows)),
                  embed_fn=lambda t: [[0.0]], per_paper=True)
    assert [h.parent_item_key for h in hits] == ["P1", "P2"]  # 同論文は 1 件に圧縮
    assert hits[0].text == "c1"  # 各論文の最良 chunk を残す


def test_per_paper_false_keeps_duplicate_chunks():
    rows = [
        {"text": "c1", "meta": {"parent_item_key": "P1", "title": "A"}, "dist": 0.1},
        {"text": "c2", "meta": {"parent_item_key": "P1", "title": "A"}, "dist": 0.2},
    ]
    hits = search("q", k=5, collection=FakeCollection(_result(rows)),
                  embed_fn=lambda t: [[0.0]], per_paper=False)
    assert len(hits) == 2  # dedupe せず chunk をそのまま返す


def test_osc8_link_wraps_url_and_label():
    link = to_osc8_link("zotero://select/library/items/P1", "Paper A")
    # ESC]8;;URL ST label ESC]8;; ST の構造
    assert link == "\033]8;;zotero://select/library/items/P1\033\\Paper A\033]8;;\033\\"
    assert "zotero://select/library/items/P1" in link
    assert "Paper A" in link


def test_open_in_zotero_calls_opener_with_url():
    opened = []
    open_in_zotero("zotero://select/library/items/P1", opener=opened.append)
    assert opened == ["zotero://select/library/items/P1"]


def test_open_in_zotero_rejects_empty():
    with pytest.raises(ValueError):
        open_in_zotero("", opener=lambda u: None)

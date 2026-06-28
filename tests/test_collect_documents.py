"""T1.1+T1.2 collect_documents の unit テスト（zotero_client をモック）。"""

import pytest

from src import ingest


def _att(key, parent=None, content_type="application/pdf", title=None):
    data = {"key": key, "itemType": "attachment", "contentType": content_type}
    if parent is not None:
        data["parentItem"] = parent
    if title is not None:
        data["title"] = title
    return {"key": key, "data": data}


@pytest.fixture
def patch_sources(monkeypatch):
    """iter_items / get_fulltext を制御可能にする helper を返す。"""

    def setup(attachments, fulltexts, title_items=None):
        def fake_iter_items(item_type=None, page_size=100):
            if item_type == "attachment":
                return iter(attachments)
            return iter(title_items or [])

        monkeypatch.setattr(ingest, "iter_items", fake_iter_items)
        monkeypatch.setattr(ingest, "get_fulltext", lambda key: fulltexts.get(key))

    return setup


def test_skips_non_pdf(patch_sources):
    patch_sources(
        attachments=[_att("A1", parent="P1", content_type="text/html")],
        fulltexts={"A1": "ignored"},
    )
    assert list(ingest.collect_documents()) == []


def test_skips_empty_fulltext_and_logs(patch_sources, caplog):
    patch_sources(
        attachments=[_att("A1", parent="P1")],
        fulltexts={"A1": None},  # 本文なし
    )
    with caplog.at_level("WARNING"):
        docs = list(ingest.collect_documents())
    assert docs == []
    assert any("no fulltext" in r.message for r in caplog.records)


def test_yields_document_with_parent_title(patch_sources):
    patch_sources(
        attachments=[_att("A1", parent="P1", title="attachment.pdf")],
        fulltexts={"A1": "body text"},
        title_items=[{"data": {"key": "P1", "itemType": "journalArticle",
                               "title": "Real Paper Title"}}],
    )
    docs = list(ingest.collect_documents())
    assert len(docs) == 1
    d = docs[0]
    assert d.attachment_key == "A1"
    assert d.parent_key == "P1"
    assert d.title == "Real Paper Title"  # parent のタイトルを優先
    assert d.text == "body text"


def test_standalone_pdf_yielded_but_logged(patch_sources, caplog):
    patch_sources(
        attachments=[_att("A1", parent=None, title="orphan.pdf")],
        fulltexts={"A1": "body"},
    )
    with caplog.at_level("WARNING"):
        docs = list(ingest.collect_documents())
    assert len(docs) == 1
    assert docs[0].parent_key is None
    assert docs[0].title == "orphan.pdf"  # parent 無ければ attachment title に fallback
    assert any("standalone PDF" in r.message for r in caplog.records)

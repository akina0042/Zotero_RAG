"""T1.1 zotero_client の unit テスト（HTTP は _get_json をモック）。"""

import urllib.error

import pytest

from src import zotero_client as zc


def _page(items, total):
    """(_get_json が返す) (status, headers, body) を組む。"""
    return 200, {"Total-Results": str(total)}, items


def test_pagination_walks_all_pages(monkeypatch):
    """Total-Results=250 / page_size=100 -> start 0,100,200 の 3 ページを走査。"""
    calls = []
    pages = {
        0: _page([{"i": n} for n in range(100)], 250),
        100: _page([{"i": n} for n in range(100, 200)], 250),
        200: _page([{"i": n} for n in range(200, 250)], 250),
    }

    def fake_get_json(path, query=""):
        start = int(dict(p.split("=") for p in query.split("&"))["start"])
        calls.append(start)
        return pages[start]

    monkeypatch.setattr(zc, "_get_json", fake_get_json)
    items = list(zc.iter_items(page_size=100))

    assert calls == [0, 100, 200]
    assert len(items) == 250


def test_pagination_empty_library(monkeypatch):
    """Total-Results=0 -> 例外なしで空。"""
    monkeypatch.setattr(zc, "_get_json", lambda path, query="": _page([], 0))
    assert list(zc.iter_items()) == []


def test_item_type_filter_is_passed(monkeypatch):
    captured = {}

    def fake_get_json(path, query=""):
        captured["query"] = query
        return _page([], 0)

    monkeypatch.setattr(zc, "_get_json", fake_get_json)
    list(zc.iter_items(item_type="attachment"))
    assert "itemType=attachment" in captured["query"]


def test_get_fulltext_returns_content(monkeypatch):
    monkeypatch.setattr(
        zc, "_get_json", lambda path, query="": (200, {}, {"content": "hello"})
    )
    assert zc.get_fulltext("ATT1") == "hello"


def test_get_fulltext_empty_content_is_none(monkeypatch):
    monkeypatch.setattr(
        zc, "_get_json", lambda path, query="": (200, {}, {"content": ""})
    )
    assert zc.get_fulltext("ATT1") is None


def test_get_fulltext_404_is_none(monkeypatch):
    def raise_404(path, query=""):
        raise urllib.error.HTTPError(path, 404, "Not Found", {}, None)

    monkeypatch.setattr(zc, "_get_json", raise_404)
    assert zc.get_fulltext("ATT1") is None


def test_get_fulltext_other_http_error_propagates(monkeypatch):
    def raise_500(path, query=""):
        raise urllib.error.HTTPError(path, 500, "Server Error", {}, None)

    monkeypatch.setattr(zc, "_get_json", raise_500)
    with pytest.raises(urllib.error.HTTPError):
        zc.get_fulltext("ATT1")

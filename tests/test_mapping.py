"""T1.2 attachment -> parent mapping の unit テスト（純粋ロジック）。"""

import pytest

from src.ingest import resolve_parent


def _attachment(key: str, parent: str | None) -> dict:
    """Zotero local API の item 形（probe で確認した構造）を模した最小 fixture。"""
    data = {"key": key, "itemType": "attachment", "contentType": "application/pdf"}
    if parent is not None:
        data["parentItem"] = parent
    return {"key": key, "data": data}


def test_returns_parent_key():
    item = _attachment("ATTACH01", parent="PARENT01")
    assert resolve_parent(item) == "PARENT01"


def test_returns_parent_not_attachment_key():
    """⚠️ attachment 自身の key を返してはいけない（deep link が壊れる）。"""
    item = _attachment("ATTACH01", parent="PARENT01")
    result = resolve_parent(item)
    assert result != "ATTACH01"
    assert result == "PARENT01"


def test_standalone_pdf_returns_none():
    """parentItem 欠落（standalone PDF）は None（呼び出し側で別扱い・log）。"""
    item = _attachment("ATTACH02", parent=None)
    assert resolve_parent(item) is None


def test_missing_data_returns_none():
    """data 自体が無い壊れた item でも例外を投げず None。"""
    assert resolve_parent({"key": "X"}) is None

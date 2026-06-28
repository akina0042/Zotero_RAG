"""T1.5 deep link 生成の unit テスト（純粋ロジック）。"""

import pytest

from src.search import to_deep_link


def test_exact_format():
    assert (
        to_deep_link("PARENT01")
        == "zotero://select/library/items/PARENT01"
    )


def test_uses_given_key_verbatim():
    assert to_deep_link("ABCD1234").endswith("/items/ABCD1234")


@pytest.mark.parametrize("bad", [None, ""])
def test_rejects_missing_key(bad):
    """standalone PDF（parent 無し）は呼び出し側で除外する契約。"""
    with pytest.raises(ValueError):
        to_deep_link(bad)

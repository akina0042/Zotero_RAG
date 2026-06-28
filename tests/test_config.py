"""GEMINI_API_KEY 読み込み契約の unit テスト（fail-fast）。

⚠️ 本物の鍵は絶対に使わない/書かない。env は monkeypatch でダミーを注入する。
"""

import pytest

from src.config import get_gemini_api_key


def test_missing_key_raises(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        get_gemini_api_key()


def test_empty_key_raises(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    with pytest.raises(RuntimeError):
        get_gemini_api_key()


def test_returns_key_when_set(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-key")
    assert get_gemini_api_key() == "dummy-key"

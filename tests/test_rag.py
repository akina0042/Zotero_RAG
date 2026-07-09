"""RAGモジュールの単体テスト (M2)。"""

from __future__ import annotations

import pytest
from src.rag import generate_answer, RAGResponse
from src.search import Hit


def test_generate_answer_no_hits(mocker):
    """検索結果がヒットしなかった場合のテスト。"""
    # src.rag 内で呼び出される search をモックする
    mocker.patch("src.rag.search", return_value=[])

    # 実行
    res = generate_answer("any query")

    # 検証
    assert isinstance(res, RAGResponse)
    assert "関連する論文が見つかりませんでした" in res.answer
    assert res.hits == []


def test_generate_answer_success(mocker):
    """検索結果がヒットし、Geminiでの回答生成に成功した場合のテスト。"""
    # 1. 検索結果のモック
    mock_hits = [
        Hit(
            text="This is chunk 1 content containing some methods.",
            title="Paper A",
            parent_item_key="itemA",
            attachment_key="attA",
            deep_link="zotero://select/library/items/itemA",
            distance=0.15,
        ),
        Hit(
            text="This is chunk 2 content talking about results.",
            title="Paper B",
            parent_item_key="itemB",
            attachment_key="attB",
            deep_link="zotero://select/library/items/itemB",
            distance=0.25,
        ),
    ]
    mocker.patch("src.rag.search", return_value=mock_hits)

    # 2. Gemini クライアントのモック
    mock_client = mocker.MagicMock()
    mock_response = mocker.MagicMock()
    mock_response.text = "Based on [1], methods are explained. Results are in [2, §Results]."
    mock_client.models.generate_content.return_value = mock_response
    mocker.patch("src.rag._get_client", return_value=mock_client)

    # 実行
    res = generate_answer("What are the methods?")

    # 検証
    assert isinstance(res, RAGResponse)
    assert res.answer == "Based on [1], methods are explained. Results are in [2, §Results]."
    assert len(res.hits) == 2
    assert res.hits[0].title == "Paper A"
    assert res.hits[1].title == "Paper B"

    # APIが想定通り呼び出されているか検証
    mock_client.models.generate_content.assert_called_once()
    call_args = mock_client.models.generate_content.call_args[1]
    
    # プロンプトの中に検索したチャンクのテキストが含まれているか
    assert "What are the methods?" in call_args["contents"]
    assert "This is chunk 1 content" in call_args["contents"]
    assert "Paper B" in call_args["contents"]
    
    # システムプロンプトの確認
    config = call_args["config"]
    assert "You are a helpful and precise academic assistant" in config.system_instruction
    assert config.temperature == 0.2

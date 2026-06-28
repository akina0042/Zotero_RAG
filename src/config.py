"""設定・シークレットの読み込み（M1 では GEMINI_API_KEY のみ）。

方針:
  - .env の読み込み（load_env）と、env からの値取得（get_gemini_api_key）を分離する。
    こうすると後者は os.environ だけに依存し、実 .env なしに unit テストできる。
  - 鍵が無ければ起動時に明確なメッセージで fail-fast する（実行時の不親切な
    エラーで落とさない）。
"""

from __future__ import annotations

import os

from dotenv import load_dotenv

GEMINI_API_KEY_ENV = "GEMINI_API_KEY"


def load_env() -> None:
    """.env を環境変数へ読み込む。エントリポイント冒頭で 1 回呼ぶ。"""
    load_dotenv()


def get_gemini_api_key() -> str:
    """GEMINI_API_KEY を返す。未設定なら分かりやすいエラーで落とす。"""
    key = os.environ.get(GEMINI_API_KEY_ENV)
    if not key:
        raise RuntimeError(
            f"{GEMINI_API_KEY_ENV} が未設定です。.env に設定してください"
            "（.env.example を参照）。"
        )
    return key

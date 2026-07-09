"""設定・シークレットの読み込み。

方針:
  - .env の読み込み（load_env）と、env からの値取得（get_*）を分離する。
    こうすると後者は os.environ だけに依存し、実 .env なしに unit テストできる。
  - 鍵が無ければ起動時に明確なメッセージで fail-fast する（実行時の不親切な
    エラーで落とさない）。
  - embedding / 生成 LLM の provider は env で切替（gemini=外部 API / ollama=ローカル）。
"""

from __future__ import annotations

import os

from dotenv import load_dotenv

GEMINI_API_KEY_ENV = "GEMINI_API_KEY"

# embedding / 生成 provider の選択と Ollama 接続設定。
EMBEDDING_PROVIDER_ENV = "EMBEDDING_PROVIDER"
LLM_PROVIDER_ENV = "LLM_PROVIDER"
OLLAMA_HOST_ENV = "OLLAMA_HOST"
OLLAMA_EMBED_MODEL_ENV = "OLLAMA_EMBED_MODEL"
OLLAMA_CHAT_MODEL_ENV = "OLLAMA_CHAT_MODEL"

DEFAULT_EMBEDDING_PROVIDER = "gemini"  # 後方互換。ローカル運用は .env で ollama に。
DEFAULT_LLM_PROVIDER = "gemini"  # 後方互換。ローカル運用は .env で ollama に。
DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_OLLAMA_EMBED_MODEL = "qwen3-embedding:0.6b"  # 1024 次元
DEFAULT_OLLAMA_CHAT_MODEL = "qwen2.5:7b-instruct"  # RAG 回答生成用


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


def get_embedding_provider() -> str:
    """embedding provider 名（"gemini" | "ollama"）。既定は gemini。"""
    return os.environ.get(
        EMBEDDING_PROVIDER_ENV, DEFAULT_EMBEDDING_PROVIDER
    ).strip().lower()


def get_llm_provider() -> str:
    """生成 LLM provider 名（"gemini" | "ollama"）。既定は gemini。"""
    return os.environ.get(
        LLM_PROVIDER_ENV, DEFAULT_LLM_PROVIDER
    ).strip().lower()


def get_ollama_host() -> str:
    """Ollama サーバの base URL（既定 http://localhost:11434）。"""
    return os.environ.get(OLLAMA_HOST_ENV, DEFAULT_OLLAMA_HOST).strip()


def get_ollama_embed_model() -> str:
    """Ollama の埋め込みモデル名（既定 qwen3-embedding:0.6b）。"""
    return os.environ.get(
        OLLAMA_EMBED_MODEL_ENV, DEFAULT_OLLAMA_EMBED_MODEL
    ).strip()


def get_ollama_chat_model() -> str:
    """Ollama の生成（chat）モデル名（既定 qwen2.5:7b-instruct）。"""
    return os.environ.get(
        OLLAMA_CHAT_MODEL_ENV, DEFAULT_OLLAMA_CHAT_MODEL
    ).strip()

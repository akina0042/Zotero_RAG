"""Ollama（ローカル）で RAG 回答を生成する。外部 API に依存しない生成経路。

既定モデルは qwen2.5:7b-instruct。Ollama サーバ（既定 http://localhost:11434）の
/api/chat を stream=false で叩く。ローカル実行でレート制限が無いため、Gemini 経路の
ような 429/503 retry は不要（接続不可・モデル未取得のみ明示エラーにする）。

依存を増やさないよう HTTP は stdlib の urllib で行う（embedding_ollama と同方針）。
"""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request

from src.config import get_ollama_chat_model, get_ollama_host

logger = logging.getLogger(__name__)

_TIMEOUT = 180.0


def _post(url: str, payload: dict) -> dict:
    """JSON を POST して JSON 応答を返す。接続/モデル不在は分かりやすい例外に変換。"""
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=_TIMEOUT) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        if e.code == 404:
            raise RuntimeError(
                f"Ollama モデルが見つかりません。`ollama pull {get_ollama_chat_model()}`"
                f" を実行してください。応答: {body}"
            ) from e
        raise RuntimeError(f"Ollama HTTP {e.code}: {body}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(
            f"Ollama に接続できません（{url}）。`ollama serve` が起動しているか確認"
            f"してください。詳細: {e.reason}"
        ) from e


def generate(system_instruction: str, prompt: str, temperature: float = 0.2) -> str:
    """system + user プロンプトから回答テキストを生成して返す（1 リクエスト・非 stream）。"""
    host = get_ollama_host().rstrip("/")
    model = get_ollama_chat_model()
    logger.info("generating answer with ollama model %s", model)
    res = _post(
        f"{host}/api/chat",
        {
            "model": model,
            "messages": [
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "options": {"temperature": temperature},
        },
    )
    msg = res.get("message") or {}
    content = msg.get("content")
    if not isinstance(content, str):
        raise RuntimeError(
            f"Ollama 応答が不正です（message.content 欠落）。keys={list(res)}"
        )
    return content

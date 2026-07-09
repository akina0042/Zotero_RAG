"""Ollama（ローカル）で埋め込みを生成する。外部 API に依存しない経路。

既定モデルは qwen3-embedding:0.6b（1024 次元）。Ollama サーバ（既定
http://localhost:11434）の /api/embed を叩く。ローカル実行でレート制限が無いため、
Gemini 経路のような retry/pacing は不要（接続不可・モデル未取得のみ明示エラーにする）。

依存を増やさないよう HTTP は stdlib の urllib で行う（requests/ollama パッケージ不要）。

NOTE: qwen3-embedding は query 側に instruction prefix を付けると retrieval が僅かに
向上するが、embed_texts は ingest（文書）と search（query）で共通の対称インタフェース
なので M1 では付けない（TODO: query/document 非対称化は M3 の比較実験で検討）。
"""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request

from src.config import get_ollama_embed_model, get_ollama_host

logger = logging.getLogger(__name__)

# qwen3-embedding:0.6b の次元（ドキュメント用。Chroma は実ベクトルから次元を推定する）。
DIM = 1024
# ローカルなので大きめでよいが、巨大ペイロードを避けて適度に分割する。
BATCH_SIZE = 64
_TIMEOUT = 120.0
# 数値表など token が膨らむ chunk（~3200 chars が 2000+ tokens になる）は、runner の
# 既定 micro-batch（-ub 2048）を超えると embedding では処理できず runner ごと落ちる
# （HTTP 400 "EOF"、truncate 指定でも再現）。num_ctx と num_batch を揃えて拡大する。
# chunk 上限 ~3200 chars は最悪 2 tokens/char でも 8192 に収まる。
NUM_CTX = 8192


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
                f"Ollama モデルが見つかりません。`ollama pull {get_ollama_embed_model()}`"
                f" を実行してください。応答: {body}"
            ) from e
        raise RuntimeError(f"Ollama HTTP {e.code}: {body}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(
            f"Ollama に接続できません（{url}）。`ollama serve` が起動しているか確認"
            f"してください。詳細: {e.reason}"
        ) from e


def _embed_batch(texts: list[str]) -> list[list[float]]:
    """1 バッチ分を埋め込む（実 HTTP・1 リクエスト）。"""
    host = get_ollama_host().rstrip("/")
    model = get_ollama_embed_model()
    res = _post(
        f"{host}/api/embed",
        {
            "model": model,
            "input": texts,
            "options": {"num_ctx": NUM_CTX, "num_batch": NUM_CTX},
        },
    )
    embs = res.get("embeddings")
    if not isinstance(embs, list) or len(embs) != len(texts):
        raise RuntimeError(
            "Ollama 応答が不正です（embeddings 欠落 / 件数不一致）。"
            f"keys={list(res)} expected={len(texts)}"
        )
    return [[float(x) for x in e] for e in embs]


def embed_texts(texts: list[str], batch_size: int = BATCH_SIZE) -> list[list[float]]:
    """texts を batch_size ごとに分割して埋め込み、ベクトルのリストを返す。"""
    vectors: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        vectors.extend(_embed_batch(texts[i:i + batch_size]))
    return vectors

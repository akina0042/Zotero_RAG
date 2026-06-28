"""Gemini embedding で埋め込みを生成する（T1.4）。

方針:
  - _embed_batch（実 API 呼び出し）と embed_texts（バッチ分割）を分離し、
    後者を mock unit でテストできるようにする。
  - client は遅延生成（import 時に鍵を要求しない。鍵は呼び出し時に fail-fast）。

NOTE: IMPLEMENTATION_PLAN は text-embedding-004 を指定していたが、現行 API では
提供終了（404）。利用可能な stable モデル gemini-embedding-001 を採用する。
"""

from __future__ import annotations

import logging
import re
import time

from src.config import get_gemini_api_key

logger = logging.getLogger(__name__)

MODEL = "gemini-embedding-001"
# 無料枠は RPM=100 requests/分、かつ 1 content=1 request。100 ちょうどの一括バーストは
# 窓に残りがあると即超過するため、余裕をもって 80 にする（1 バッチ/分で 80 req/分）。
# RPD=1000・TPM=30K には余裕があり、律速は RPM のみ。
BATCH_SIZE = 80
MAX_RETRIES = 6
# 無料枠は 100 contents/分。レートリミッタは拒否リクエストも窓にカウントするため、
# 60 秒未満で再試行すると窓がリセットされず復帰できない。最低でも丸々 1 分待つ。
_MIN_RETRY_DELAY = 60.0
_RETRY_BUFFER = 3.0

_client = None


def _get_client():
    global _client
    if _client is None:
        from google import genai

        _client = genai.Client(api_key=get_gemini_api_key())
    return _client


def _embed_batch(texts: list[str]) -> list[list[float]]:
    """1 バッチ分を埋め込む（実 API・1 リクエスト）。"""
    resp = _get_client().models.embed_content(model=MODEL, contents=texts)
    return [list(e.values) for e in resp.embeddings]


def _parse_retry_delay(err: Exception) -> float:
    """429 エラーから待機秒数を決める。

    推奨秒数が読めてもレート窓(60s)を必ず跨ぐよう最低 1 分は待つ（拒否リクエストも
    窓にカウントされるため、60s 未満の再試行では復帰できない）。
    """
    s = str(err)
    m = re.search(r"retry in ([0-9.]+)s", s) or re.search(r"retryDelay'?:?\s*'?(\d+)s", s)
    suggested = float(m.group(1)) if m else _MIN_RETRY_DELAY
    return max(suggested, _MIN_RETRY_DELAY) + _RETRY_BUFFER


def _embed_batch_with_retry(texts: list[str]) -> list[list[float]]:
    """429（レート制限）なら推奨秒数だけ待って再試行する。

    バッチは原子的（成功 or 拒否）なので、再送による二重消費は起きない。
    """
    for attempt in range(MAX_RETRIES):
        try:
            return _embed_batch(texts)
        except Exception as e:  # noqa: BLE001
            if getattr(e, "code", None) == 429 and attempt < MAX_RETRIES - 1:
                delay = _parse_retry_delay(e)
                logger.warning(
                    "rate limited (429); sleeping %.0fs then retry (attempt %d/%d)",
                    delay, attempt + 1, MAX_RETRIES,
                )
                time.sleep(delay)
                continue
            raise
    raise RuntimeError("unreachable")


def embed_texts(texts: list[str], batch_size: int = BATCH_SIZE) -> list[list[float]]:
    """texts を batch_size ごとに分割して埋め込み、ベクトルのリストを返す。"""
    vectors: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        vectors.extend(_embed_batch_with_retry(texts[i:i + batch_size]))
    return vectors

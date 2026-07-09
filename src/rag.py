"""RAG (Retrieval-Augmented Generation) 回答生成モジュール（M2）。

ChromaDB から取得した検索結果をコンテキストとして LLM に入力し、インラインの引用
（citation）を含む回答を生成します。生成 provider は LLM_PROVIDER で切替（gemini=外部
API / ollama=ローカル）。無料枠の Gemini は 429/503 が頻発するため、ローカル Ollama を
既定の代替として選べる。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable

from src.config import get_gemini_api_key, get_llm_provider
from src.search import Hit, search

logger = logging.getLogger(__name__)

# Gemini 経路の生成モデル
# gemini-2.0-flash-lite は無料枠の quota が 0（対象外）になったため 2.5 を使う
GENERATION_MODEL = "gemini-2.5-flash-lite"

# 生成の温度（精確性を高めるため低め）。provider 共通。
GENERATION_TEMPERATURE = 0.2

_client = None


def _get_client():
    global _client
    if _client is None:
        from google import genai

        _client = genai.Client(api_key=get_gemini_api_key())
    return _client


@dataclass
class RAGResponse:
    """RAGの回答と参照したHitリスト。"""
    answer: str
    hits: list[Hit]


def generate_answer(
    query: str,
    k: int = 5,
    collection=None,
    embed_fn: Callable[[list[str]], list[list[float]]] = None,
    per_paper: bool = True,
) -> RAGResponse:
    """検索を実行し、その結果（ヒットしたチャンク）を基に回答を生成する。"""
    # 1. 検索を実行
    search_kwargs = {"query": query, "k": k, "collection": collection, "per_paper": per_paper}
    if embed_fn is not None:
        search_kwargs["embed_fn"] = embed_fn

    hits = search(**search_kwargs)
    if not hits:
        return RAGResponse(
            answer="関連する論文が見つかりませんでした。インデックスに論文が登録されているか確認してください。",
            hits=[],
        )

    # 2. コンテキストの構築
    context_parts = []
    for idx, hit in enumerate(hits, 1):
        context_parts.append(
            f"--- Document [{idx}] ---\n"
            f"Title: {hit.title}\n"
            f"Content: {hit.text}\n"
        )
    context = "\n".join(context_parts)

    # 3. システムプロンプトおよびユーザー指示の構築
    system_instruction = (
        "You are a helpful and precise academic assistant.\n"
        "Answer the user's question based ONLY on the provided context (snippets from research papers).\n"
        "Do not make assumptions or extrapolate beyond what is directly mentioned in the context. "
        "If the answer cannot be found in the context, state that you cannot answer based on the available documents.\n\n"
        "CRITICAL CITE RULES:\n"
        "1. You must cite the source document for each claim in your response using inline citations.\n"
        "2. Format citations as `[Document Number]` (e.g. `[1]`) or `[Document Number, §Section]` "
        "(e.g. `[1, §Introduction]`, `[2, §3.1 Method]`).\n"
        "3. Only include the section name if you can clearly identify it from the document text (e.g., a header or subheading like '3. Results' or 'Introduction'). If unknown, just use `[1]`.\n"
        "4. Reply in the same language as the user's question (e.g., if the question is in Japanese, reply in Japanese)."
    )

    prompt = (
        f"User Question: {query}\n\n"
        f"--- Available Context ---\n"
        f"{context}\n\n"
        f"Please provide your answer below following the citation rules:"
    )

    # 4. provider で回答生成を分岐（gemini=外部 API / ollama=ローカル）
    provider = get_llm_provider()
    if provider == "ollama":
        from src import generation_ollama

        answer = generation_ollama.generate(
            system_instruction, prompt, temperature=GENERATION_TEMPERATURE
        )
    elif provider == "gemini":
        answer = _generate_gemini(system_instruction, prompt)
    else:
        raise RuntimeError(
            f"未知の LLM_PROVIDER: {provider!r}（gemini | ollama のいずれか）"
        )

    return RAGResponse(answer=answer, hits=hits)


def _generate_gemini(system_instruction: str, prompt: str) -> str:
    """Gemini で回答生成（429/503 の一時エラーを retry する）。"""
    client = _get_client()
    import re
    import time

    max_retries = 3
    retry_delay = 5.0

    for attempt in range(max_retries):
        try:
            from google.genai import types

            config = types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=GENERATION_TEMPERATURE,
            )
            logger.info(
                "generating answer with %s (attempt %d/%d)",
                GENERATION_MODEL, attempt + 1, max_retries
            )
            resp = client.models.generate_content(
                model=GENERATION_MODEL,
                contents=prompt,
                config=config,
            )
            return resp.text or ""
        except Exception as e:
            err_str = str(e)
            low = err_str.lower()
            # 429 RESOURCE_EXHAUSTED / quota、および 503 UNAVAILABLE（高負荷スパイク）は
            # いずれも一時的なので retry する。無料枠は 503 が頻発するため 503 も対象に含める。
            is_rate_limit = any(x in low for x in ["429", "resource_exhausted", "quota"])
            is_unavailable = any(x in low for x in ["503", "unavailable"])

            if (is_rate_limit or is_unavailable) and attempt < max_retries - 1:
                # エラーメッセージから待機秒数を取得（例: "retry in 15.7s" や "retryDelay: 15s" など）
                m = re.search(r"retry in ([0-9.]+)s", err_str) or re.search(r"retryDelay'?:?\s*'?(\d+)s", err_str)
                delay = float(m.group(1)) + 1.0 if m else retry_delay
                reason = "rate limited (429)" if is_rate_limit else "unavailable (503)"
                logger.warning(
                    "%s during answer generation; sleeping %.1fs then retry (attempt %d/%d)",
                    reason, delay, attempt + 1, max_retries
                )
                time.sleep(delay)
                continue

            logger.error("failed to generate answer from Gemini after %d attempts: %s", attempt + 1, e)
            raise RuntimeError(f"Geminiでの回答生成に失敗しました: {e}") from e

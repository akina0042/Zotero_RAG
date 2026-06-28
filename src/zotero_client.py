"""
Zotero local API ラッパ（共通 util）。

probe_zotero.py で疎通・データ構造は確認済み（T0.1 合格、fulltext 充足率 100%）。
ここでは ingest / search から再利用する薄いクライアントを提供する。

確定事項:
  - BASE は local 固定: http://127.0.0.1:23119/api/users/0 （userID=0 は local 固定）
  - 本文は /items/<attachmentKey>/fulltext（Zotero 抽出済みテキスト）から取る
  - ページネーション: Total-Results ヘッダ + start/limit
  - itemKey ≠ attachmentKey。deep link は parent item に飛ばす（data.parentItem を保持）
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Iterator

BASE = "http://127.0.0.1:23119/api/users/0"
TIMEOUT = 10
PAGE_SIZE = 100


def _get_json(path: str, query: str = "") -> tuple[int, dict, object]:
    """GET して (status, headers, parsed_json) を返す。

    HTTPError / URLError は呼び出し側に伝播させる（呼び出し側で 404 等を判断）。
    """
    url = f"{BASE}{path}"
    if query:
        url += f"?{query}"
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
        body = resp.read().decode("utf-8")
        obj = json.loads(body) if body.strip() else None
        return resp.status, dict(resp.headers), obj


def iter_items(item_type: str | None = None, page_size: int = PAGE_SIZE) -> Iterator[dict]:
    """/items を Total-Results + start/limit でページネーションしながら全件 yield する。

    item_type を指定すると itemType フィルタ（例: "attachment"）。
    総件数 0 でも例外を投げず、何も yield しない。
    """
    start = 0
    total: int | None = None
    while True:
        query = f"start={start}&limit={page_size}"
        if item_type:
            query += f"&itemType={item_type}"
        _, headers, items = _get_json("/items", query)
        if total is None:
            total = int(headers.get("Total-Results", 0) or 0)
        if not items:
            break
        for it in items:
            yield it
        start += page_size
        if start >= total:
            break


def get_fulltext(attachment_key: str) -> str | None:
    """attachment の Zotero 抽出済みテキストを返す。

    本文が無い場合（404 / content 空）は None を返す（呼び出し側で skip + log）。
    404 以外の HTTPError は伝播させる（無言で握りつぶさない）。
    """
    try:
        _, _, obj = _get_json(f"/items/{attachment_key}/fulltext")
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise
    content = (obj or {}).get("content") or "" if isinstance(obj, dict) else ""
    return content or None

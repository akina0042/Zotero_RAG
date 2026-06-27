"""
Zotero local API ラッパ（共通 util）。

probe_zotero.py で疎通・データ構造は確認済み（T0.1 合格、fulltext 充足率 100%）。
ここでは ingest / search から再利用する薄いクライアントを提供する。

確定事項:
  - BASE は local 固定: http://127.0.0.1:23119/api/users/0 （userID=0 は local 固定）
  - 本文は /items/<attachmentKey>/fulltext（Zotero 抽出済みテキスト）から取る
  - ページネーション: Total-Results ヘッダ + start/limit
  - itemKey ≠ attachmentKey。deep link は parent item に飛ばす（data.parentItem を保持）

TODO(T1.1): GET ヘルパ / ページネーション付き items 取得 / fulltext 取得 を実装。
"""

BASE = "http://127.0.0.1:23119/api/users/0"
TIMEOUT = 10

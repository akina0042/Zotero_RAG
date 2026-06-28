"""
T0.1 — Zotero local API 疎通確認 & データ構造プローブ

目的:
  1. localhost:23119 のローカルAPIが生きているか確認する
  2. items の JSON 構造を実際に見て ingest 設計に使う
  3. PDF attachment が fulltext を持っているか（充足率）を測る
     -> これが M1 設計の前提（fulltext経由でPDF parsingを回避できるか）を確定する

依存: 標準ライブラリのみ（requests 不要）。Python 3.9+
実行: python probe_zotero.py
"""

import json
import sys
import urllib.error
import urllib.request

# ローカルAPIは userID=0 で固定（オンラインのユーザーIDとは別物）
BASE = "http://127.0.0.1:23119/api/users/0"
TIMEOUT = 10
MAX_ATTACHMENTS_TO_CHECK = 25  # fulltext充足率のサンプル上限（全件叩くと遅いので）


def get(path, query=""):
    """GET して (status, headers, body_text) を返す。例外は呼び出し側で扱う。"""
    url = f"{BASE}{path}"
    if query:
        url += f"?{query}"
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
        return resp.status, dict(resp.headers), resp.read().decode("utf-8")


def get_json(path, query=""):
    status, headers, body = get(path, query)
    return status, headers, json.loads(body) if body.strip() else None


def check_reachable():
    print("=" * 60)
    print("[1] 疎通確認")
    print("=" * 60)
    try:
        status, headers, items = get_json("/items", "limit=1")
    except urllib.error.URLError as e:
        print(f"  NG: 接続失敗 ({e.reason})")
        print("  → Zotero 7 が起動しているか、ローカルAPIが有効か確認:")
        print("    Zotero > 設定 > 詳細 > 'Allow other applications on this")
        print("    computer to communicate with Zotero' 系の設定 / ポート23119")
        print("  → fallback: zotero.sqlite を read-only コピーして直読みする経路へ")
        sys.exit(1)
    except Exception as e:  # noqa: BLE001
        print(f"  NG: 想定外のエラー: {type(e).__name__}: {e}")
        sys.exit(1)

    total = headers.get("Total-Results", "?")
    print(f"  OK: HTTP {status} / ライブラリ総アイテム数(Total-Results) = {total}")
    return items


def inspect_item_shape(items):
    print()
    print("=" * 60)
    print("[2] item の構造（ingest設計用）")
    print("=" * 60)
    if not items:
        print("  アイテムが0件。Zoteroに論文を入れてから再実行してください。")
        return
    sample = items[0]
    print("  トップレベルのキー:", list(sample.keys()))
    data = sample.get("data", {})
    show = {k: data.get(k) for k in ("key", "itemType", "title", "DOI", "date")}
    print("  data の主要フィールド例:")
    for k, v in show.items():
        v_str = (str(v)[:60] + "…") if v and len(str(v)) > 60 else v
        print(f"    {k:10}: {v_str}")


def inspect_attachments_and_fulltext():
    print()
    print("=" * 60)
    print("[3] PDF attachment と fulltext 充足率（M1の核心前提）")
    print("=" * 60)
    try:
        _, headers, atts = get_json(
            "/items", "itemType=attachment&limit=100"
        )
    except Exception as e:  # noqa: BLE001
        print(f"  attachment 取得失敗: {e}")
        return

    if not atts:
        print("  attachment が0件。")
        return

    pdfs = [
        a for a in atts
        if a.get("data", {}).get("contentType") == "application/pdf"
    ]
    print(f"  attachment 総数(このページ): {len(atts)} / うち PDF: {len(pdfs)}")
    print(f"  attachment 全体の Total-Results: {headers.get('Total-Results', '?')}")

    if not pdfs:
        print("  PDF attachment がない。fulltext経路は使えない可能性。")
        return

    sample = pdfs[:MAX_ATTACHMENTS_TO_CHECK]
    has_ft = 0
    char_counts = []
    no_parent = 0
    print(f"\n  先頭 {len(sample)} 件の PDF で fulltext を確認:")
    for a in sample:
        d = a.get("data", {})
        key = d.get("key")
        parent = d.get("parentItem")  # deep link は parent に飛ばしたい
        if not parent:
            no_parent += 1
        try:
            _, _, ft = get_json(f"/items/{key}/fulltext")
            content = (ft or {}).get("content", "") or ""
            n = len(content)
        except urllib.error.HTTPError as e:
            n = 0
            content = ""
            if e.code != 404:
                print(f"    {key}: fulltext HTTP {e.code}")
        except Exception:  # noqa: BLE001
            n = 0
            content = ""
        if n > 0:
            has_ft += 1
            char_counts.append(n)

    print()
    print("  --- 充足率サマリ ---")
    print(f"  fulltext あり: {has_ft}/{len(sample)} 件 "
          f"({100 * has_ft // max(len(sample), 1)}%)")
    if char_counts:
        avg = sum(char_counts) // len(char_counts)
        print(f"  fulltext 文字数: min={min(char_counts)} "
              f"max={max(char_counts)} avg={avg}")
    print(f"  parentItem 欠落(standalone PDF): {no_parent}/{len(sample)} 件")
    print("  ※ parent欠落分は deep link が論文本体に飛ばせない -> ingest時に要対処")


def main():
    items = check_reachable()
    inspect_item_shape(items)
    inspect_attachments_and_fulltext()
    print()
    print("=" * 60)
    print("判定の見方:")
    print("  - 充足率が高い(目安70%+) -> M1設計どおり fulltext経路で確定")
    print("  - 充足率が低い           -> Zoteroで全文インデックス再構築を実行、")
    print("                              それでも低ければ自前PDF parsingをM1に戻す判断")
    print("  - parentItem欠落が多い   -> ingestで attachment->parent mapping を強化")
    print("=" * 60)


if __name__ == "__main__":
    main()

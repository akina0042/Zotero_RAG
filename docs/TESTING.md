# テスト方針・テスト項目（M1）

Zotero RAG M1 のテスト仕様。実装は `src/`、テストは `tests/`。
M1 の性質上、外部依存（Zotero local API / Gemini / ChromaDB）が絡むため **3 層**に分ける。

## テスト戦略（3 層）

| 層 | 対象 | 依存 | CI |
|----|------|------|----|
| **Unit** | 純粋ロジック（chunking / mapping / deep link / skip 判定 / ページネーション計算） | なし（HTTP はモック） | 常時 |
| **Integration** | Zotero local API・ChromaDB・Gemini embedding との実通信 | Zotero 起動 / API キー | ローカルのみ |
| **E2E** | ingest → search 通し（既知 query で期待論文が上位） | 全部 | 手動（T1.6） |

肝: **Unit で純粋ロジックを固め、外部依存は mock で切り、integration は `@pytest.mark.integration` で分離**。
既定（`pytest`）は unit のみ実行（`pytest.ini` の `addopts = -m "not integration"`）。integration は `pytest -m integration`。

## 実行方法

依存・テスト設定は `pyproject.toml`（`[tool.pytest.ini_options]` / `[dependency-groups] dev`）に集約、環境は uv 管理。

```bash
uv sync                       # .venv 作成 + 依存同期（pytest 含む）
uv run pytest                 # unit のみ（既定）
uv run pytest -m integration  # 実 Zotero / API キー / Chroma が必要
```

---

## タスクごとのテスト項目

### T1.1 取得 + fulltext（`zotero_client.py` / `ingest.py`）
推奨契約: `get(path, query="")`, `iter_items(item_type=None)`, `get_fulltext(attachment_key) -> str | None`

- **Unit（HTTP モック）**
  - ページネーション: `Total-Results=250`, `limit=100` → 3 ページ・`start` が 0/100/200
  - `Total-Results=0` → 空イテレート（例外なし）
  - fulltext 正常 → `content` を返す
  - **fulltext 404 → `None`（例外を投げない＝skip 対象）**
  - **fulltext `content` 空文字 → skip 判定**
  - 非 PDF attachment（`contentType != application/pdf`）は本文取得対象外
  - 200 以外（403 等）で意味のある例外/ログ
- **Integration**
  - 実 API で `iter_items` が `Total-Results` 件を完走
  - PDF fulltext 充足率がしきい値以上（probe と整合）

### T1.2 attachment → parent mapping（`resolve_parent`）— ✅ TDD 済み（`tests/test_mapping.py`）
- 正常 → `data.parentItem` を返す
- **`parentItem` 欠落（standalone PDF）→ `None`（別扱い・log）**
- **attachment key を返さない**（混同するとリンク崩壊）
- `data` 欠落の壊れた item でも例外なし → `None`

### T1.3 chunking（`chunk_text` / `Chunk`）— ✅ TDD 済み（`tests/test_chunking.py`）
- 空 / 空白のみ → `[]`
- target 未満 → 1 chunk（全体）
- 長文 → 複数 chunk、各 chunk は `target_tokens * CHARS_PER_TOKEN` 以下
- `chunk.text == text[start:end]`、先頭 `start==0` / 末尾 `end==len(text)`
- **取りこぼしゼロ**（隣接で穴が無い）＆隣接 chunk が overlap
- `index` が単調増加

### T1.4 embedding + Chroma 投入
推奨契約: `embed(texts)`, `upsert_chunks(collection, chunks)`

- **Unit（Gemini/Chroma モック or in-memory）**
  - **metadata に `parent_item_key` / `title` が確実に乗る**（deep link の生命線）
  - 投入 id がユニーク（重複 chunk で衝突しない）
  - 全件再 index で二重化しない（drop→create 挙動）
  - embed バッチ分割の境界（N / N+1 件）
- **Integration**
  - `text-embedding-004` が想定次元のベクトルを返す
  - Chroma persistent に書いて再オープンで読める

### T1.5 search + deep link（`search` / `to_deep_link`）— deep link は ✅ TDD 済み（`tests/test_deep_link.py`）
- **deep link 厳密一致**: `zotero://select/library/items/<parentItemKey>`（parent キー使用）
- `parent_item_key` が None/空 → `ValueError`（standalone は呼び出し側で除外）
- top-k の k 件返却、score 降順
- **Integration / E2E**: 既知 query で期待論文が top-k（T1.6 の軽量自動化）

---

## 準備物
- `pyproject.toml`: dev group に `pytest` / `pytest-mock`、`[tool.pytest.ini_options]` に
  `integration` マーカー定義 + 既定除外、`pythonpath = ["."]`
- `tests/fixtures/`: probe で得た実レスポンスを JSON 化（API なしで unit を回す。T1.1 実装時に追加）

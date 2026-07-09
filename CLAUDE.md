# CLAUDE.md

Zotero 蔵書に対する private な semantic 検索 / RAG ツール。詳細な確定仕様は `docs/IMPLEMENTATION_PLAN.md` が**唯一の前提**。本ファイルはその要約と作業上の注意点。迷ったら必ず `docs/IMPLEMENTATION_PLAN.md` を参照すること。

## プロジェクトの目的
- 本来の目的は **RAG の実装経験を積むこと**（就活ポートフォリオ）。「最強の論文ツールを作る」ではない。
- Zotero を**置き換えない**。Zotero の上に retrieval layer を乗せるだけ。PDF 入手・保存・閲覧・書誌 metadata は Zotero に任せる。
- 対象は **既に Zotero にある論文のみ**。新規論文の discovery は作らない。

## 最重要: completion-first
- **M1 が完成ライン**。M2/M3 は時間が許せば積む boost。M1 を最短で完成させることを常に優先する。
- M1: 「論文を入れる → 中身で semantic 検索 → Zotero で開く」が成立（retrieval only、LLM 生成なし）。
- M2: retrieved chunk を根拠に Gemini Flash-Lite で回答 + citation（論文+節まで）。FastAPI 化。
- M3: eval（recall@k, MRR）+ chunking / embedding の比較実験。

## やらないこと（Non-goals / scope creep watchlist）
明示的な指示があるまで実装しない:
- ❌ PDF ビューア（検索結果は `zotero://select/library/items/<parentItemKey>` deep link で Zotero に飛ばす）
- ❌ PDF parsing / 全文抽出（Zotero の fulltext API を使う。充足率が低い時のみ §7 で再検討）
- ❌ discovery（持っていない論文の発見）
- ❌ incremental sync（M1 は全件再 index で十分。最適化は M2）
- ❌ section-aware chunking / table 抽出（reference 除去と文/段落境界ベース分割は実装済み。`src/ingest.py` の `strip_references` / `chunk_text` 参照）
- ❌ LangChain（splitter で構造が壊れるのを避ける。Gemini ベースで自前処理）
- ❌ 認証 / マルチユーザー / ACL（single-user local tool）
- ❌ Zotero plugin 化（M2 の FastAPI で代替。plugin でも Python service は別途必要で利得なし）
- 最終 UI は **localhost web app**（M2 の FastAPI に単一 HTML フロント、リンクは `zotero://select`）

## 技術スタック（確定）
| layer | 採用 |
|-------|------|
| 言語 | Python 3.9+ |
| データ源 | Zotero 7 local API (`http://127.0.0.1:23119/api/users/0`)。local では userID は `0` 固定 |
| 本文取得 | `/items/<attachmentKey>/fulltext`（Zotero 抽出済みテキスト） |
| fallback | `zotero.sqlite` を read-only コピーして直読み（local API 無効時のみ） |
| embedding | provider 切替（`EMBEDDING_PROVIDER`、`src/embedding_provider.py`）: **gemini** `gemini-embedding-001`（3072次元・外部 API、無料枠 100 contents/分 → 429 で throttle/retry） / **ollama** `qwen3-embedding:0.6b`（1024次元・ローカル、外部 API 非依存、stdlib urllib で `/api/embed`） |
| vector store | ChromaDB（local persistent、`data/chroma/`）。次元混在を避け provider 別 collection（gemini=`zotero_chunks` / ollama=`zotero_chunks_ollama`） |
| 生成 LLM | provider 切替（`LLM_PROVIDER`、`src/rag.py`）: **gemini** `gemini-2.5-flash-lite`（外部 API、無料枠は 429/503 頻発 → retry） / **ollama** `qwen2.5:7b-instruct`（ローカル、外部 API 非依存、stdlib urllib で `/api/chat`）（**M2 から**） |
| API 層 | FastAPI（**M2 から**。M1 は CLI で可） |

環境変数（`.env.example` に記載）:
- `EMBEDDING_PROVIDER` / `LLM_PROVIDER`（各 `gemini`｜`ollama`、既定 `gemini`）
- `GEMINI_API_KEY`（gemini 経路で必須）
- `OLLAMA_HOST` / `OLLAMA_EMBED_MODEL` / `OLLAMA_CHAT_MODEL`（ollama 経路、既定で動作）

⚠️ ingest と search は**同じ EMBEDDING_PROVIDER で揃える**こと（次元が違うと検索が一致しない）。
CLI は `--provider {gemini,ollama}` で embedding を上書き可能。
無料枠 Gemini は embedding/生成とも実用に耐えないため、完全ローカル運用は両方 `ollama` を推奨。

## リポジトリ構成
```
src/zotero_client.py  # Zotero local API ラッパ（共通 util）
src/ingest.py         # T1.1〜T1.4: 取得→chunk→embed→Chroma投入
src/search.py         # T1.5: query→top-k→deep link 出力
src/embedding.py          # Gemini 埋め込み（外部 API）
src/embedding_ollama.py   # Ollama 埋め込み（ローカル、外部 API 非依存）
src/embedding_provider.py # embedding provider 切替 factory + collection 命名
src/rag.py                # RAG 回答生成（LLM_PROVIDER で gemini/ollama 分岐）
src/generation_ollama.py  # Ollama 生成（ローカル、外部 API 非依存）
data/chroma/          # ChromaDB 永続化先（.gitignore）
scripts/probe_zotero.py  # T0.1 疎通確認（診断用スクリプト）
docs/IMPLEMENTATION_PLAN.md  # 確定仕様（唯一の前提）
docs/TESTING.md          # テスト方針・項目
```

## 着手手順
1. **まず `python scripts/probe_zotero.py` を実行**し、3点を確認してから T1 に進む（飛ばさない。結果次第で T1.1 の設計が変わる）:
   - local API が HTTP 200 を返すか
   - item の `data` から `title` / `DOI` / `date` が取れるか
   - **PDF attachment の fulltext 充足率**（M1 の生死。目安 70%+ なら fulltext 経路で確定）
2. 充足率が低い / API 不通なら `docs/IMPLEMENTATION_PLAN.md` §7 の分岐に従ってから実装。

## 実装上の落とし穴（必ず守る）
- ⚠️ **`itemKey ≠ attachmentKey`**。fulltext は attachment key で取るが、deep link は **parent item（論文本体）** に飛ばす。`data.parentItem` を保持すること。混同するとリンクが壊れる。
- fulltext が空 / 404 の item は **skip し必ず log 出力**（無言で欠落させない）。
- parent 欠落（standalone PDF）は別扱いで log。
- ChromaDB の metadata に **parent itemKey・論文タイトル・(あれば) section/offset を保持**（検索結果→deep link の生命線）。
- ページネーション: `Total-Results` ヘッダ + `start` / `limit`。
- chunking は **文/段落境界ベース**: ピリオド・改行で区切った segment を ~800 tokens を**上限**に greedy パック / overlap ~15%（文の途中で切らない。境界の無い長大塊のみ char split に fallback）。
- chunk 前に **References / Bibliography 見出し以降を除去**（`strip_references`、誤爆防止に文書後半の見出しのみ対象）。除去時は log 出力。

## コマンド
- 環境構築 / 依存同期: `uv sync`（`.venv` 作成 + 依存導入。dev group に pytest 含む）
- 疎通確認: `uv run python scripts/probe_zotero.py`
- テスト: `uv run pytest`（unit のみ。integration は `uv run pytest -m integration`）
- 依存管理は `pyproject.toml` + `uv.lock`（requirements.txt は廃止）

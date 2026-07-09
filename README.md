# Zotero RAG

Zotero 蔵書に対する private な **semantic 検索 / RAG** ツール。Zotero を置き換えず、その上に retrieval layer を乗せる。「中身で論文を探し、Zotero の該当論文に飛ぶ」を実現する。

> 目的は RAG の実装経験（ポートフォリオ）。対象は **既に Zotero にある論文**のみで、新規論文の discovery は行わない。

## できること

- **semantic 検索（M1）**: 論文を入れる → **中身（semantic）で検索** → ヒット chunk と出典タイトル + `zotero://select/...` deep link を表示 → Zotero で開く。
- **RAG 回答（M2）**: retrieved chunk を根拠に LLM が回答し、インライン citation（論文 + 節）を付ける。**FastAPI + 単一 HTML の Web UI**（localhost）で、検索ボックス・AI Chat・Zotero への deep link をブラウザから操作できる。
- **完全ローカル運用**: embedding も生成も Ollama に切替えれば外部 API 非依存で動く（`EMBEDDING_PROVIDER` / `LLM_PROVIDER`）。

CLI（retrieval only）の例:

```
$ uv run python -m src.search "selective attention modulates alpha band oscillations"
#1 [dist=0.1500] The role of alpha-band brain oscillations as a sensory suppression ...
    zotero://select/library/items/MPC5ZTUJ
    ... density multi-channel electro- and magneto-encephalographic recordings ...
```

Web UI（RAG 回答 + citation）は後述の「Web UI で使う（M2）」を参照。

## アーキテクチャ

```
Zotero 7+ local API ──(fulltext)──> chunk ──> embedding ──> ChromaDB
   (src/zotero_client.py)        (src/ingest.py)  (embedding_provider)  (data/chroma/)
                                                                          │
                                          query ──> top-k cosine ──> deep link ─┐
                                                       (src/search.py)          │
                                                                                ▼
                                    Web UI ◀── 回答 + citation ◀── LLM 生成 ◀── retrieved chunk
                              (src/static/ + FastAPI)              (src/rag.py)
                                    (src/app.py)
```

| layer        | 採用                                                                                                                                                                                          |
| ------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| データ源     | Zotero local API (`http://127.0.0.1:23119/api/users/0`) の抽出済み fulltext                                                                                                                 |
| embedding    | provider 切替（`EMBEDDING_PROVIDER`）: **gemini** `gemini-embedding-001`（3072 次元・外部 API） / **ollama** `qwen3-embedding:0.6b`（1024 次元・ローカル、外部 API 非依存） |
| vector store | ChromaDB（local persistent, cosine）。次元が違うため provider ごとに別 collection（gemini=`zotero_chunks` / ollama=`zotero_chunks_ollama`）                                               |
| 生成 LLM     | provider 切替（`LLM_PROVIDER`, `src/rag.py`）: **gemini** `gemini-2.5-flash-lite`（外部 API） / **ollama** `qwen2.5:7b-instruct`（ローカル、外部 API 非依存）                            |
| API / UI     | FastAPI（`src/app.py`）+ 単一 HTML フロント（`src/static/`）。`/api/search`・`/api/chat`・`/api/reindex` を提供し、`http://127.0.0.1:8000` で Web UI を配信                              |

deep link は **parent item（論文本体）** に飛ばす（`itemKey ≠ attachmentKey` に注意）。fulltext が空/404 の attachment、parent 欠落の standalone PDF は skip/log する。

### chunking

- **前処理**: References / Bibliography 見出し（文書後半に現れる行全体）以降を除去し、引用一覧を embedding 対象から外す（`strip_references`）。
- **境界ベース分割**: ピリオド・改行で文/段落に区切り、**~800 tokens を上限**として greedy にパック（overlap ~15%）。文の途中で切らない。文境界の無い長大塊のみ char split に fallback する。

## セットアップ

### 前提

- Python 3.9+（開発環境は 3.12）
- [uv](https://docs.astral.sh/uv/)
- Zotero 7+ が起動し、**ローカル API が有効**であること
  - 設定 → 詳細 → 「Allow other applications on this computer to communicate with Zotero」を ON
- provider（embedding / 生成）に応じて:
  - **gemini**: `GEMINI_API_KEY`（[Google AI Studio](https://aistudio.google.com/apikey) で発行）
  - **ollama**: [Ollama](https://ollama.com) を起動し、使うモデルを pull（外部 API 不要）
    - 埋め込み: `ollama pull qwen3-embedding:0.6b`
    - RAG 生成（Web UI の AI Chat 用）: `ollama pull qwen2.5:7b-instruct`

### 手順

```bash
uv sync                       # .venv 作成 + 依存同期
cp .env.example .env          # EMBEDDING_PROVIDER と鍵を記入（.env は gitignore 済み）
uv run python scripts/probe_zotero.py # 疎通 & fulltext 充足率の確認（T0.1）
uv run python -m src.ingest   # 全件 index（chunk→embed→Chroma 投入）
uv run python -m src.search "your query"
```

provider は `.env` の `EMBEDDING_PROVIDER`、または CLI の `--provider {gemini,ollama}` で切替える。
⚠️ ingest と search は**同じ provider で揃える**こと（次元が違うと検索が一致しない）。

### Web UI で使う（M2）

RAG 回答（citation 付き）とブラウザ操作は FastAPI サーバー経由で行う。index 済みであれば、サーバーを起動してブラウザで開くだけ。

```bash
uv run uvicorn src.app:app --host 127.0.0.1 --port 8000
# → ブラウザで http://127.0.0.1:8000 を開く
```

- **Search Only / AI Chat** をトグルで切替（AI Chat が RAG 回答生成、Search Only は検索のみ）。
- 各結果カードの **View in Zotero** で `zotero://select/...` deep link を開く。
- **Sync Zotero** ボタンで Zotero からの再 index をバックグラウンド実行（進捗バー付き）。
- 生成 provider は `.env` の `LLM_PROVIDER`（`gemini` | `ollama`）で決まる。`ollama` の場合は事前に `ollama pull qwen2.5:7b-instruct` が必要（後述「ローカル（Ollama）で動かす」）。

> ⚠️ Web UI が使う collection は `EMBEDDING_PROVIDER` に対応するもの。index 時と同じ provider を `.env` に設定しておくこと。

#### ローカル（Ollama）で動かす

検索の埋め込みだけでなく、M2 の RAG 回答生成もローカル Ollama で動かせる
（`LLM_PROVIDER=ollama`）。無料枠 Gemini は embedding/生成とも 429/503 が頻発するため、
完全ローカル運用では両方 `ollama` にするのを推奨。

```bash
ollama serve                              # 別ターミナルで起動
ollama pull qwen3-embedding:0.6b          # 埋め込み（1024 次元）
ollama pull qwen2.5:7b-instruct           # RAG 回答生成
uv run python -m src.ingest --provider ollama
uv run python -m src.search --provider ollama "your query"

# Web UI / RAG 生成をローカルで動かす場合は .env に両方を設定して uvicorn を起動:
#   EMBEDDING_PROVIDER=ollama
#   LLM_PROVIDER=ollama
uv run uvicorn src.app:app --host 127.0.0.1 --port 8000   # → http://127.0.0.1:8000
```

> 現状 `ollama serve` は別途起動が必要（macOS で `brew services` により常駐していれば実質不要）。RAG コマンドへの統合は [#6](https://github.com/akina0042/Zotero_RAG/issues/6) で検討中。
> 初回の AI Chat はモデルのメモリロードで数十秒かかることがある（以降は warm な間は高速）。

### rate limit / pacing

- **gemini**: 無料枠は **TPM = 30,000 input tokens/分** が律速（RPM=100/分・RPD=1000/日）。
  `src/ingest.py` はトークン量ベースのバッチング（予算 24K/バッチ）+ バッチ後 61 秒 pacing で
  この制限を超えないよう自動調整する。全件 index は蔵書規模に応じて数十分かかることがある。
- **ollama**: ローカルのためレート制限なし（pacing 0 秒・件数ベースのバッチのみ）。速度はマシン性能依存。
- いずれも per-batch upsert + `skip_existing` で、中断しても再実行で resume 可能。

## テスト

```bash
uv run pytest                 # unit のみ（既定。外部依存は mock）
uv run pytest -m integration  # 実 Zotero / Gemini / Ollama が必要
```

純粋ロジック（chunking / mapping / deep link / token batching / 鍵 fail-fast）と、
HTTP・embedding・Chroma をモックした取得/index/検索ロジックを unit で網羅。
テスト方針の詳細は [`docs/TESTING.md`](docs/TESTING.md)。

## ロードマップ

- **M1（完成）**: retrieval only。semantic 検索 → deep link。
- **M2（完成）**: retrieved chunk を根拠に LLM が回答 + citation（論文+節）。FastAPI + Web UI 化。embedding / 生成とも Ollama でローカル運用可。
- **M3**: eval（recall@k, MRR）+ chunking / embedding の比較実験。

詳細仕様は [`docs/IMPLEMENTATION_PLAN.md`](docs/IMPLEMENTATION_PLAN.md) を参照。
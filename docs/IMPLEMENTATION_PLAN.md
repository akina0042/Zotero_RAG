# Zotero 論文 RAG — 実装引き継ぎ仕様書

> Claude Code 向けハンドオフ。設計判断はすべて確定済み。**この文書が唯一の前提**として動いてよい。
> 迷ったら「M1を最短で完成させる」を優先し、non-goals に挙げたものは作らないこと。

---

## 0. プロジェクト要約（最初に読む）

Zotero の蔵書（自分が集めた論文 PDF）に対して、**中身（semantic）で検索できる private な retrieval/RAG ツール**を作る。

- **本来の目的**: RAG の実装経験を積むこと（就活ポートフォリオ + 開発経験）。「最強の論文ツールを作る」ではない。
- **解決する pain**: Zotero は著者・ジャーナル等の書誌 metadata は自動で付くが、**中身を考慮した検索ができない**。これを semantic search で埋める。
- **オーナーシップの境界**: Zotero を置き換えない。**Zotero の上に retrieval layer を乗せるだけ**。PDF の入手・保存・閲覧・書誌 metadata は Zotero に任せる。

---

## 1. Non-goals（作らないもの・最重要）

過剰実装は M1 完成を遠ざける。以下は **M1 のスコープ外**。明示的な指示があるまで実装しない。

- ❌ **PDF ビューア**: 検索結果は `zotero://select/...` deep link で Zotero の該当論文に飛ばす。自前ビューアは作らない。
- ❌ **PDF parsing / 全文抽出**: Zotero の fulltext API が抽出済みテキストを返すので自前 parse しない（充足率が低い場合のみ再検討、§7 参照）。
- ❌ **discovery（新規論文の発見）**: 持っていない論文を探す機能は作らない。それは DeepResearch / Elicit の領域で、自作 RAG では勝てない。対象は**既に Zotero にある論文**のみ。
- ❌ **incremental sync**: 新規 item だけ embed する最適化は M2 送り。M1 は全件再 index で十分。
- ❌ **section-aware chunking / table 抽出 / reference 除去**: M1 は naive chunking。これらは M3 の比較実験 or 後回し。
- ❌ **LangChain**: 使わない（Gemini ベースの処理で metadata を保持したいため。splitter で構造が壊れるのを避ける）。
- ❌ 認証・マルチユーザー・ACL: single-user local tool なので不要。
- ❌ **Zotero plugin 化**: FastAPI（M2）で代替する。plugin にしても embedding / 検索を担う Python service は別途必要で、plugin 化による利得がない（むしろ Zotero の plugin API に縛られる）。UI は §6 の localhost web app で十分。

---

## 2. 確定済み技術スタック

| layer | 採用 | 備考 |
|-------|------|------|
| 言語 | Python 3.9+ | |
| データ源 | Zotero 7 local API (`http://127.0.0.1:23119/api/users/0`) | userID は local では `0` 固定 |
| 本文取得 | `/items/<attachmentKey>/fulltext` | Zotero 抽出済みテキスト。PDF parse 回避の核 |
| fallback | `zotero.sqlite` を read-only コピーして直読み | local API が無効/不足の時のみ |
| embedding | Gemini `text-embedding-004` | M3 で SPECTER2 系と比較予定（M1 では固定） |
| vector store | ChromaDB（local persistent） | zero-infra |
| 生成 LLM | Gemini Flash-Lite | **M2 から**。M1 では使わない |
| API 層 | FastAPI | **M2 から**。M1 は CLI スクリプトで可 |

環境変数: `GEMINI_API_KEY`（必須、M1 の embedding から使用）。

---

## 3. マイルストン構成と「完成」の定義

**completion-first。M1 が完成ライン。** M2/M3 は時間が許せば積む boost。就活が逼迫したら M1 で確定リリースしてよい。

- **M1（= 完成 / retrieval only）**: 「論文を入れる → 中身で semantic 検索 → Zotero で開く」が成立。これ単体で実用ツールとして自己完結する。
- **M2（RAG 化 / portfolio 本体）**: 検索結果 chunk を根拠に LLM が回答し、citation を付ける。ここで初めて "RAG"。
- **M3（eval / 差別化）**: retrieval を計測（recall@k, MRR）し、chunking と embedding を比較実験。QA 志望への適合と差別化。

---

## 4. リポジトリ構成（提案）

```
zotero-rag/
├── README.md
├── CLAUDE.md                # Claude Code 向け作業ガイド（root 維持・自動読込）
├── pyproject.toml / uv.lock # 依存・テスト設定（uv 管理）
├── .env.example             # GEMINI_API_KEY=...
├── docs/
│   ├── IMPLEMENTATION_PLAN.md  # 本ファイル（確定仕様）
│   └── TESTING.md           # テスト方針・項目
├── scripts/
│   └── probe_zotero.py      # T0.1 疎通確認（診断用）
├── src/
│   ├── config.py            # GEMINI_API_KEY ローダ（fail-fast）
│   ├── zotero_client.py     # Zotero local API ラッパ（共通 util）
│   ├── embedding.py         # gemini-embedding-001 + バッチ/レート制御
│   ├── ingest.py            # T1.1〜T1.4: 取得→chunk→embed→Chroma投入
│   └── search.py            # T1.5: query→top-k→deep link 出力
├── tests/                   # unit（外部依存は mock）+ integration
└── data/
    └── chroma/              # ChromaDB 永続化先（.gitignore）
```

---

## 5. M1 実装タスク（依存順）

### 前提: T0.1 疎通確認（`scripts/probe_zotero.py`、実装済み）
着手前に必ず実行し、出力を確認する。3点をクリアしてから T1 に進む:
1. local API が HTTP 200 を返す（NG なら §7 の fallback 判断）
2. item の `data` から `title` / `DOI` / `date` が取れる
3. **PDF attachment の fulltext 充足率**（これが M1 の生死。§7 参照）

### T1.1 ingest: items 取得 + fulltext 取得
- `/items` で書誌一覧、`/items?itemType=attachment` で添付一覧を取得（ページネーション: `Total-Results` ヘッダ + `start`/`limit`）。
- PDF attachment（`data.contentType == "application/pdf"`）について `/items/<key>/fulltext` で本文取得。
- **fulltext が空/404 の item は skip し、必ず log 出力**（無言で欠落させない）。これを入れないと蔵書が静かに欠ける。

### T1.2 attachment → parent mapping
- fulltext は attachment key で取るが、deep link は **parent item（論文本体）**へ飛ばしたい。
- `data.parentItem` を保持。parent 欠落（standalone PDF）は別扱いで log。
- ⚠️ `itemKey ≠ attachmentKey`。混同するとリンクが壊れる。

### T1.3 chunking
- naive recursive character split。目安 **~800 tokens / overlap ~15%**。
- flat text なので凝らない。境界に references/header が混ざるが M1 では許容。

### T1.4 embedding + Chroma 投入
- 各 chunk を `text-embedding-004` で embed。
- ChromaDB に投入。**metadata に parent itemKey・論文タイトル・（あれば）section/offset を保持**。これが検索結果→deep link の生命線。
- M1 は全件再 index でよい（incremental は M2）。

### T1.5 search + deep link 出力
- query を embed → top-k cosine 検索。
- 出力: ヒット chunk のテキスト + 出典タイトル + `zotero://select/library/items/<parentItemKey>`。
- M1 はここまで（LLM 生成なし）。CLI で query を受けて結果を表示する形でよい。

### T1.6 動作確認
- 実際の自分の query で「期待する論文が上位に来るか」を手で確認。
- ここで M1 完成。README を書く。

---

## 6. M2 / M3（boost、概要のみ）

### M2 — RAG 化
- Gemini Flash-Lite で、retrieved chunk を根拠に回答生成。
- **citation 粒度は「論文 + 節」まで**（文単位まで下げない。scope creep の本命なので 2 段で止める）。
- FastAPI で endpoint 化。
- **最終 UI = localhost web app**: M2 の FastAPI に単一 HTML フロント（検索ボックス + 結果一覧）を載せる。各結果のリンクは `zotero://select/library/items/<parentItemKey>` で Zotero に飛ばす（自前ビューアは作らない＝§1）。これが本ツールの最終的な見た目で、Zotero plugin 化はしない（§1）。

### M3 — eval / 差別化
- 自前の eval set（query ↔ relevant doc 対）を構築。
- eval harness: **recall@k, MRR** を計測。「retrieval を test した」を示せる＝QA 志望に直結し、強い差別化。
- 比較実験 2 軸:
  - chunking: naive vs section-aware
  - embedding: `gemini-embedding-001` vs SPECTER2 系（科学論文で効く可能性あり、要実測。※当初想定の `text-embedding-004` は API 廃止のため M1 で `gemini-embedding-001` に変更済み）
- 結果を README / portfolio にまとめる。

---

## 7. リスクと判断分岐（実装中に効くガードレール）

- **fulltext 充足率が低い場合**: まず Zotero 側で全文 index を再構築（Zotero の検索インデックス再生成）。それでも低ければ、自前 PDF parsing を M1 に戻す判断（その場合 §1 の PDF parse 禁止を解除）。**この判断は probe の結果を見てから**。
- **local API が無効**: Zotero 7 はローカル API がデフォルト無効な可能性あり（要実機確認）。有効化できなければ `zotero.sqlite` の read-only コピー直読みに切替（Zotero 起動中は DB がロックされるため、コピーを `READONLY` で開く）。
- **flat text の汚染**: references 節や header/footer が chunk に混入し検索ノイズになりうる。M1 は無視。気になれば M3 で cleaning 実験。
- **scope creep watchlist**: PDF ビューア / citation を文単位に / table 抽出 — どれも M1 を遅らせる。発生したら M4 以降に積む。
- **embedding 言語**: 蔵書は約 90% 英語（日本語の先行修論は除外可）。`text-embedding-004` で問題なし。

---

## 8. 着手手順（Claude Code はここから始める）

1. `scripts/probe_zotero.py` を実行し、§5 の3点を確認する。**結果次第で T1.1 の設計が変わる**ため、ここを飛ばさない。
2. 充足率が十分（目安 70%+）なら fulltext 経路で M1 を確定し、T1.1 → T1.5 を実装。
3. 充足率が低い / API 不通なら §7 の分岐に従って方針を決めてから実装。
4. M1 完成（T1.6）後に README を書き、M2 着手可否を判断する。

---

## 付録: 確定している設計判断の根拠（参照用）

- **なぜ RAG（managed connector / NotebookLM ではなく）**: NotebookLM は bounded notebook（source 上限・notebook 間 isolated・少数 source で最適）で、蔵書全体の横断 semantic 検索・管理という pain には構造的に向かない。retrieval layer（chunking / metadata filter / eval）を自分で握れることを示すのが目的。
- **なぜ private / 自蔵書限定**: 大規模化すると discovery 領域に踏み込み、既存ツールに勝てず RAG の強みも薄れる。自蔵書限定が「①discovery 回避 + ②re-finding に集中」を自動的に満たす。
- **なぜ fulltext API**: PDF parsing（multi-column / table）が最大の沼。Zotero が抽出済みテキストを返すので、M1 ではそこを丸ごと回避する（その代償として section 構造は失う＝M3 の比較対象に格上げ）。

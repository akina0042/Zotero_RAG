"""T1.4 build_records / index_documents の unit テスト（embed・Chroma はモック）。"""

from src.ingest import (
    CHARS_PER_TOKEN,
    Document,
    _batch_by_tokens,
    build_records,
    index_documents,
)


def test_batch_by_tokens_respects_budget():
    # 各 text = 1000 文字 = 250 token。budget=600 token なら 1 バッチ最大 2 件。
    texts = ["x" * 1000] * 5
    batches = _batch_by_tokens(texts, token_budget=600, max_count=100)
    assert all(
        sum(len(texts[i]) // CHARS_PER_TOKEN for i in b) <= 600 for b in batches
    )
    assert sum(len(b) for b in batches) == 5  # 取りこぼしなし


def test_batch_by_tokens_respects_max_count():
    texts = ["x" * 4] * 10  # トークンは極小
    batches = _batch_by_tokens(texts, token_budget=10**9, max_count=3)
    assert all(len(b) <= 3 for b in batches)
    assert sum(len(b) for b in batches) == 10


def test_batch_by_tokens_oversized_single_text():
    # 1 件で budget 超でも、単独バッチとして必ず含める（取りこぼさない）。
    batches = _batch_by_tokens(["x" * 100000], token_budget=1000, max_count=100)
    assert batches == [[0]]


def _doc(att, parent, title, text):
    return Document(attachment_key=att, parent_key=parent, title=title, text=text)


def test_metadata_carries_parent_and_title():
    docs = [_doc("A1", "P1", "Paper One", "hello world")]
    ids, texts, metas = build_records(iter(docs))
    assert len(ids) == 1
    assert metas[0]["parent_item_key"] == "P1"
    assert metas[0]["title"] == "Paper One"
    assert metas[0]["attachment_key"] == "A1"
    assert metas[0]["chunk_index"] == 0


def test_ids_unique_across_docs_and_chunks():
    long_text = "a" * 10000  # 複数 chunk に割れる
    docs = [_doc("A1", "P1", "t", long_text), _doc("A2", "P2", "t", long_text)]
    ids, _, _ = build_records(iter(docs))
    assert len(ids) == len(set(ids))  # 衝突なし
    assert all(":" in i for i in ids)


def test_none_parent_and_title_normalized_to_empty():
    docs = [_doc("A1", None, None, "text body")]
    _, _, metas = build_records(iter(docs))
    assert metas[0]["parent_item_key"] == ""  # None を Chroma 許容値へ正規化
    assert metas[0]["title"] == ""


def test_empty_documents_no_upsert():
    class FakeCollection:
        def __init__(self):
            self.called = False

        def upsert(self, **kwargs):
            self.called = True

    col = FakeCollection()
    n = index_documents(col, iter([]), embed_fn=lambda t: [])
    assert n == 0
    assert col.called is False


def test_index_documents_upserts_with_aligned_lengths():
    captured = {}

    class FakeCollection:
        def upsert(self, **kwargs):
            captured.update(kwargs)

    docs = [_doc("A1", "P1", "t", "hello")]
    n = index_documents(
        FakeCollection(), iter(docs), embed_fn=lambda texts: [[0.1, 0.2]] * len(texts)
    )
    assert n == 1
    assert (
        len(captured["ids"])
        == len(captured["embeddings"])
        == len(captured["documents"])
        == len(captured["metadatas"])
        == 1
    )


def test_per_batch_upsert_persists_incrementally():
    """バッチ単位で upsert される（途中失敗でも成功分が残る設計）。"""
    upserts = []

    class FakeCollection:
        def upsert(self, **kwargs):
            upserts.append(len(kwargs["ids"]))

    # 1 文書を chunk 分割（target ~3200 chars） -> 複数 chunk
    docs = [_doc("A1", "P1", "t", "a" * 10000)]
    index_documents(
        FakeCollection(), iter(docs),
        embed_fn=lambda texts: [[0.0]] * len(texts), batch_size=2,
    )
    assert len(upserts) >= 2  # 複数バッチに分かれて upsert
    assert all(c <= 2 for c in upserts)


def test_skip_existing_resumes():
    """skip_existing=True で既存 id を embed せず飛ばす（resume）。"""
    embedded = []

    class FakeCollection:
        def get(self, ids):
            return {"ids": ["A1:0"]}  # 既に 1 件だけ入っている

        def upsert(self, **kwargs):
            pass

    docs = [_doc("A1", "P1", "t", "a" * 10000)]

    def embed_fn(texts):
        embedded.extend(texts)
        return [[0.0]] * len(texts)

    index_documents(
        FakeCollection(), iter(docs), embed_fn=embed_fn,
        batch_size=100, skip_existing=True,
    )
    # A1:0 は skip されるので、embed 対象に含まれない（全 chunk より少ない）
    all_ids, all_texts, _ = build_records([_doc("A1", "P1", "t", "a" * 10000)])
    assert len(embedded) == len(all_texts) - 1

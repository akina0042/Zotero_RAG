"""T1.3 chunking の unit テスト（純粋ロジック・テストの主戦場）。

target_tokens を小さくして短い文字列で境界を検証する。
target_chars = target_tokens * CHARS_PER_TOKEN。
"""

import pytest

from src.ingest import CHARS_PER_TOKEN, Chunk, chunk_text, strip_references


def test_empty_returns_no_chunks():
    assert chunk_text("") == []


def test_whitespace_only_returns_no_chunks():
    assert chunk_text("   \n\t  ") == []


def test_short_text_is_single_chunk():
    text = "short paragraph"
    chunks = chunk_text(text, target_tokens=100)
    assert len(chunks) == 1
    assert chunks[0].text == text
    assert chunks[0].start == 0
    assert chunks[0].end == len(text)
    assert chunks[0].index == 0


def test_long_text_splits_into_multiple():
    text = "a" * 1000
    chunks = chunk_text(text, target_tokens=10)  # target_chars = 40
    assert len(chunks) > 1


def test_each_chunk_within_target_size():
    target_tokens = 10
    target_chars = target_tokens * CHARS_PER_TOKEN
    chunks = chunk_text("a" * 1000, target_tokens=target_tokens)
    for c in chunks:
        assert len(c.text) <= target_chars


def test_chunk_text_matches_offsets():
    text = "".join(str(i % 10) for i in range(500))
    chunks = chunk_text(text, target_tokens=10)
    for c in chunks:
        assert c.text == text[c.start:c.end]


def test_covers_full_text():
    """先頭は 0、末尾は len(text)、間に欠落（穴）がない。"""
    text = "".join(str(i % 10) for i in range(500))
    chunks = chunk_text(text, target_tokens=10)
    assert chunks[0].start == 0
    assert chunks[-1].end == len(text)
    # 隣接 chunk は overlap するので next.start <= prev.end（穴が無い）
    for prev, nxt in zip(chunks, chunks[1:]):
        assert nxt.start <= prev.end


def test_adjacent_chunks_overlap():
    text = "".join(str(i % 10) for i in range(500))
    chunks = chunk_text(text, target_tokens=10, overlap_ratio=0.15)
    assert len(chunks) >= 2
    # overlap がある = 次の chunk の開始は前の chunk の終端より手前
    for prev, nxt in zip(chunks, chunks[1:]):
        assert nxt.start < prev.end


def test_index_is_monotonic():
    chunks = chunk_text("a" * 1000, target_tokens=10)
    assert [c.index for c in chunks] == list(range(len(chunks)))


# --- 境界ベース分割 ---

def test_splits_on_sentence_boundaries():
    """target に収まらない複数文は、文の途中ではなく文末で切れる。"""
    sentences = [f"Sentence number {i} here." for i in range(20)]
    text = " ".join(sentences)
    chunks = chunk_text(text, target_tokens=10)  # target_chars = 40
    assert len(chunks) > 1
    # 各 chunk は空白を除けば '.' で終わる（文の途中で切れていない）
    for c in chunks[:-1]:
        assert c.text.rstrip().endswith(".")


def test_splits_on_newlines():
    paras = ["paragraph one content"] * 10
    text = "\n".join(paras)
    chunks = chunk_text(text, target_tokens=8)  # target_chars = 32
    # 連続スライス契約は段落分割でも保たれる
    for c in chunks:
        assert c.text == text[c.start:c.end]


def test_boundaryless_text_respects_upper_bound():
    """文境界の無い塊でも target を上限として char split に fallback する。"""
    target_tokens = 10
    target_chars = target_tokens * CHARS_PER_TOKEN
    chunks = chunk_text("a" * 1000, target_tokens=target_tokens)
    assert len(chunks) > 1
    for c in chunks:
        assert len(c.text) <= target_chars


def test_offsets_and_coverage_with_sentences():
    text = " ".join(f"This is sentence {i}." for i in range(30))
    chunks = chunk_text(text, target_tokens=12)
    assert chunks[0].start == 0
    assert chunks[-1].end == len(text)
    for c in chunks:
        assert c.text == text[c.start:c.end]
    for prev, nxt in zip(chunks, chunks[1:]):
        assert nxt.start <= prev.end


# --- references 除去 ---

def test_strip_references_removes_trailing_section():
    body = "Intro. " + "Body text here. " * 50
    refs = "References\n[1] Foo et al. 2020.\n[2] Bar 2021."
    text = body + "\n" + refs
    out = strip_references(text)
    assert "References" not in out
    assert "Foo et al" not in out
    assert out.startswith("Intro.")


def test_strip_references_case_and_numbering():
    body = "Body. " * 50
    text = body + "\n7. BIBLIOGRAPHY\n[1] something"
    out = strip_references(text)
    assert "BIBLIOGRAPHY" not in out
    assert "something" not in out


def test_strip_references_ignores_early_mention():
    """本文前半の 'references' 言及では切らない。"""
    text = "We discuss our references to prior work.\n" + "More body. " * 50
    out = strip_references(text)
    assert out == text


def test_strip_references_no_heading_returns_unchanged():
    text = "Just body text with no bibliography heading on its own line."
    assert strip_references(text) == text

"""T1.3 chunking の unit テスト（純粋ロジック・テストの主戦場）。

target_tokens を小さくして短い文字列で境界を検証する。
target_chars = target_tokens * CHARS_PER_TOKEN。
"""

import pytest

from src.ingest import CHARS_PER_TOKEN, Chunk, chunk_text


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

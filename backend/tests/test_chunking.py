"""Unit tests for ChunkingService."""
from __future__ import annotations

import pytest

from app.models import TranscriptSegment
from app.services.chunking import ChunkingService


@pytest.fixture
def svc() -> ChunkingService:
    return ChunkingService(max_chars=200, max_span_seconds=30)


def seg(start: float, end: float, text: str, source: str = "transcript") -> TranscriptSegment:
    return TranscriptSegment(start_seconds=start, end_seconds=end, text=text, source=source)


# ── basic cases ────────────────────────────────────────────────────────────────


def test_empty_input_returns_empty(svc: ChunkingService) -> None:
    assert svc.build_chunks([]) == []


def test_single_short_segment_becomes_one_chunk(svc: ChunkingService) -> None:
    chunks = svc.build_chunks([seg(0, 5, "Hello world.")])
    assert len(chunks) == 1
    assert "Hello world" in chunks[0].text
    assert chunks[0].start_seconds == 0
    assert chunks[0].end_seconds == 5


def test_chunk_preserves_timestamps(svc: ChunkingService) -> None:
    chunks = svc.build_chunks([
        seg(10.0, 15.0, "First sentence."),
        seg(15.0, 20.0, "Second sentence."),
    ])
    assert chunks[0].start_seconds == 10.0
    assert chunks[-1].end_seconds == 20.0


# ── text length flushing ───────────────────────────────────────────────────────


def test_long_text_creates_multiple_chunks(svc: ChunkingService) -> None:
    """Each segment alone is short, but together they exceed max_chars."""
    word = "word " * 15          # ~75 chars per segment
    segments = [seg(i * 5, (i + 1) * 5, word.strip() + ".") for i in range(10)]
    chunks = svc.build_chunks(segments)
    assert len(chunks) >= 2, "Long input should produce at least 2 chunks"


def test_chunk_text_does_not_exceed_max_chars_by_much(svc: ChunkingService) -> None:
    """No individual chunk text should wildly exceed max_chars."""
    word = "word " * 20          # ~100 chars
    segments = [seg(i * 5, (i + 1) * 5, word.strip()) for i in range(20)]
    chunks = svc.build_chunks(segments)
    for chunk in chunks:
        # Allow a single-segment overage (we flush *after* detecting overflow)
        assert len(chunk.text) < svc.max_chars * 2.5


# ── OCR handling ───────────────────────────────────────────────────────────────


def test_ocr_segment_gets_prefix(svc: ChunkingService) -> None:
    chunks = svc.build_chunks([seg(0, 5, "Welcome to the presentation", source="ocr")])
    assert any("On-screen text:" in c.text for c in chunks)


def test_ocr_and_transcript_produce_separate_chunks(svc: ChunkingService) -> None:
    inputs = [
        seg(0, 5, "Speaker says something."),
        seg(0, 5, "Slide title: Methods", source="ocr"),
    ]
    chunks = svc.build_chunks(inputs)
    sources = {c.source for c in chunks}
    assert "transcript" in sources
    assert "ocr" in sources


# ── source metadata ────────────────────────────────────────────────────────────


def test_chunk_has_expected_metadata_keys(svc: ChunkingService) -> None:
    chunks = svc.build_chunks([seg(0, 5, "Testing.")])
    assert len(chunks) == 1
    meta = chunks[0].metadata
    assert "segment_count" in meta
    assert "source_kind" in meta
    assert "evidence_role" in meta


def test_transcript_chunk_evidence_role_is_primary(svc: ChunkingService) -> None:
    chunks = svc.build_chunks([seg(0, 5, "Primary evidence.")])
    assert chunks[0].metadata["evidence_role"] == "primary"


def test_ocr_chunk_evidence_role_is_supporting(svc: ChunkingService) -> None:
    chunks = svc.build_chunks([seg(0, 5, "Slide text", source="ocr")])
    assert chunks[0].metadata["evidence_role"] == "supporting"


# ── chronological ordering ─────────────────────────────────────────────────────


def test_chunks_are_ordered_by_timestamp(svc: ChunkingService) -> None:
    segments = [seg(20, 25, "Later."), seg(0, 5, "Earlier."), seg(10, 15, "Middle.")]
    chunks = svc.build_chunks(segments)
    starts = [c.start_seconds for c in chunks]
    assert starts == sorted(starts)

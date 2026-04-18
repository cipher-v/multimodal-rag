"""Unit tests for RetrievalService helpers."""
from __future__ import annotations

import pytest

from app.models import Citation, KnowledgeChunk
from app.services.retrieval import RetrievalService, is_summarization_query


# ── helpers ────────────────────────────────────────────────────────────────────


def make_chunk(start: float, end: float, text: str = "chunk text",
               source: str = "transcript") -> KnowledgeChunk:
    return KnowledgeChunk(
        chunk_id="test",
        start_seconds=start,
        end_seconds=end,
        text=text,
        source=source,
        vector=[0.0] * 4,
    )


def make_citation(start: float, end: float, score: float = 0.8,
                  source: str = "transcript") -> Citation:
    return Citation(
        start_seconds=start, end_seconds=end,
        source=source, score=score, text="test"
    )


@pytest.fixture
def svc() -> RetrievalService:
    return RetrievalService()


# ── is_summarization_query ────────────────────────────────────────────────────


@pytest.mark.parametrize("question", [
    "Summarize the video",
    "summarize this",
    "Give me an overview",
    "What is this video about?",
    "What does this video cover?",
    "What are the main points?",
    "What are the key takeaways?",
    "Tell me about the video",
    "Give me a summary",
    "What topics are discussed?",
    "What happened in the video?",
])
def test_is_summarization_query_true(question: str) -> None:
    assert is_summarization_query(question) is True, f"Expected True for: {question!r}"


@pytest.mark.parametrize("question", [
    "What is the boiling point of water?",
    "Who invented the telescope?",
    "How does FAISS work?",
    "When was NASA founded?",
    "What is the speed of light?",
    "Which model architecture does BERT use?",
])
def test_is_summarization_query_false(question: str) -> None:
    assert is_summarization_query(question) is False, f"Expected False for: {question!r}"


# ── _is_duplicate_window ───────────────────────────────────────────────────────


def test_duplicate_window_detects_heavy_overlap(svc: RetrievalService) -> None:
    existing = [make_citation(0, 10)]
    candidate = make_citation(1, 9)   # fully inside — 8/9 overlap
    assert svc._is_duplicate_window(candidate, existing) is True


def test_duplicate_window_allows_non_overlapping(svc: RetrievalService) -> None:
    existing = [make_citation(0, 10)]
    candidate = make_citation(15, 25)  # no overlap at all
    assert svc._is_duplicate_window(candidate, existing) is False


def test_duplicate_window_different_source_not_duplicate(svc: RetrievalService) -> None:
    """OCR and transcript at the same time window are NOT considered duplicates."""
    existing = [make_citation(0, 10, source="transcript")]
    candidate = make_citation(0, 10, source="ocr")
    assert svc._is_duplicate_window(candidate, existing) is False


# ── _looks_like_low_signal_ocr ─────────────────────────────────────────────────


def test_low_signal_ocr_too_short(svc: RetrievalService) -> None:
    c = make_citation(0, 5, source="ocr")
    c = c.model_copy(update={"text": "OK"})
    assert svc._looks_like_low_signal_ocr(c) is True


def test_low_signal_ocr_mostly_garbage_chars(svc: RetrievalService) -> None:
    c = make_citation(0, 5, source="ocr")
    c = c.model_copy(update={"text": "On-screen text: |||###|||###|||###|||###|||"})
    assert svc._looks_like_low_signal_ocr(c) is True


def test_low_signal_ocr_clean_text_is_fine(svc: RetrievalService) -> None:
    c = make_citation(0, 5, source="ocr")
    c = c.model_copy(update={"text": "On-screen text: Introduction to Machine Learning"})
    assert svc._looks_like_low_signal_ocr(c) is False


def test_low_signal_transcript_never_flagged(svc: RetrievalService) -> None:
    """Non-OCR citations are never flagged as low-signal."""
    c = make_citation(0, 5, source="transcript")
    c = c.model_copy(update={"text": "On-screen text: X"})  # transcript, not ocr
    assert svc._looks_like_low_signal_ocr(c) is False


# ── search_for_summary ────────────────────────────────────────────────────────


def test_summary_distributes_across_zones(svc: RetrievalService) -> None:
    """Citations should cover the full video, not just the start."""
    chunks = [make_chunk(i * 10, i * 10 + 9, f"chunk {i}") for i in range(20)]
    citations = svc.search_for_summary(chunks, zones=4, per_zone=1)
    starts = [c.start_seconds for c in citations]
    # There should be citations near both the beginning and end
    assert min(starts) < 30          # some early coverage
    assert max(starts) > 100         # some late coverage


def test_summary_is_sorted_chronologically(svc: RetrievalService) -> None:
    chunks = [make_chunk(i * 5, i * 5 + 4) for i in range(20)]
    citations = svc.search_for_summary(chunks)
    starts = [c.start_seconds for c in citations]
    assert starts == sorted(starts)


def test_summary_empty_input_returns_empty(svc: RetrievalService) -> None:
    assert svc.search_for_summary([]) == []

import re
from pathlib import Path

import numpy as np

from app.models import Citation, KnowledgeChunk


QUESTION_TOKEN_RE = re.compile(r"[a-z0-9']+")
VISUAL_QUERY_KEYWORDS = {
    "slide", "screen", "chart", "diagram", "text", "title", "image",
    "show", "shown", "appear", "appears", "display", "displayed", "visual", "frame",
}

# Patterns that signal the user wants a general overview / summary
SUMMARIZATION_RE = re.compile(
    r"\b("
    r"summar\w*"                     # summarize, summary, summarise
    r"|overview"
    r"|what\s+(is\s+)?(this|the)\s+video\s+(about|on|cover\w*|discuss\w*)"
    r"|what\s+(does|did)\s+(this|the)\s+(video|clip|talk|speaker)\s+(cover|discuss|talk|say|explain|show)"
    r"|what\s+(is|are)\s+(this|the)\s+video\s+(about|regarding|covering|discussing)"
    r"|what\s+(topic|subject|theme|point|content|concept)\w*"
    r"|what\s+happen\w*"
    r"|what\s+(is|was)\s+(discussed|covered|talked|presented|explained|shown)"
    r"|tell\s+me\s+about"
    r"|give\s+(me\s+)?(a\s+)?(summary|overview|synopsis|rundown|brief)"
    r"|describe\s+(the|this)\s+(video|clip|content)"
    r"|explain\s+(the|this)\s+(video|clip|content)"
    r"|main\s+(point|topic|idea|theme|takeaway)\w*"
    r"|key\s+(point|topic|idea|theme|takeaway|insight|finding)\w*"
    r")\b",
    re.IGNORECASE,
)


def is_summarization_query(question: str) -> bool:
    """Return True if the question asks for a general summary/overview of the video."""
    return bool(SUMMARIZATION_RE.search(question))


class RetrievalService:
    def __init__(self) -> None:
        try:
            import faiss  # noqa: F401
            self.faiss_available = True
        except Exception:
            self.faiss_available = False

    # ------------------------------------------------------------------ #
    # Summary retrieval — time-distributed, not similarity-based          #
    # ------------------------------------------------------------------ #

    def search_for_summary(
        self,
        chunks: list[KnowledgeChunk],
        zones: int = 8,
        per_zone: int = 2,
    ) -> list[Citation]:
        """
        For summarization queries, pick citations evenly distributed across the
        video timeline so the answer synthesises the whole video, not just the
        part most similar to the query text.
        """
        transcript_chunks = sorted(
            [c for c in chunks if c.source in {"transcript", "caption"}],
            key=lambda c: c.start_seconds,
        )
        ocr_chunks = [c for c in chunks if c.source == "ocr"]

        if not transcript_chunks:
            return self._chunks_to_citations(chunks[: zones * per_zone])

        # Divide into equal index-based zones and pick the richest chunks per zone
        n = len(transcript_chunks)
        zone_size = max(n // zones, 1)
        selected: list[KnowledgeChunk] = []

        for z in range(zones):
            start = z * zone_size
            end = start + zone_size if z < zones - 1 else n
            zone = transcript_chunks[start:end]
            if not zone:
                continue
            # Prefer the chunks with the most text content (more information density)
            richest = sorted(zone, key=lambda c: len(c.text), reverse=True)
            selected.extend(richest[:per_zone])

        # Include a few OCR frames for visual context
        selected.extend(ocr_chunks[:3])

        citations = self._chunks_to_citations(selected)
        # Sort chronologically so the summary reads in order
        return sorted(citations, key=lambda c: c.start_seconds)

    # ------------------------------------------------------------------ #
    # Standard similarity search                                           #
    # ------------------------------------------------------------------ #

    def build_index(
        self,
        video_id: str,
        chunks: list[KnowledgeChunk],
        index_path: Path,
    ) -> None:
        if not self.faiss_available or not chunks:
            return
        import faiss

        matrix = np.array([chunk.vector for chunk in chunks], dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] == 0:
            return
        faiss.normalize_L2(matrix)
        index = faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)
        faiss.write_index(index, str(index_path))

    def search(
        self,
        query_vector: np.ndarray,
        chunks: list[KnowledgeChunk],
        top_k: int,
        query_text: str | None = None,
        index_path: Path | None = None,
    ) -> list[Citation]:
        if not chunks:
            return []

        matrix = np.asarray([chunk.vector for chunk in chunks], dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] == 0:
            return []

        query = np.asarray(query_vector, dtype=np.float32)
        query_norm = np.linalg.norm(query)
        if query_norm > 0:
            query = query / query_norm

        candidate_k = min(max(top_k * 4, top_k), len(chunks))

        if self.faiss_available and index_path is not None and index_path.exists():
            citations = self._search_faiss_from_file(query, index_path, chunks, candidate_k)
        elif self.faiss_available:
            citations = self._search_faiss(query, matrix, chunks, candidate_k)
        else:
            citations = self._search_cosine(query, matrix, chunks, candidate_k)

        return self._rerank_citations(citations, top_k, query_text or "")

    # ------------------------------------------------------------------ #
    # Internal search backends                                             #
    # ------------------------------------------------------------------ #

    def _search_faiss_from_file(
        self,
        query: np.ndarray,
        index_path: Path,
        chunks: list[KnowledgeChunk],
        top_k: int,
    ) -> list[Citation]:
        import faiss

        index = faiss.read_index(str(index_path))
        query_copy = query.reshape(1, -1).copy()
        faiss.normalize_L2(query_copy)
        scores, indices = index.search(query_copy, min(top_k, len(chunks)))
        return self._build_citations(scores[0], indices[0], chunks)

    def _search_faiss(
        self,
        query: np.ndarray,
        matrix: np.ndarray,
        chunks: list[KnowledgeChunk],
        top_k: int,
    ) -> list[Citation]:
        import faiss

        index = faiss.IndexFlatIP(matrix.shape[1])
        normalized = matrix.copy()
        faiss.normalize_L2(normalized)
        query_copy = query.reshape(1, -1).copy()
        faiss.normalize_L2(query_copy)
        index.add(normalized)
        scores, indices = index.search(query_copy, min(top_k, len(chunks)))
        return self._build_citations(scores[0], indices[0], chunks)

    def _search_cosine(
        self,
        query: np.ndarray,
        matrix: np.ndarray,
        chunks: list[KnowledgeChunk],
        top_k: int,
    ) -> list[Citation]:
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        normalized = matrix / norms
        scores = normalized @ query
        order = np.argsort(scores)[::-1][:top_k]
        return self._build_citations(scores[order], order, chunks)

    # ------------------------------------------------------------------ #
    # Re-ranking                                                           #
    # ------------------------------------------------------------------ #

    def _rerank_citations(
        self,
        citations: list[Citation],
        top_k: int,
        query_text: str,
    ) -> list[Citation]:
        if not citations:
            return []

        visual_query = self._is_visual_query(query_text)
        adjusted: list[Citation] = []
        for citation in citations:
            weighted_score = citation.score * self._source_weight(citation, visual_query)
            if self._looks_like_low_signal_ocr(citation):
                weighted_score *= 0.75
            adjusted.append(citation.model_copy(update={"score": float(weighted_score)}))

        ordered = sorted(adjusted, key=lambda c: c.score, reverse=True)
        selected: list[Citation] = []

        if not visual_query:
            transcript_first = [c for c in ordered if c.source in {"transcript", "caption"}]
            for citation in transcript_first:
                if len(selected) >= min(2, top_k):
                    break
                if not self._is_duplicate_window(citation, selected):
                    selected.append(citation)

        for citation in ordered:
            if len(selected) >= top_k:
                break
            if self._is_duplicate_window(citation, selected):
                continue
            selected.append(citation)

        return selected

    # ------------------------------------------------------------------ #
    # Helpers                                                              #
    # ------------------------------------------------------------------ #

    def _source_weight(self, citation: Citation, visual_query: bool) -> float:
        if citation.source in {"transcript", "caption"}:
            return 1.08 if not visual_query else 0.98
        if citation.source == "ocr":
            return 1.0 if visual_query else 0.8
        return 1.0

    def _is_visual_query(self, query_text: str) -> bool:
        tokens = set(QUESTION_TOKEN_RE.findall(query_text.lower()))
        return any(token in VISUAL_QUERY_KEYWORDS for token in tokens)

    def _looks_like_low_signal_ocr(self, citation: Citation) -> bool:
        if citation.source != "ocr":
            return False
        text = citation.text.replace("On-screen text:", "").strip()
        if len(text) < 16:
            return True
        weird_chars = sum(
            1 for char in text
            if not (char.isalnum() or char.isspace() or char in ".,:%()/-'&")
        )
        return (weird_chars / max(len(text), 1)) > 0.08

    def _is_duplicate_window(self, candidate: Citation, selected: list[Citation]) -> bool:
        for existing in selected:
            overlap_start = max(candidate.start_seconds, existing.start_seconds)
            overlap_end = min(candidate.end_seconds, existing.end_seconds)
            overlap = max(overlap_end - overlap_start, 0.0)
            candidate_span = max(candidate.end_seconds - candidate.start_seconds, 1.0)
            existing_span = max(existing.end_seconds - existing.start_seconds, 1.0)
            overlap_ratio = overlap / min(candidate_span, existing_span)
            if overlap_ratio >= 0.7 and candidate.source == existing.source:
                return True
        return False

    def _build_citations(
        self,
        scores: np.ndarray,
        indices: np.ndarray,
        chunks: list[KnowledgeChunk],
    ) -> list[Citation]:
        citations: list[Citation] = []
        for score, index in zip(scores.tolist(), indices.tolist(), strict=False):
            if index < 0:
                continue
            chunk = chunks[index]
            citations.append(
                Citation(
                    start_seconds=chunk.start_seconds,
                    end_seconds=chunk.end_seconds,
                    source=chunk.source,
                    score=float(score),
                    text=chunk.text,
                    frame_path=str(chunk.metadata.get("frame_path") or "") or None,
                )
            )
        return citations

    def _chunks_to_citations(self, chunks: list[KnowledgeChunk]) -> list[Citation]:
        """Convert chunks to citations with a neutral score of 1.0 (used for summary path)."""
        return [
            Citation(
                start_seconds=chunk.start_seconds,
                end_seconds=chunk.end_seconds,
                source=chunk.source,
                score=1.0,
                text=chunk.text,
                frame_path=str(chunk.metadata.get("frame_path") or "") or None,
            )
            for chunk in chunks
        ]

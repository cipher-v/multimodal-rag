import re
from uuid import uuid4

from app.models import KnowledgeChunk, TranscriptSegment


SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


class ChunkingService:
    def __init__(self, max_chars: int, max_span_seconds: int) -> None:
        self.max_chars = max_chars
        self.max_span_seconds = max_span_seconds

    def build_chunks(self, segments: list[TranscriptSegment]) -> list[KnowledgeChunk]:
        ordered = sorted(segments, key=lambda segment: (segment.start_seconds, segment.end_seconds))
        if not ordered:
            return []

        transcript_segments = [segment for segment in ordered if segment.source in {"transcript", "caption"}]
        ocr_segments = [segment for segment in ordered if segment.source == "ocr"]

        sentence_segments = self._expand_transcript_segments(transcript_segments)

        chunks = self._build_grouped_chunks(sentence_segments)
        chunks.extend(self._build_ocr_chunks(ocr_segments))
        return sorted(chunks, key=lambda chunk: (chunk.start_seconds, chunk.end_seconds, chunk.source))

    def _expand_transcript_segments(self, segments: list[TranscriptSegment]) -> list[TranscriptSegment]:
        expanded: list[TranscriptSegment] = []
        for segment in segments:
            expanded.extend(self._split_segment_into_sentences(segment))
        return expanded

    def _split_segment_into_sentences(self, segment: TranscriptSegment) -> list[TranscriptSegment]:
        text = " ".join(segment.text.split())
        if not text:
            return []

        sentences = [sentence.strip() for sentence in SENTENCE_SPLIT_RE.split(text) if sentence.strip()]
        if len(sentences) <= 1:
            return [segment.model_copy(update={"text": text})]

        duration = max(segment.end_seconds - segment.start_seconds, 0.001)
        weighted_lengths = [max(len(sentence), 1) for sentence in sentences]
        total_weight = sum(weighted_lengths)
        cursor = segment.start_seconds
        sentence_segments: list[TranscriptSegment] = []

        for index, sentence in enumerate(sentences):
            fraction = weighted_lengths[index] / total_weight
            next_cursor = segment.end_seconds if index == len(sentences) - 1 else cursor + (duration * fraction)
            sentence_segments.append(
                TranscriptSegment(
                    start_seconds=round(cursor, 3),
                    end_seconds=round(max(next_cursor, cursor + 0.001), 3),
                    text=sentence,
                    source=segment.source,
                    frame_path=segment.frame_path,
                )
            )
            cursor = next_cursor

        if sentence_segments:
            sentence_segments[-1].end_seconds = segment.end_seconds
        return sentence_segments

    def _build_grouped_chunks(self, segments: list[TranscriptSegment]) -> list[KnowledgeChunk]:
        if not segments:
            return []

        chunks: list[KnowledgeChunk] = []
        current_segments: list[TranscriptSegment] = []

        for segment in segments:
            candidate_segments = [*current_segments, segment]
            candidate_text = " ".join(item.text for item in candidate_segments).strip()
            span = candidate_segments[-1].end_seconds - candidate_segments[0].start_seconds

            should_flush = False
            if current_segments and (len(candidate_text) > self.max_chars or span > self.max_span_seconds):
                should_flush = True
            elif current_segments and self._is_good_sentence_boundary(segment) and len(candidate_text) >= int(self.max_chars * 0.55):
                should_flush = True

            if should_flush:
                chunks.append(self._make_chunk(current_segments, source_kind=current_segments[0].source))
                current_segments = [segment]
            else:
                current_segments = candidate_segments

        if current_segments:
            chunks.append(self._make_chunk(current_segments, source_kind=current_segments[0].source))

        return chunks

    def _is_good_sentence_boundary(self, segment: TranscriptSegment) -> bool:
        return segment.text.rstrip().endswith((".", "?", "!"))

    def _build_ocr_chunks(self, segments: list[TranscriptSegment]) -> list[KnowledgeChunk]:
        return [
            self._make_chunk(
                [segment],
                source_kind="ocr",
                text_prefix="On-screen text: ",
            )
            for segment in segments
        ]

    def _make_chunk(
        self,
        segments: list[TranscriptSegment],
        source_kind: str,
        text_prefix: str = "",
    ) -> KnowledgeChunk:
        text = f"{text_prefix}{' '.join(segment.text for segment in segments).strip()}".strip()
        frame_path = next((segment.frame_path for segment in segments if segment.frame_path), None)
        return KnowledgeChunk(
            chunk_id=uuid4().hex[:10],
            start_seconds=segments[0].start_seconds,
            end_seconds=segments[-1].end_seconds,
            text=text,
            source=source_kind,
            metadata={
                "segment_count": len(segments),
                "frame_path": frame_path or "",
                "source_kind": source_kind,
                "evidence_role": "primary" if source_kind in {"transcript", "caption"} else "supporting",
            },
        )

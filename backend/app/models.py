from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field


VideoStatus = Literal["queued", "processing", "ready", "error"]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class TranscriptSegment(BaseModel):
    start_seconds: float
    end_seconds: float
    text: str
    source: Literal["transcript", "ocr", "caption"] = "transcript"
    frame_path: str | None = None


class KnowledgeChunk(BaseModel):
    chunk_id: str
    start_seconds: float
    end_seconds: float
    text: str
    source: str
    # Vectors are stored in a sidecar vectors.npy file — excluded from JSON to keep
    # records small and human-readable.
    vector: list[float] = Field(default_factory=list, exclude=True)
    metadata: dict[str, str | float | int] = Field(default_factory=dict)


class VideoRecord(BaseModel):
    id: str
    title: str
    source_filename: str
    source_path: str
    status: VideoStatus = "queued"
    processing_stage: str | None = None
    duration_seconds: float = 0.0
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    error: str | None = None
    transcript_segments: list[TranscriptSegment] = Field(default_factory=list)
    chunks: list[KnowledgeChunk] = Field(default_factory=list)
    processing_notes: list[str] = Field(default_factory=list)


class VideoSummary(BaseModel):
    id: str
    title: str
    source_filename: str
    status: VideoStatus
    processing_stage: str | None = None
    duration_seconds: float
    created_at: datetime
    updated_at: datetime
    error: str | None = None


class ConversationTurn(BaseModel):
    question: str
    answer: str


class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    top_k: int | None = Field(default=None, ge=1, le=10)
    conversation_history: list[ConversationTurn] = Field(default_factory=list)


class Citation(BaseModel):
    start_seconds: float
    end_seconds: float
    source: str
    score: float
    text: str
    frame_path: str | None = None


class QuestionResponse(BaseModel):
    answer: str
    explanation: str | None = None
    citations: list[Citation]
    mode: Literal["extractive", "ollama", "local_model"]


class UrlUploadRequest(BaseModel):
    url: str = Field(min_length=7, max_length=2048)
    title: str | None = Field(default=None, max_length=200)

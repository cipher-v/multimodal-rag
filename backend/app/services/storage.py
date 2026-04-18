import shutil
from pathlib import Path
from uuid import uuid4

import numpy as np
from fastapi import UploadFile

from app.config import Settings
from app.models import KnowledgeChunk, VideoRecord, VideoSummary, utc_now


class VideoRepository:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def create_video_id(self) -> str:
        return uuid4().hex[:12]

    def record_dir(self, video_id: str) -> Path:
        path = self.settings.records_root / video_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def frames_dir(self, video_id: str) -> Path:
        path = self.settings.frames_root / video_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def upload_dir(self, video_id: str) -> Path:
        path = self.settings.uploads_root / video_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def record_path(self, video_id: str) -> Path:
        return self.record_dir(video_id) / "record.json"

    def vectors_path(self, video_id: str) -> Path:
        return self.record_dir(video_id) / "vectors.npy"

    def index_path(self, video_id: str) -> Path:
        return self.record_dir(video_id) / "index.faiss"

    def save_upload(self, video_id: str, upload: UploadFile) -> Path:
        original_name = upload.filename or "video.bin"
        suffix = Path(original_name).suffix or ".bin"
        destination = self.upload_dir(video_id) / f"source{suffix}"
        upload.file.seek(0)
        with destination.open("wb") as target:
            shutil.copyfileobj(upload.file, target)
        return destination

    def save_record(self, record: VideoRecord) -> VideoRecord:
        record.updated_at = utc_now()
        self.record_path(record.id).write_text(
            record.model_dump_json(indent=2),
            encoding="utf-8",
        )
        return record

    def save_vectors(self, video_id: str, chunks: list[KnowledgeChunk]) -> None:
        """Persist chunk embedding vectors to a sidecar .npy file."""
        if not chunks:
            return
        matrix = np.array([chunk.vector for chunk in chunks], dtype=np.float32)
        np.save(str(self.vectors_path(video_id)), matrix)

    def load_vectors(self, video_id: str, chunks: list[KnowledgeChunk]) -> None:
        """Rehydrate chunk vectors from the sidecar .npy file in-place."""
        path = self.vectors_path(video_id)
        if not path.exists() or not chunks:
            return
        try:
            matrix = np.load(str(path))
        except Exception:
            return
        if matrix.ndim != 2 or matrix.shape[0] != len(chunks):
            return  # shape mismatch — record was likely re-indexed; skip silently
        for chunk, row in zip(chunks, matrix, strict=False):
            chunk.vector = row.tolist()

    def get_record(self, video_id: str) -> VideoRecord:
        import time
        from pydantic import ValidationError

        path = self.record_path(video_id)
        for attempt in range(5):
            if not path.exists():
                raise FileNotFoundError(f"Video record '{video_id}' was not found.")
            try:
                record = VideoRecord.model_validate_json(path.read_text(encoding="utf-8"))
                self.load_vectors(video_id, record.chunks)
                return record
            except ValidationError as exc:
                if attempt == 4:
                    raise exc
                time.sleep(0.1)

    def list_records(self) -> list[VideoRecord]:
        records: list[VideoRecord] = []
        for record_path in self.settings.records_root.glob("*/record.json"):
            try:
                records.append(
                    VideoRecord.model_validate_json(record_path.read_text(encoding="utf-8"))
                )
            except Exception:
                continue
        return sorted(records, key=lambda record: record.updated_at, reverse=True)

    def list_summaries(self) -> list[VideoSummary]:
        return [
            VideoSummary(
                id=record.id,
                title=record.title,
                source_filename=record.source_filename,
                status=record.status,
                duration_seconds=record.duration_seconds,
                created_at=record.created_at,
                updated_at=record.updated_at,
                error=record.error,
            )
            for record in self.list_records()
        ]

from pathlib import Path

from fastapi import UploadFile

from app.config import Settings
from app.models import VideoRecord
from app.services.chunking import ChunkingService
from app.services.downloader import download_video
from app.services.embeddings import EmbeddingService
from app.services.qa import AnswerService
from app.services.retrieval import RetrievalService
from app.services.storage import VideoRepository
from app.services.transcription import TranscriptionService
from app.services.video import extract_frame_segments, probe_duration


class VideoPipeline:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.repository = VideoRepository(settings)
        self.transcription = TranscriptionService(
            settings.whisper_model_size,
            settings.whisper_cache_root,
            settings.whisper_device,
            settings.whisper_compute_type,
        )
        self.chunking = ChunkingService(
            max_chars=settings.chunk_max_chars,
            max_span_seconds=settings.chunk_max_span_seconds,
        )
        self.embeddings = EmbeddingService(
            model_name=settings.sentence_transformer_model,
            hashed_dimensions=settings.hashed_embedding_dimensions,
            cache_root=settings.huggingface_cache_root,
        )
        self.retrieval = RetrievalService()
        self.answers = AnswerService(
            ollama_base_url=settings.ollama_base_url,
            ollama_model=settings.ollama_model,
            local_model_name=settings.local_qa_model,
            cache_root=settings.huggingface_cache_root,
            local_model_max_new_tokens=settings.local_qa_max_new_tokens,
        )

    def create_video(self, upload: UploadFile) -> VideoRecord:
        video_id = self.repository.create_video_id()
        source_path = self.repository.save_upload(video_id, upload)
        title = Path(upload.filename or source_path.name).stem.replace("_", " ").strip() or "Untitled Video"

        record = VideoRecord(
            id=video_id,
            title=title,
            source_filename=upload.filename or source_path.name,
            source_path=str(source_path),
            status="queued",
            processing_notes=[
                "Upload stored locally.",
                "Waiting for transcription and indexing.",
            ],
        )
        return self.repository.save_record(record)

    def create_video_stub(self, title: str) -> VideoRecord:
        """Create a VideoRecord with no source file yet (used for URL imports)."""
        video_id = self.repository.create_video_id()
        record = VideoRecord(
            id=video_id,
            title=title,
            source_filename=title,
            source_path="",
            status="queued",
            processing_notes=["Queued for download."],
        )
        return self.repository.save_record(record)

    def process_from_url(self, video_id: str, url: str) -> None:
        record = self.repository.get_record(video_id)
        record.status = "processing"
        record.error = None
        record.processing_stage = "downloading"
        record.processing_notes = [f"Downloading from {url}…"]
        self.repository.save_record(record)

        try:
            import subprocess
            import json
            from pathlib import Path
            
            destination_dir = Path(self.repository.settings.data_root) / "uploads"
            destination_dir.mkdir(parents=True, exist_ok=True)
            out_path = destination_dir / f"{video_id}.%(ext)s"
            
            try:
                meta_cmd = ["yt-dlp", "--dump-json", "--no-playlist", url]
                res = subprocess.run(meta_cmd, check=True, capture_output=True, text=True)
                metadata = json.loads(res.stdout)
                record.title = metadata.get("title", record.title)
                self.repository.save_record(record)
            except Exception:
                pass
                
            cmd = [
                "yt-dlp",
                "-f", "bestvideo[ext=mp4][height<=720]+bestaudio[ext=m4a]/best[ext=mp4]/best",
                "-o", str(out_path),
                "--no-playlist",
                url
            ]
            subprocess.run(cmd, check=True, capture_output=True)
            
            downloaded = list(destination_dir.glob(f"{video_id}.*"))
            if not downloaded:
                raise RuntimeError("Download completed but file was not found on disk.")
                
            record.source_path = str(downloaded[0])
            record.source_filename = downloaded[0].name
            self.repository.save_record(record)
            
            self.process_video(video_id)

        except Exception as exc:
            record.status = "error"
            record.processing_stage = None
            msg = str(exc)
            if hasattr(exc, 'stderr') and getattr(exc, 'stderr'):
                decoded = getattr(exc, 'stderr').decode('utf-8', errors='replace').strip()
                lines = [line for line in decoded.split('\n') if line.strip()]
                msg = lines[-1] if lines else "Unknown yt-dlp error"
            elif hasattr(exc, 'output') and getattr(exc, 'output'):
                msg = getattr(exc, 'output').decode('utf-8', errors='replace')
            record.error = f"Download failed: {msg}"
            self.repository.save_record(record)

    def process_video(self, video_id: str) -> None:
        record = self.repository.get_record(video_id)
        record.status = "processing"
        record.error = None
        record.processing_notes = [
            "Transcribing audio.",
            "Sampling frames for OCR when available.",
            f"Embedding with {self.embeddings.mode}.",
        ]
        self.repository.save_record(record)

        try:
            source_path = Path(record.source_path)

            record.processing_stage = "transcribing"
            record.processing_notes = ["Transcribing audio…"]
            self.repository.save_record(record)
            duration_seconds = probe_duration(source_path)
            transcript_segments = self.transcription.transcribe(source_path, duration_seconds)

            record.processing_stage = "extracting_frames"
            record.processing_notes = ["Extracting video frames for OCR…"]
            self.repository.save_record(record)
            frame_segments = extract_frame_segments(
                video_path=source_path,
                output_dir=self.repository.frames_dir(video_id),
                sample_every_seconds=self.settings.frame_sampling_seconds,
                max_frames=self.settings.max_ocr_frames,
                tesseract_cmd=self.settings.tesseract_cmd,
            )

            all_segments = [*transcript_segments, *frame_segments]
            if not all_segments:
                raise RuntimeError("No transcript or OCR text could be extracted from this video.")

            chunks = self.chunking.build_chunks(all_segments)
            if not chunks:
                raise RuntimeError("Video text was extracted, but no searchable chunks were created.")

            record.processing_stage = "embedding"
            record.processing_notes = [f"Building search index with {self.embeddings.mode} embeddings…"]
            self.repository.save_record(record)
            vectors = self.embeddings.encode_texts([chunk.text for chunk in chunks])

            for chunk, vector in zip(chunks, vectors, strict=False):
                chunk.vector = vector.tolist()

            record.processing_stage = "indexing"
            record.processing_notes = ["Saving index to disk…"]
            self.repository.save_record(record)
            # Persist vectors to sidecar .npy file (kept out of the JSON record)
            self.repository.save_vectors(video_id, chunks)

            # Build and persist a FAISS index for fast repeated queries
            index_path = self.repository.index_path(video_id)
            self.retrieval.build_index(video_id, chunks, index_path)

            record.duration_seconds = duration_seconds
            record.transcript_segments = sorted(
                all_segments,
                key=lambda segment: (segment.start_seconds, segment.end_seconds),
            )
            record.chunks = chunks
            record.status = "ready"
            record.processing_stage = None
            record.processing_notes = [
                f"Indexed {len(transcript_segments)} transcript segment(s).",
                f"Indexed {len(frame_segments)} OCR frame note(s).",
                f"Prepared {len(chunks)} searchable chunk(s) using {self.embeddings.mode} embeddings.",
            ]
            self.repository.save_record(record)
        except Exception as exc:
            record.status = "error"
            record.processing_stage = None
            record.error = str(exc)
            record.processing_notes.append("Processing stopped before indexing finished.")
            self.repository.save_record(record)

    def process_from_url(self, video_id: str, url: str) -> None:
        """Download from a URL then run the full processing pipeline."""
        record = self.repository.get_record(video_id)
        record.status = "processing"
        record.processing_stage = "downloading"
        domain = url.split("/")[2] if url.count("/") >= 2 else url
        record.processing_notes = [f"Downloading from {domain}…"]
        self.repository.save_record(record)

        try:
            upload_dir = self.repository.upload_dir(video_id)
            file_path, resolved_title = download_video(url, upload_dir)

            record.source_path = str(file_path)
            record.source_filename = file_path.name
            # Always use the title resolved by yt-dlp (it's better than any placeholder)
            record.title = resolved_title
            record.processing_notes = [f"Downloaded: {resolved_title}"]
            record.processing_stage = "transcribing"
            self.repository.save_record(record)

            # Hand off to the standard processing pipeline
            self.process_video(video_id)

        except Exception as exc:
            record.status = "error"
            record.processing_stage = None
            record.error = str(exc)
            record.processing_notes = [f"Download failed: {exc}"]
            self.repository.save_record(record)

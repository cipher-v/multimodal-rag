import asyncio
import json
import shutil
from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse

from app.config import Settings, get_settings
from app.models import QuestionRequest, QuestionResponse, UrlUploadRequest, VideoRecord, VideoSummary
from app.services.pipeline import VideoPipeline
from app.services.retrieval import is_summarization_query
from app.services.storage import VideoRepository


router = APIRouter()

_ACCEPTED_CONTENT_TYPES = {
    "video/mp4", "video/webm", "video/ogg", "video/quicktime", "video/x-msvideo",
    "video/x-matroska", "video/x-flv", "video/mpeg", "video/3gpp", "audio/mpeg",
    "audio/mp4", "audio/ogg", "audio/wav", "audio/webm", "audio/x-wav",
    "application/octet-stream",
}
_VIDEO_EXTENSIONS = {
    ".mp4", ".webm", ".mkv", ".avi", ".mov", ".ogv", ".flv", ".mpeg",
    ".mpg", ".m4v", ".3gp", ".wmv", ".ts", ".mp3", ".m4a", ".ogg", ".wav",
}
_MEDIA_TYPES: dict[str, str] = {
    ".mp4": "video/mp4", ".webm": "video/webm", ".mkv": "video/x-matroska",
    ".avi": "video/x-msvideo", ".mov": "video/quicktime", ".ogv": "video/ogg",
    ".m4v": "video/mp4", ".ts": "video/mp2t", ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4", ".ogg": "audio/ogg", ".wav": "audio/wav",
}


@lru_cache
def _pipeline_singleton() -> VideoPipeline:
    return VideoPipeline(get_settings())


def get_pipeline() -> VideoPipeline:
    return _pipeline_singleton()


def get_repository(settings: Settings = Depends(get_settings)) -> VideoRepository:
    return VideoRepository(settings)


def _make_summary(record: VideoRecord) -> VideoSummary:
    return VideoSummary(
        id=record.id, title=record.title, source_filename=record.source_filename,
        status=record.status, processing_stage=record.processing_stage,
        duration_seconds=record.duration_seconds, created_at=record.created_at,
        updated_at=record.updated_at, error=record.error,
    )


# ──────────────────────────────────────────
# Utility routes
# ──────────────────────────────────────────

@router.get("/health")
def healthcheck() -> dict[str, str]:
    return {"status": "ok"}


# ──────────────────────────────────────────
# Video management
# ──────────────────────────────────────────

@router.get("/videos", response_model=list[VideoSummary])
def list_videos(repository: VideoRepository = Depends(get_repository)) -> list[VideoSummary]:
    return repository.list_summaries()


@router.get("/videos/{video_id}", response_model=VideoRecord)
def get_video(video_id: str, repository: VideoRepository = Depends(get_repository)) -> VideoRecord:
    try:
        return repository.get_record(video_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/videos/upload", response_model=VideoSummary, status_code=202)
def upload_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    pipeline: VideoPipeline = Depends(get_pipeline),
    repository: VideoRepository = Depends(get_repository),
    settings: Settings = Depends(get_settings),
) -> VideoSummary:
    if not file.filename:
        raise HTTPException(status_code=400, detail="A video file is required.")

    content_type = (file.content_type or "").split(";")[0].strip().lower()
    filename_lower = (file.filename or "").lower()
    has_valid_extension = any(filename_lower.endswith(ext) for ext in _VIDEO_EXTENSIONS)

    if content_type not in _ACCEPTED_CONTENT_TYPES and not has_valid_extension:
        raise HTTPException(status_code=400, detail=(
            f"Unsupported file type '{content_type}'. "
            "Please upload a video or audio file (MP4, WebM, MKV, MOV, AVI, …)."
        ))

    max_bytes = settings.max_upload_mb * 1024 * 1024
    file.file.seek(0, 2)
    file_size = file.file.tell()
    file.file.seek(0)

    if file_size > max_bytes:
        raise HTTPException(status_code=413, detail=(
            f"File is too large ({file_size // (1024 * 1024)} MB). "
            f"Maximum allowed size is {settings.max_upload_mb} MB."
        ))

    record = pipeline.create_video(file)
    background_tasks.add_task(pipeline.process_video, record.id)
    return _make_summary(repository.get_record(record.id))


@router.post("/videos/from-url", response_model=VideoSummary, status_code=202)
def upload_from_url(
    body: UrlUploadRequest,
    background_tasks: BackgroundTasks,
    pipeline: VideoPipeline = Depends(get_pipeline),
    repository: VideoRepository = Depends(get_repository),
) -> VideoSummary:
    url = body.url.strip()
    if not url.startswith(("http://", "https://")):
        raise HTTPException(status_code=400, detail="URL must start with http:// or https://")

    # Use user-provided title, or a sensible placeholder (yt-dlp will overwrite it after download)
    placeholder = body.title or "Importing from URL…"

    record = pipeline.create_video_stub(title=placeholder)
    background_tasks.add_task(pipeline.process_from_url, record.id, url)
    return _make_summary(repository.get_record(record.id))


@router.delete("/videos/{video_id}")
def delete_video(
    video_id: str,
    repository: VideoRepository = Depends(get_repository),
) -> dict[str, bool]:
    # We no longer block on "processing" status so ghost videos can be cleaned up
    try:
        record = repository.get_record(video_id)
    except FileNotFoundError:
        pass # Ignore, just blast the folders

    import shutil
    for get_dir in [repository.record_dir, repository.frames_dir, repository.upload_dir]:
        path = get_dir(video_id)
        if path.exists():
            shutil.rmtree(path, ignore_errors=True)

    return {"deleted": True}


@router.post("/videos/{video_id}/reprocess", response_model=VideoSummary, status_code=202)
def reprocess_video(
    video_id: str,
    background_tasks: BackgroundTasks,
    pipeline: VideoPipeline = Depends(get_pipeline),
    repository: VideoRepository = Depends(get_repository),
) -> VideoSummary:
    try:
        record = repository.get_record(video_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if record.status == "processing":
        raise HTTPException(status_code=409, detail="Already processing.")

    # Reconstruct path from repository root (handles Windows path stored in records
    # when re-running under Docker where the container path differs)
    upload_dir = repository.upload_dir(video_id)
    candidates = sorted(upload_dir.glob("source.*"))
    if not candidates:
        raise HTTPException(status_code=400, detail="Original file missing - please re-upload.")
    # Update the stored path to the current-platform correct path
    record.source_path = str(candidates[0])

    record.status = "queued"
    record.error = None
    record.processing_stage = None
    record.processing_notes = ["Re-queued for processing."]
    repository.save_record(record)
    background_tasks.add_task(pipeline.process_video, video_id)
    return _make_summary(record)


# ──────────────────────────────────────────
# Video media (range-aware streaming)
# ──────────────────────────────────────────

@router.get("/videos/{video_id}/media")
async def get_video_media(
    video_id: str,
    request: Request,
    repository: VideoRepository = Depends(get_repository),
) -> Response:
    try:
        record = repository.get_record(video_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Video not found.") from exc

    # Reconstruct the path from the repository root so it works in both local
    # dev (Windows absolute path) and Docker (Linux container path).
    upload_dir = repository.upload_dir(video_id)
    candidates = sorted(upload_dir.glob("source.*"))
    if not candidates:
        raise HTTPException(status_code=404, detail="Video file missing from disk.")
    source_path = candidates[0]

    file_size = source_path.stat().st_size
    media_type = _MEDIA_TYPES.get(source_path.suffix.lower(), "video/mp4")
    range_header = request.headers.get("range")

    if not range_header:
        return FileResponse(str(source_path), media_type=media_type,
                            headers={"Accept-Ranges": "bytes"})

    try:
        spec = range_header.replace("bytes=", "")
        start_s, _, end_s = spec.partition("-")
        start = int(start_s) if start_s else 0
        end = int(end_s) if end_s else file_size - 1
        end = min(end, file_size - 1)
    except ValueError:
        raise HTTPException(status_code=416, detail="Invalid Range header.")

    if start > end or start >= file_size:
        raise HTTPException(status_code=416,
                            headers={"Content-Range": f"bytes */{file_size}"},
                            detail="Range not satisfiable.")

    chunk_size = end - start + 1

    async def _iterate():
        with open(source_path, "rb") as fh:
            fh.seek(start)
            remaining = chunk_size
            while remaining > 0:
                data = fh.read(min(65536, remaining))
                if not data:
                    break
                remaining -= len(data)
                yield data

    return StreamingResponse(
        _iterate(), status_code=206, media_type=media_type,
        headers={
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Accept-Ranges": "bytes",
            "Content-Length": str(chunk_size),
        },
    )


# ──────────────────────────────────────────
# SSE — video status stream
# ──────────────────────────────────────────

@router.get("/videos/{video_id}/stream")
async def stream_video_status(
    video_id: str,
    repository: VideoRepository = Depends(get_repository),
) -> StreamingResponse:
    async def event_generator():
        for _ in range(300):
            try:
                record = repository.get_record(video_id)
            except FileNotFoundError:
                yield f"data: {json.dumps({'error': 'not found'})}\n\n"
                return
            yield f"data: {_make_summary(record).model_dump_json()}\n\n"
            if record.status in ("ready", "error"):
                return
            await asyncio.sleep(2)

    return StreamingResponse(event_generator(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ──────────────────────────────────────────
# Q&A — streaming (primary) + batch (compat)
# ──────────────────────────────────────────

def _resolve_citations(body: QuestionRequest, record: VideoRecord, pipeline: VideoPipeline,
                       repository: VideoRepository):
    is_summary = is_summarization_query(body.question)
    if is_summary:
        citations = pipeline.retrieval.search_for_summary(record.chunks)
    else:
        qvec = pipeline.embeddings.encode_query(body.question)
        citations = pipeline.retrieval.search(
            query_vector=qvec, chunks=record.chunks,
            top_k=body.top_k or pipeline.settings.retrieval_top_k,
            query_text=body.question,
            index_path=repository.index_path(record.id),
        )
    history = [{"question": t.question, "answer": t.answer} for t in body.conversation_history]
    return citations, is_summary, history


@router.post("/videos/{video_id}/questions/stream")
async def ask_question_stream(
    video_id: str,
    body: QuestionRequest,
    pipeline: VideoPipeline = Depends(get_pipeline),
    repository: VideoRepository = Depends(get_repository),
) -> StreamingResponse:
    try:
        record = repository.get_record(video_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if record.status != "ready":
        raise HTTPException(status_code=409, detail="Video not ready.")
    if not record.chunks:
        raise HTTPException(status_code=400, detail="No indexed content.")

    citations, is_summary, history = _resolve_citations(body, record, pipeline, repository)

    async def event_generator():
        answers = pipeline.answers

        # Pre-compute citations / explanation (fast)
        if is_summary:
            display_cits = citations
            explanation = answers._build_summary_explanation(display_cits)
        else:
            display_cits = answers._merge_neighboring_citations(
                answers._curate_citations_for_answer(body.question, citations)
            )
            explanation = answers._build_explanation(body.question, display_cits)

        mode = "ollama" if answers.ollama_model else "extractive"
        citations_payload = {
            "type": "citations",
            "citations": [c.model_dump() for c in display_cits],
            "explanation": explanation,
            "mode": mode,
        }
        yield f"data: {json.dumps(citations_payload)}\n\n"

        if answers.ollama_model:
            collected: list[str] = []
            try:
                async for token in answers.stream_ollama_answer(
                    body.question, display_cits, history, is_summary
                ):
                    collected.append(token)
                    yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"
            except Exception:
                pass

            if not collected:
                # Ollama failed — extractive fallback
                fb = (answers._answer_summarization(display_cits) if is_summary
                      else answers._synthesize_grounded_response(body.question, display_cits)[0])
                yield f"data: {json.dumps({'type': 'answer', 'content': fb, 'mode': 'extractive'})}\n\n"
        else:
            fb = (answers._answer_summarization(display_cits) if is_summary
                  else answers._synthesize_grounded_response(body.question, display_cits)[0])
            yield f"data: {json.dumps({'type': 'answer', 'content': fb, 'mode': 'extractive'})}\n\n"

        yield 'data: {"type":"done"}\n\n'

    return StreamingResponse(event_generator(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.post("/videos/{video_id}/questions", response_model=QuestionResponse)
def ask_question(
    video_id: str,
    body: QuestionRequest,
    pipeline: VideoPipeline = Depends(get_pipeline),
    repository: VideoRepository = Depends(get_repository),
) -> QuestionResponse:
    try:
        record = repository.get_record(video_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if record.status != "ready":
        raise HTTPException(status_code=409, detail="Video not ready.")
    if not record.chunks:
        raise HTTPException(status_code=400, detail="No indexed content.")

    citations, is_summary, history = _resolve_citations(body, record, pipeline, repository)
    hist_dicts = [{"question": t.question, "answer": t.answer} for t in body.conversation_history]
    return pipeline.answers.answer(body.question, citations, history=hist_dicts)

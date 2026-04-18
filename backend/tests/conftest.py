"""
Shared pytest fixtures for the multimodal-rag backend test suite.

Heavy ML components (Whisper, sentence-transformers, Ollama) are mocked so
tests run fast on any machine without GPU or large model downloads.
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient


# ── fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture(scope="session")
def tmp_data(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A temporary directory used as the data root for all tests."""
    return tmp_path_factory.mktemp("mmrag_data")


@pytest.fixture(scope="session")
def test_settings(tmp_data: Path):
    """Settings wired to a temp directory so tests never touch real data."""
    from app.config import Settings

    s = Settings(
        data_root=tmp_data,
        uploads_root=tmp_data / "uploads",
        records_root=tmp_data / "videos",
        frames_root=tmp_data / "frames",
        huggingface_cache_root=tmp_data / "hf-cache",
        whisper_cache_root=tmp_data / "whisper-cache",
        ollama_model=None,          # disable LLM
        local_qa_model=None,
        whisper_model_size="tiny",  # smallest possible if ever needed
    )
    for d in [s.uploads_root, s.records_root, s.frames_root,
              s.huggingface_cache_root, s.whisper_cache_root]:
        d.mkdir(parents=True, exist_ok=True)
    return s


@pytest.fixture(scope="session")
def real_repository(test_settings):
    """A real VideoRepository backed by the temp directory."""
    from app.services.storage import VideoRepository
    return VideoRepository(test_settings)


@pytest.fixture(scope="session")
def client(test_settings, real_repository) -> TestClient:
    """
    FastAPI TestClient with heavy ML dependencies replaced by mocks.
    The VideoRepository is real (uses temp dir) so CRUD routes work correctly.
    pipeline.create_video / create_video_stub call through to a real pipeline
    instance (which does NOT load Whisper / sentence-transformers — those are
    lazy and only triggered by process_video / process_from_url).
    """
    from app.main import app
    from app.config import get_settings
    from app.routes.api import get_pipeline, get_repository
    from app.services.pipeline import VideoPipeline

    # Build a real pipeline so create_video / create_video_stub work, but
    # mock out process_video / process_from_url so ML is never triggered.
    real_pipeline = VideoPipeline.__new__(VideoPipeline)
    real_pipeline.settings = test_settings
    real_pipeline.repository = real_repository

    mock_pipeline = MagicMock(wraps=real_pipeline)
    # intercept only the heavy processing calls
    mock_pipeline.process_video = MagicMock(return_value=None)
    mock_pipeline.process_from_url = MagicMock(return_value=None)

    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_pipeline] = lambda: mock_pipeline
    app.dependency_overrides[get_repository] = lambda: real_repository

    with TestClient(app, raise_server_exceptions=False) as c:
        yield c

    app.dependency_overrides.clear()

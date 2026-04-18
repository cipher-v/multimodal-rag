from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TESSERACT_PATH = Path("C:/Program Files/Tesseract-OCR/tesseract.exe")


class Settings(BaseSettings):
    app_name: str = "Multimodal RAG API"
    api_prefix: str = "/api"

    data_root: Path = PROJECT_ROOT / "data"
    uploads_root: Path = data_root / "uploads"
    records_root: Path = data_root / "videos"
    frames_root: Path = data_root / "frames"
    huggingface_cache_root: Path = PROJECT_ROOT.parent / ".hf-cache"
    whisper_cache_root: Path = PROJECT_ROOT.parent / ".whisper-cache"
    tesseract_cmd: Path | None = DEFAULT_TESSERACT_PATH if DEFAULT_TESSERACT_PATH.exists() else None

    whisper_model_size: str = "small"
    whisper_device: str = "cpu"
    whisper_compute_type: str = "int8"
    sentence_transformer_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    frame_sampling_seconds: int = 15
    max_ocr_frames: int = 12
    chunk_max_chars: int = 320
    chunk_max_span_seconds: int = 45
    hashed_embedding_dimensions: int = 512
    retrieval_top_k: int = 5

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str | None = None
    local_qa_model: str | None = None
    local_qa_max_new_tokens: int = 80
    max_upload_mb: int = 500

    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ]
    )

    model_config = SettingsConfigDict(
        env_prefix="MMRAG_",
        env_file=str(PROJECT_ROOT / ".env"),
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.uploads_root.mkdir(parents=True, exist_ok=True)
    settings.records_root.mkdir(parents=True, exist_ok=True)
    settings.frames_root.mkdir(parents=True, exist_ok=True)
    settings.huggingface_cache_root.mkdir(parents=True, exist_ok=True)
    settings.whisper_cache_root.mkdir(parents=True, exist_ok=True)
    return settings

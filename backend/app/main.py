from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.routes.api import router as api_router
from app.services.storage import VideoRepository


@asynccontextmanager
async def lifespan(app: FastAPI):
    """On startup, re-queue any video that was left in 'processing' state
    from a previous server run (crash / forced restart)."""
    settings = get_settings()
    repository = VideoRepository(settings)
    recovered = 0
    for record in repository.list_records():
        if record.status == "processing":
            record.status = "queued"
            record.processing_notes = [
                "Server restarted while this video was being processed.",
                "Re-queued — upload the video again or wait for automatic re-processing.",
            ]
            repository.save_record(record)
            recovered += 1
    if recovered:
        print(f"[startup] Re-queued {recovered} video(s) that were stuck in 'processing' state.")
    yield


settings = get_settings()
app = FastAPI(title=settings.app_name, lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router, prefix=settings.api_prefix)

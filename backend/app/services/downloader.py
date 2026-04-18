"""
Video downloader — supports YouTube, direct video URLs, and any yt-dlp–compatible site.
"""
from __future__ import annotations

import re
import shutil
import urllib.request
from pathlib import Path


_DIRECT_VIDEO_EXTENSIONS = {
    ".mp4", ".webm", ".mkv", ".avi", ".mov", ".ogv", ".m4v",
    ".flv", ".mpeg", ".mpg", ".ts", ".mp3", ".m4a", ".ogg", ".wav",
}

_YTDLP_SITES = re.compile(
    r"(youtu\.be|youtube\.com|vimeo\.com|dailymotion\.com|twitter\.com|"
    r"x\.com|twitch\.tv|tiktok\.com|reddit\.com|instagram\.com|"
    r"facebook\.com|soundcloud\.com|bilibili\.com)",
    re.IGNORECASE,
)


def is_ytdlp_url(url: str) -> bool:
    return bool(_YTDLP_SITES.search(url))


def _ytdlp_available() -> bool:
    try:
        import yt_dlp  # noqa: F401
        return True
    except ImportError:
        return False


def download_video(
    url: str,
    output_dir: Path,
    preferred_title: str | None = None,
    progress_hook: "callable | None" = None,
) -> tuple[Path, str]:
    """
    Download a video from *url* into *output_dir*.
    Returns (local_file_path, resolved_title).
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    if _ytdlp_available() and (is_ytdlp_url(url) or not _looks_like_direct_file(url)):
        return _download_ytdlp(url, output_dir, preferred_title, progress_hook)
    return _download_direct(url, output_dir, preferred_title)


def _looks_like_direct_file(url: str) -> bool:
    path = url.split("?")[0].rstrip("/")
    return Path(path).suffix.lower() in _DIRECT_VIDEO_EXTENSIONS


# ─── yt-dlp download ────────────────────────────────────────────────────────

def _download_ytdlp(
    url: str,
    output_dir: Path,
    preferred_title: str | None,
    progress_hook: "callable | None",
) -> tuple[Path, str]:
    import yt_dlp  # type: ignore[import]

    # 1. Extract metadata without downloading
    with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True}) as ydl:
        try:
            info = ydl.extract_info(url, download=False)
            title = preferred_title or info.get("title") or "Untitled Video"
        except Exception:
            title = preferred_title or "Untitled Video"
            info = None

    # 2. Download
    outtmpl = str(output_dir / "source.%(ext)s")
    hooks = [progress_hook] if progress_hook else []

    ydl_opts = {
        "outtmpl": outtmpl,
        # Only request pre-muxed single-file formats (no ffmpeg needed).
        # YouTube serves these as webm or mp4 up to ~1080p.
        # Priority: best mp4 ≤1080p, then best webm ≤1080p, then any single file.
        "format": (
            "best[ext=mp4][height<=1080]"
            "/best[ext=webm][height<=1080]"
            "/best[ext=mp4]"
            "/best[ext=webm]"
            "/best"
        ),
        "quiet": True,
        "no_warnings": True,
        "progress_hooks": hooks,
        "retries": 3,
        # Never merge streams — abort instead of failing silently
        "postprocessors": [],
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])

    # 3. Find the downloaded file
    for ext in [".mp4", ".webm", ".mkv", ".m4v", ".avi", ".mov", ".ogv", ""]:
        candidate = output_dir / f"source{ext}"
        if candidate.exists() and candidate.stat().st_size > 0:
            return candidate, title

    # Glob fallback
    candidates = sorted(
        (f for f in output_dir.iterdir() if f.name.startswith("source")),
        key=lambda f: -f.stat().st_size,
    )
    if candidates:
        return candidates[0], title

    raise RuntimeError("yt-dlp download completed but no output file was found.")


# ─── Direct URL download ─────────────────────────────────────────────────────

def _download_direct(
    url: str,
    output_dir: Path,
    preferred_title: str | None,
) -> tuple[Path, str]:
    """Stream a direct video URL to disk."""
    raw_path = url.split("?")[0].rstrip("/")
    ext = Path(raw_path).suffix.lower()
    if ext not in _DIRECT_VIDEO_EXTENSIONS:
        ext = ".mp4"

    output_path = output_dir / f"source{ext}"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
        ),
    }

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=300) as response:
        with open(output_path, "wb") as fh:
            shutil.copyfileobj(response, fh)

    title = preferred_title or Path(raw_path).stem.replace("-", " ").replace("_", " ").title()
    return output_path, title

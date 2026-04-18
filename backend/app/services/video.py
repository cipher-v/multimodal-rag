import re
import subprocess
from pathlib import Path

import numpy as np

from app.models import TranscriptSegment

OCR_TOKEN_RE = re.compile(r"[^A-Za-z0-9.,:%()/'&+\-]+")


def format_timestamp(seconds: float) -> str:
    whole_seconds = max(int(seconds), 0)
    hours, remainder = divmod(whole_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def probe_duration(video_path: Path) -> float:
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
        return max(float(result.stdout.strip()), 0.0)
    except Exception:
        pass

    try:
        import cv2

        capture = cv2.VideoCapture(str(video_path))
        fps = capture.get(cv2.CAP_PROP_FPS) or 0.0
        frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
        capture.release()
        if fps > 0:
            return frame_count / fps
    except Exception:
        pass

    return 0.0


def extract_frame_segments(
    video_path: Path,
    output_dir: Path,
    sample_every_seconds: int,
    max_frames: int,
    tesseract_cmd: Path | None = None,
) -> list[TranscriptSegment]:
    try:
        import cv2
    except Exception:
        return []

    try:
        import pytesseract
    except Exception:
        return []

    if tesseract_cmd and tesseract_cmd.exists():
        pytesseract.pytesseract.tesseract_cmd = str(tesseract_cmd)

    capture = cv2.VideoCapture(str(video_path))
    fps = capture.get(cv2.CAP_PROP_FPS) or 0.0
    frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
    duration = (frame_count / fps) if fps else 0.0

    if duration <= 0:
        capture.release()
        return []

    timestamps = np.arange(0, duration, sample_every_seconds, dtype=float)[:max_frames]
    output_dir.mkdir(parents=True, exist_ok=True)

    segments: list[TranscriptSegment] = []
    previous_tokens: set[str] = set()
    for index, timestamp in enumerate(timestamps):
        capture.set(cv2.CAP_PROP_POS_MSEC, float(timestamp) * 1000)
        ok, frame = capture.read()
        if not ok:
            continue

        frame_path = output_dir / f"frame-{index:03d}.jpg"
        cv2.imwrite(str(frame_path), frame)
        cleaned, confidence = _extract_ocr_text(frame, cv2, pytesseract)
        if not cleaned:
            continue

        current_tokens = set(word.lower() for word in cleaned.split())
        if previous_tokens and _token_overlap_ratio(previous_tokens, current_tokens) >= 0.8:
            continue
        previous_tokens = current_tokens

        segments.append(
            TranscriptSegment(
                start_seconds=float(timestamp),
                end_seconds=float(timestamp) + sample_every_seconds,
                text=cleaned,
                source="ocr",
                frame_path=str(frame_path),
            )
        )

    capture.release()
    return segments


def _extract_ocr_text(frame, cv2, pytesseract) -> tuple[str, float]:
    grayscale = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    enlarged = cv2.resize(grayscale, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
    thresholded = cv2.threshold(enlarged, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

    data = pytesseract.image_to_data(
        thresholded,
        config="--oem 3 --psm 6",
        output_type=pytesseract.Output.DICT,
    )

    words: list[str] = []
    confidences: list[float] = []
    for raw_text, raw_confidence in zip(data["text"], data["conf"], strict=False):
        text = _clean_ocr_token(raw_text)
        confidence = _parse_confidence(raw_confidence)
        if not text or confidence < 45:
            continue
        words.append(text)
        confidences.append(confidence)

    cleaned = " ".join(words).strip()
    if not cleaned or len(words) < 3:
        return "", 0.0

    alpha_chars = sum(char.isalpha() for char in cleaned)
    alpha_ratio = alpha_chars / max(len(cleaned), 1)
    avg_confidence = sum(confidences) / len(confidences)
    if len(cleaned) < 12 or alpha_ratio < 0.4 or avg_confidence < 55:
        return "", avg_confidence

    return cleaned, avg_confidence


def _clean_ocr_token(value: str) -> str:
    cleaned = OCR_TOKEN_RE.sub(" ", value)
    return " ".join(cleaned.split())


def _parse_confidence(value: str) -> float:
    try:
        return float(value)
    except ValueError:
        return -1.0


def _token_overlap_ratio(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    overlap = len(left & right)
    return overlap / max(min(len(left), len(right)), 1)

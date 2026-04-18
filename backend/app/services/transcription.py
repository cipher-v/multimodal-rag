import re
from pathlib import Path

from app.models import TranscriptSegment


TIMECODE_RE = re.compile(
    r"(?P<start>\d{2}:\d{2}:\d{2}(?:[,.]\d{1,3})?)\s*-->\s*(?P<end>\d{2}:\d{2}:\d{2}(?:[,.]\d{1,3})?)"
)


def parse_timecode(value: str) -> float:
    clean = value.replace(",", ".")
    hours, minutes, seconds = clean.split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


class TranscriptionService:
    def __init__(
        self,
        whisper_model_size: str,
        whisper_cache_root: Path,
        whisper_device: str,
        whisper_compute_type: str,
    ) -> None:
        self.whisper_model_size = whisper_model_size
        self.whisper_cache_root = whisper_cache_root
        self.whisper_device = whisper_device
        self.whisper_compute_type = whisper_compute_type

    def transcribe(self, video_path: Path, duration_seconds: float = 0.0) -> list[TranscriptSegment]:
        segments = self._load_sidecar_transcript(video_path, duration_seconds)
        if segments:
            return segments

        try:
            from faster_whisper import WhisperModel
        except Exception as exc:
            raise RuntimeError(
                "No transcription backend available. Install faster-whisper or add a sidecar .srt/.vtt/.txt transcript."
            ) from exc

        model = WhisperModel(
            self.whisper_model_size,
            device=self.whisper_device,
            compute_type=self.whisper_compute_type,
            download_root=str(self.whisper_cache_root),
        )
        raw_segments, _info = model.transcribe(
            str(video_path),
            beam_size=1,
            vad_filter=True,
            word_timestamps=False,
        )
        cleaned_segments: list[TranscriptSegment] = []
        for segment in raw_segments:
            text = (segment.text or "").strip()
            if len(text) < 2:
                continue
            cleaned_segments.append(
                TranscriptSegment(
                    start_seconds=float(segment.start),
                    end_seconds=float(segment.end),
                    text=text,
                    source="transcript",
                )
            )
        return cleaned_segments

    def _load_sidecar_transcript(
        self,
        video_path: Path,
        duration_seconds: float,
    ) -> list[TranscriptSegment]:
        for suffix in (".srt", ".vtt", ".txt"):
            sidecar = video_path.with_suffix(suffix)
            if not sidecar.exists():
                continue
            if suffix == ".txt":
                return self._parse_plaintext(sidecar.read_text(encoding="utf-8"), duration_seconds)
            return self._parse_caption_file(sidecar.read_text(encoding="utf-8"))
        return []

    def _parse_caption_file(self, contents: str) -> list[TranscriptSegment]:
        segments: list[TranscriptSegment] = []
        blocks = re.split(r"\n\s*\n", contents.replace("\r\n", "\n"))
        for block in blocks:
            lines = [line.strip() for line in block.splitlines() if line.strip()]
            if not lines:
                continue
            time_line = next((line for line in lines if "-->" in line), None)
            if not time_line:
                continue
            match = TIMECODE_RE.search(time_line)
            if not match:
                continue
            text_lines = [line for line in lines if line != time_line and not line.isdigit()]
            text = " ".join(text_lines).strip()
            if not text:
                continue
            segments.append(
                TranscriptSegment(
                    start_seconds=parse_timecode(match.group("start")),
                    end_seconds=parse_timecode(match.group("end")),
                    text=text,
                    source="transcript",
                )
            )
        return segments

    def _parse_plaintext(self, contents: str, duration_seconds: float) -> list[TranscriptSegment]:
        paragraphs = [
            " ".join(chunk.split())
            for chunk in re.split(r"\n\s*\n", contents)
            if chunk.strip()
        ]
        if not paragraphs:
            return []

        duration = duration_seconds or max(len(paragraphs) * 30, 30)
        step = max(duration / len(paragraphs), 1.0)

        segments: list[TranscriptSegment] = []
        for index, paragraph in enumerate(paragraphs):
            start = index * step
            end = min(start + step, duration)
            segments.append(
                TranscriptSegment(
                    start_seconds=float(start),
                    end_seconds=float(end),
                    text=paragraph,
                    source="transcript",
                )
            )
        return segments

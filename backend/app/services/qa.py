import json
import os
import re
from pathlib import Path
from typing import Any
from urllib import error, request

from app.models import Citation, QuestionResponse
from app.services.retrieval import is_summarization_query
from app.services.video import format_timestamp


QUESTION_TOKEN_RE = re.compile(r"[a-z0-9']+")
ANSWER_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does",
    "for", "from", "had", "has", "have", "how", "i", "in", "into", "is",
    "it", "its", "of", "on", "or", "part", "show", "tell", "that", "the",
    "their", "them", "they", "this", "those", "to", "us", "video", "was",
    "were", "what", "when", "where", "which", "who", "why", "with",
}
VISUAL_QUERY_KEYWORDS = {
    "slide", "screen", "chart", "diagram", "text", "title", "image",
    "show", "shown", "appear", "appears", "display", "displayed", "visual", "frame",
}
INSUFFICIENT_ANSWER = "I couldn't find a reliable answer in the indexed video."

# Minimum sentence length worth including in an extractive answer
_MIN_SENTENCE_CHARS = 28


class AnswerService:
    def __init__(
        self,
        ollama_base_url: str,
        ollama_model: str | None,
        local_model_name: str | None,
        cache_root: Path,
        local_model_max_new_tokens: int = 80,
    ) -> None:
        self.ollama_base_url = ollama_base_url.rstrip("/")
        self.ollama_model = ollama_model
        self.local_model_name = local_model_name
        self.cache_root = cache_root
        self.local_model_max_new_tokens = local_model_max_new_tokens
        self._local_tokenizer: Any | None = None
        self._local_model: Any | None = None
        self._local_model_error: str | None = None

    # ------------------------------------------------------------------ #
    # Public entry point                                                   #
    # ------------------------------------------------------------------ #

    def answer(self, question: str, citations: list[Citation], history: list[dict] | None = None) -> QuestionResponse:
        if not citations:
            return QuestionResponse(
                answer=INSUFFICIENT_ANSWER,
                explanation="No relevant transcript or on-screen text matched the question yet.",
                citations=[],
                mode="extractive",
            )

        is_summary = is_summarization_query(question)

        if is_summary:
            # Summary path: citations are already time-distributed; keep them as-is
            display_citations = citations
            explanation = self._build_summary_explanation(display_citations)
        else:
            curated = self._curate_citations_for_answer(question, citations)
            display_citations = self._merge_neighboring_citations(curated)
            explanation = self._build_explanation(question, display_citations)

        # --- LLM backends (preferred when available) ---
        if self.ollama_model:
            if is_summary:
                answer_text = self._answer_with_ollama_summary(question, display_citations)
            else:
                answer_text = self._answer_with_ollama(question, display_citations, history)
            if answer_text:
                return QuestionResponse(
                    answer=self._strip_trailing_timestamp(answer_text),
                    explanation=explanation,
                    citations=display_citations,
                    mode="ollama",
                )

        if self.local_model_name:
            answer_text = self._answer_with_local_model(question, display_citations)
            if answer_text:
                return QuestionResponse(
                    answer=self._strip_trailing_timestamp(answer_text),
                    explanation=explanation,
                    citations=display_citations,
                    mode="local_model",
                )

        # --- Extractive fallback ---
        if is_summary:
            extractive_answer = self._answer_summarization(display_citations)
        else:
            extractive_answer, explanation = self._synthesize_grounded_response(question, display_citations)

        return QuestionResponse(
            answer=self._strip_trailing_timestamp(extractive_answer),
            explanation=explanation,
            citations=display_citations,
            mode="extractive",
        )

    # ================================================================== #
    # SUMMARIZATION PATH                                                   #
    # ================================================================== #

    def _answer_summarization(self, citations: list[Citation]) -> str:
        """
        Build a multi-sentence, comprehensive summary from time-distributed citations.
        Aims for 5-8 distinct, non-redundant sentences covering the whole video.
        """
        sorted_cits = sorted(
            [c for c in citations if c.source in {"transcript", "caption"}],
            key=lambda c: c.start_seconds,
        )
        if not sorted_cits:
            sorted_cits = sorted(citations, key=lambda c: c.start_seconds)

        sentences: list[str] = []
        seen_tokens: set[str] = set()

        for citation in sorted_cits:
            text = self._clean_display_text(citation)
            if not text:
                continue

            # Split into sentences; keep longer, more information-dense ones
            raw = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) >= _MIN_SENTENCE_CHARS]
            if not raw:
                # Whole chunk is a single fragment — include it directly if long enough
                if len(text) >= _MIN_SENTENCE_CHARS:
                    raw = [text]
                else:
                    continue

            for sentence in raw:
                if self._is_low_value_sentence(sentence):
                    continue

                normalized = self._normalize_speech_text(sentence)
                if len(normalized) < _MIN_SENTENCE_CHARS:
                    continue

                sentence_tokens = set(self._content_keywords(normalized))
                if not sentence_tokens:
                    continue

                # Skip if too redundant with already-selected content
                if seen_tokens:
                    overlap_ratio = len(sentence_tokens & seen_tokens) / len(sentence_tokens)
                    if overlap_ratio > 0.55:
                        continue

                seen_tokens |= sentence_tokens
                sentences.append(normalized)

                if len(sentences) >= 8:
                    break

            if len(sentences) >= 8:
                break

        if not sentences:
            all_text = " ".join(
                self._clean_display_text(c) for c in sorted_cits[:6] if self._clean_display_text(c)
            )
            return all_text[:900] if all_text else INSUFFICIENT_ANSWER

        return self._format_sentence_list(sentences)

    def _build_summary_explanation(self, citations: list[Citation]) -> str | None:
        transcript_count = sum(1 for c in citations if c.source in {"transcript", "caption"})
        ocr_count = sum(1 for c in citations if c.source == "ocr")
        if not citations:
            return None

        parts: list[str] = []
        if transcript_count:
            parts.append(f"{transcript_count} transcript passage{'s' if transcript_count != 1 else ''}")
        if ocr_count:
            parts.append(f"{ocr_count} on-screen text frame{'s' if ocr_count != 1 else ''}")

        t_start = min(c.start_seconds for c in citations)
        t_end = max(c.end_seconds for c in citations)
        span = f"{format_timestamp(t_start)}–{format_timestamp(t_end)}"
        sources = " and ".join(parts) if parts else "multiple sources"
        return f"Synthesized from {sources} spanning {span} of the video."

    def _answer_with_ollama_summary(self, question: str, citations: list[Citation]) -> str | None:
        payload = {
            "model": self.ollama_model,
            "stream": False,
            "prompt": self._build_summary_prompt(question, citations),
        }
        req = request.Request(
            url=f"{self.ollama_base_url}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=60) as response:
                data = json.loads(response.read().decode("utf-8"))
            return (data.get("response") or "").strip() or None
        except (error.URLError, TimeoutError, json.JSONDecodeError):
            return None

    def _build_summary_prompt(self, question: str, citations: list[Citation]) -> str:
        sorted_cits = sorted(
            [c for c in citations if c.source in {"transcript", "caption"}],
            key=lambda c: c.start_seconds,
        )
        context = "\n\n".join(
            f"[{format_timestamp(c.start_seconds)}–{format_timestamp(c.end_seconds)}]: "
            f"{self._clean_display_text(c)}"
            for c in sorted_cits
        )
        return (
            "You are given transcript excerpts from a video. Write a comprehensive summary.\n"
            "Rules:\n"
            "- Write 5–8 complete, informative sentences.\n"
            "- Cover the main topics in roughly chronological order.\n"
            "- Be specific — mention actual subjects, names, concepts, and findings discussed.\n"
            "- Vary sentence structure. Avoid starting every sentence with 'The video'.\n"
            "- Only use information from the transcript excerpts. Do not invent facts.\n\n"
            f"Question: {question}\n\n"
            f"Transcript excerpts:\n{context}\n\n"
            "Summary:"
        )

    # ================================================================== #
    # STANDARD Q&A PATH                                                    #
    # ================================================================== #

    # --- Streaming Ollama (async, token by token) ---

    async def stream_ollama_answer(
        self,
        question: str,
        citations: list[Citation],
        history: list[dict] | None = None,
        is_summary: bool = False,
    ):
        """Async generator that yields tokens from Ollama's streaming API."""
        import asyncio

        if not self.ollama_model:
            return

        prompt = (
            self._build_summary_prompt(question, citations)
            if is_summary
            else self._build_prompt(question, citations, history)
        )
        payload = {"model": self.ollama_model, "stream": True, "prompt": prompt}

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[str | None] = asyncio.Queue(maxsize=500)

        def _fetch() -> None:
            req = request.Request(
                url=f"{self.ollama_base_url}/api/generate",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with request.urlopen(req, timeout=600) as resp:
                    for raw in resp:
                        raw = raw.strip()
                        if not raw:
                            continue
                        try:
                            event = json.loads(raw)
                            if event.get("done"):
                                break
                            token = event.get("response", "")
                            if token:
                                loop.call_soon_threadsafe(queue.put_nowait, token)
                        except Exception:
                            pass
            except Exception:
                pass
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        loop.run_in_executor(None, _fetch)
        while True:
            token = await queue.get()
            if token is None:
                break
            yield token

    def _answer_with_ollama(self, question: str, citations: list[Citation], history: list[dict] | None = None) -> str | None:
        payload = {
            "model": self.ollama_model,
            "stream": False,
            "prompt": self._build_prompt(question, citations),
        }
        req = request.Request(
            url=f"{self.ollama_base_url}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=30) as response:
                data = json.loads(response.read().decode("utf-8"))
            return (data.get("response") or "").strip() or None
        except (error.URLError, TimeoutError, json.JSONDecodeError):
            return None

    def _build_prompt(self, question: str, citations: list[Citation], history: list[dict] | None = None) -> str:
        context = "\n\n".join(
            f"[{format_timestamp(c.start_seconds)}–{format_timestamp(c.end_seconds)}] "
            f"({c.source}): {self._clean_display_text(c)}"
            for c in self._context_citations(citations)
        )
        history_text = ""
        if history:
            history_text = "Previous Q&A for context:\n" + "\n\n".join(
                f"Q: {t['question']}\nA: {t['answer']}" for t in history[-2:]
            ) + "\n\n"
        return (
            "You are a video assistant. Answer the question using ONLY the evidence below.\n"
            f"{history_text}"
            "Rules:\n"
            "- Write 2–4 complete, informative sentences.\n"
            "- Reference the timestamps that support your answer, e.g. (02:14).\n"
            f'- If the evidence does not answer the question, reply exactly: "{INSUFFICIENT_ANSWER}"\n'
            "- Do not invent facts. Do not repeat the question verbatim.\n\n"
            f"Question: {question}\n\n"
            f"Evidence:\n{context}\n\n"
            "Answer:"
        )

    def _answer_with_local_model(self, question: str, citations: list[Citation]) -> str | None:
        bundle = self._load_local_model()
        if bundle is None:
            return None

        tokenizer, model = bundle
        prompt = self._build_grounded_prompt(question, citations)

        try:
            import torch

            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=768)
            with torch.inference_mode():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=self.local_model_max_new_tokens,
                    do_sample=False,
                    num_beams=4,
                    no_repeat_ngram_size=3,
                    repetition_penalty=1.08,
                    early_stopping=True,
                )
            decoded = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
        except Exception:
            return None

        cleaned = self._clean_generated_answer(decoded)
        if not cleaned:
            return None
        if self._looks_like_question_echo(cleaned, question):
            return None
        if self._generated_answer_lacks_grounding(cleaned, citations):
            return None
        return self._attach_primary_timestamp(cleaned, citations)

    def _load_local_model(self) -> tuple[Any, Any] | None:
        if self._local_tokenizer is not None and self._local_model is not None:
            return self._local_tokenizer, self._local_model
        if self._local_model_error is not None or not self.local_model_name:
            return None

        try:
            os.environ.setdefault("USE_TF", "0")
            os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
            os.environ.setdefault("HF_HOME", str(self.cache_root))
            os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(self.cache_root))

            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                self.local_model_name, cache_dir=str(self.cache_root), local_files_only=True,
            )
            model = AutoModelForSeq2SeqLM.from_pretrained(
                self.local_model_name, cache_dir=str(self.cache_root), local_files_only=True,
            )
            model.eval()
            self._local_tokenizer = tokenizer
            self._local_model = model
            return tokenizer, model
        except Exception as exc:
            self._local_model_error = str(exc)
            return None

    def _build_grounded_prompt(self, question: str, citations: list[Citation]) -> str:
        evidence = "\n".join(
            f"{i}. [{format_timestamp(c.start_seconds)}–{format_timestamp(c.end_seconds)}] "
            f"{c.source}: {self._clean_display_text(c)}"
            for i, c in enumerate(self._context_citations(citations), start=1)
        )
        return (
            "Answer the video question using only the evidence.\n"
            "Give one short factual sentence.\n"
            "Ignore jokes, filler, and meta commentary from the speaker.\n"
            "If the evidence is uncertain, mention the uncertainty briefly.\n"
            f'If the evidence is not enough, reply exactly: {INSUFFICIENT_ANSWER}\n\n'
            f"Question: {question}\n\nEvidence:\n{evidence}\n\nAnswer:"
        )

    # ------------------------------------------------------------------ #
    # Extractive synthesis for standard questions                          #
    # ------------------------------------------------------------------ #

    def _synthesize_grounded_response(
        self,
        question: str,
        citations: list[Citation],
    ) -> tuple[str, str | None]:
        extractive_answer = self._answer_extractive(question, citations)
        explanation = self._build_explanation(question, citations)
        return extractive_answer, explanation

    def _answer_extractive(self, question: str, citations: list[Citation]) -> str:
        passage_candidates = self._rank_passage_candidates(question, citations)

        if not passage_candidates:
            primary = citations[0]
            return self._clean_display_text(primary)

        rewritten = self._rewrite_extractive_answer(question, passage_candidates)
        if rewritten:
            # Try to enrich with a second complementary passage
            if len(passage_candidates) > 1 and self._should_include_second_candidate(
                passage_candidates[0], passage_candidates[1]
            ):
                second = self._clean_answer_fallback(str(passage_candidates[1]["passage"]).strip())
                if second and second.lower() not in rewritten.lower():
                    return f"{rewritten} {second}"
            return rewritten

        # Fallback: raw passage text
        best_lines = [self._clean_answer_fallback(str(passage_candidates[0]["passage"]).strip())]
        if len(passage_candidates) > 1 and self._should_include_second_candidate(
            passage_candidates[0], passage_candidates[1]
        ):
            second = self._clean_answer_fallback(str(passage_candidates[1]["passage"]).strip())
            if second and second not in best_lines:
                best_lines.append(second)

        return " ".join(best_lines)

    def _rank_passage_candidates(
        self,
        question: str,
        citations: list[Citation],
    ) -> list[dict[str, str | float | Citation]]:
        visual_query = self._is_visual_query(question)
        answer_citations = self._preferred_answer_citations(citations, visual_query)
        content_keywords = self._content_keywords(question)
        key_phrases = self._key_phrases(question, content_keywords)
        passage_candidates = []

        for citation in answer_citations[:6]:
            candidate = self._best_passage_candidate(citation, content_keywords, key_phrases)
            if candidate is not None:
                passage_candidates.append(candidate)

        return sorted(passage_candidates, key=lambda c: float(c["score"]), reverse=True)

    def _passage_score(
        self,
        passage: str,
        content_keywords: list[str],
        key_phrases: list[str],
    ) -> float:
        tokens = self._content_keywords(passage)
        unique_overlap = len(set(tokens) & set(content_keywords))
        token_overlap = sum(1 for t in tokens if t in content_keywords)
        phrase_bonus = sum(1.6 for phrase in key_phrases if phrase in passage.lower())
        weird_chars = sum(
            1 for char in passage
            if not (char.isalnum() or char.isspace() or char in ".,:%()/-'&")
        )
        penalty = weird_chars / max(len(passage), 1)
        length_penalty = max(len(passage) - 220, 0) / 600
        return (unique_overlap * 2.4) + (token_overlap * 0.35) + phrase_bonus - penalty - length_penalty

    def _curate_citations_for_answer(self, question: str, citations: list[Citation]) -> list[Citation]:
        if self._is_visual_query(question):
            return citations
        transcript = [c for c in citations if c.source in {"transcript", "caption"}]
        ocr = [c for c in citations if c.source == "ocr"]
        return [*transcript, *ocr] if transcript else citations

    def _preferred_answer_citations(self, citations: list[Citation], visual_query: bool) -> list[Citation]:
        if visual_query:
            return citations
        transcript = [c for c in citations if c.source in {"transcript", "caption"}]
        if transcript:
            return [*transcript, *[c for c in citations if c.source == "ocr"]]
        return citations

    def _best_passage_candidate(
        self,
        citation: Citation,
        content_keywords: list[str],
        key_phrases: list[str],
    ) -> dict[str, str | float | Citation] | None:
        cleaned_text = self._clean_display_text(citation)
        if not cleaned_text:
            return None

        if citation.source == "ocr":
            score = self._passage_score(cleaned_text, content_keywords, key_phrases) + (citation.score * 0.2)
            return {"citation": citation, "passage": cleaned_text, "score": score}

        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned_text) if s.strip()]
        if not sentences:
            return None

        candidates: list[dict[str, str | float | Citation]] = []
        for idx, sentence in enumerate(sentences):
            single_score = self._passage_score(sentence, content_keywords, key_phrases) + (citation.score * 0.2)
            candidates.append({"citation": citation, "passage": sentence, "score": single_score})

            if idx + 1 < len(sentences):
                paired = f"{sentence} {sentences[idx + 1]}".strip()
                paired_score = self._passage_score(paired, content_keywords, key_phrases) + (citation.score * 0.2)
                candidates.append({"citation": citation, "passage": paired, "score": paired_score})

        return max(candidates, key=lambda c: float(c["score"]), default=None)

    def _rewrite_extractive_answer(
        self,
        question: str,
        candidates: list[dict[str, str | float | Citation]],
    ) -> str | None:
        if not candidates:
            return None
        return self._rewrite_passage_for_question(
            question=question,
            passage=str(candidates[0]["passage"]).strip(),
        )

    def _rewrite_passage_for_question(self, question: str, passage: str) -> str | None:
        if not passage:
            return None

        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", passage) if s.strip()]
        while len(sentences) > 1 and self._is_low_value_sentence(sentences[0]):
            sentences.pop(0)
        if not sentences:
            return None

        rewritten = sentences[0]
        if len(rewritten) < 36 and len(sentences) > 1:
            rewritten = f"{rewritten} {sentences[1]}".strip()
        rewritten = self._normalize_speech_text(rewritten)
        focus = self._extract_question_focus(question)

        if focus:
            if re.match(r"^(they|these|those)\s+(are|'re)\b", rewritten, flags=re.IGNORECASE):
                rewritten = re.sub(r"^(they|these|those)\s+(are|'re)\b", f"{focus} are", rewritten, count=1, flags=re.IGNORECASE)
            elif re.match(r"^(it|this|that)\s+(is|'s)\b", rewritten, flags=re.IGNORECASE):
                rewritten = re.sub(r"^(it|this|that)\s+(is|'s)\b", f"{focus} is", rewritten, count=1, flags=re.IGNORECASE)

        if focus:
            lwr = rewritten.lower()
            flwr = focus.lower()
            if lwr.startswith(f"{flwr} are "):
                descriptor = self._normalize_speech_text(rewritten[len(focus) + 5:].strip()).strip(" .")
                rewritten = f"The video describes {focus} as {descriptor}"
            elif lwr.startswith(f"{flwr} is "):
                descriptor = self._normalize_speech_text(rewritten[len(focus) + 4:].strip()).strip(" .")
                rewritten = f"The video describes {focus} as {descriptor}"

        if question.lower().startswith("what does") and not rewritten.lower().startswith("the video says"):
            lowered = rewritten[0].lower() + rewritten[1:] if len(rewritten) > 1 else rewritten.lower()
            rewritten = f"The video says {lowered}"

        rewritten = rewritten.strip(" .")
        if not rewritten:
            return None
        finalized = f"{rewritten[0].upper()}{rewritten[1:]}" if len(rewritten) > 1 else rewritten.upper()
        if finalized[-1] not in ".!?":
            finalized = f"{finalized}."
        return finalized

    # ------------------------------------------------------------------ #
    # Explanation builder (standard Q&A)                                  #
    # ------------------------------------------------------------------ #

    def _build_explanation(self, question: str, citations: list[Citation]) -> str | None:
        ranked = self._rank_passage_candidates(question, citations)
        if not ranked:
            return None

        parts: list[str] = []
        seen_windows: list[tuple[float, float]] = []

        for candidate in ranked[:3]:
            citation = candidate["citation"]
            assert isinstance(citation, Citation)

            duplicate = False
            for ws, we in seen_windows:
                overlap = max(0.0, min(citation.end_seconds, we) - max(citation.start_seconds, ws))
                span = max(citation.end_seconds - citation.start_seconds, 1.0)
                if overlap / span >= 0.6:
                    duplicate = True
                    break
            if duplicate:
                continue
            seen_windows.append((citation.start_seconds, citation.end_seconds))

            detail = self._explanation_detail(question, candidate)
            if detail:
                parts.append(
                    f"At {format_timestamp(citation.start_seconds)}–"
                    f"{format_timestamp(citation.end_seconds)}, {detail}"
                )
            if len(parts) >= 2:
                break

        return " ".join(parts) if parts else None

    def _explanation_detail(
        self,
        question: str,
        candidate: dict[str, str | float | Citation],
    ) -> str | None:
        citation = candidate["citation"]
        assert isinstance(citation, Citation)

        if citation.source == "ocr":
            text = self._clean_display_text(citation)
            return f'the on-screen text reads "{text}."' if text else None

        passage = str(candidate["passage"]).strip()
        if not passage:
            return None

        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", passage) if s.strip()]
        while len(sentences) > 1 and self._is_low_value_sentence(sentences[0]):
            sentences.pop(0)
        if not sentences:
            return None

        selected = sentences[0]
        if len(selected) < 48 and len(sentences) > 1:
            selected = f"{selected} {sentences[1]}".strip()

        passage = self._normalize_speech_text(selected)
        focus = self._extract_question_focus(question)
        if focus:
            if re.match(r"^(they|these|those)\s+(are|'re)\b", passage, flags=re.IGNORECASE):
                passage = re.sub(r"^(they|these|those)\s+(are|'re)\b", f"{focus} are", passage, count=1, flags=re.IGNORECASE)
            elif re.match(r"^(it|this|that)\s+(is|'s)\b", passage, flags=re.IGNORECASE):
                passage = re.sub(r"^(it|this|that)\s+(is|'s)\b", f"{focus} is", passage, count=1, flags=re.IGNORECASE)

        passage = passage.strip(" .")
        if not passage:
            return None
        detail = passage[0].lower() + passage[1:] if len(passage) > 1 else passage.lower()
        return f"{detail}." if detail[-1] not in ".!?" else detail

    # ------------------------------------------------------------------ #
    # Citation helpers                                                     #
    # ------------------------------------------------------------------ #

    def _merge_neighboring_citations(
        self,
        citations: list[Citation],
        max_gap_seconds: float = 4.0,
        max_merged_chars: int = 260,
    ) -> list[Citation]:
        if not citations:
            return []

        transcript_like = [c.model_copy() for c in citations if c.source in {"transcript", "caption"}]
        others = [c.model_copy() for c in citations if c.source not in {"transcript", "caption"}]

        transcript_like.sort(key=lambda c: (c.start_seconds, c.end_seconds))
        merged: list[Citation] = []

        for citation in transcript_like:
            if not merged:
                merged.append(citation)
                continue
            prev = merged[-1]
            if (
                citation.source == prev.source
                and (citation.start_seconds - prev.end_seconds) <= max_gap_seconds
                and len(prev.text) + len(citation.text) <= max_merged_chars
            ):
                merged[-1] = prev.model_copy(update={
                    "end_seconds": max(prev.end_seconds, citation.end_seconds),
                    "score": max(prev.score, citation.score),
                    "text": self._merge_citation_text(prev.text, citation.text),
                    "frame_path": prev.frame_path or citation.frame_path,
                })
            else:
                merged.append(citation)

        combined = [*merged, *others]
        return sorted(combined, key=lambda c: c.score, reverse=True)

    def _merge_citation_text(self, first: str, second: str) -> str:
        a, b = first.strip(), second.strip()
        if not a: return b
        if not b: return a
        if b in a: return a
        if a in b: return b
        return f"{a} {b}".strip()

    def _context_citations(self, citations: list[Citation]) -> list[Citation]:
        sel = [c for c in citations[:5] if len(self._clean_display_text(c)) >= 12]
        return sel or citations[:4]

    # ------------------------------------------------------------------ #
    # Text utilities                                                       #
    # ------------------------------------------------------------------ #

    def _clean_display_text(self, citation: Citation) -> str:
        return " ".join(citation.text.replace("On-screen text:", "").strip().split())

    def _normalize_speech_text(self, text: str) -> str:
        normalized = text
        for src, tgt in {"they're": "they are", "it's": "it is", "there's": "there is", "that's": "that is"}.items():
            normalized = re.sub(rf"\b{re.escape(src)}\b", tgt, normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"\b([A-Za-z]+)\s+\1\b", r"\1", normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"\b(kind of|sort of)\b", "", normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"\blike(?=\s+(coming|saying|thinking|trying|looking)\b)", "", normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"\b(?:uh|um)\b", "", normalized, flags=re.IGNORECASE)
        return re.sub(r"\s+", " ", normalized).strip()

    def _is_low_value_sentence(self, sentence: str) -> bool:
        lowered = sentence.lower()
        return any(m in lowered for m in ("we call them", "we call it", "very creative", "it looks exactly like"))

    def _extract_question_focus(self, question: str) -> str | None:
        lowered = question.strip().lower()
        m = re.search(r"^what\s+(?:is|are)\s+(?:the\s+|a\s+|an\s+)?(.+?)(?:\s+(?:in|on|from|of|about)\b|\?|$)", lowered)
        if m:
            return m.group(1).strip()
        m = re.search(r"^what does .*? say about\s+(.+?)(?:\?|$)", lowered)
        if m:
            return m.group(1).strip()
        return None

    def _format_sentence_list(self, sentences: list[str]) -> str:
        clean: list[str] = []
        for s in sentences:
            s = s.strip(" .")
            if not s:
                continue
            s = s[0].upper() + s[1:] if len(s) > 1 else s.upper()
            if s[-1] not in ".!?":
                s += "."
            clean.append(s)
        return " ".join(clean)

    def _clean_generated_answer(self, text: str) -> str:
        cleaned = text.strip()
        if not cleaned:
            return ""
        cleaned = re.sub(r"^\s*answer\s*:\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = cleaned.splitlines()[0].strip()
        cleaned = re.sub(r"^(based on|from|according to) the evidence[,:]?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = cleaned.strip(" \"'")
        cleaned = " ".join(cleaned.split())
        lowered = cleaned.lower()
        if any(p in lowered for p in ("couldn't find", "cannot find", "not enough information", "insufficient", "don't know", "do not know")):
            return INSUFFICIENT_ANSWER
        return cleaned

    def _generated_answer_lacks_grounding(self, answer: str, citations: list[Citation]) -> bool:
        if answer == INSUFFICIENT_ANSWER or len(answer) < 12:
            return len(answer) < 12
        evidence_text = " ".join(self._clean_display_text(c) for c in citations[:4])
        evidence_kw = set(self._content_keywords(evidence_text))
        answer_kw = set(self._content_keywords(answer))
        return not bool(answer_kw & evidence_kw) if answer_kw else True

    def _looks_like_question_echo(self, answer: str, question: str) -> bool:
        na = re.sub(r"[^a-z0-9 ]+", " ", answer.lower()).strip()
        nq = re.sub(r"[^a-z0-9 ]+", " ", question.lower()).strip()
        if not na or not nq or na == nq:
            return na == nq
        at = na.split()
        qt = nq.split()
        if not at or not qt:
            return False
        overlap = sum(1 for t in at if t in set(qt))
        return answer.endswith("?") or (len(at) >= max(len(qt) - 1, 1) and overlap / len(at) >= 0.8)

    def _attach_primary_timestamp(self, answer: str, citations: list[Citation]) -> str:
        if not citations or answer == INSUFFICIENT_ANSWER:
            return answer
        if re.search(r"\(\d{2}:\d{2}-\d{2}:\d{2}\)\s*$", answer):
            return answer
        p = citations[0]
        return f"{answer} ({format_timestamp(p.start_seconds)}-{format_timestamp(p.end_seconds)})"

    def _strip_trailing_timestamp(self, answer: str) -> str:
        stripped = re.sub(r"\s*\(\d{2}:\d{2}-\d{2}:\d{2}\)\s*$", "", answer).strip()
        return stripped or answer

    def _clean_answer_fallback(self, passage: str) -> str:
        cleaned = self._normalize_speech_text(passage).strip(" .")
        if not cleaned:
            return ""
        if cleaned[-1] not in ".!?":
            cleaned = f"{cleaned}."
        return cleaned[0].upper() + cleaned[1:] if len(cleaned) > 1 else cleaned.upper()

    def _should_include_second_candidate(self, primary: dict, secondary: dict) -> bool:
        ps = float(primary["score"])
        ss = float(secondary["score"])
        # Always include second if it has positive relevance and primary isn't dominant
        if ss <= 0:
            return False
        if ps >= 4.0 and ss < (ps * 0.5):
            return False
        return True

    def _join_phrases(self, parts: list[str]) -> str:
        cleaned = [p.strip() for p in parts if p and p.strip()]
        if not cleaned: return ""
        if len(cleaned) == 1: return cleaned[0]
        if len(cleaned) == 2: return f"{cleaned[0]} and {cleaned[1]}"
        return f"{', '.join(cleaned[:-1])}, and {cleaned[-1]}"

    def _is_visual_query(self, question: str) -> bool:
        tokens = set(QUESTION_TOKEN_RE.findall(question.lower()))
        return any(t in VISUAL_QUERY_KEYWORDS for t in tokens)

    def _content_keywords(self, text: str) -> list[str]:
        return [t for t in QUESTION_TOKEN_RE.findall(text.lower()) if t not in ANSWER_STOPWORDS and len(t) > 2]

    def _key_phrases(self, question: str, content_keywords: list[str]) -> list[str]:
        lowered = question.lower()
        phrases: list[str] = list({p.strip() for p in re.findall(r'"([^"]+)"', lowered) if p.strip()})
        for size in (3, 2):
            for i in range(max(len(content_keywords) - size + 1, 0)):
                phrase = " ".join(content_keywords[i: i + size]).strip()
                if phrase and phrase in lowered:
                    phrases.append(phrase)
        seen: set[str] = set()
        unique: list[str] = []
        for p in phrases:
            if p not in seen:
                seen.add(p)
                unique.append(p)
        return unique

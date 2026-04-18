import { useState } from "react";
import { Citation, ConversationEntry } from "../lib/api";

type Props = {
  video?: { id: string; status: string; source_filename?: string } | undefined;
  isStreaming: boolean;
  streamingTokens: string;
  streamingCitations: Citation[];
  streamingExplanation: string | null;
  streamingMode: string;
  currentQuestion: string | null;
  conversationHistory: ConversationEntry[];
  onAsk: (question: string) => void;
  onClear: () => void;
  onSeek?: (seconds: number) => void;
};

const stopWords = new Set([
  "a","an","and","are","as","at","be","by","did","do","does","for","from","give",
  "had","has","have","how","i","in","into","is","it","its","me","of","on","or",
  "part","show","tell","that","the","their","them","they","this","those","to",
  "us","video","was","were","what","when","where","which","who","why","with",
]);

function extractKeywords(question: string): string[] {
  return question
    .toLowerCase()
    .replace(/[^a-z0-9 ]/g, " ")
    .split(/\s+/)
    .filter((w) => w.length > 2 && !stopWords.has(w));
}

function HighlightedText({ text, keywords }: { text: string; keywords: string[] }) {
  if (!keywords.length) return <>{text}</>;
  const pattern = new RegExp(
    `(${keywords.map((k) => k.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|")})`,
    "gi",
  );
  const parts = text.split(pattern);
  const kwSet = new Set(keywords.map((k) => k.toLowerCase()));
  return (
    <>
      {parts.map((part, i) =>
        kwSet.has(part.toLowerCase()) ? (
          <mark key={i} className="keyword-highlight">{part}</mark>
        ) : (
          <span key={i}>{part}</span>
        ),
      )}
    </>
  );
}

function formatTimestamp(s: number): string {
  const w = Math.max(0, Math.floor(s));
  const m = Math.floor(w / 60), sec = w % 60;
  return `${m}:${String(sec).padStart(2, "0")}`;
}

function ModeBadge({ mode }: { mode: string }) {
  const label = mode === "ollama" ? "Ollama LLM" : mode === "local_model" ? "Local Model" : "Extractive";
  return <span className={`mode-badge mode-badge--${mode}`}>{label}</span>;
}

function SourceBadge({ source }: { source: string }) {
  const icon = source === "ocr" ? "🖥" : source === "caption" ? "📄" : "🎙";
  return <span className={`source-badge source-badge--${source}`}>{icon} {source}</span>;
}

function CitationCard({
  citation, rank, keywords, onSeek,
}: {
  citation: Citation; rank: number; keywords: string[]; onSeek?: (s: number) => void;
}) {
  const pct = Math.round(Math.min(Math.max(citation.score, 0), 1) * 100);
  return (
    <article className="citation-card">
      <div className="citation-card__header">
        <span className="citation-card__rank">#{rank}</span>
        <button
          className="citation-card__timestamp"
          onClick={() => onSeek?.(citation.start_seconds)}
          title="Jump to this moment in the video"
        >
          ▶ {formatTimestamp(citation.start_seconds)} — {formatTimestamp(citation.end_seconds)}
        </button>
        <SourceBadge source={citation.source} />
        <span className="citation-card__score">{pct}% match</span>
      </div>
      <div className="citation-card__bar">
        <div className="citation-card__bar-fill" style={{ width: `${pct}%` }} />
      </div>
      <p className="citation-card__text">
        <HighlightedText text={citation.text.replace(/^On-screen text:\s*/i, "")} keywords={keywords} />
      </p>
    </article>
  );
}

function AnswerBlock({
  entry, keywords, onSeek,
}: {
  entry: ConversationEntry; keywords: string[]; onSeek?: (s: number) => void;
}) {
  return (
    <div className="answer-block">
      <div className="answer-block__question">{entry.question}</div>
      <div className="answer-block__answer">
        <div className="answer-block__heading"><span>ANSWER</span><ModeBadge mode={entry.mode} /></div>
        <p>{entry.answer}</p>
      </div>
      {entry.explanation && (
        <div className="answer-block__explanation">
          <div className="answer-block__section-label">EVIDENCE SUMMARY</div>
          <p>{entry.explanation}</p>
        </div>
      )}
      {entry.citations.length > 0 && (
        <div className="answer-block__citations">
          <div className="answer-block__section-label">SOURCE EVIDENCE ({entry.citations.length} PASSAGES)</div>
          {entry.citations.map((c, i) => (
            <CitationCard key={i} citation={c} rank={i + 1} keywords={keywords} onSeek={onSeek} />
          ))}
        </div>
      )}
    </div>
  );
}

export function QuestionPanel({
  video, isStreaming, streamingTokens, streamingCitations, streamingExplanation,
  streamingMode, currentQuestion, conversationHistory, onAsk, onClear, onSeek,
}: Props) {
  const [question, setQuestion] = useState("");
  const isReady = video?.status === "ready";
  const hasHistory = conversationHistory.length > 0;

  const activeKeywords = currentQuestion ? extractKeywords(currentQuestion) : [];
  const lastKeywords = conversationHistory.length > 0
    ? extractKeywords(conversationHistory[conversationHistory.length - 1].question)
    : [];

  function handleSubmit() {
    const q = question.trim();
    if (!q || !isReady || isStreaming) return;
    setQuestion("");
    onAsk(q);
  }

  return (
    <section className="panel">
      <div className="section-heading qp-heading">
        <div>
          <h2>Ask a Question</h2>
          <p>Get answers backed by evidence from the indexed video.</p>
        </div>
        {hasHistory && (
          <button className="btn-icon" onClick={onClear} title="Clear conversation history">
            🗑 Clear
          </button>
        )}
      </div>

      {/* Past conversation */}
      {conversationHistory.map((entry, i) => (
        <AnswerBlock
          key={i}
          entry={entry}
          keywords={extractKeywords(entry.question)}
          onSeek={onSeek}
        />
      ))}

      {/* Live streaming answer */}
      {isStreaming && (
        <div className="answer-block">
          {currentQuestion && <div className="answer-block__question">{currentQuestion}</div>}
          <div className="answer-block__answer">
            <div className="answer-block__heading">
              <span>ANSWER</span><ModeBadge mode={streamingMode} />
            </div>
            {streamingTokens ? (
              <p>{streamingTokens}<span className="streaming-cursor" /></p>
            ) : (
              <p className="streaming-waiting">Thinking<span className="streaming-cursor" /></p>
            )}
          </div>
          {streamingExplanation && (
            <div className="answer-block__explanation">
              <div className="answer-block__section-label">EVIDENCE SUMMARY</div>
              <p>{streamingExplanation}</p>
            </div>
          )}
          {streamingCitations.length > 0 && (
            <div className="answer-block__citations">
              <div className="answer-block__section-label">
                SOURCE EVIDENCE ({streamingCitations.length} PASSAGES)
              </div>
              {streamingCitations.map((c, i) => (
                <CitationCard key={i} citation={c} rank={i + 1} keywords={activeKeywords} onSeek={onSeek} />
              ))}
            </div>
          )}
        </div>
      )}

      {/* Input */}
      <div className="qp-form">
        <textarea
          className="qp-textarea"
          rows={3}
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={(e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) handleSubmit(); }}
          disabled={!isReady || isStreaming}
          placeholder={
            !video ? "Select a ready video first…"
            : video.status !== "ready" ? "Video is still processing…"
            : isStreaming ? "Waiting for answer…"
            : hasHistory ? "Ask a follow-up question… (Ctrl+Enter)"
            : "Ask anything about the video… (Ctrl+Enter)"
          }
        />
        <button
          className="btn-ask"
          onClick={handleSubmit}
          disabled={!isReady || isStreaming || !question.trim()}
        >
          {isStreaming ? <><span className="spinner" /> Thinking…</> : "Ask"}
        </button>
        {!hasHistory && !isStreaming && isReady && (
          <p className="qp-hint">Tip: try "Summarize the video" or "What does it say about X?"</p>
        )}
      </div>
    </section>
  );
}

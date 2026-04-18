import { useEffect, useMemo, useRef, useState } from "react";

import { QuestionPanel } from "./components/QuestionPanel";
import { UploadPanel } from "./components/UploadPanel";
import { VideoList } from "./components/VideoList";
import { VideoPlayer, VideoPlayerHandle } from "./components/VideoPlayer";
import {
  ConversationEntry,
  Citation,
  deleteVideo,
  getVideo,
  listVideos,
  reprocessVideo,
  streamQuestion,
  streamVideoStatus,
  uploadVideo,
  uploadFromUrl,
  VideoRecord,
  VideoSummary,
} from "./lib/api";

function App() {
  const [videos, setVideos] = useState<VideoSummary[]>([]);
  const [selectedId, setSelectedId] = useState<string | undefined>();
  const [selectedVideo, setSelectedVideo] = useState<VideoRecord | undefined>();
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Conversation state
  const [conversationHistory, setConversationHistory] = useState<ConversationEntry[]>([]);
  const [currentQuestion, setCurrentQuestion] = useState<string | null>(null);
  const [isStreaming, setIsStreaming] = useState(false);
  const [streamingTokens, setStreamingTokens] = useState("");
  const [streamingCitations, setStreamingCitations] = useState<Citation[]>([]);
  const [streamingExplanation, setStreamingExplanation] = useState<string | null>(null);
  const [streamingMode, setStreamingMode] = useState("extractive");

  // Refs
  const sseCleanups = useRef<Map<string, () => void>>(new Map());
  const cancelStream = useRef<(() => void) | null>(null);
  const videoPlayerRef = useRef<VideoPlayerHandle>(null);

  const anyProcessing = useMemo(
    () => videos.some((v) => v.status === "queued" || v.status === "processing"),
    [videos],
  );

  async function refreshVideos() {
    try {
      const next = await listVideos();
      setVideos(next);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load videos");
    }
  }

  async function refreshSelected(id: string) {
    try {
      const record = await getVideo(id);
      setSelectedVideo(record);
    } catch {
      /* ignore */
    }
  }

  function openSse(videoId: string) {
    if (sseCleanups.current.has(videoId)) return;
    const cleanup = streamVideoStatus(
      videoId,
      (summary) => {
        setVideos((prev) => prev.map((v) => (v.id === summary.id ? { ...v, ...summary } : v)));
        if (summary.id === selectedId && (summary.status === "ready" || summary.status === "error")) {
          void refreshSelected(summary.id);
        }
      },
      () => {
        sseCleanups.current.delete(videoId);
        void refreshVideos();
      },
    );
    sseCleanups.current.set(videoId, cleanup);
  }

  useEffect(() => { void refreshVideos(); }, []);

  useEffect(() => {
    if (!selectedId) { setSelectedVideo(undefined); return; }
    setConversationHistory([]);
    setCurrentQuestion(null);
    setStreamingTokens("");
    setStreamingCitations([]);
    void refreshSelected(selectedId);
  }, [selectedId]);

  useEffect(() => {
    for (const v of videos) {
      if (v.status === "queued" || v.status === "processing") openSse(v.id);
    }
  }, [videos]);

  useEffect(() => {
    if (!anyProcessing) return;
    const t = window.setInterval(() => { void refreshVideos(); }, 6000);
    return () => window.clearInterval(t);
  }, [anyProcessing]);

  useEffect(() => () => { for (const c of sseCleanups.current.values()) c(); }, []);

  async function handleUpload(file: File) {
    setUploading(true);
    setError(null);
    try {
      const created = await uploadVideo(file);
      setVideos((prev) => [created, ...prev]);
      setSelectedId(created.id);
      openSse(created.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setUploading(false);
    }
  }

  function handleUrlImport(summary: VideoSummary) {
    setVideos((prev) => [summary, ...prev]);
    setSelectedId(summary.id);
    openSse(summary.id);
  }

  async function handleDelete(videoId: string) {
    try {
      await deleteVideo(videoId);
      setVideos((prev) => prev.filter((v) => v.id !== videoId));
      if (selectedId === videoId) { setSelectedId(undefined); setSelectedVideo(undefined); }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Delete failed");
    }
  }

  async function handleReprocess(videoId: string) {
    try {
      const updated = await reprocessVideo(videoId);
      setVideos((prev) => prev.map((v) => (v.id === videoId ? { ...v, ...updated } : v)));
      openSse(videoId);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Reprocess failed");
    }
  }

  function handleSeek(seconds: number) {
    videoPlayerRef.current?.seekTo(seconds);
  }

  function handleAsk(question: string) {
    if (!selectedId) return;
    cancelStream.current?.();
    setCurrentQuestion(question);
    setIsStreaming(true);
    setStreamingTokens("");
    setStreamingCitations([]);
    setStreamingExplanation(null);
    setStreamingMode("extractive");

    let accumulated = "";
    let finalMode = "extractive";
    let finalCitations: Citation[] = [];
    let finalExplanation: string | null = null;

    const cancel = streamQuestion(
      selectedId,
      question,
      conversationHistory.slice(-4).map((e) => ({ question: e.question, answer: e.answer })),
      (ev) => {
        finalCitations = ev.citations;
        finalExplanation = ev.explanation;
        finalMode = ev.mode;
        setStreamingCitations(ev.citations);
        setStreamingExplanation(ev.explanation);
        setStreamingMode(ev.mode);
      },
      (token) => {
        accumulated += token;
        setStreamingTokens(accumulated);
      },
      (mode) => {
        finalMode = mode;
        setIsStreaming(false);
        setCurrentQuestion(null);
        setStreamingTokens("");
        const entry: ConversationEntry = {
          question,
          answer: accumulated,
          mode: finalMode,
          citations: finalCitations,
          explanation: finalExplanation,
        };
        setConversationHistory((prev) => [...prev, entry]);
        setStreamingCitations([]);
        setStreamingExplanation(null);
      },
      (err) => {
        setError(err);
        setIsStreaming(false);
        setCurrentQuestion(null);
        setStreamingTokens("");
      },
    );
    cancelStream.current = cancel;
  }


  return (
    <div className="app-shell">
      <header className="topbar">
        <div>
          <p className="eyebrow">Multimodal RAG</p>
          <h1>Video Q/A Assistant</h1>
        </div>
        <p className="topbar__copy">
          Upload a video, index its transcript and slide text, then ask anything about it.
        </p>
      </header>

      {error && (
        <div className="banner banner--error" onClick={() => setError(null)} style={{ cursor: "pointer" }}>
          {error} <span style={{ float: "right", opacity: 0.6 }}>✕</span>
        </div>
      )}

      <main className="workspace">
        <div className="workspace__left">
          <UploadPanel busy={uploading} onUpload={handleUpload} onUrlImport={handleUrlImport} />
          <VideoList
            videos={videos}
            selectedId={selectedId}
            onSelect={setSelectedId}
            onDelete={handleDelete}
            onReprocess={handleReprocess}
          />
        </div>

        <div className="workspace__right">
          {selectedVideo?.status === "ready" && (
            <VideoPlayer ref={videoPlayerRef} videoId={selectedVideo.id} />
          )}

          <QuestionPanel
            video={selectedVideo}
            isStreaming={isStreaming}
            streamingTokens={streamingTokens}
            streamingCitations={streamingCitations}
            streamingExplanation={streamingExplanation}
            streamingMode={streamingMode}
            currentQuestion={currentQuestion}
            conversationHistory={conversationHistory}
            onAsk={handleAsk}
            onClear={() => setConversationHistory([])}
            onSeek={handleSeek}
          />

        </div>
      </main>
    </div>
  );
}

function formatTimestamp(s: number): string {
  const w = Math.max(0, Math.floor(s));
  const h = Math.floor(w / 3600), m = Math.floor((w % 3600) / 60), sec = w % 60;
  return h > 0
    ? `${h}:${String(m).padStart(2, "0")}:${String(sec).padStart(2, "0")}`
    : `${m}:${String(sec).padStart(2, "0")}`;
}

function formatDuration(s: number): string {
  const w = Math.max(0, Math.round(s));
  const h = Math.floor(w / 3600), m = Math.floor((w % 3600) / 60), sec = w % 60;
  if (h > 0) return `${h}h ${m}m`;
  if (m > 0) return `${m}m ${sec}s`;
  return `${sec}s`;
}

export default App;

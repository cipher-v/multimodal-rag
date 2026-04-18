export type VideoStatus = "queued" | "processing" | "ready" | "error";

export type TranscriptSegment = {
  start_seconds: number;
  end_seconds: number;
  text: string;
  source: "transcript" | "ocr" | "caption";
  frame_path?: string | null;
};

export type VideoSummary = {
  id: string;
  title: string;
  source_filename: string;
  status: VideoStatus;
  processing_stage?: string | null;
  duration_seconds: number;
  created_at: string;
  updated_at: string;
  error?: string | null;
};

export type VideoRecord = VideoSummary & {
  source_path: string;
  transcript_segments: TranscriptSegment[];
  chunks: Array<{
    chunk_id: string;
    start_seconds: number;
    end_seconds: number;
    text: string;
    source: string;
    metadata: Record<string, string | number>;
  }>;
  processing_notes: string[];
};

export type Citation = {
  start_seconds: number;
  end_seconds: number;
  source: string;
  score: number;
  text: string;
  frame_path?: string | null;
};

export type QuestionResponse = {
  answer: string;
  explanation?: string | null;
  citations: Citation[];
  mode: "extractive" | "ollama" | "local_model";
};

export type ConversationEntry = {
  question: string;
  answer: string;
  mode: string;
  citations: Citation[];
  explanation: string | null;
};

export type StreamEvent =
  | { type: "citations"; citations: Citation[]; explanation: string | null; mode: string }
  | { type: "token"; content: string }
  | { type: "answer"; content: string; mode?: string }
  | { type: "done" };

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000/api";
export { API_BASE };

async function parseJson<T>(response: Response): Promise<T> {
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error((body as { detail?: string }).detail ?? "Request failed");
  }
  return (await response.json()) as T;
}

export async function listVideos(): Promise<VideoSummary[]> {
  return parseJson<VideoSummary[]>(await fetch(`${API_BASE}/videos`));
}

export async function getVideo(videoId: string): Promise<VideoRecord> {
  return parseJson<VideoRecord>(await fetch(`${API_BASE}/videos/${videoId}`));
}

export async function uploadVideo(file: File): Promise<VideoSummary> {
  const formData = new FormData();
  formData.append("file", file);
  return parseJson<VideoSummary>(await fetch(`${API_BASE}/videos/upload`, { method: "POST", body: formData }));
}

export async function uploadFromUrl(url: string, title?: string): Promise<VideoSummary> {
  return parseJson<VideoSummary>(
    await fetch(`${API_BASE}/videos/from-url`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url, title: title || undefined }),
    })
  );
}

export async function deleteVideo(videoId: string): Promise<void> {
  const res = await fetch(`${API_BASE}/videos/${videoId}`, { method: "DELETE" });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error((body as { detail?: string }).detail ?? "Delete failed");
  }
}

export async function reprocessVideo(videoId: string): Promise<VideoSummary> {
  return parseJson<VideoSummary>(
    await fetch(`${API_BASE}/videos/${videoId}/reprocess`, { method: "POST" }),
  );
}

/** Stream a question answer token-by-token. Returns a cancel function. */
export function streamQuestion(
  videoId: string,
  question: string,
  history: Array<{ question: string; answer: string }>,
  onCitations: (ev: Extract<StreamEvent, { type: "citations" }>) => void,
  onToken: (token: string) => void,
  onDone: (mode: string) => void,
  onError: (err: string) => void,
): () => void {
  const controller = new AbortController();

  (async () => {
    let finalMode = "extractive";
    try {
      const response = await fetch(`${API_BASE}/videos/${videoId}/questions/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, conversation_history: history }),
        signal: controller.signal,
      });

      if (!response.ok || !response.body) {
        const body = await response.json().catch(() => ({}));
        throw new Error((body as { detail?: string }).detail ?? `HTTP ${response.status}`);
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() ?? "";

        for (const line of lines) {
          if (!line.startsWith("data: ")) continue;
          try {
            const event = JSON.parse(line.slice(6)) as StreamEvent;
            if (event.type === "citations") {
              finalMode = event.mode;
              onCitations(event);
            } else if (event.type === "token") {
              onToken(event.content);
            } else if (event.type === "answer") {
              if (event.mode) finalMode = event.mode;
              onToken(event.content);
            } else if (event.type === "done") {
              // handled below
            }
          } catch {
            // malformed event
          }
        }
      }
    } catch (err) {
      if (err instanceof Error && err.name !== "AbortError") {
        onError(err.message);
      }
    }
    onDone(finalMode);
  })();

  return () => controller.abort();
}

export function streamVideoStatus(
  videoId: string,
  onUpdate: (summary: VideoSummary) => void,
  onDone: () => void,
): () => void {
  const source = new EventSource(`${API_BASE}/videos/${videoId}/stream`);
  source.onmessage = (event: MessageEvent<string>) => {
    try {
      const data = JSON.parse(event.data) as VideoSummary & { error?: string };
      if ("error" in data && data.error === "not found") { source.close(); onDone(); return; }
      onUpdate(data);
      if (data.status === "ready" || data.status === "error") { source.close(); onDone(); }
    } catch { /* ignore */ }
  };
  source.onerror = () => { source.close(); onDone(); };
  return () => source.close();
}

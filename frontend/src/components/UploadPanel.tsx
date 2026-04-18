import { useRef, useState } from "react";
import { uploadFromUrl } from "../lib/api";

type Props = {
  busy: boolean;
  onUpload: (file: File) => void;
  onUrlImport: (summary: Awaited<ReturnType<typeof uploadFromUrl>>) => void;
};

const ACCEPT = "video/*,audio/*,.mp4,.webm,.mkv,.avi,.mov,.ogv,.m4v,.flv,.mp3,.m4a,.wav";

const URL_PLACEHOLDERS = [
  "https://www.youtube.com/watch?v=...",
  "https://vimeo.com/...",
  "https://youtu.be/...",
  "https://example.com/lecture.mp4",
];

export function UploadPanel({ busy, onUpload, onUrlImport }: Props) {
  const [tab, setTab] = useState<"file" | "url">("file");
  const [dragging, setDragging] = useState(false);
  const [url, setUrl] = useState("");
  const [urlBusy, setUrlBusy] = useState(false);
  const [urlError, setUrlError] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  function handleFile(file: File | null | undefined) {
    if (file) onUpload(file);
  }

  async function handleUrlSubmit() {
    const trimmed = url.trim();
    if (!trimmed) return;
    if (!trimmed.startsWith("http://") && !trimmed.startsWith("https://")) {
      setUrlError("URL must start with http:// or https://");
      return;
    }
    setUrlError(null);
    setUrlBusy(true);
    try {
      const summary = await uploadFromUrl(trimmed);
      setUrl("");
      onUrlImport(summary);
    } catch (e: unknown) {
      setUrlError(e instanceof Error ? e.message : "Failed to import URL");
    } finally {
      setUrlBusy(false);
    }
  }

  return (
    <section className="panel">
      <div className="section-heading">
        <h2>Add Video</h2>
        <p>Upload a file or import from a URL.</p>
      </div>

      {/* Tab switcher */}
      <div className="upload-tabs">
        <button
          className={`upload-tab ${tab === "file" ? "upload-tab--active" : ""}`}
          onClick={() => setTab("file")}
        >
          📁 File
        </button>
        <button
          className={`upload-tab ${tab === "url" ? "upload-tab--active" : ""}`}
          onClick={() => setTab("url")}
        >
          🔗 URL
        </button>
      </div>

      {tab === "file" ? (
        <>
          <input
            ref={inputRef}
            type="file"
            accept={ACCEPT}
            style={{ display: "none" }}
            onChange={(e) => handleFile(e.target.files?.[0])}
            disabled={busy}
          />
          <div
            className={`upload-box ${dragging ? "upload-box--drag" : ""} ${busy ? "upload-box--busy" : ""}`}
            onClick={() => !busy && inputRef.current?.click()}
            onDragEnter={(e) => { e.preventDefault(); setDragging(true); }}
            onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragging(false);
              if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
                handleFile(e.dataTransfer.files[0]);
              }
            }}
            style={{ cursor: busy ? "not-allowed" : "pointer" }}
          >
            <span className="upload-box__icon">
              {busy ? "⏳" : dragging ? "📂" : "🎬"}
            </span>
            <p className="upload-box__label">
              {busy ? "Uploading…" : dragging ? "Drop to upload" : "Drop a video or click to browse"}
            </p>
            <p className="upload-box__hint">
              {busy ? "Please wait…" : "MP4, WebM, MKV, MOV, AVI and more · max 500 MB"}
            </p>
          </div>
        </>
      ) : (
        <div className="url-import">
          <input
            className="url-input"
            type="url"
            value={url}
            onChange={(e) => { setUrl(e.target.value); setUrlError(null); }}
            onKeyDown={(e) => { if (e.key === "Enter") void handleUrlSubmit(); }}
            placeholder={URL_PLACEHOLDERS[0]}
            disabled={urlBusy}
          />
          {urlError && <p className="url-error">{urlError}</p>}
          <p className="url-hint">
            Supports YouTube, Vimeo, and direct video links (.mp4, .webm, …)
          </p>
          <button
            className="btn-ask"
            onClick={() => void handleUrlSubmit()}
            disabled={!url.trim() || urlBusy}
            style={{ width: "100%" }}
          >
            {urlBusy
              ? <><span className="spinner" /> Downloading…</>
              : "Fetch & Index"}
          </button>
        </div>
      )}
    </section>
  );
}

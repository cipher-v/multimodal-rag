import { VideoSummary } from "../lib/api";

type Props = {
  videos: VideoSummary[];
  selectedId?: string;
  onSelect: (id: string) => void;
  onDelete: (id: string) => Promise<void>;
  onReprocess: (id: string) => Promise<void>;
};

function formatDuration(s: number): string {
  const w = Math.max(0, Math.round(s));
  const h = Math.floor(w / 3600), m = Math.floor((w % 3600) / 60), sec = w % 60;
  if (h > 0) return `${h}h ${m}m`;
  if (m > 0) return `${m}m ${sec}s`;
  return `${sec}s`;
}

export function VideoList({ videos, selectedId, onSelect, onDelete, onReprocess }: Props) {
  return (
    <section className="panel">
      <div className="section-heading">
        <h2>Indexed Videos</h2>
        <p>{videos.length === 0 ? "No videos yet — start with an upload." : `${videos.length} video${videos.length !== 1 ? "s" : ""} indexed`}</p>
      </div>
      {videos.length === 0 ? (
        <p className="empty-state">Upload a video to get started.</p>
      ) : (
        <ul className="video-list">
          {videos.map((v) => (
            <li
              key={v.id}
              className={`video-item ${v.id === selectedId ? "video-item--selected" : ""}`}
            >
              <button
                className="video-item__body"
                onClick={() => onSelect(v.id)}
              >
                <div className="video-item__name">{v.title}</div>
                <div className="video-item__meta">
                  {v.duration_seconds > 0 && <span>{formatDuration(v.duration_seconds)}</span>}
                  <span className="video-item__filename text-muted">{v.source_filename}</span>
                </div>
                <div className="video-item__status-row">
                  <span className={`status-pill status-pill--${v.status}`}>
                    {v.status === "processing"
                      ? `⟳ ${v.processing_stage ?? "processing"}…`
                      : v.status}
                  </span>
                </div>
              </button>
              <div className="video-item__actions">
                {v.status === "error" && (
                  <button
                    className="btn-icon btn-icon--sm"
                    title="Retry processing"
                    onClick={(e) => { e.stopPropagation(); void onReprocess(v.id); }}
                  >↺</button>
                )}
                <button
                  className="btn-icon btn-icon--sm btn-icon--danger"
                  title="Delete video"
                  onClick={(e) => { e.stopPropagation(); void onDelete(v.id); }}
                >🗑</button>
              </div>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

import { forwardRef, useImperativeHandle, useRef } from "react";
import { API_BASE } from "../lib/api";

export type VideoPlayerHandle = {
  seekTo: (seconds: number) => void;
};

type Props = {
  videoId: string;
};

export const VideoPlayer = forwardRef<VideoPlayerHandle, Props>(({ videoId }, ref) => {
  const videoRef = useRef<HTMLVideoElement>(null);

  useImperativeHandle(ref, () => ({
    seekTo(seconds: number) {
      if (videoRef.current) {
        videoRef.current.currentTime = seconds;
        videoRef.current.play().catch(() => {});
      }
    },
  }));

  return (
    <section className="panel panel--video">
      <div className="section-heading">
        <h2>▶ Video Preview</h2>
        <p>Click a citation timestamp to jump to that moment.</p>
      </div>
      <video
        ref={videoRef}
        src={`${API_BASE}/videos/${videoId}/media`}
        controls
        className="video-player"
        preload="metadata"
      />
    </section>
  );
});

VideoPlayer.displayName = "VideoPlayer";

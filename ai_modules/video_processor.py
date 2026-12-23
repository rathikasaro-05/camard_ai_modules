"""
video_processor.py
Video acquisition and frame preprocessing for CAMARD AI.
Accepts webcam index, RTSP/IP camera URL, mobile camera stream, or video file.
"""

import cv2
import numpy as np
from typing import Optional, Generator, Tuple


class VideoProcessor:
    """
    Opens a video source and yields preprocessed frames.

    Supported sources:
        - Webcam:        VideoProcessor(source=0)
        - IP/RTSP cam:   VideoProcessor(source="rtsp://...")
        - Mobile cam:    VideoProcessor(source="http://192.168.1.x:8080/video")
        - Video file:    VideoProcessor(source="clip.mp4")

    Usage:
        with VideoProcessor(source=0) as vp:
            for frame, meta in vp.frames():
                ...
    """

    def __init__(
        self,
        source=0,
        target_width: int = 640,
        target_height: int = 480,
        skip_frames: int = 0,
        camera_id: str = "camera_01",
    ):
        """
        Args:
            source: Camera index (int) or URL/path (str).
            target_width: Resize width for each frame (pixels).
            target_height: Resize height for each frame (pixels).
            skip_frames: Skip N frames between processed frames (0 = process all).
            camera_id: Label attached to every frame's metadata.
        """
        self.source = source
        self.target_width = target_width
        self.target_height = target_height
        self.skip_frames = skip_frames
        self.camera_id = camera_id
        self._cap: Optional[cv2.VideoCapture] = None
        self._frame_count = 0

    def open(self) -> bool:
        """Open the video source. Returns True on success."""
        self._cap = cv2.VideoCapture(self.source)
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {self.source}")
        return True

    def release(self):
        """Release the video capture resource."""
        if self._cap and self._cap.isOpened():
            self._cap.release()

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *_):
        self.release()

    def frames(self) -> Generator[Tuple[np.ndarray, dict], None, None]:
        """
        Generator that yields (frame, metadata) tuples.

        frame: BGR numpy array resized to target_width × target_height.
        metadata: dict with keys: camera_id, frame_index, original_shape.
        """
        if self._cap is None or not self._cap.isOpened():
            raise RuntimeError("VideoProcessor is not opened. Call open() first.")

        self._frame_count = 0
        skip_counter = 0

        while True:
            ret, raw_frame = self._cap.read()
            if not ret:
                break  # end of file or disconnected

            self._frame_count += 1

            if skip_counter < self.skip_frames:
                skip_counter += 1
                continue
            skip_counter = 0

            frame = self._preprocess(raw_frame)
            meta = {
                "camera_id": self.camera_id,
                "frame_index": self._frame_count,
                "original_shape": raw_frame.shape,
            }
            yield frame, meta

    def read_one(self) -> Optional[Tuple[np.ndarray, dict]]:
        """Read and return a single (frame, metadata) tuple, or None on failure."""
        if self._cap is None or not self._cap.isOpened():
            return None
        ret, raw_frame = self._cap.read()
        if not ret:
            return None
        self._frame_count += 1
        frame = self._preprocess(raw_frame)
        meta = {
            "camera_id": self.camera_id,
            "frame_index": self._frame_count,
            "original_shape": raw_frame.shape,
        }
        return frame, meta

    def _preprocess(self, frame: np.ndarray) -> np.ndarray:
        """Resize and normalise a raw frame."""
        resized = cv2.resize(frame, (self.target_width, self.target_height))
        return resized

    @property
    def fps(self) -> float:
        """Source FPS (may be 0 for live streams)."""
        if self._cap:
            return self._cap.get(cv2.CAP_PROP_FPS)
        return 0.0

    @property
    def frame_count(self) -> int:
        """Total frames read so far."""
        return self._frame_count

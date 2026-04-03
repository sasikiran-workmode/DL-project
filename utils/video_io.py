"""Video frame iteration with FPS control and memory-friendly streaming."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from config import AppConfig

log = logging.getLogger(__name__)


@dataclass
class VideoInfo:
    path: Path
    duration_sec: float
    fps_src: float
    width: int
    height: int


def get_video_info(path: Path | str) -> VideoInfo:
    p = Path(path)
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {p}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    dur = (n / fps) if fps > 1e-6 else 0.0
    cap.release()
    return VideoInfo(path=p, duration_sec=float(dur), fps_src=float(fps), width=w, height=h)


def resize_frame_max_side(bgr: np.ndarray, max_side: int) -> np.ndarray:
    if max_side <= 0:
        return bgr
    h, w = bgr.shape[:2]
    m = max(h, w)
    if m <= max_side:
        return bgr
    scale = max_side / float(m)
    nw, nh = int(w * scale), int(h * scale)
    return cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)


def iter_frames_uniform_fps(
    path: Path | str,
    target_fps: float,
    cfg: AppConfig,
    max_frames: int | None = None,
) -> Iterator[tuple[np.ndarray, float]]:
    """Yield (bgr_frame, time_sec) sampled at approximately target_fps."""
    p = Path(path)
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {p}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    if src_fps < 1e-6:
        src_fps = 24.0
    step = max(1, int(round(src_fps / max(target_fps, 1e-6))))
    idx = 0
    out_i = 0
    max_f = max_frames if max_frames is not None else cfg.max_frames_per_video
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            t = idx / src_fps
            frame = resize_frame_max_side(frame, cfg.frame_resize_max_side)
            yield frame, float(t)
            out_i += 1
            if out_i >= max_f:
                log.warning("Stopped at max_frames_per_video=%s", max_f)
                break
        idx += 1
    cap.release()

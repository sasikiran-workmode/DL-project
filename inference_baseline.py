"""Baseline inference: frame-wise speaking probability -> segments."""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from config import AppConfig, load_config
from utils.logging_config import get_logger
from utils.segments import gaussian_smooth_1d, scores_to_segments
from utils.video_io import iter_frames_uniform_fps

log = get_logger(__name__)


def load_baseline_model(ckpt: Path, device: torch.device) -> torch.nn.Module:
    w = MobileNet_V3_Small_Weights.DEFAULT
    m = mobilenet_v3_small(weights=w)
    in_f = m.classifier[3].in_features
    m.classifier[3] = torch.nn.Linear(in_f, 1)
    try:
        state = torch.load(ckpt, map_location=device, weights_only=False)
    except TypeError:
        state = torch.load(ckpt, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        m.load_state_dict(state["state_dict"])
    else:
        m.load_state_dict(state)
    m.to(device)
    m.eval()
    return m


def frame_to_tensor(bgr: np.ndarray, device: torch.device) -> torch.Tensor:
    import torchvision.transforms as T

    rgb = bgr[:, :, ::-1].copy()
    t = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
    t = T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))(t)
    return t.unsqueeze(0).to(device)


def run_baseline_on_video(
    video_path: Path | str,
    cfg: AppConfig | None = None,
    checkpoint: Path | None = None,
) -> tuple[list[tuple[float, float, float]], dict[str, Any]]:
    cfg = cfg or load_config()
    ckpt = checkpoint or cfg.resolve(cfg.baseline_checkpoint)
    if not ckpt.is_file():
        raise FileNotFoundError(f"Baseline checkpoint not found: {ckpt}")
    device = torch.device("cpu")
    t0 = time.perf_counter()
    model = load_baseline_model(ckpt, device)
    times: list[float] = []
    scores: list[float] = []
    with torch.no_grad():
        for bgr, ts in iter_frames_uniform_fps(video_path, cfg.inference_fps, cfg):
            x = frame_to_tensor(bgr, device)
            logit = model(x)
            p = torch.sigmoid(logit).item()
            times.append(ts)
            scores.append(p)
    arr = np.array(scores, dtype=np.float64)
    if len(arr) == 0:
        return [], {"inference_sec": time.perf_counter() - t0, "frames": 0}
    sm = gaussian_smooth_1d(arr, cfg.smoothing_sigma_frames)
    segs = scores_to_segments(times, sm, cfg.similarity_threshold, cfg.min_segment_seconds, cfg.merge_gap_seconds)
    meta = {"inference_sec": time.perf_counter() - t0, "frames": len(times)}
    return segs, meta

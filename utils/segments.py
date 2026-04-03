"""Temporal smoothing, thresholding, segment grouping."""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def gaussian_smooth_1d(x: np.ndarray, sigma_frames: float) -> np.ndarray:
    if sigma_frames <= 0 or len(x) < 2:
        return x.astype(np.float64)
    radius = max(1, int(math.ceil(3 * sigma_frames)))
    k = 2 * radius + 1
    t = np.arange(-radius, radius + 1, dtype=np.float64)
    sig = max(sigma_frames, 1e-6)
    g = np.exp(-0.5 * (t / sig) ** 2)
    g /= g.sum()
    pad = np.pad(x.astype(np.float64), (radius, radius), mode="edge")
    out = np.convolve(pad, g, mode="valid")
    return out


def scores_to_segments(
    times: Sequence[float],
    scores: np.ndarray,
    threshold: float,
    min_seg_sec: float,
    merge_gap_sec: float,
) -> list[tuple[float, float, float]]:
    """Return [(start, end, confidence_mean), ...]."""
    if len(times) == 0:
        return []
    t = np.asarray(times, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    mask = s >= threshold
    segs: list[tuple[float, float, float]] = []
    i = 0
    n = len(t)
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and mask[j + 1]:
            j += 1
        start_t = float(t[i])
        end_t = float(t[j])
        conf = float(s[i : j + 1].mean())
        segs.append((start_t, end_t, conf))
        i = j + 1
    if not segs:
        return []
    merged: list[tuple[float, float, float]] = [segs[0]]
    for st, en, cf in segs[1:]:
        ps, pe, pc = merged[-1]
        if st - pe <= merge_gap_sec:
            nconf = (pc + cf) / 2.0
            merged[-1] = (ps, en, nconf)
        else:
            merged.append((st, en, cf))
    out: list[tuple[float, float, float]] = []
    for st, en, cf in merged:
        if en - st >= min_seg_sec:
            out.append((st, en, cf))
    return out


def format_hhmmss(sec: float) -> str:
    if sec < 0:
        sec = 0.0
    ms = int(round(sec * 1000))
    s, ms = divmod(ms, 1000)
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms//100:01d}"

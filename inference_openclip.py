"""OpenCLIP ViT-B/16 inference-only moment retrieval."""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from config import AppConfig, load_config
from utils.logging_config import get_logger
from utils.segments import gaussian_smooth_1d, scores_to_segments
from utils.video_io import iter_frames_uniform_fps

log = get_logger(__name__)


class OpenCLIPLoadError(RuntimeError):
    """Raised when pretrained weights cannot be downloaded or loaded."""


def _load_model(cfg: AppConfig):
    try:
        import open_clip
    except ImportError as e:
        raise OpenCLIPLoadError("open_clip is not installed. pip install open-clip-torch") from e
    try:
        try:
            model, _, preprocess = open_clip.create_model_and_transforms(
                cfg.openclip_model_name,
                pretrained=cfg.openclip_pretrained,
                device="cpu",
            )
        except TypeError:
            model, _, preprocess = open_clip.create_model_and_transforms(
                cfg.openclip_model_name,
                pretrained=cfg.openclip_pretrained,
            )
            model = model.to("cpu")
        tokenizer = open_clip.get_tokenizer(cfg.openclip_model_name)
    except Exception as e:
        raise OpenCLIPLoadError(
            "Failed to download or load OpenCLIP weights. Check internet, firewall, proxy, "
            "or retry later. Original error: " + repr(e)
        ) from e
    model.eval()
    return model, preprocess, tokenizer


_CLIP_CACHE: tuple | None = None
_CLIP_KEY: tuple[str, str] | None = None


def get_openclip_cached(cfg: AppConfig):
    global _CLIP_CACHE, _CLIP_KEY
    key = (cfg.openclip_model_name, cfg.openclip_pretrained)
    if _CLIP_CACHE is None or _CLIP_KEY != key:
        log.info("Loading OpenCLIP %s %s (cached for subsequent calls)", key[0], key[1])
        _CLIP_CACHE = _load_model(cfg)
        _CLIP_KEY = key
    return _CLIP_CACHE


def prompt_ensemble_templates(query: str) -> list[str]:
    q = query.strip()
    return [
        q,
        f"a photo of {q}",
        f"a video frame showing {q}",
        f"a CCTV frame showing {q}",
        f"a scene with {q}",
    ]


@torch.no_grad()
def text_embedding_ensemble(
    model,
    tokenizer,
    query: str,
    device: torch.device,
) -> torch.Tensor:
    prompts = prompt_ensemble_templates(query)
    toks = tokenizer(prompts)
    toks = toks.to(device)
    feats = model.encode_text(toks)
    feats = feats / feats.norm(dim=-1, keepdim=True)
    z = feats.mean(dim=0)
    z = z / z.norm()
    return z


@torch.no_grad()
def run_openclip_on_video(
    video_path: Path | str,
    query: str,
    cfg: AppConfig | None = None,
    threshold: float | None = None,
) -> tuple[list[tuple[float, float, float]], dict[str, Any]]:
    cfg = cfg or load_config()
    thr = cfg.similarity_threshold if threshold is None else threshold
    device = torch.device("cpu")
    t0 = time.perf_counter()
    model, preprocess, tokenizer = get_openclip_cached(cfg)
    text_z = text_embedding_ensemble(model, tokenizer, query, device)
    times: list[float] = []
    sims: list[float] = []
    for bgr, ts in iter_frames_uniform_fps(video_path, cfg.inference_fps, cfg):
        rgb = bgr[:, :, ::-1]
        pil = Image.fromarray(rgb)
        im = preprocess(pil).unsqueeze(0).to(device)
        img_feat = model.encode_image(im)
        img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
        sim = float((img_feat @ text_z).squeeze().item())
        times.append(ts)
        sims.append(sim)
    arr = np.array(sims, dtype=np.float64)
    if len(arr) == 0:
        return [], {"inference_sec": time.perf_counter() - t0, "frames": 0}
    sm = gaussian_smooth_1d(arr, cfg.smoothing_sigma_frames)
    segs = scores_to_segments(times, sm, thr, cfg.min_segment_seconds, cfg.merge_gap_seconds)
    meta = {"inference_sec": time.perf_counter() - t0, "frames": len(times)}
    return segs, meta


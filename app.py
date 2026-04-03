"""Gradio localhost UI for baseline vs OpenCLIP moment retrieval."""
from __future__ import annotations

import logging
import traceback
from pathlib import Path

import gradio as gr

from config import AppConfig, load_config
from inference_baseline import run_baseline_on_video
from inference_openclip import OpenCLIPLoadError, run_openclip_on_video
from utils.logging_config import get_logger

log = get_logger(__name__)

def _video_path(video) -> Path | None:
    if video is None:
        return None
    if isinstance(video, dict):
        v = video.get("name") or video.get("path") or video.get("video")
        if v is None:
            return None
        return Path(v)
    return Path(video)

def fmt_seg(seg: tuple[float, float, float]) -> str:
    a, b, c = seg
    def hhmmss(x: float) -> str:
        s = int(x)
        h, s = divmod(s, 3600)
        m, s = divmod(s, 60)
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{hhmmss(a)} - {hhmmss(b)}  (conf={c:.3f})"


def run_ui(
    video,
    query: str,
    mode: str,
    fps: float,
    threshold: float,
    sigma: float,
) -> tuple[str, str]:
    cfg: AppConfig = load_config()
    cfg.inference_fps = float(fps)
    cfg.similarity_threshold = float(threshold)
    cfg.smoothing_sigma_frames = float(sigma)

    path = _video_path(video)
    if path is None:
        return "No video uploaded.", ""
    if not path.is_file():
        return "Invalid video path.", ""

    q = (query or "").strip()
    if mode.startswith("OpenCLIP") and not q:
        return "Enter a non-empty text query for OpenCLIP mode.", ""

    try:
        if mode.startswith("Baseline"):
            log.info("Baseline inference (query text is informational for speaking model): %r", q)
            segs, meta = run_baseline_on_video(path, cfg=cfg)
        else:
            log.info("OpenCLIP inference query=%r", q)
            segs, meta = run_openclip_on_video(path, q, cfg=cfg, threshold=threshold)
    except FileNotFoundError as e:
        return f"Model or file error: {e}", ""
    except OpenCLIPLoadError as e:
        return (
            "OpenCLIP could not load or download weights. Check your internet connection, firewall, or proxy, "
            "then retry. Details: "
            + str(e),
            "",
        )
    except Exception as e:
        log.error(traceback.format_exc())
        return f"Inference failed: {e!r}", ""

    lines = [fmt_seg(s) for s in segs]
    if not lines:
        out = "No segments detected. Try lowering threshold (OpenCLIP), adjusting FPS/smoothing, or use a different query."
    else:
        out = "\n".join(lines)
    meta_s = f"frames={meta.get('frames')} inference_sec={meta.get('inference_sec', 0):.2f}"
    return out, meta_s


def build_app() -> gr.Blocks:
    cfg = load_config()
    with gr.Blocks(title="Video moment retrieval") as demo:
        gr.Markdown("Upload a video, enter a query (OpenCLIP), choose mode, submit.")
        with gr.Row():
            vid = gr.Video(label="Video")
            q = gr.Textbox(label="Text query", placeholder='e.g. "person speaking"')
        mode = gr.Radio(
            choices=["Baseline (Charades speaking)", "OpenCLIP (ViT-B/16)"],
            value="OpenCLIP (ViT-B/16)",
            label="Mode",
        )
        fps = gr.Slider(0.5, 8.0, value=cfg.inference_fps, step=0.5, label="Inference FPS")
        thr = gr.Slider(0.05, 0.95, value=cfg.similarity_threshold, step=0.01, label="Threshold")
        sig = gr.Slider(0.0, 8.0, value=cfg.smoothing_sigma_frames, step=0.1, label="Smoothing sigma (frames)")
        btn = gr.Button("Run")
        out = gr.Textbox(label="Segments", lines=10)
        meta = gr.Textbox(label="Stats", lines=2)
        btn.click(run_ui, [vid, q, mode, fps, thr, sig], [out, meta])
    return demo


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    build_app().launch(server_name="127.0.0.1", server_port=7860)

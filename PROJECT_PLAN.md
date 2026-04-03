# Video moment retrieval — project plan (updated)

This document extends the approved architecture with **configuration**, **demo assets**, and **OpenCLIP failure handling**. Implementation files are blocked while Cursor **Plan mode** is active; switch to **Agent mode** to generate `config.py`, `app.py`, etc., or paste the code from the repository once created.

## Status (implementation)

The repository now includes runnable modules: [`config.py`](config.py), [`config.json.example`](config.json.example), [`train.py`](train.py), [`inference_baseline.py`](inference_baseline.py), [`inference_openclip.py`](inference_openclip.py) (with download-error handling and in-process model cache), [`evaluate.py`](evaluate.py), [`app.py`](app.py), [`utils/`](utils/), [`scripts/create_demo_video.py`](scripts/create_demo_video.py), [`data/demo/expected_output_example.txt`](data/demo/expected_output_example.txt), [`requirements.txt`](requirements.txt), [`README.md`](README.md).

Use a **Python 3.11** venv if you need to match the original spec (`py -3.11 -m venv .venv` on Windows).

## Additions (user request)

### 1. CONFIG (`config.py` + optional `config.json`)

- **Single source of truth**: [`config.py`](config.py) defines `AppConfig` with:
  - `train_fps`, `inference_fps`
  - `similarity_threshold`
  - `smoothing_sigma_frames` (Gaussian sigma in **frames** for 1D smoothing)
  - `batch_size`, `num_epochs`, `learning_rate`, `train_val_split`, `num_workers`
  - `min_segment_seconds`, `merge_gap_seconds`
  - `baseline_checkpoint`, `baseline_config_name`
  - `openclip_model_name`, `openclip_pretrained`
  - `demo_video_path`, `expected_output_example_path`
  - `max_frames_per_video`, `frame_resize_max_side`
  - `speaking_class_keywords` (tuple; overridable via JSON list)
- **Optional override**: `config.json` in the project root merged by `load_config()`; ship `config.json.example` via `save_config_template()`.

### 2. Demo video and expected output

- **`scripts/create_demo_video.py`**: creates a short synthetic MP4 (OpenCV) under `data/demo/demo.mp4` (configurable path).
- **`data/demo/expected_output_example.txt`**: illustrative example of segment list format and notes (not exact numerical guarantees for synthetic video).

### 3. OpenCLIP download / load failures

- **`inference_openclip.py`** and **`app.py`**: wrap `open_clip.create_model_and_transforms` (and preprocess) in `try/except` catching:
  - `OSError`, `RuntimeError`, `urllib.error.URLError`, `ConnectionError`, `TimeoutError`
- Surface a **user-visible** Gradio message: check network, firewall, retry; suggest offline cache / manual weight placement if documented in README.

---

## Execution reminder

1. Install: `python -m venv .venv` → activate → `pip install -r requirements.txt`
2. Optional: copy `config.json.example` → `config.json` and tune FPS/threshold/sigma/paths.
3. Generate demo: `python scripts/create_demo_video.py`
4. Prepare Charades subset + train baseline → `python train.py ...`
5. Run app: `python app.py` → choose Baseline vs OpenCLIP.

---

*(Full original roadmap: see `.cursor/plans/video_moment_retrieval_plan_0885c1d7.plan.md`.)*

# Video moment retrieval (CPU, Charades baseline + OpenCLIP)

Two-phase **local** system: (1) lightweight **MobileNetV3-small** baseline trained on a **Charades** subset with weak **speaking** labels; (2) **OpenCLIP ViT-B/16** inference-only retrieval with prompt ensembling and temporal smoothing.

## Requirements

- Python **3.11**
- CPU only (Ryzen 7 + 16 GB RAM is enough for small subsets)
- Optional: **FFmpeg** on PATH for problematic codecs (OpenCV is used first)

## Install

```powershell
cd "c:\Users\Sasi Kiran\Desktop\final DL project"
python -m venv .venv
.\.venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Configuration

- Defaults live in [`config.py`](config.py) (`train_fps`, `inference_fps`, `similarity_threshold`, `smoothing_sigma_frames`, `batch_size`, model paths, etc.).
- Optional overrides: copy `config.json.example` to `config.json` and edit (merged at runtime by `load_config()`).

## Prepare Charades subset

1. Download Charades annotations (CSV + `Charades_v1_classes.txt`) from the [Charades site](https://prior.allenai.org/projects/charades).
2. Place:
   - `data/charades/annotations/Charades_v1_train.csv`
   - `data/charades/annotations/Charades_v1_classes.txt`
3. Place 480p videos as `data/charades/videos/{id}.mp4`.
4. Create `data/charades/subset_100.txt` with one video id per line (about 100 lines).

Verify paths:

```powershell
python train.py --verify_only
```

## Demo video (no dataset)

```powershell
python scripts/create_demo_video.py
```

Creates `data/demo/demo.mp4`. See `data/demo/expected_output_example.txt` for an **illustrative** output shape (real segments depend on content and thresholds).

## Train baseline

```powershell
python train.py --data_root data/charades --subset subset_100.txt
```

Saves `models/baseline.pt` and `models/baseline_train_config.json` when validation F1 improves.

### Verify checkpoint

```powershell
python -c "import torch; from pathlib import Path; from config import load_config; c=load_config(); p=c.resolve(c.baseline_checkpoint); print(p, p.stat().st_size); print(torch.load(p, map_location='cpu', weights_only=False).keys())"
```

(On older PyTorch, omit `weights_only=False`.)

## Evaluate

```powershell
python evaluate.py --data_root data/charades
```

## Launch UI

```powershell
python app.py
```

Open `http://127.0.0.1:7860`. Choose **Baseline** vs **OpenCLIP**, set FPS / threshold / smoothing.

- **Baseline**: binary speaking detector (Charades weak labels); free-text query is **informational only**.
- **OpenCLIP**: uses your **query**; requires **non-empty** query.

### If OpenCLIP download fails

You will see a clear error in the UI (and logs): check internet, firewall, VPN, or retry. Weights download once into the OpenCLIP/torch cache.

### If no segments are returned

Lower **threshold**, adjust **FPS** / **smoothing**, or change the query (OpenCLIP).

## Metrics (short)

- **Accuracy / precision / recall / F1**: frame-level on sampled times vs weak labels (evaluate script).
- **Temporal IoU**: greedy match of predicted segments to GT speaking intervals (subset-dependent).

## Project layout

- `config.py` — constants + optional `config.json`
- `train.py` — baseline training
- `inference_baseline.py`, `inference_openclip.py`
- `evaluate.py`
- `app.py` — Gradio
- `utils/` — video, Charades labels, segments, metrics
- `scripts/create_demo_video.py`


---
name: Video Moment Retrieval Plan
overview: A single markdown specification (PROJECT_PLAN.md) for a CPU-only, two-phase (baseline CNN + OpenCLIP) video moment retrieval system with Gradio UI, Charades subset training for binary "speaking" detection, and full evaluation/metrics documentation—ready to implement after approval.
todos:
  - id: write-project-plan-md
    content: "After approval: save plan as PROJECT_PLAN.md at project root"
    status: pending
  - id: implement-utils-data
    content: Implement video_io, charades weak labels, segments, metrics, logging
    status: pending
  - id: implement-train-baseline
    content: train.py + lightweight CNN checkpoint + config JSON
    status: pending
  - id: implement-inference
    content: inference_baseline.py and inference_openclip.py with shared postprocess
    status: pending
  - id: implement-eval-app
    content: evaluate.py, app.py Gradio, README, requirements.txt
    status: pending
isProject: false
---

# PROJECT_PLAN.md (complete specification)

This document is the authoritative plan for implementing the project. After you approve, it should be saved as `[PROJECT_PLAN.md](c:\Users\Sasi Kiran\Desktop\final DL project\PROJECT_PLAN.md)` at the repo root (implementation of code comes in a follow-up step).

---

## 1. Goals and non-goals

**Goals**

- Local **localhost** web app (prefer **Gradio**) with: video upload, text query, submit, output as **timestamp segments** (optionally with confidence).
- **Two modes**: (A) **baseline** model trained on a **Charades** subset for binary **speaking vs not-speaking** moments; (B) **OpenCLIP ViT-B/16** inference-only retrieval with prompt ensembling, similarity smoothing, thresholding, and segment grouping.
- **CPU-only**, **Python 3.11**, **PyTorch**, practical on **Ryzen 7 + 16 GB RAM**.
- Complete modular layout: `[app.py](c:\Users\Sasi Kiran\Desktop\final DL project\app.py)`, `[train.py](c:\Users\Sasi Kiran\Desktop\final DL project\train.py)`, `[inference_baseline.py](c:\Users\Sasi Kiran\Desktop\final DL project\inference_baseline.py)`, `[inference_openclip.py](c:\Users\Sasi Kiran\Desktop\final DL project\inference_openclip.py)`, `[evaluate.py](c:\Users\Sasi Kiran\Desktop\final DL project\evaluate.py)`, `[data/](c:\Users\Sasi Kiran\Desktop\final DL project\data)`, `[models/](c:\Users\Sasi Kiran\Desktop\final DL project\models)`, `[utils/](c:\Users\Sasi Kiran\Desktop\final DL project\utils)`, `[requirements.txt](c:\Users\Sasi Kiran\Desktop\final DL project\requirements.txt)`, `[README.md](c:\Users\Sasi Kiran\Desktop\final DL project\README.md)`.
- **Lighthouse-inspired** logic (simplified): encode video moments and text into a comparable space, score temporal locations, produce segments—not a full replication of LINE Lighthouse.

**Non-goals**

- No cloud APIs, no GPU requirement, no giant video transformers or multi-day training.
- No downloading the full Charades corpus in code; user supplies **480p videos + official CSVs** and a **~100 video** list.

---

## 2. Relation to LINE Lighthouse (conceptual)

[Lighthouse](https://github.com/line/lighthouse)-style systems typically combine **video encoding**, **text encoding**, and **temporal grounding** to retrieve intervals. This project **narrows** that to:

- **Phase 1**: Supervised **frame/clips** labeled speaking/not-speaking from Charades intervals → lightweight **frame encoder + temporal pooling** → binary **segment scores** over time (query is fixed to "speaking" semantics at training; at inference the UI can still accept text but baseline is **semantically tied** to that training objective—see §5.4).
- **Phase 2**: **OpenCLIP** aligns **frames** and **arbitrary text** in a **shared embedding space**; similarity over time replaces learned class heads—**true open-vocabulary** moment search for queries like "person speaking".

```mermaid
flowchart LR
  subgraph phase1 [Phase1_Baseline]
    V1[Video]
    F1[Frame_sample_CPU]
    E1[Small_CNN_MLP]
    S1[Binary_scores]
    G1[Smooth_threshold_group]
    T1[Timestamps]
  end
  subgraph phase2 [Phase2_OpenCLIP]
    V2[Video]
    F2[Frame_sample_CPU]
    E2[ViT-B16_image_text]
    Sim[Cosine_similarity]
    G2[Smooth_threshold_group]
    T2[Timestamps]
  end
  Q[Text_query] --> E2
  V1 --> F1 --> E1 --> S1 --> G1 --> T1
  V2 --> F2 --> E2 --> Sim --> G2 --> T2
```



---

## 3. Final folder structure (target)

```
project/
  app.py                 # Gradio: upload, query, mode, FPS, outputs
  train.py               # CLI: preprocess index, train, save checkpoint
  inference_baseline.py  # Load baseline, run segments (+ optional query ignored or logged)
  inference_openclip.py  # OpenCLIP pipeline: prompts, similarity, smooth, segments
  evaluate.py            # Metrics on held-out Charades subset or saved preds
  requirements.txt
  README.md
  PROJECT_PLAN.md        # This document (optional but recommended)
  data/
    charades/            # User-placed: videos, CSVs, optional subset list
    README.md            # Short pointer: where to put files (in README main doc to avoid duplication if you prefer)
  models/                # Saved .pt checkpoints (gitignored)
  utils/
    video_io.py          # FFmpeg/OpenCV extract, safe FPS, memory caps
    charades_labels.py   # Parse CSV, map actions to speaking mask
    segments.py          # Smooth, threshold, group, format HH:MM:SS
    metrics.py           # Precision, recall, F1, acc, temporal IoU helpers
    logging_config.py    # Readable structured logs
```

Optional splits: `utils/model_baseline.py` (network definition) if `train.py` grows large.

---

## 4. Charades dataset usage

**What the user downloads (manual)**

- From [Charades](https://prior.allenai.org/projects/charades): **annotation zip** (contains `Charades_v1_train.csv`, `Charades_v1_test.csv`, `Charades_v1_classes.txt`, etc.).
- **480p video set** (user-chosen mirror; filenames must match `id` in CSV, typically `{id}.mp4`).
- Create a **subset manifest** (e.g. `data/charades/subset_100.txt`) listing **100 video ids** (one per line) present on disk.

**Official CSV fields (per README)** include `id`, `actions` as semicolon-separated `**class start end`** triplets (e.g. `c092 11.90 21.20`), and `length`.

**Weak labeling for "speaking" (explicit and auditable)**

- Charades has **157 action classes** (`c000`… in `Charades_v1_classes.txt`); there is **no single official "speaking" bit**.
- **Procedure** (to implement in `utils/charades_labels.py` with comments):
  1. Load `Charades_v1_classes.txt` and build `class_id -> description`.
  2. Define a **keyword set** for speech-related actions, e.g. `{talk, speaking, conversation, phone, laughing}` (tuned after inspecting class names—implementation will **print** matched classes once for transparency).
  3. For each training row in the subset, parse `actions`; any interval whose **class** matches the speaking set contributes **positive** time ranges; merge overlaps.
  4. **Negative** frames/clips: sampled from video timeline **outside** merged positive intervals (and optionally a minimum gap from positives to avoid label noise).
  5. If a video has **no** positive intervals: either **exclude** from training or treat entire video as negative-only clips (config flag; default **exclude** for cleaner binary training).
- **Validation**: log count of videos with at least one positive interval; warn if very low.

**Preprocessing for training**

- For each video in subset: extract frames at **training FPS** (e.g. 4–8 FPS configurable) with **streaming** (batch of N frames → model → discard) to respect RAM.
- Assign each sampled frame time `t` a label: **1** if `t` falls in any merged positive interval, else **0** (or use **clip-level** labels over short windows for stability).
- **Train/val split**: e.g. 80/20 **by video id** (not by frame) to reduce leakage.

---

## 5. Phase 1: Baseline model (CPU training)

**Architecture (lightweight)**

- **Backbone**: Small CNN (e.g. **MobileNetV3-small** or **EfficientNet-B0** from `torchvision`) or a compact custom CNN—frozen partially optional for speed.
- **Head**: Binary classifier after **global average pooling** on frame features.
- **Temporal aggregation (inference)**: Per-frame logits/probs at sample FPS; optional **1D moving average** over scores (shared smoothing module with phase 2 where sensible).
- **Loss**: `BCEWithLogitsLoss` (or focal if severe imbalance—start simple).

**Training pipeline (`train.py`)**

- CLI args: `--data_root`, `--subset_list`, `--epochs`, `--batch_size`, `--lr`, `--train_fps`, `--num_workers` (0 on Windows if needed), `--output_path` under `models/`.
- Steps: validate files → build dataset → train → **save** `state_dict` + training config JSON alongside.
- **Evaluation during training**: periodic val **frame accuracy**; save best F1 checkpoint.

**Inference (`inference_baseline.py`)**

- Load weights; run frame-wise positive probability; **smooth → threshold → merge** into segments; return `[(start, end, confidence), ...]`.
- **Query text**: Baseline is trained for **speaking vs not**; if query is not speech-related, **document** behavior: either ignore text and run speaking detector, or compare query embedding later—**recommended**: **always run speaking detector** and log that query is informational only unless you add a second head (out of scope). README must state this clearly.

---

## 6. Phase 2: OpenCLIP optimized inference (no training)

**Model**: `open_clip` **ViT-B/16** pretrained weights (downloaded on first run—acceptable one-time weight pull; not a separate huge dataset).

**Prompt ensembling**

- For user query `q`, build templates, e.g. `a photo of {q}`, `a video frame showing {q}`, `{q}`, etc.; **L2-normalize** text embeddings and **average** then renormalize (or average similarities—pick one and document).

**Pipeline (`inference_openclip.py`)**

1. Extract frames at **inference FPS** (UI slider).
2. **Image embeddings** for each frame; **text embedding** from ensemble.
3. **Cosine similarity** per frame → time series `s[t]`.
4. **Smooth**: moving average or Gaussian kernel (width configurable); **defaults** chosen to reduce flicker.
5. **Threshold**: global default (e.g. percentile or fixed 0.25–0.35 on similarity scale—tune empirically); optional **per-video** normalization (e.g. z-score) for long videos.
6. **Group**: consecutive frames above threshold → segments; **minimum duration** (e.g. 0.5–1.0s) to drop noise.
7. **Timestamps**: `frame_index / fps` with **inclusive/exclusive** rules documented; format `HH:MM:SS` in UI.

**Stability**

- Merge segments separated by gaps **< merge_gap_seconds**.
- Cap **max frames** for very long videos (stride increase) with log message.

---

## 7. Gradio UI (`app.py`)

- Inputs: **video file**, **text query**, **mode** (radio: Baseline / OpenCLIP), **FPS** (slider), optional **threshold** (OpenCLIP), optional **smoothing window**.
- Output: **markdown or JSON-like text** listing segments and confidences; **status** for edge cases.
- **Logging**: use Python `logging` to console with stages: load model, extract frames, infer, post-process.

---

## 8. Evaluation (`evaluate.py` + `utils/metrics.py`)

**Ground truth for baseline task**

- From Charades merged **speaking** intervals on the **val** split (same weak labeling).

**Frame-level metrics** (for baseline binary classifier on sampled times)

- **Accuracy**: fraction of sampled frame labels correctly predicted.
- **Precision / Recall / F1** for **positive class** (speaking): standard definitions from TP/FP/FN on frames (or clips).

**Temporal / segment metrics**

- Convert predictions to binary **mask** over a uniform grid (e.g. 100 ms bins) on `[0, duration]`.
- **Temporal IoU**: for each predicted segment matched to GT (greedy by IoU or Hungarian optional—keep **greedy** for simplicity), report mean IoU; also **mIoU** over dataset.
- Optional: **detection mAP** is heavier; **not required** for v1; document omission.

**Comparing baseline vs OpenCLIP**

- Run both on same **held-out** videos with **same FPS** where possible.
- For OpenCLIP, **automatic GT for arbitrary text** is not in Charades; comparison options:
  - **A**: Fix query to **speech-related** prompts and approximate GT using same weak labels (fair for "person speaking").
  - **B**: Report **qualitative** + **timing** only for OpenCLIP on open queries.
- README will state **A** as default comparison protocol.

**Efficiency metrics**

- Wall-clock **inference seconds per video**; **peak RSS** optional via `psutil` if acceptable dependency else omit.

---

## 9. Edge cases (required behaviors)


| Case                        | Behavior                                                                                                    |
| --------------------------- | ----------------------------------------------------------------------------------------------------------- |
| Empty query                 | Block submit; show message; OpenCLIP may treat as error; baseline can still run speaking-only if documented |
| Invalid / unreadable video  | Catch OpenCV/FFmpeg errors; user-facing message; log traceback path                                         |
| Very short video            | If duration < min segment or < 1 frame at FPS: return "no segments" + explanation                           |
| No matching segments        | Return empty list message + suggestion to lower threshold (OpenCLIP)                                        |
| Multiple disjoint segments  | Grouping returns many intervals; UI lists all                                                               |
| Long video                  | Stride / max frames / chunked read; log when subsampling                                                    |
| Memory                      | Stream frames; small batch; `torch.no_grad()`; optional `gc.collect()` between videos                       |
| Missing annotations / files | Skip with warning; if no training samples → abort train with clear error                                    |
| Model file missing          | UI/eval exits with instructive path to `train.py`                                                           |
| Frame extraction failure    | Same as invalid video; distinguish "codec not supported" if possible                                        |


---

## 10. Dependencies (`requirements.txt` strategy)

- `torch` (CPU wheel), `torchvision`, `open-clip-torch`, `gradio`, `opencv-python-headless`, `numpy`, `pandas`, `tqdm`, `scikit-learn` (metrics, optional splits).
- **FFmpeg**: document **system** install for robust decoding (Windows: `winget` or PATH); Python can call `ffmpeg` subprocess as fallback if OpenCV fails.

---

## 11. Python 3.11 and install/run commands (for README later)

**Install (venv)**

```text
python -m venv .venv
.venv\Scripts\activate   # Windows
pip install --upgrade pip
pip install -r requirements.txt
```

**Prepare Charades subset**

1. Place videos under `data/charades/videos/`.
2. Place `Charades_v1_train.csv` (and optionally test) under `data/charades/annotations/`.
3. Write `subset_100.txt` with 100 ids.
4. Run a future `python train.py --verify_only` (or `scripts/verify_data.py`) to list missing files.

**Train**

```text
python train.py --data_root data/charades --subset subset_100.txt --out models/baseline.pt
```

**Evaluate**

```text
python evaluate.py --checkpoint models/baseline.pt --val_subset ...
```

**Launch app**

```text
python app.py
```

Browser: `http://127.0.0.1:7860` (default Gradio).

---

## 12. Verification checklists

**Model saved correctly**

- File exists under `models/`; `torch.load` loads `state_dict` keys matching model; run one forward on dummy tensor; checksum/size noted in README.

**Subset prepared correctly**

- Number of lines in manifest == existing files; sample row from CSV parses; at least N videos with positive speech labels (logged).

**UI mode switch**

- Radio changes which inference module is called; log line includes mode name.

**No predicted segments**

- Show: "No segments above threshold" + suggest adjusting threshold/FPS for OpenCLIP; for baseline suggest training/val calibration.

---

## 13. Metrics reference (for README "Metrics section")

- **Accuracy**: \text{ACC} = \frac{TP+TN}{TP+TN+FP+FN} on frames/clips.
- **Precision**: P = \frac{TP}{TP+FP}; **Recall**: R = \frac{TP}{TP+FN}; **F1**: \frac{2PR}{P+R}.
- **Timestamp / temporal IoU**: Intersection length of predicted and GT intervals over union; average over pairs; report **mean** and **std**.
- **Inference time**: `time.perf_counter()` around load + infer + post-process.

---

## 14. Risks and mitigations

- **Weak labels noisy**: merge intervals, keyword audit, exclude ambiguous videos.
- **OpenCLIP CPU slow**: reduce FPS, resize frames to CLIP input size early, use `float32` and batch frames moderately.
- **Windows path issues**: use `pathlib` everywhere.

---

## 15. Implementation order (when coding starts)

1. `utils/video_io.py`, `utils/segments.py`, `utils/logging_config.py`
2. `utils/charades_labels.py` + small test print of matched classes
3. Baseline model + `train.py` + checkpoint
4. `inference_baseline.py`
5. `inference_openclip.py`
6. `evaluate.py` + `utils/metrics.py`
7. `app.py` + `README.md` + `requirements.txt`

---

This plan is sufficient to implement the full project without scope drift; the only product artifact requested **now** is saving this content as `**PROJECT_PLAN.md`** after your confirmation (implementation of Python files is a separate step).
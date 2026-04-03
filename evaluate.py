"""Evaluate baseline on validation split: frame metrics + temporal IoU on segments."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import load_config
from models.baseline_net import build_model
from train import FrameAtTimeDataset, build_samples_for_split, load_csv_rows
from utils.charades_labels import (
    load_class_descriptions,
    positive_speaking_intervals_for_video,
    speaking_class_ids,
)
from utils.logging_config import get_logger
from utils.metrics import frame_classification_metrics, temporal_iou_sets
from inference_baseline import run_baseline_on_video

log = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=Path, default=Path("data/charades"))
    parser.add_argument("--annotations", type=str, default="Charades_v1_train.csv")
    parser.add_argument("--classes_file", type=str, default="Charades_v1_classes.txt")
    parser.add_argument("--videos_subdir", type=str, default="videos")
    parser.add_argument("--train_config", type=str, default="models/baseline_train_config.json")
    args = parser.parse_args()

    cfg = load_config()
    cfg_path = cfg.resolve(args.train_config)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing {cfg_path}. Train the baseline first.")

    meta = json.loads(cfg_path.read_text(encoding="utf-8"))
    val_ids = meta.get("val_ids") or []
    ann = args.data_root / "annotations" / args.annotations
    cls_path = args.data_root / "annotations" / args.classes_file
    video_dir = args.data_root / args.videos_subdir
    rows = load_csv_rows(ann)
    desc = load_class_descriptions(cls_path)
    speaking_ids = speaking_class_ids(desc, cfg.speaking_class_keywords)

    val_samples = build_samples_for_split(
        list(val_ids), rows, video_dir, speaking_ids, cfg, require_positive=False
    )
    if not val_samples:
        raise RuntimeError("No validation samples.")

    ds = FrameAtTimeDataset(val_samples, cfg)
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)

    device = torch.device("cpu")
    ckpt_path = cfg.resolve(cfg.baseline_checkpoint)
    mdl = build_model(num_classes=1, pretrained=True).to(device)
    try:
        blob = torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:
        blob = torch.load(ckpt_path, map_location=device)
    mdl.load_state_dict(blob["state_dict"])
    mdl.eval()

    ys: list[int] = []
    ps: list[int] = []
    with torch.no_grad():
        for xb, yb in tqdm(loader, desc="eval_frames"):
            xb = xb.to(device)
            logits = mdl(xb)
            prob = torch.sigmoid(logits).cpu().numpy().ravel()
            pred = (prob >= 0.5).astype(int)
            ys.extend(yb.numpy().astype(int).tolist())
            ps.extend(pred.tolist())

    fm = frame_classification_metrics(np.array(ys), np.array(ps))
    log.info("Frame metrics: %s", fm)

    ious: list[float] = []
    for vid in val_ids:
        row = rows.get(vid)
        if not row:
            continue
        vp = video_dir / f"{vid}.mp4"
        if not vp.is_file():
            continue
        gt = positive_speaking_intervals_for_video(row.get("actions") or "", speaking_ids)
        pred_segs, _ = run_baseline_on_video(vp, cfg=cfg)
        pred_iv = [(a, b) for a, b, _ in pred_segs]
        ious.append(temporal_iou_sets(pred_iv, gt))
    mean_iou = float(np.mean(ious)) if ious else 0.0
    log.info("Mean temporal IoU (greedy): %s over %s videos", mean_iou, len(ious))
    print(json.dumps({"frame_metrics": fm, "mean_temporal_iou": mean_iou, "videos_evaluated": len(ious)}, indent=2))


if __name__ == "__main__":
    main()

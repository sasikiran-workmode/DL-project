"""Train baseline MobileNetV3-small binary speaking detector on Charades subset (CPU)."""
from __future__ import annotations

import argparse
import csv
import json
import logging
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from config import AppConfig, load_config, save_config_template
from models.baseline_net import build_model
from utils.charades_labels import (
    load_class_descriptions,
    positive_speaking_intervals_for_video,
    speaking_class_ids,
    label_for_time,
)
from utils.logging_config import get_logger
from utils.metrics import frame_classification_metrics
from utils.video_io import resize_frame_max_side

log = get_logger(__name__)


def read_subset(path: Path) -> list[str]:
    ids = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            ids.append(line)
    return ids


def load_csv_rows(csv_path: Path) -> dict[str, dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            rows[row["id"]] = row
    return rows


def build_samples_for_split(
    video_ids: list[str],
    csv_rows: dict[str, dict[str, str]],
    video_dir: Path,
    speaking_ids: set[str],
    cfg: AppConfig,
    require_positive: bool,
) -> list[tuple[Path, float, int]]:
    samples: list[tuple[Path, float, int]] = []
    for vid in video_ids:
        row = csv_rows.get(vid)
        if not row:
            log.warning("Missing CSV row for id=%s", vid)
            continue
        vp = video_dir / f"{vid}.mp4"
        if not vp.is_file():
            log.warning("Missing video file: %s", vp)
            continue
        try:
            length = float(row.get("length") or 0.0)
        except ValueError:
            length = 0.0
        if length <= 0.1:
            log.warning("Bad length for %s", vid)
            continue
        pos = positive_speaking_intervals_for_video(row.get("actions") or "", speaking_ids)
        if require_positive and not pos:
            continue
        step = 1.0 / max(cfg.train_fps, 1e-6)
        t = 0.0
        while t < length:
            y = label_for_time(t, pos)
            samples.append((vp, float(t), y))
            t += step
    return samples


class FrameAtTimeDataset(Dataset):
    def __init__(self, samples: list[tuple[Path, float, int]], cfg: AppConfig):
        self.samples = samples
        self.cfg = cfg
        import torchvision.transforms as T

        self.norm = T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        import cv2

        path, t, y = self.samples[idx]
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"open failed {path}")
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, bgr = cap.read()
        cap.release()
        # Fallback frame if decode fails
        target_side = int(self.cfg.frame_resize_max_side)
        if target_side <= 0:
            target_side = 320
        if not ok or bgr is None:
            bgr = np.zeros((target_side, target_side, 3), dtype=np.uint8)

        # Resize while preserving aspect ratio, then pad to fixed square size
        bgr = resize_frame_max_side(bgr, target_side)
        h, w = bgr.shape[:2]
        pad_bottom = max(0, target_side - h)
        pad_right = max(0, target_side - w)
        if pad_bottom or pad_right:
            bgr = cv2.copyMakeBorder(
                bgr,
                0,
                pad_bottom,
                0,
                pad_right,
                cv2.BORDER_CONSTANT,
                value=(0, 0, 0),
            )
        rgb = bgr[:, :, ::-1].copy()
        x = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        x = self.norm(x)
        return x, torch.tensor(y, dtype=torch.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=Path, default=Path("data/charades"))
    parser.add_argument("--annotations", type=str, default="Charades_v1_train.csv")
    parser.add_argument("--classes_file", type=str, default="Charades_v1_classes.txt")
    parser.add_argument("--videos_subdir", type=str, default="videos")
    parser.add_argument("--subset", type=str, default="subset_100.txt")
    parser.add_argument("--verify_only", action="store_true")
    args, _rest = parser.parse_known_args()
    cfg = load_config()

    ann = args.data_root / "annotations" / args.annotations
    cls_path = args.data_root / "annotations" / args.classes_file
    subset_path = args.data_root / args.subset
    video_dir = args.data_root / args.videos_subdir

    if not ann.is_file():
        raise FileNotFoundError(f"Missing annotations CSV: {ann}")
    if not cls_path.is_file():
        raise FileNotFoundError(f"Missing classes file: {cls_path}")
    if not subset_path.is_file():
        raise FileNotFoundError(f"Missing subset list: {subset_path}")

    save_config_template()

    ids = read_subset(subset_path)
    rows = load_csv_rows(ann)
    desc = load_class_descriptions(cls_path)
    speaking_ids = speaking_class_ids(desc, cfg.speaking_class_keywords)

    present = [i for i in ids if (video_dir / f"{i}.mp4").is_file()]
    log.info("Subset ids=%d, videos present on disk=%d", len(ids), len(present))
    if args.verify_only:
        return

    random.seed(42)
    random.shuffle(present)
    n = len(present)
    n_val = max(1, int(round(n * cfg.train_val_split)))
    val_ids = set(present[:n_val])
    train_ids = [x for x in present if x not in val_ids]

    train_samples = build_samples_for_split(
        train_ids, rows, video_dir, speaking_ids, cfg, require_positive=False
    )
    val_samples = build_samples_for_split(val_ids, rows, video_dir, speaking_ids, cfg, require_positive=False)

    if len(train_samples) == 0:
        raise RuntimeError("No training samples. Check subset, videos, and CSV alignment.")

    train_ds = FrameAtTimeDataset(train_samples, cfg)
    val_ds = FrameAtTimeDataset(val_samples, cfg) if val_samples else train_ds

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
    )
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)

    device = torch.device("cpu")
    model = build_model(num_classes=1, pretrained=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
    loss_fn = nn.BCEWithLogitsLoss()

    best_f1 = -1.0
    out_path = cfg.resolve(cfg.baseline_checkpoint)
    cfg_out = cfg.resolve(cfg.baseline_config_name)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(cfg.num_epochs):
        model.train()
        total_loss = 0.0
        for xb, yb in tqdm(train_loader, desc=f"train e{epoch+1}"):
            xb = xb.to(device)
            yb = yb.to(device).unsqueeze(1)
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            total_loss += float(loss.item())

        model.eval()
        ys: list[int] = []
        ps: list[int] = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                logits = model(xb)
                prob = torch.sigmoid(logits).cpu().numpy().ravel()
                pred = (prob >= 0.5).astype(int)
                ys.extend(yb.numpy().astype(int).tolist())
                ps.extend(pred.tolist())
        m = frame_classification_metrics(np.array(ys), np.array(ps))
        log.info("epoch %s val metrics: %s", epoch + 1, m)
        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            torch.save({"state_dict": model.state_dict(), "metrics": m, "epoch": epoch}, out_path)
            with open(cfg_out, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "train_ids": train_ids,
                        "val_ids": list(val_ids),
                        "classes_keywords": list(cfg.speaking_class_keywords),
                        "best_f1": best_f1,
                    },
                    f,
                    indent=2,
                )
            log.info("saved checkpoint to %s", out_path)

    log.info("done. best_f1=%s", best_f1)


if __name__ == "__main__":
    main()

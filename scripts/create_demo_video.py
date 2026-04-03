"""Create a tiny synthetic MP4 for smoke tests (no external download)."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from config import load_config


def main() -> None:
    cfg = load_config()
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=str, default=None)
    p.add_argument("--seconds", type=float, default=6.0)
    p.add_argument("--fps", type=float, default=12.0)
    args = p.parse_args()
    out = Path(args.out or cfg.demo_video_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    w, h = 320, 240
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(out), fourcc, args.fps, (w, h))
    n = int(args.seconds * args.fps)
    for i in range(n):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[:, :] = (40, 40, 40)
        cv2.putText(frame, f"demo {i}", (20, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 2)
        vw.write(frame)
    vw.release()
    print("wrote", out.resolve())


if __name__ == "__main__":
    main()

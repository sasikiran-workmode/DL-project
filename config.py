"""Central configuration; optional config.json overrides (see load_config)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


@dataclass
class AppConfig:
    train_fps: float = 6.0
    inference_fps: float = 2.0
    batch_size: int = 8
    num_epochs: int = 15
    learning_rate: float = 1e-3
    train_val_split: float = 0.2
    num_workers: int = 0
    similarity_threshold: float = 0.22
    smoothing_sigma_frames: float = 2.0
    min_segment_seconds: float = 0.6
    merge_gap_seconds: float = 0.35
    baseline_checkpoint: str = "models/baseline.pt"
    baseline_config_name: str = "models/baseline_train_config.json"
    openclip_model_name: str = "ViT-B-16"
    openclip_pretrained: str = "openai"
    demo_video_path: str = "data/demo/demo.mp4"
    expected_output_example_path: str = "data/demo/expected_output_example.txt"
    max_frames_per_video: int = 12000
    frame_resize_max_side: int = 320
    speaking_class_keywords: tuple[str, ...] = (
        "talk",
        "speak",
        "conversation",
        "laugh",
        "phone",
        "whisper",
        "sing",
    )
    extra: dict = field(default_factory=dict)

    def resolve(self, p: str | Path) -> Path:
        path = Path(p)
        return path if path.is_absolute() else PROJECT_ROOT / path


def load_config(path: Path | None = None) -> AppConfig:
    cfg = AppConfig()
    json_path = path or (PROJECT_ROOT / "config.json")
    if json_path.is_file():
        with open(json_path, encoding="utf-8") as f:
            data = json.load(f)
        known = {f.name for f in AppConfig.__dataclass_fields__.values()}
        for k, v in data.items():
            if k == "extra":
                cfg.extra.update(v if isinstance(v, dict) else {})
            elif k in known and k != "speaking_class_keywords":
                setattr(cfg, k, v)
            elif k == "speaking_class_keywords" and isinstance(v, list):
                cfg.speaking_class_keywords = tuple(v)
        cfg.extra.setdefault("_loaded_from", str(json_path))
    return cfg


def save_config_template(path: Path | None = None) -> None:
    out = path or (PROJECT_ROOT / "config.json.example")
    cfg = AppConfig()
    d = asdict(cfg)
    d["speaking_class_keywords"] = list(cfg.speaking_class_keywords)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=2)
        f.write("\n")

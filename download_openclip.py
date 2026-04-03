#!/usr/bin/env python3
"""Download OpenCLIP ViT-B-16 model manually to avoid UI interruptions."""
import os
from pathlib import Path
from huggingface_hub import hf_hub_download

# Model details from config.py defaults
model_name = "ViT-B-16"
pretrained = "openai"
repo_id = "timm/vit_base_patch16_clip_224.openai"
filename = "open_clip_model.safetensors"

# Default cache dir (adjust if needed)
cache_dir = Path.home() / ".cache" / "huggingface" / "hub"

print(f"Downloading {filename} from {repo_id} to {cache_dir} (resume enabled)...")
try:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        cache_dir=cache_dir,
        resume_download=True,
    )
    print(f"Downloaded successfully: {path}")
except KeyboardInterrupt:
    print("Download interrupted by user (KeyboardInterrupt). You can rerun this script to resume.")
except Exception as e:
    print(f"Download failed: {e}")
    print("Check your internet connection, firewall/antivirus, or try again later.")
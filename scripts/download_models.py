#!/usr/bin/env python3
"""Download required Magenta RealTime 3 and MiniCPM5-2B model weights into expected folders.

Usage:
    python scripts/download_models.py            # Download from huggingface.co
    python scripts/download_models.py --mirror   # Download from hf-mirror.com (China mirror)
    python scripts/download_models.py --only-minicpm
"""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent

MRT3_FILES = [
    "resources/musiccoca/audio_preprocessor.tflite",
    "resources/musiccoca/mapper.tflite",
    "resources/musiccoca/music_encoder.tflite",
    "resources/musiccoca/pretrained_vector_quantizer.tflite",
    "resources/musiccoca/spm.model",
    "resources/musiccoca/text_encoder.tflite",
    "resources/spectrostream/decoder.safetensors",
    "resources/spectrostream/encoder.safetensors",
    "resources/spectrostream/quantizer.safetensors",
    "checkpoints/mrt3_base.safetensors",
]

MINICPM_REPO = "openbmb/MiniCPM5-2B-GGUF"
MINICPM_FILE = "MiniCPM5-2B-Q4_K_M.gguf"


def download_file(url: str, dst: pathlib.Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"[GET] {url}\n   -> {dst}")
    cmd = ["curl", "-L", "-C", "-", "--retry", "5", "--retry-delay", "2", "-o", str(dst), url]
    res = subprocess.run(cmd)
    if res.returncode != 0:
        raise RuntimeError(f"Download failed ({res.returncode}): {url}")
    size_mb = dst.stat().st_size / (1024 * 1024)
    print(f"   [OK] {size_mb:.1f} MB")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download Magenta Fluid Studio model weights")
    parser.add_argument("--mirror", action="store_true", help="Use https://hf-mirror.com instead of huggingface.co")
    parser.add_argument("--only-minicpm", action="store_true", help="Only download MiniCPM5-2B-Q4_K_M.gguf")
    parser.add_argument("--only-mrt3", action="store_true", help="Only download Google Magenta RealTime 3 assets")
    args = parser.parse_args()

    host = "https://hf-mirror.com" if args.mirror else "https://huggingface.co"

    if not args.only_minicpm:
        mrt_root = ROOT / "magenta-rt-v3"
        for rel in MRT3_FILES:
            dst = mrt_root / rel
            if rel == "checkpoints/mrt3_base.safetensors" and (mrt_root / "checkpoints" / "mrt3_base_bf16.safetensors").exists():
                print("[SKIP] mrt3_base_bf16.safetensors already exists.")
                continue
            url = f"{host}/google/magenta-realtime-3/resolve/main/{rel}"
            download_file(url, dst)

    if not args.only_mrt3:
        dst = ROOT / "models" / "minicpm" / MINICPM_FILE
        url = f"{host}/{MINICPM_REPO}/resolve/main/{MINICPM_FILE}"
        download_file(url, dst)

    print("\nAll requested model files are ready!")
    print("Optional: Run `python scripts/convert_bf16.py` inside WSL2 to halve mrt3_base.safetensors (9.0GB -> 4.6GB) for 2x faster startup.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

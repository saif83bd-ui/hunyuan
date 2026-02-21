#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
decode_latents.py
-----------------

This script loads a latent `.pt` file, feeds it through the SD‑1.5 VAE,
and writes an MP4 using ffmpeg (or the `torchvision` encoder).

Install the prerequisites once:

    pip install diffusers transformers torch pillow ffmpeg-python

(You can also install `ffmpeg` via conda: `conda install -c conda-forge ffmpeg`)

"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKL
from PIL import Image
import ffmpeg
import webbrowser

# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Decode a Hunyuan latent file into an MP4."
    )
    parser.add_argument(
        "--latents",
        type=Path,
        required=True,
        help="Path to the .pt latent file.",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=Path("./results"),
        help="Where to put the output video.",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Frames per second for the MP4.",
    )
    parser.add_argument(
        "--resolution",
        type=str,
        default="720p",
        help="Target resolution: 720p, 1080p, etc.",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        help="Open the video after decoding.",
    )
    return parser.parse_args()


def _load_latents(latent_path: Path) -> torch.Tensor:
    return torch.load(latent_path, map_location="cpu")


def _decode_latents(latents: torch.Tensor) -> np.ndarray:
    """
    Returns a numpy array of shape (T, H, W, 3) in uint8 (0-255).
    """
    # 1️⃣ Load the SD‑1.5 VAE
    vae = AutoencoderKL.from_pretrained(
        "runwayml/stable-diffusion-v1-5", subfolder="vae"
    )
    vae.eval()

    with torch.no_grad():
        # Output shape: (B, C, T, H, W)
        decoded = vae.decode(latents, output_type="pt")  # tensor
        decoded = decoded.cpu()  # bring to CPU
        decoded = decoded.permute(0, 2, 3, 4, 1)  # (B, T, H, W, C)

    # 2️⃣ Convert to 0‑255 uint8
    decoded_np = decoded[0].numpy()  # (T, H, W, 3) float32, range [-1, 1]
    decoded_np = ((decoded_np + 1) / 2 * 255).clip(0, 255).astype(np.uint8)
    return decoded_np


def _resize_frames(frames: np.ndarray, resolution: str) -> np.ndarray:
    """
    Resize frames to target resolution.
    resolution: '720p' or '1080p' (hard‑coded for now).
    """
    if resolution == "720p":
        size = (1280, 720)
    elif resolution == "1080p":
        size = (1920, 1080)
    else:
        raise ValueError(f"Unsupported resolution: {resolution}")

    resized = []
    for frame in frames:
        img = Image.fromarray(frame)
        img = img.resize(size, Image.LANCZOS)
        resized.append(np.array(img))
    return np.stack(resized, axis=0)  # (T, H, W, 3)


def _write_video(frames: np.ndarray, out_path: Path, fps: int):
    """
    Uses ffmpeg to write a video.
    """
    (
        ffmpeg
        .input("pipe:", format="rawvideo", pix_fmt="rgb24", s="{}x{}".format(frames.shape[2], frames.shape[1]), r=fps)
        .output(str(out_path), pix_fmt="yuv420p", vcodec="libx264", crf=18)
        .overwrite_output()
        .run(quiet=True)
    )
    print(f"✅ Video saved to {out_path}")


def main() -> None:
    args = _parse_args()

    print("📥 Loading latents …")
    latents = _load_latents(args.latents)

    print("🚀 Decoding with SD‑1.5 VAE …")
    frames = _decode_latents(latents)

    print(f"🔍 Resizing to {args.resolution} …")
    frames = _resize_frames(frames, args.resolution)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"lion_{time.strftime('%Y%m%d-%H%M%S')}.mp4"

    print("🎬 Writing video …")
    _write_video(frames, out_path, args.fps)

    if args.open:
        print("📽️ Opening video …")
        webbrowser.open(str(out_path))


if __name__ == "__main__":
    # Ensure stdout uses UTF‑8 on Windows
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()

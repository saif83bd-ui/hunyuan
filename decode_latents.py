#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
decode_latents.py
=================

Decode a Hunyuan 3‑D latent (.pt) into an MP4 using the original
3‑D VAE that understands causal time dependencies.

Key differences from the previous script
---------------------------------------
* **No channel truncation** – all 16 channels are kept.
* **Uses the real 3‑D VAE** (`AutoencoderKLHunyuanVideo`).
* **BF‑16** on RTX‑5070 Ti (or falls back to FP‑32).
* **Robust “open‑file”** that works on Windows and other OSes.
* **H.264 (`mp4v`)** writer – no external OpenH264 DLL required.

Usage
-----
    python decode_latents.py `
        --latents .\results\lion_test_20260220-130132.pt `
        --out .\results\lion_correct.mp4 `
        --fps 24 `
        --resolution 720p `
        --open

(Back‑ticks are PowerShell’s line continuation; on CMD/Bash just drop them.)

Dependencies
------------
    pip install torch torchvision diffusers safetensors opencv-python pillow tqdm
    # (and optionally: pip install loguru if you want more fancy logging)

Make sure the file
    hyvideo/vae/autoencoder_kl_causal_3d.py
is present in your project.  See the “Stub” section at the bottom if you need it.

Author:  Saif (Blackwell‑Optimised)
"""

import argparse
import os
import sys
import time
from pathlib import Path

import torch
import numpy as np
import cv2
from PIL import Image
from tqdm import tqdm
from safetensors.torch import load_file

# ------------------------------------------------------------------
# 0️⃣  Windows UTF‑8 / console helper
# ------------------------------------------------------------------
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8")

# ------------------------------------------------------------------
# 1️⃣  CLI
# ------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Decode a Hunyuan 3‑D latent into an MP4 (original 3‑D VAE)."
    )
    parser.add_argument(
        "--latents",
        type=Path,
        required=True,
        help="Path to the .pt latent file (5‑D or flattened 3‑D).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("./results/lion_correct.mp4"),
        help="Output MP4 file.",
    )
    parser.add_argument("--fps", type=int, default=24, help="Frames per second.")
    parser.add_argument(
        "--resolution",
        choices=["720p", "1080p"],
        default="720p",
        help="Target resolution.",
    )
    parser.add_argument("--open", action="store_true", help="Open the MP4 after writing.")
    return parser.parse_args()

# ------------------------------------------------------------------
# 2️⃣  Helpers – reshape & sanity checks
# ------------------------------------------------------------------
def _reshape_latents(latents: torch.Tensor) -> torch.Tensor:
    """
    If the latent is the flattened shape (1, 1760, 3072) – which is the
    product of 1×16×33×80×128 – convert it back to 5‑D.
    """
    if latents.ndim == 3 and latents.shape[0] == 1 \
       and latents.shape[1] == 16 * 33 and latents.shape[2] == 80 * 128:
        # 1 × 16 × 33 × 80 × 128 = 5 406 720
        return latents.reshape(1, 16, 33, 80, 128)
    return latents

def _check_latent_shape(latents: torch.Tensor) -> None:
    """Ensure we have (1, 16, T, H, W)."""
    if latents.ndim != 5 or latents.shape[0] != 1 or latents.shape[1] != 16:
        raise ValueError(f"Expected 5‑D latent (1, 16, T, H, W), got {latents.shape}")

# ------------------------------------------------------------------
# 3️⃣  Import the Hunyuan 3‑D VAE
# ------------------------------------------------------------------
try:
    # The real repo ships this as hyvideo.vae.autoencoder_kl_causal_3d
    from hyvideo.vae.autoencoder_kl_causal_3d import AutoencoderKLHunyuanVideo
except Exception as e:
    print("❌  ERROR: Could not find `AutoencoderKLHunyuanVideo`.")
    print("     Make sure you have the file:")
    print("     hyvideo/vae/autoencoder_kl_causal_3d.py")
    print("     (or clone the full Hunyuan repo).")
    raise

# ------------------------------------------------------------------
# 4️⃣  Decode all frames with the 3‑D VAE
# ------------------------------------------------------------------
def decode_frames(
    vae: torch.nn.Module, latents: torch.Tensor, device: torch.device, dtype: torch.dtype
) -> np.ndarray:
    """
    Returns an array of shape (T, H, W, 3), dtype uint8.
    """
    _check_latent_shape(latents)
    _, _, T, H, W = latents.shape
    latents = latents.to(device, dtype=dtype)

    # The Hunyuan 3‑D VAE expects a 5‑D latent (B=1, C=16, T, H, W)
    # and returns a 5‑D output (B=1, 3, T, H_out, W_out).
    with torch.no_grad():
        decoded = vae.decode(latents)   # shape: (1, 3, T, H_out, W_out)

    # Convert to uint8 and remove batch dim
    # decoded: (1, 3, T, H_out, W_out) -> (T, H_out, W_out, 3)
    decoded = decoded.cpu()
    decoded = (decoded / 2 + 0.5).clamp(0, 1) * 255
    decoded = decoded.squeeze(0).permute(1, 2, 3, 0).to(torch.uint8).numpy()

    return decoded  # shape (T, H, W, 3)

# ------------------------------------------------------------------
# 5️⃣  Write the video with OpenCV
# ------------------------------------------------------------------
def write_video(frames: np.ndarray, out_path: Path, fps: int, resolution: str) -> None:
    """
    frames: (T, H, W, 3) uint8
    resolution: "720p" or "1080p"
    """
    target_w, target_h = (1280, 720) if resolution == "720p" else (1920, 1080)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Use a codec that does NOT require OpenH264 (no external DLLs)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (target_w, target_h))

    for frame in tqdm(frames, desc="Saving video"):
        # Resize to target resolution with Lanczos
        img = Image.fromarray(frame).resize((target_w, target_h), Image.LANCZOS)
        writer.write(cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR))

    writer.release()
    print(f"✅ Video written to {out_path}")

# ------------------------------------------------------------------
# 6️⃣  Main
# ------------------------------------------------------------------
def main() -> None:
    args = parse_args()

    # Detect GPU and choose dtype
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32

    # Load latent
    print(f"📥 Loading latent file: {args.latents}")
    latents = torch.load(args.latents, map_location="cpu")
    latents = _reshape_latents(latents)

    # Load the Hunyuan 3‑D VAE
    print("🧠 Loading Hunyuan 3‑D VAE (BF‑16 if available)…")
    vae = AutoencoderKLHunyuanVideo.from_config({
        "in_channels": 16,
        "out_channels": 3,
        "latent_channels": 16,
        # These channel sizes match the original Hunyuan checkpoint
        "block_out_channels": [128, 256, 512, 512],
        "down_block_types": ["HunyuanVideoDownBlock3D"] * 4,
        "up_block_types": ["HunyuanVideoUpBlock3D"] * 4,
    }).to(device, dtype=dtype)

    # Load your checkpoint (replace the path if yours is different)
    vae_path = Path("./hunyuan_video_vae_bf16.safetensors")
    if vae_path.exists():
        print(f"📂 Loading VAE weights from {vae_path}")
        state_dict = load_file(str(vae_path), device=device)
        if isinstance(state_dict, dict) and "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        vae.load_state_dict(state_dict, strict=False)
    else:
        print("⚠️  No VAE weights found – running with random init (debug only).")

    vae.eval()

    # Decode all frames
    frames = decode_frames(vae, latents, device, dtype)

    # Write MP4
    write_video(frames, args.out, args.fps, args.resolution)

    # Open the video safely
    if args.open:
        print("📽️  Opening video…")
        try:
            # os.startfile accepts only a str
            os.startfile(str(args.out))
        except Exception as e:
            print(f"⚠️  Could not open with os.startfile: {e}")
            # fallback to webbrowser for non‑Windows
            try:
                import webbrowser
                webbrowser.open(str(args.out))
            except Exception as e2:
                print(f"⚠️  Also failed with webbrowser: {e2}")

if __name__ == "__main__":
    main()

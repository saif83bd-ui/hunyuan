import argparse
import importlib.util
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger
from PIL import Image
from tqdm import tqdm
from safetensors.torch import load_file

# ──────────────────────────────────────────────────────────────────────── #
# PyTorch & Blackwell Tuning
# ──────────────────────────────────────────────────────────────────────── #
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
torch.backends.cudnn.benchmark = True

def parse_args():
    parser = argparse.ArgumentParser(description="Hunyuan Video Blackwell Runner")
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--out_dir", type=Path, default=Path("./results"))
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--resolution", choices=["720p", "1080p"], default="720p")
    parser.add_argument("--keep-frames", action="store_true")
    parser.add_argument("--open", action="store_true")
    parser.add_argument("--latents", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--decode-only", action="store_true")
    parser.add_argument("--root", type=Path, default=Path("."))
    return parser.parse_args()

def _get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def _find_file(root: Path, name: str) -> Optional[Path]:
    direct = root / name
    if direct.exists(): return direct
    for p in root.rglob(name): return Path(p)
    return None

# ──────────────────────────────────────────────────────────────────────── #
# Latent Reconstruction Logic
# ──────────────────────────────────────────────────────────────────────── #
def _reconstruct_latents(latents: torch.Tensor, transformer_model: torch.nn.Module) -> torch.Tensor:
    """Converts 3D sequence tokens [1, 52800, 3072] back to 5D video latents."""
    if latents.ndim != 3:
        return latents

    logger.info("🔧 Reconstructing 3D tokens into 5D video tensor...")
    b, tokens, d = latents.shape
    
    # Use the transformer's output head to get back to latent channels (16 channels * 2x2x2 patch = 128)
    if hasattr(transformer_model, "linear_out"):
        latents = transformer_model.linear_out(latents)
    
    # Standard Hunyuan Patch Dimensions for 720p (1280x704) @ 120 frames
    # t_patches=15, h_patches=44, w_patches=80
    t, h, w = 15, 44, 80 
    c = 16
    p = 2 # spatial/temporal patch size
    
    # Reshape: [B, T, H, W, C, p, p, p]
    latents = latents.view(b, t, h, w, c, p, p, p)
    # Permute to: [B, C, T, p, H, p, W, p]
    latents = latents.permute(0, 4, 1, 5, 2, 6, 3, 7)
    # Fold into 5D: [B, C, T*p, H*p, W*p] -> [1, 16, 30, 88, 160] (Example sizes)
    latents = latents.reshape(b, c, t*p, h*p, w*p)
    
    return latents

# ──────────────────────────────────────────────────────────────────────── #
# VAE Wrapper (Fixed for SM 10.0)
# ──────────────────────────────────────────────────────────────────────── #
class AutoEncoder3D_Wrapper(torch.nn.Module):
    def __init__(self, EncoderCls, DecoderCls):
        super().__init__()
        # Fix: Removed unexpected 'z_channels' from Encoder
        self.encoder = EncoderCls(in_channels=3)
        self.decoder = DecoderCls(
            z_channels=16,
            out_channels=3,
            embed_dim=512,
            depth=4,
            num_res_blocks=2,
        )

    def decode(self, z):
        return self.decoder(z)

# ──────────────────────────────────────────────────────────────────────── #
# Main Execution
# ──────────────────────────────────────────────────────────────────────── #
def main():
    args = parse_args()
    device = _get_device()
    dtype = torch.bfloat16
    
    # Import modules from local path
    sys.path.append(str(args.root.resolve()))
    from hyvideo.vae.vae import EncoderCausal3D, DecoderCausal3D
    from hyvideo.transformer import HunyuanVideoTransformer3D

    # 1. Load Transformer (Needed even for decode-only to use the output head)
    logger.info("🏗️  Loading Transformer Head...")
    transformer = HunyuanVideoTransformer3D(
        in_channels=16, out_channels=16, attention_head_dim=128,
        num_attention_heads=24, num_layers=20, patch_size=2
    ).to(device, dtype=dtype)
    
    brain_file = _find_file(args.root, "hunyuan_video_720_cfgdistill_e5m2.safetensors")
    raw_state = load_file(str(brain_file), device="cpu")
    transformer.load_state_dict({k.replace("transformer.", ""): v.to(dtype) for k, v in raw_state.items()}, strict=False)

    # 2. Load Latents
    logger.info(f"📂 Loading: {args.latents}")
    data = torch.load(args.latents, map_location=device)
    latents = data["latent"] if isinstance(data, dict) else data
    
    # Fix the shape if it's in 3D token format
    latents = _reconstruct_latents(latents, transformer)
    
    # 3. Load VAE
    logger.info("🧪 Loading VAE...")
    vae_file = args.weights if args.weights else _find_file(args.root, "pytorch_model.pt")
    autoencoder = AutoEncoder3D_Wrapper(EncoderCausal3D, DecoderCausal3D).to(device, dtype)
    vae_state = torch.load(str(vae_file), map_location=device)
    autoencoder.load_state_dict({k.replace("vae.", ""): v for k, v in vae_state.items()}, strict=False)
    autoencoder.eval()

    # 4. Decode
    logger.info(f"🎬 Decoding {latents.shape[2]} frames...")
    video_frames = []
    with torch.no_grad():
        for i in tqdm(range(latents.shape[2])):
            slice_l = latents[:, :, i:i+1, :, :].contiguous()
            out = autoencoder.decode(slice_l)
            # Normalise and convert to CPU
            img = ((out[0, :, 0, :, :].cpu().float() + 1) / 2 * 255).clamp(0, 255).byte().permute(1, 2, 0).numpy()
            video_frames.append(img)

    # 5. Save Video
    ts = datetime.now().strftime("%H%M%S")
    out_path = args.out_dir / f"output_{ts}.mp4"
    import imageio
    imageio.mimsave(str(out_path), video_frames, fps=args.fps)
    logger.success(f"✅ Video saved to: {out_path}")
    
    if args.open:
        os.startfile(out_path)

if __name__ == "__main__":
    main()
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
run_lion.py
============

A production‑ready pipeline that

* Loads a latent tensor (file or random).
* Runs a 3‑D diffusion transformer (unless `--decode-only` is used).
* Decodes the sequence with a 512‑channel Blackwell‑optimised VAE.
* Optionally keeps PNG frames and/or deletes them afterward.
* Assembles an MP4 video.
* Provides dry‑run / confirm / age‑filter cleanup.

Author: Hunyuan Project – 2026
"""

# ─────────────────────────────────────────────────────────────────────────────────────────────────────────── #
# Imports
# ─────────────────────────────────────────────────────────────────────────────────────────────────────────── #
import argparse
import inspect
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger
from PIL import Image
from tqdm import tqdm
from safetensors.torch import load_file

# Optional dependencies – fall back gracefully
try:  # pragma: no cover
    import imageio  # type: ignore
    HAS_IMAGEIO = True
except Exception:
    HAS_IMAGEIO = False

try:  # pragma: no cover
    import cv2  # type: ignore
    HAS_CV2 = True
except Exception:
    HAS_CV2 = False

try:  # pragma: no cover
    import send2trash  # type: ignore
    HAS_SEND2TRASH = True
except Exception:
    HAS_SEND2TRASH = False


# ─────────────────────────────────────────────────────────────────────────────────────────────────────────── #
# PyTorch & CUDA tuning
# ─────────────────────────────────────────────────────────────────────────────────────────────────────────── #
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
torch.backends.cudnn.benchmark = True
torch.backends.cuda.allow_tf32 = True
if hasattr(torch, "set_float32_matmul_precision"):
    torch.set_float32_matmul_precision("high")


# ─────────────────────────────────────────────────────────────────────────────────────────────────────────── #
# Argument parsing
# ─────────────────────────────────────────────────────────────────────────────────────────────────────────── #
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Blackwell‑optimised lion generator (single‑in, single‑out)."
    )
    parser.add_argument("--frames", type=int, default=120,
                        help="Number of latent frames (must be >= 2, unless `--decode-only`).")
    parser.add_argument("--steps", type=int, default=30,
                        help="Diffusion steps per frame.")
    parser.add_argument("--out_dir", type=Path, default=Path("./results"),
                        help="Output directory.")
    parser.add_argument("--fps", type=float, default=30.0,
                        help="Target FPS.")
    parser.add_argument(
        "--resolution", choices=["720p", "1080p"], default="720p",
        help="Output resolution."
    )
    parser.add_argument("--keep-frames", action="store_true",
                        help="Keep PNG frames in a sub‑folder.")
    parser.add_argument("--clean", action="store_true",
                        help="Delete temporary PNGs after video.")
    parser.add_argument("--open", action="store_true",
                        help="Open the resulting video after finish.")
    parser.add_argument(
        "--latents",
        type=Path,
        help="Path to a latent .pt file. If omitted, random latents are generated.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("."),
        help="Project root directory containing modules and checkpoints.",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        help="Path to the VAE checkpoint (.pt). If omitted, a default location is searched.",
    )
    parser.add_argument("--decode-only", action="store_true",
                        help="Skip diffusion – only decode the provided latents.")
    parser.add_argument("--cleanup", action="store_true",
                        help="Run a cleanup of old artefacts.")
    parser.add_argument("--dry-cleanup", action="store_true",
                        help="Preview what would be deleted – no files are actually removed.")
    parser.add_argument(
        "--confirm-cleanup", action="store_true",
        help="Ask for confirmation before each deletion."
    )
    parser.add_argument("--max-age", type=int, default=7,
                        help="Maximum age (days) for cleanup.")
    parser.add_argument(
        "--dtype",
        choices=["bfloat16", "fp16", "fp32", "auto"],
        default="auto",
        help="Tensor dtype to use. Auto picks BF16 if available.",
    )
    parser.add_argument(
        "--device",
        choices=["cuda", "cpu", "auto"],
        default="auto",
        help="Device to run on. Auto uses CUDA if available.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=[
            "TRACE", "DEBUG", "INFO", "SUCCESS",
            "WARNING", "ERROR", "CRITICAL",
        ],
        help="Logging level.",
    )
    parser.add_argument("--batch-size", type=int, default=4,
                        help="Batch size for decoding.")
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────────────────────────────────── #
# Logger helper
# ─────────────────────────────────────────────────────────────────────────────────────────────────────────── #
def _setup_logger(level: str) -> None:
    logger.remove()
    logger.add(
        sys.stderr,
        format="<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | <level>{message}</level>",
        level=level,
    )


# ─────────────────────────────────────────────────────────────────────────────────────────────────────────── #
# Device / dtype helpers
# ─────────────────────────────────────────────────────────────────────────────────────────────────────────── #
def _get_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available.")
        return torch.device("cuda")
    return torch.device("cpu")


def _get_dtype(dtype_arg: str) -> torch.dtype:
    if dtype_arg == "auto":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
    if dtype_arg == "bfloat16":
        return torch.bfloat16
    if dtype_arg == "fp16":
        return torch.float16
    return torch.float32


# ─────────────────────────────────────────────────────────────────────────────────────────────────────────── #
# File finder
# ─────────────────────────────────────────────────────────────────────────────────────────────────────────── #
def _find_file(root: Path, name: str) -> Optional[Path]:
    direct = root / name
    if direct.exists():
        return direct
    for p in root.rglob(name):
        return Path(p)
    return None


# ─────────────────────────────────────────────────────────────────────────────────────────────────────────── #
# OS‑specific opener
# ─────────────────────────────────────────────────────────────────────────────────────────────────────────── #
def _open_path(p: Path) -> None:
    try:
        if sys.platform == "win32":
            os.startfile(p)
        elif sys.platform == "darwin":
            subprocess.run(["open", str(p)], check=False)
        else:
            if shutil.which("xdg-open"):
                subprocess.run(["xdg-open", str(p)], check=False)
            else:
                logger.warning("❌ xdg-open not found – cannot auto‑open video.")
    except Exception as exc:
        logger.warning(f"⚠️ Could not open video automatically: {exc}")


# ─────────────────────────────────────────────────────────────────────────────────────────────────────────── #
# Loading functions
# ─────────────────────────────────────────────────────────────────────────────────────────────────────────── #
def _load_transformer(
    tr_path: Path, device: torch.device, dtype: torch.dtype
) -> torch.nn.Module:
    logger.info("🏗️  Loading transformer…")
    spec = importlib.util.spec_from_file_location("tr_mod", str(tr_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load spec from {tr_path}")
    tr_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tr_mod)  # type: ignore

    TransformerCls = getattr(tr_mod, "HunyuanVideoTransformer3D", None)
    if TransformerCls is None:
        raise AttributeError("HunyuanVideoTransformer3D missing in transformer.py")

    transformer = TransformerCls(
        in_channels=16,
        out_channels=16,
        attention_head_dim=128,
        num_attention_heads=24,
        num_layers=20,
        patch_size=2,
    ).to(device, dtype=dtype)
    logger.success("✅  Transformer loaded.")
    return transformer


def _load_brain_weights(
    brain_file: Path, transformer: torch.nn.Module, dtype: torch.dtype
) -> None:
    logger.info("🧨  Loading SAFETENSORS weights…")
    raw_state = load_file(str(brain_file), device="cpu")
    cleaned_state = {
        k.replace("transformer.", "")
        .replace("base_model.", "")
        .replace("model.", ""): v.to(dtype)
        for k, v in raw_state.items()
    }
    transformer.load_state_dict(cleaned_state, strict=False)
    logger.success("✅  Brain weights loaded.")


def _load_latents(
    latents_path: Optional[Path],
    frames: int,
    device: torch.device,
    dtype: torch.dtype,
    decode_only: bool = False,
) -> torch.Tensor:
    if latents_path is not None:
        if not latents_path.is_file():
            raise FileNotFoundError(f"Latents file not found: {latents_path}")
        data = torch.load(str(latents_path), map_location=device)
        latents = data.get("latent", data) if isinstance(data, dict) else data
        if not isinstance(latents, torch.Tensor):
            raise ValueError(f"Loaded latent data is not a tensor: {type(latents)}")
        if latents.ndim != 5:
            raise ValueError(
                f"Unexpected latent shape {latents.shape}. Expected (B, C, D, H, W)."
            )
        if not decode_only:
            if latents.shape[2] != frames:
                raise ValueError(
                    f"Loaded latent depth {latents.shape[2]} does not match requested frames {frames}."
                )
            if latents.shape[2] < 2:
                raise ValueError(
                    f"Loaded latent has depth {latents.shape[2]}, "
                    "but the transformer requires depth >= 2. "
                    "Either generate a latent with `--frames >= 2` or use `--decode-only`."
                )
        return latents.to(dtype, non_blocking=True)

    logger.info("📂  No latents file provided – generating random latents.")
    if frames < 2:
        raise ValueError("`--frames` must be at least 2 when generating random latents.")
    return torch.randn((1, 16, frames, 45, 80), device=device, dtype=dtype)


# ─────────────────────────────────────────────────────────────────────────────────────────────────────────── #
# Diffusion loop
# ─────────────────────────────────────────────────────────────────────────────────────────────────────────── #
def _run_diffusion(
    transformer: torch.nn.Module,
    latents: torch.Tensor,
    steps: int,
) -> torch.Tensor:
    if latents.ndim != 5:
        raise ValueError(f"Latents must be 5‑D (B,C,D,H,W), got {latents.shape}")
    if latents.shape[2] < 2:
        raise RuntimeError(
            f"Diffusion requires latent depth >= 2, got {latents.shape[2]}. "
            "Use `--decode-only` if you only want to decode a single‑frame latent."
        )
    logger.info("🚀  Running diffusion…")
    # Use mixed‑precision + no‑grad
    device_type = device.type if isinstance(device, torch.device) else "cpu"
    with torch.autocast(device_type, dtype=dtype):
        for step in tqdm(range(1, steps + 1), desc="Diffusion step"):
            latents = transformer(latents)
            if latents.max().item() > 500:
                latents = torch.clamp(latents, -250, 250)
                logger.warning(f"⚠️  Step {step}: values clamped.")
    logger.success("✅  Diffusion finished.")
    return latents


# ─────────────────────────────────────────────────────────────────────────────────────────────────────────── #
# VAE wrapper
# ─────────────────────────────────────────────────────────────────────────────────────────────────────────── #
class AutoEncoder3D_Wrapper(torch.nn.Module):
    def __init__(
        self,
        EncoderCausal3D,
        DecoderCausal3D,
        z_channels: int = 16,
        embed_dim: int = 512,
    ):
        super().__init__()
        self.encoder = EncoderCausal3D(in_channels=3, z_channels=z_channels)
        self.decoder = DecoderCausal3D(
            z_channels=z_channels,
            out_channels=3,
            embed_dim=embed_dim,
            depth=4,
            num_res_blocks=2,
        )

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    # forward just forwards decode
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.decode(z)


# ─────────────────────────────────────────────────────────────────────────────────────────────────────────── #
# Decode latents to frames
# ───────────────────────────
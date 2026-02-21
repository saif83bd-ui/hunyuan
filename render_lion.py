import torch
import torch.nn.functional as F
import numpy as np
import imageio
import os
from datetime import datetime
from pathlib import Path
from loguru import logger
from hyvideo.vae.vae import DecoderCausal3D

def main():
    device = "cuda"
    
    # 1. SETUP ABSOLUTE PATHS (No more guessing where the file went)
    base_dir = Path("C:/Hunyuan_Project")
    results_dir = base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    
    latent_path = results_dir / "output_video.pt"
    vae_weights = base_dir / "ckpts" / "vae" / "pytorch_model.pt"
    
    # Create Timestamped Filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = results_dir / f"Lion_Render_{timestamp}.mp4"

    # 2. LOAD DATA
    if not latent_path.exists():
        logger.error(f"❌ Latent file not found at: {latent_path}")
        return

    logger.info(f"📂 Loading 16-bit latents from {latent_path}...")
    data = torch.load(latent_path, map_location=device, weights_only=False)
    latents = data['latent'] if isinstance(data, dict) else data
    latents = latents.to(device).half() 

    # 3. INITIALIZE VAE & INJECT WEIGHTS
    logger.info(f"🏗️ Initializing VAE and injecting weights from {vae_weights}...")
    decoder = DecoderCausal3D(in_channels=16, out_channels=3).to(device).half()
    
    if vae_weights.exists():
        decoder.load_state_dict(torch.load(vae_weights, map_location=device))
    else:
        logger.warning("⚠️ VAE weights not found at path! Using default initialization.")
    
    decoder.eval()

    # 4. DECODE & UPSCALE (Social Media Standard)
    frames = []
    num_frames = latents.shape[2]
    
    logger.info(f"🚀 DECODING: Developing {num_frames} frames at 1080x1080...")
    for t in range(num_frames):
        with torch.no_grad():
            f = latents[:, :, t:t+1, :, :]
            pixels = decoder(f)
            
            # High-end Upscale
            pixels = F.interpolate(pixels, size=(1080, 1080), mode='bicubic')
            pixels = torch.clamp(pixels, -1, 1) # Safety clamp
            
            # Convert to RGB uint8
            img = pixels[0, :, 0].permute(1, 2, 0).cpu().float().numpy()
            img = ((img + 1) / 2 * 255).clip(0, 255).astype(np.uint8)
            frames.append(img)
            print(f"  Progress: {int((t+1)/num_frames*100)}% | Frame {t+1}/{num_frames}", end='\r')

    # 5. SECURE ENCODING (Social Media Compatible)
    if frames:
        logger.info(f"\n🎬 Encoding to {out_path.name}...")
        
        # Using libx264 and yuv420p for maximum compatibility (Instagram/TikTok)
        imageio.mimsave(
            str(out_path), 
            frames, 
            fps=30, 
            codec='libx264',
            pixelformat='yuv420p', 
            quality=10,
            output_params=["-crf", "18", "-pix_fmt", "yuv420p"]
        )
        
        # FINAL HARD CHECK
        if out_path.exists():
            file_size = out_path.stat().st_size / (1024 * 1024)
            logger.success(f"✅ VIDEO SAVED: {out_path}")
            logger.info(f"📊 Final Size: {file_size:.2f} MB")
            # Open the folder automatically to show you the file
            os.startfile(results_dir) 
        else:
            logger.error(f"❌ SUCCESS reported, but file NOT FOUND at {out_path}!")
    else:
        logger.error("❌ No frames were produced during decoding.")

if __name__ == "__main__":
    main()
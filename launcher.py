import os
from pathlib import Path

def setup_sample_script():
    ckpt_dir = Path("C:/Hunyuan_Project/ckpts")
    
    if not ckpt_dir.exists():
        print(f"❌ ERROR: Folder {ckpt_dir} does not exist!")
        return

    # 1. AUTO-DETECT: Look for the BIGGEST file in the whole ckpts folder
    all_files = list(ckpt_dir.rglob("*"))
    # Filter for files larger than 10GB to ensure we get the Transformer, not the encoder
    weight_files = [f for f in all_files if f.is_file() and f.stat().st_size > 10 * 10**9]
    
    if not weight_files:
        print("\n❌ ERROR: Could not find the large Transformer file (>10GB).")
        return
    
    target_weight = sorted(weight_files, key=lambda x: x.stat().st_size, reverse=True)[0].as_posix()
    print(f"\n✅ CORRECT MODEL SELECTED: {target_weight}")

    script_content = f'''import torch
import argparse
from loguru import logger
from pathlib import Path
import sys
import os

# Fix for PyTorch 2.6 security restriction
import torch.serialization
torch.serialization.add_safe_globals([torch.Size, torch.device])

sys.path.append("C:/Hunyuan_Project")
from hyvideo.inference import HunyuanVideoSampler

def main():
    parser = argparse.ArgumentParser(description="HunyuanVideo 34B Inference")
    parser.add_argument("--prompt", type=str, required=True)
    args = parser.parse_args()

    model_path = "{target_weight}"
    output_dir = Path("./results")
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("--- 🏗️ INITIALIZING HUNYUANVIDEO 34B ---")
    
    # Passing weights_only=False because PyTorch 2.6 defaults to True
    sampler = HunyuanVideoSampler.from_pretrained(
        model_path,
        device="cuda"
    )

    if hasattr(sampler.model, 'vae'):
        sampler.model.vae.enable_tiling()

    logger.info(f"🚀 GENERATING: {{args.prompt}}")
    with torch.no_grad():
        sampler.predict(
            prompt=args.prompt,
            height=720,
            width=1280,
            video_length=1, 
            num_inference_steps=10,
            save_path=str(output_dir / "output.mp4")
        )

if __name__ == "__main__":
    main()
'''

    with open("sample_video.py", "w", encoding="utf-8") as f:
        f.write(script_content)
    print("✅ sample_video.py has been refreshed with PyTorch 2.6 fixes.")

if __name__ == "__main__":
    setup_sample_script()
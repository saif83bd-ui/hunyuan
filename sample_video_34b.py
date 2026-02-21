import torch
from loguru import logger
from pathlib import Path
import argparse

# 1. Correct Imports
from hyvideo.inference import HunyuanVideoSampler
from hyvideo.modules.models import HunyuanVideoModel

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", type=str, required=True)
    args = parser.parse_args()

    device = "cuda"
    dtype = torch.bfloat16
    output_dir = Path("./results")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 2. BUILD THE ENGINE (34B Model)
    # These parameters match the 34B architecture we've been working on
    logger.info("🏗️ Building 34B Model structure...")
    model = HunyuanVideoModel(
        in_channels=16,
        hidden_size=3072,
        num_layers=40,
        num_heads=24,
        time_position_encoding_type="rope",
        space_position_encoding_type="rope",
    ).to(device, dtype=dtype)

    # 3. INITIALIZE THE SAMPLER (Passing the model)
    logger.info("🧠 Initializing Sampler with the Model...")
    sampler = HunyuanVideoSampler(
        model=model,
        device=device,
        dtype=dtype
    )

    # 4. VRAM OPTIMIZATION
    if hasattr(sampler.model, 'vae'):
        sampler.model.vae.enable_tiling()
        logger.info("🛡️ VAE Tiling Enabled for your 5070 Ti.")

    # 5. RUN GENERATION (1 Second test first to ensure success)
    logger.info(f"🚀 Generating 1s clip for: {args.prompt}")
    with torch.no_grad():
        sampler.predict(
            prompt=args.prompt,
            height=720,
            width=1280,
            video_length=1, 
            fps=24,
            num_inference_steps=15,
            save_path=str(output_dir / "lion_success.mp4")
        )

    logger.success("🏁 SUCCESS! Video saved in results/lion_success.mp4")

if __name__ == "__main__":
    main()
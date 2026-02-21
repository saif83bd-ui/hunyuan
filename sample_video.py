import torch
import os
import sys
import importlib.util
from loguru import logger
from safetensors.torch import load_file
from pathlib import Path
import time

# --- 🛰️ AUTOMATIC PATH FINDER ---
def find_file_globally(start_node, target_name):
    """ Searches for a specific file anywhere in the project root """
    for root, dirs, files in os.walk(start_node):
        if target_name in files:
            return Path(root) / target_name
    return None

def main_operation():
    # Saif, ensuring the project root is locked
    project_root = Path("C:/Hunyuan_Project")
    sys.path.insert(0, str(project_root))
    
    logger.info("--- 🦁 STARTING SAIF'S LION GENERATOR (BLACKWELL OPTIMIZED) ---")

    # 1. FIND THE SKULL (Transformer Architecture)
    transformer_path = find_file_globally(project_root / "hyvideo", "transformer.py")
    if not transformer_path:
        logger.error("❌ SKULL NOT FOUND: Check your hyvideo folder.")
        return

    logger.success(f"✅ SKULL LOCATED: {transformer_path}")
    
    # Load the Architecture Class
    spec = importlib.util.spec_from_file_location("trans_mod", transformer_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    HunyuanVideoTransformer3D = getattr(mod, "HunyuanVideoTransformer3D", None)

    # 2. FIND THE BRAIN (Weights)
    brain_file = find_file_globally(project_root, "hunyuan_video_720_cfgdistill_e5m2.safetensors")
    if not brain_file:
        logger.error("❌ BRAIN NOT FOUND: Ensure the 13GB .safetensors file is in the project folder.")
        return

    logger.success(f"✅ BRAIN LOCATED: {brain_file}")

    # 3. INITIALIZE GPU (RTX 5070 Ti)
    device, dtype = "cuda", torch.bfloat16
    model = HunyuanVideoTransformer3D(
        in_channels=16, 
        out_channels=16, 
        attention_head_dim=128,
        num_attention_heads=24, 
        num_layers=20, 
        patch_size=2,
    ).to(device, dtype=dtype)

    # 4. INJECT WEIGHTS
    logger.info("💉 Injecting weights into Blackwell Engine...")
    state_dict = load_file(str(brain_file), device=device)
    new_state_dict = {}
    matched = 0
    model_keys = model.state_dict().keys()

    for k, v in state_dict.items():
        clean_key = k.replace("transformer.", "").replace("base_model.", "").replace("model.", "")
        if clean_key in model_keys:
            new_state_dict[clean_key] = v.to(dtype=dtype)
            matched += 1

    logger.info(f"📊 {matched} weight layers injected.")
    model.load_state_dict(new_state_dict, strict=False)
    model.eval()

    # 5. GENERATE THE LION
    prompt = "A majestic golden lion running through a futuristic neon city, 720p, cinematic"
    logger.info(f"🚀 INFERENCE START: {prompt}")
    
    latents = torch.randn((1, 16, 5, 45, 80), device=device, dtype=dtype)
    STEPS = 30 
    
    with torch.no_grad():
        for i in range(1, STEPS + 1):
            logger.info(f"Step {i}/{STEPS} - Shaping the pixels...")
            latents = model(latents) 
            
            if i % 10 == 0:
                max_v = latents.max().item()
                logger.debug(f"Current Signal Intensity: {max_v:.2f}")

    # 6. SAVE RESULTS (Now with unique timestamps)
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = project_root / "results"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"lion_test_{timestamp}.pt"

    torch.save(latents.cpu(), out_path)
    logger.success(f"✨ DONE: Lion math saved to {out_path}")
    logger.info("🎬 Final step: Ready for VAE decoding to MP4.")

if __name__ == "__main__":
    main_operation()
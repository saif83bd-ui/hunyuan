import os
import sys
import torch
from pathlib import Path
from loguru import logger
from safetensors import safe_open

def run_audit():
    logger.info("🔍 STARTING FULL SYSTEM AUDIT...")
    project_root = Path("C:/Hunyuan_Project")
    
    # 1. Check Directories
    expected_paths = {
        "Base Project": project_root,
        "Weights (Brain)": project_root / "hunyuan-video-t2v-720p",
        "VAE (Decoder)": project_root / "ckpts/vae",
        "Modules": project_root / "hyvideo"
    }
    
    for name, path in expected_paths.items():
        if path.exists():
            logger.success(f"✅ FOLDER FOUND: {name} at {path}")
        else:
            logger.error(f"❌ FOLDER MISSING: {name} at {path}")

    # 2. Check Specific Large Files
    files_to_check = [
        project_root / "hunyuan-video-t2v-720p/hunyuan_video_720_cfgdistill_e5m2.safetensors",
        project_root / "ckpts/vae/pytorch_model.pt"
    ]

    for f in files_to_check:
        if f.exists():
            size_gb = f.stat().st_size / (1024**3)
            logger.success(f"✅ FILE FOUND: {f.name} ({size_gb:.2f} GB)")
        else:
            logger.error(f"❌ FILE MISSING: {f}")

    # 3. Test Python Path & Module Visibility
    logger.info("🧪 TESTING MODULE HANDSHAKE...")
    sys.path.insert(0, str(project_root))
    
    try:
        # We try to find the transformer.py file specifically
        found_it = False
        for root, dirs, files in os.walk(project_root / "hyvideo"):
            if "transformer.py" in files:
                logger.success(f"✅ ARCHITECTURE LOCATED: {os.path.join(root, 'transformer.py')}")
                found_it = True
                break
        if not found_it:
            logger.error("❌ ARCHITECTURE MISSING: Could not find transformer.py in hyvideo folder.")
    except Exception as e:
        logger.error(f"❌ MODULE ERROR: {e}")

    # 4. Check Weight Keys (The 852 Layers Mystery)
    brain_file = files_to_check[0]
    if brain_file.exists():
        try:
            with safe_open(brain_file, framework="pt", device="cpu") as f:
                keys = list(f.keys())
                logger.info(f"📊 BRAIN ANALYSIS: Found {len(keys)} weight entries.")
                sample_key = keys[0]
                logger.info(f"🧬 KEY STYLE: Example key is '{sample_key}'")
                
                if sample_key.startswith("transformer."):
                    logger.warning("📝 NOTE: Your weights use the 'transformer.' prefix. Operation Code will strip this for you.")
                else:
                    logger.info("📝 NOTE: Your weights are clean (no prefix).")
        except Exception as e:
            logger.error(f"❌ BRAIN READ ERROR: {e}")

    logger.info("--- 🏁 AUDIT COMPLETE ---")

if __name__ == "__main__":
    run_audit()
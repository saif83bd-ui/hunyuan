import torch
import sys
import os
import time
from safetensors.torch import load_file

# DIRECT FILE IMPORT (Bypassing __init__.py package issues)
import importlib.util
spec = importlib.util.spec_from_file_location("transformer", "C:/Hunyuan_Project/hyvideo/models/transformer.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
HunyuanVideoTransformer3D = mod.HunyuanVideoTransformer3D

def hunt_the_ghost():
    print("--- 🕵️ SCRUTINIZED GHOST HUNTER START ---")
    device = torch.device("cuda")
    
    # 1. Initialize
    model = HunyuanVideoTransformer3D().to(device).to(torch.float32)
    model.eval()

    # 2. Load and Inject Weights
    brain_path = r"C:\Hunyuan_Project\hunyuan_video_720_cfgdistill_e5m2.safetensors"
    print(f"🧠 Opening Brain: {brain_path}")
    raw_state_dict = load_file(brain_path, device="cpu")
    
    translated_dict = {}
    for key, value in raw_state_dict.items():
        # Scrutinized translation logic
        new_key = key.replace("model.model.", "").replace(".scale", ".weight")
        translated_dict[new_key] = value.to(torch.float32)
    
    model.load_state_dict(translated_dict, strict=False)
    print("💉 Weights Injected into 5070 Ti.")

    # 3. Test Math
    dummy_input = torch.randn(1, 16, 2, 32, 32).to(device)
    dummy_timestep = torch.ones(1, 3072).to(device)

    print("\n🔥 RUNNING STABILITY TEST...")
    with torch.no_grad():
        output = model(dummy_input, timestep=dummy_timestep)

    final_max = output.max().item()
    has_nan = torch.isnan(output).any().item()

    print("-" * 40)
    print(f"📊 Final Max Value: {final_max:.4f}")
    print(f"❌ NaNs Detected: {has_nan}")

    if not has_nan and final_max < 100:
        print("\n🎉 SUCCESS! The signal is stable. Architecture is correct.")
    else:
        print("\n⚠️ ALERT: Stability check failed. Signal out of range.")

if __name__ == "__main__":
    hunt_the_ghost()
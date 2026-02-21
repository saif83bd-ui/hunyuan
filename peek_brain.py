from safetensors.torch import load_file
import os

brain_path = r"C:\Hunyuan_Project\hunyuan_video_720_cfgdistill_e5m2.safetensors"

if not os.path.exists(brain_path):
    print(f"❌ Error: Could not find the file at {brain_path}")
else:
    print("--- 🧠 OPENING BRAIN FILE ---")
    state_dict = load_file(brain_path, device="cpu")
    keys = list(state_dict.keys())
    print(f"Total keys found: {len(keys)}")
    print("\nFirst 20 Layer Names:")
    for name in keys[:20]:
        print(f" - {name}")
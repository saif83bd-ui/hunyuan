
import torch
from safetensors.torch import load_file
import os

file_path = r"C:\Hunyuan_Project\hunyuan_video_720_cfgdistill_e5m2.safetensors"

if not os.path.exists(file_path):
    print(f"? ERROR: File not found at {file_path}")
else:
    print(f"?? INSPECTING: {file_path}")
    try:
        # load_file reads the header of the safetensors file
        state_dict = load_file(file_path)
        keys = sorted(list(state_dict.keys()))
        print("\n? SUCCESS! Here are the layer names (Top 30):")
        print("-" * 60)
        for key in keys[:30]:
            print(key)
        print("-" * 60)
        print(f"Total layers in file: {len(keys)}")
    except Exception as e:
        print(f"? ERROR reading file: {e}")


import torch
from safetensors.torch import load_file, save_file
from loguru import logger

input_path = "./hunyuan_video_34b_real.safetensors"
output_path = "./hunyuan_video_34b_CLEAN.safetensors"

logger.info(f"Reading raw weights from {input_path}...")
raw_state = load_file(input_path, device="cpu")

# Strip prefix: this removes the "model.model." layer
logger.info("Stripping prefixes...")
clean_state = {k.replace("model.model.", ""): v for k, v in raw_state.items()}

logger.info(f"Saving cleaned weights to {output_path}...")
save_file(clean_state, output_path)
logger.info("✅ Done! Use the CLEAN file in your sample_video.py now.")
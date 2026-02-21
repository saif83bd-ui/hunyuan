import torch
from hyvideo.models.transformer import HunyuanVideoTransformer3D

model = HunyuanVideoTransformer3D(
    in_channels=16,
    num_attention_heads=24,
    attention_head_dim=128,
    num_layers=20,
)

print("\n--- 🛠️ YOUR CODE'S INTERNAL NAMES (First 10) ---")
names = [n for n, p in model.named_parameters()]
for name in names[:10]:
    print(name)
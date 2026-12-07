import json

import torch

from inference_lab.cache import KV_Cache
from src.inference_lab.generate import Generator
from src.inference_lab.load_model import Load_Model

with open(".local/model/config.json") as f:
    data = json.load(f)

cache = KV_Cache(
    data["n_blocks"],
    data["n_heads"],
)
model_loader = Load_Model(cache)
model = model_loader.get_model()
generator = Generator(model=model, context_length=2048)
x = torch.tensor([[1, 40, 3]], device="cuda")
generator.benchmark(x, 512)

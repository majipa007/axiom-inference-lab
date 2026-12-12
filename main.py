import torch

from config.config import Config
from src.inference_lab.benchmark import Benchmark
from src.inference_lab.load_model import Load_Model

try:
    model_loader = Load_Model()
    cnf = Config()
    model = model_loader.get_model()
    # generator = Generator(model=model, context_length=2048)
    benchmark = Benchmark(model, 2048)
    x = torch.tensor([[1, 40, 3]], device=cnf.device)
    # print(generator.generate(x, 512, 2))
    print("Benchmark with KV Cache")
    benchmark.benchmark(x, 2000)
    print("Benchmark without KV Cache")
    benchmark.benchmark_without_kv(x, 2000)
except RuntimeError as e:
    print(e)

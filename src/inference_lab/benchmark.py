import time

import torch
from torch import Tensor

from config.config import Config
from model.model import Axiom
from src.inference_lab.generate import Generator


class Benchmark:
    def __init__(self, model: Axiom, context_length: int) -> None:
        self.cnf = Config()
        self.generator = Generator(model, context_length)

    def benchmark(self, inp_x: Tensor, max_new_tokens: int):
        # warming up my cuda cores
        for _ in range(5):  # 5 warmup runs
            start_time = time.perf_counter()
            x = self.generator.generate(inp_x, max_new_tokens, None)
            generated_tokens = x.shape[1] - inp_x.shape[1]
            elapsed = time.perf_counter() - start_time
            tps = generated_tokens / elapsed
            print(f"Elapsed time: {elapsed:.4f}s")
            print(f"Generated tokens: {generated_tokens}")
            print(f"TPS: {tps:.2f}")

        if self.cnf.device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        elif self.cnf.device == "xpu":
            torch.xpu.synchronize()
            torch.xpu.reset_peak_memory_stats()
        else:
            raise ValueError(
                f"Device not supported for benchmark - device: {self.cnf.device}"
            )

        start_time = time.perf_counter()
        x = inp_x
        x = self.generator.generate(x, max_new_tokens, None)
        generated_tokens = x.shape[1] - inp_x.shape[1]
        elapsed = time.perf_counter() - start_time
        tps = generated_tokens / elapsed
        print(f"Elapsed time: {elapsed:.4f}s")
        print(f"Generated tokens: {generated_tokens}")
        print(f"TPS: {tps:.2f}")
        if self.cnf.device == "cuda":
            torch.cuda.synchronize()
        elif self.cnf.device == "xpu":
            torch.xpu.synchronize()
        else:
            raise ValueError("Device not supported for benchmark{self.cnf.device}")
        return x

    def benchmark_without_kv(self, inp_x: Tensor, max_new_tokens: int):
        for _ in range(5):  # 5 warmup runs
            start_time = time.perf_counter()
            x = self.generator.generate_without_kv(inp_x, max_new_tokens, None)
            generated_tokens = x.shape[1] - inp_x.shape[1]
            elapsed = time.perf_counter() - start_time
            tps = generated_tokens / elapsed
            print(f"Elapsed time: {elapsed:.4f}s")
            print(f"Generated tokens: {generated_tokens}")
            print(f"TPS: {tps:.2f}")

        if self.cnf.device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        elif self.cnf.device == "xpu":
            torch.xpu.synchronize()
            torch.xpu.reset_peak_memory_stats()
        else:
            raise ValueError(
                f"Device not supported for benchmark - device: {self.cnf.device}"
            )

        start_time = time.perf_counter()
        x = inp_x
        x = self.generator.generate(x, max_new_tokens, None)
        generated_tokens = x.shape[1] - inp_x.shape[1]
        elapsed = time.perf_counter() - start_time
        tps = generated_tokens / elapsed
        print(f"Elapsed time: {elapsed:.4f}s")
        print(f"Generated tokens: {generated_tokens}")
        print(f"TPS: {tps:.2f}")
        if self.cnf.device == "cuda":
            torch.cuda.synchronize()
        elif self.cnf.device == "xpu":
            torch.xpu.synchronize()
        else:
            raise ValueError("Device not supported for benchmark{self.cnf.device}")
        return x

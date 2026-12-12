import time

import torch
from torch import Tensor

from config.config import Config
from inference_lab.cache import KV_Cache
from model.model import Axiom


class Generator:
    def __init__(self, model: Axiom, context_length: int) -> None:
        self.model = model
        self.context_length = context_length
        self.cnf = Config()

    def generate(
        self, x: Tensor, max_new_tokens: int, eos_token_id: int | None
    ) -> Tensor:
        self.model.eval()
        start = True
        cache = KV_Cache(4, 4)
        with torch.no_grad():
            for _ in range(max_new_tokens):
                if start:
                    x_context = x
                    start = False
                else:
                    x_context = x[:, -1:]
                logits = self.model(x_context, cache)
                last_logits = logits[:, -1, :]
                next_token = torch.argmax(last_logits, dim=-1, keepdim=True)
                x = torch.cat((x, next_token), dim=1)
                if eos_token_id is not None and torch.all(next_token == eos_token_id):
                    break
        return x

    def generate_without_kv(
        self, x: Tensor, max_new_tokens: int, eos_token_id: int | None
    ):
        self.model.eval()
        with torch.no_grad():
            for _ in range(max_new_tokens):
                cache = KV_Cache(4, 4)
                x_context = x
                logits = self.model(x_context, cache)
                last_logits = logits[:, -1, :]
                next_token = torch.argmax(last_logits, dim=-1, keepdim=True)
                x = torch.cat((x, next_token), dim=1)
                if eos_token_id is not None and torch.all(next_token == eos_token_id):
                    break
        return x

    # def benchmark(self, inp_x: Tensor, max_new_tokens: int):
    #     self.model.eval()
    #     # warming up my cuda cores
    #     for _ in range(5):  # 5 warmup runs
    #         start_time = time.perf_counter()
    #         cache = KV_Cache(4, 4)
    #         x = inp_x
    #         start = True
    #         with torch.no_grad():
    #             for _ in range(max_new_tokens):
    #                 if start:
    #                     x_context = x
    #                     start = False
    #                 else:
    #                     x_context = x[:, -1:]
    #                 logits = self.model(x_context, cache)
    #                 last_logits = logits[:, -1, :]
    #                 next_token = torch.argmax(last_logits, dim=-1, keepdim=True)
    #                 x = torch.cat((x, next_token), dim=1)
    #         cache.reset()
    #         generated_tokens = x.shape[1] - inp_x.shape[1]
    #         elapsed = time.perf_counter() - start_time
    #         tps = generated_tokens / elapsed
    #         print(f"Elapsed time: {elapsed:.4f}s")
    #         print(f"Generated tokens: {generated_tokens}")
    #         print(f"TPS: {tps:.2f}")
    #
    #     if self.cnf.device == "cuda":
    #         torch.cuda.synchronize()
    #         torch.cuda.reset_peak_memory_stats()
    #     elif self.cnf.device == "xpu":
    #         torch.xpu.synchronize()
    #         torch.xpu.reset_peak_memory_stats()
    #     else:
    #         raise ValueError(
    #             f"Device not supported for benchmark - device: {self.cnf.device}"
    #         )
    #
    #     start_time = time.perf_counter()
    #     x = inp_x
    #     start = True
    #     cache = KV_Cache(4, 4)
    #     with torch.no_grad():
    #         for _ in range(max_new_tokens):
    #             if start:
    #                 x_context = x
    #                 start = False
    #             else:
    #                 x_context = x[:, -1:]
    #             logits = self.model(x_context, cache)
    #             last_logits = logits[:, -1, :]
    #             next_token = torch.argmax(last_logits, dim=-1, keepdim=True)
    #             x = torch.cat((x, next_token), dim=1)
    #             # if eos_token_id is not None and torch.all(next_token==eos_token_id):
    #             #     break
    #         generated_tokens = x.shape[1] - inp_x.shape[1]
    #         elapsed = time.perf_counter() - start_time
    #         tps = generated_tokens / elapsed
    #         print(f"Elapsed time: {elapsed:.4f}s")
    #         print(f"Generated tokens: {generated_tokens}")
    #         print(f"TPS: {tps:.2f}")
    #     if self.cnf.device == "cuda":
    #         torch.cuda.synchronize()
    #     elif self.cnf.device == "xpu":
    #         torch.xpu.synchronize()
    #     else:
    #         raise ValueError("Device not supported for benchmark{self.cnf.device}")
    #     return x


# with sampling and temerature
# def generate(self, x:torch.tensor, max_new_tokens: int, eos_token_id: int):
#     self.model.eval()
#     with torch.no_grad():
#         for _ in range(max_new_tokens):
#             x_context = x[:, -self.context_length: ]
#             logits =  self.model(x_context)
#             last_logits = logits[:, -1, :]
#             last_logits = last_logits/0.8 # adding temperature
#             top_values, _ = torch.topk(last_logits, k=40)
#             threshold = top_values[:,-1].unsqueeze(-1)
#             last_logits = last_logits.masked_fill(last_logits<threshold, float("-inf"))
#             probabilities = torch.softmax(last_logits, dim = -1)
#             next_token = torch.multinomial(probabilities, num_samples=1)
#             x = torch.cat((x, next_token), dim=1)
#             if eos_token_id is not None and torch.all(next_token==eos_token_id):
#                 break
#
#     return x

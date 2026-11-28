import torch
from torch import Tensor


class KV_Cache:
    def __init__(
        self,
        H: int,
        block: int,
    ) -> None:
        self.K_cache: list[list[Tensor | None]] = [
            [None for _ in range(H)] for _ in range(block)
        ]
        self.V_cache: list[list[Tensor | None]] = [
            [None for _ in range(H)] for _ in range(block)
        ]
        self.H = H
        self.block = block

    def update(self, K: Tensor, V: Tensor, block_no: int, head_no: int) -> None:
        k_cached = self.K_cache[block_no][head_no]
        v_cached = self.V_cache[block_no][head_no]
        if k_cached is None and v_cached is None:
            self.K_cache[block_no][head_no] = K
            self.V_cache[block_no][head_no] = V

        elif k_cached is not None and v_cached is not None:
            self.K_cache[block_no][head_no] = torch.concat((k_cached, K), dim=-2)
            self.V_cache[block_no][head_no] = torch.concat((v_cached, V), dim=-2)

        else:
            raise RuntimeError("Inconsistent KV Cache")

    def get(self, block_no: int, head_no: int) -> tuple[Tensor | None, Tensor | None]:
        return (self.K_cache[block_no][head_no], self.V_cache[block_no][head_no])

    def reset(self) -> None:
        self.K_cache = [[None for _ in range(self.H)] for _ in range(self.block)]
        self.V_cache = [[None for _ in range(self.H)] for _ in range(self.block)]

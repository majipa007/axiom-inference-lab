import torch
from torch import Tensor


class KV_Cache:
    def __init__(
        self,
        H: int,
        block: int,
    ) -> None:
        self.cache: list[list[tuple[Tensor | None, Tensor | None]]] = [
            [(None, None) for _ in range(H)] for _ in range(block)
        ]
        self.H = H
        self.block = block

    def update(self, K: Tensor, V: Tensor, block_no: int, head_no: int) -> None:
        k_cached, v_cached = self.cache[block_no][head_no]
        if k_cached is None and v_cached is None:
            self.cache[block_no][head_no] = (K, V)

        elif k_cached is not None and v_cached is not None:
            self.cache[block_no][head_no] = (
                torch.concat((k_cached, K), dim=-2),
                torch.concat((v_cached, V), dim=-2),
            )

        else:
            raise RuntimeError("Inconsistent KV Cache")

    def get(self, block_no: int, head_no: int) -> tuple[Tensor | None, Tensor | None]:
        return self.cache[block_no][head_no]

    def reset(self) -> None:
        self.cache = [[(None, None) for _ in range(self.H)] for _ in range(self.block)]

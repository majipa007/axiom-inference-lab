from src.inference_lab.cache import KV_Cache
import torch

H = 4
block = 3
cache = KV_Cache(H, block)
print("test-1: object-creation-successful")

K = torch.tensor([1, 1, 2])
V = torch.tensor([1, 1, 2])
block_no = 0
head_no = 0


def printer():
    arr: list[list[tuple]] = [[() for _ in range(H)] for _ in range(block)]
    for i in range(block):
        for j in range(H):
            arr[i][j] = cache.get(i, j)
        print(arr[i])
    print("=" * 10)


printer()
cache.update(K, V, 0, 1)
printer()
cache.update(K, V, 2, 2)
printer()
cache.reset()
printer()

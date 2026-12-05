import torch

from src.inference_lab.cache import KV_Cache

H = 4
block = 3
cache = KV_Cache(H, block)
block_no = 0
head_no = 0


def printer():
    arr: list[list[tuple]] = [[() for _ in range(H)] for _ in range(block)]
    for i in range(block):
        for j in range(H):
            arr[i][j] = cache.get(i, j)
        temp = []
        for x in arr[i]:
            temp.append(
                (
                    x[0].shape if x[0] is not None else None,
                    x[1].shape if x[1] is not None else None,
                )
            )
        print(temp)
    print("=" * 10)


printer()
cache.update(torch.randn([1, 3, 64]), torch.randn([1, 3, 64]), 0, 1)
printer()
cache.update(torch.randn([1, 3, 64]), torch.randn([1, 3, 64]), 2, 2)
printer()
cache.update(torch.randn([1, 1, 64]), torch.randn([1, 1, 64]), 2, 2)
printer()
cache.reset()
printer()

from inference_lab.cache import KV_Cache
import torch
from torch import nn


class SingleHeadAttention(nn.Module):
    def __init__(
        self,
        d_model: int,  # dimention of the model's training vectors
        head_size: int,  # head size of the single head attnetion
        context_length: int,  # context lenght or the  max lenght of tokens we take
    ) -> None:
        super().__init__()
        self.head_size = head_size
        self.context_length = context_length
        self.query = nn.Linear(d_model, head_size, bias=False)

        self.key = nn.Linear(d_model, head_size, bias=False)

        self.value = nn.Linear(d_model, head_size, bias=False)

        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(context_length, context_length, dtype=torch.bool)),
            persistent=False,  # this is so that the model doesn't add causal mask as trainable param count
            # but this is to be set false when running inference ( not training ) because you don't need
            # A causal mask is not a learned parameter. It's a deterministic tensor that we generate during model initialization.
        )

    def forward(
        self, x: torch.Tensor, block_no: int, head_no: int, cache: KV_Cache
    ) -> torch.Tensor:
        # x = [B, T, C]
        _, sequence_length, _ = x.shape
        causal_mask: torch.Tensor = self.get_buffer("causal_mask")

        # [B, T, C] gets converted to [B, T, head_size]
        # query = x.WQT
        # x : [B T C] | WQT: [C H]
        # query = [B T H]
        query = self.query(x)
        key = self.key(x)
        value = self.value(x)

        cache.update(key, value, block_no, head_no)
        key, value = cache.get(block_no, head_no)

        # [B T H] @ [B H T] ->  [B T T]
        # scores = Query@Key(Transpose)
        if key is not None and value is not None:
            scores = query @ key.transpose(-2, -1)
        else:
            raise ValueError

        # scaling the score with root of the head size
        scaled_scores = scores / (self.head_size**0.5)

        if sequence_length > 1:
            # This is for Prefill when we need causal mask to prevent model from having a look at the future tokens

            ## [T, T]
            mask = causal_mask[
                :sequence_length,
                :sequence_length,
            ]

            # future tokens are -inifity so that softmax returns 0
            masked_scores = scaled_scores.masked_fill(~mask, float("-inf"))

            attention_weights = torch.softmax(masked_scores, dim=-1)

        else:
            # this is when a single token comes in for decoding, there are no future tokens attached, so we don't need causal mask
            attention_weights = torch.softmax(scaled_scores, dim=-1)

        output = attention_weights @ value

        return output


class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        d_model: int,  # dimention of the model
        n_heads: int,  # no of single head attention
        context_length: int,  # max length
    ) -> None:
        super().__init__()

        # 1. make the d_model divisible by n_heads
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model : {d_model} is not divisible by n_heads {n_heads}"
            )

        # 2. calculate the head_size ( head_size = d_model // n_heads )
        self.head_size = d_model // n_heads

        # 3. create n_heads SingleHeadAttention modules using nn.ModuleList
        # using a module list because pytorch registers all those attention heads as parts of your model

        self.heads = nn.ModuleList(
            SingleHeadAttention(
                d_model=d_model, head_size=self.head_size, context_length=context_length
            )
            for _ in range(n_heads)
        )

        # 4. create the output projection -> Linear(c, c)
        self.output_projection = nn.Linear(
            in_features=d_model, out_features=d_model, bias=False
        )

    def forward(self, x: torch.Tensor, block_no: int, cache: KV_Cache) -> torch.Tensor:
        results = []
        for head_no, head in enumerate(self.heads):
            result = head(x, block_no, head_no, cache)
            results.append(result)
        concatinated_result = torch.cat(results, dim=-1)
        output = self.output_projection(concatinated_result)
        return output

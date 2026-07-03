import torch
import torch.nn as nn
import math
from einops import einsum

class Linear(nn.Module):
    def __init__(self, in_features, out_features, device=None, dtype=None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.device = device if device is not None else None
        self.dtype = dtype if dtype is not None else None

        self.weight = nn.Parameter(torch.empty(in_features, out_features))
        mean = 0.0
        std = math.sqrt(2.0 / (in_features + out_features))
        a = -3.0 * std
        b = 3.0 * std
        nn.init.trunc_normal_(self.weight, mean=mean, std=std, a=a, b=b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = einsum(x, self.weight, '... i, i o -> ... o')
        return result
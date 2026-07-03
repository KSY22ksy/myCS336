import torch
import torch.nn as nn

class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff, device=None, dtype=None):
        super().__init__()

        self.d_model = d_model
        self.d_diff = d_ff

        self.w1 = nn.Parameter(torch.ones(d_ff, d_model))
        self.w2 = nn.Parameter(torch.ones(d_model, d_ff))
        self.w3 = nn.Parameter(torch.ones(d_ff, d_model))

        self.device = device if device is not None else None
        self.dtype = dtype if dtype is not None else None
        

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w1_x = x @ self.w1.t()
        w3_x = x @ self.w3.t()
        silu_x = w1_x / (torch.exp(-w1_x) + 1)

        ffn_x = (silu_x * w3_x) @ self.w2.t()

        return ffn_x
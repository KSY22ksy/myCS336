import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        super().__init__()
        # Hidden dimension of the model
        self.d_model = d_model
        self.eps = eps # 𝜀
        self.device = device if device is not None else None
        self.dtype = dtype if dtype is not None else None
        self.weight = nn.Parameter(torch.ones(self.d_model, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 输入：(batch_size, sequence_length, d_model) 
        # return a tensor of the same shape
        input_dtype = x.dtype
        x_f32 = x.to(torch.float32)

        # 平方运算
        x_squared = x_f32 ** 2
        # 求平均值
        mean_squared = x_squared.mean(dim=-1, keepdim=True)
        # 开根号求RMS(a)
        rms_a = torch.sqrt(mean_squared + self.eps)
        # 求RMSNorm
        output = (x_f32 / rms_a) * self.weight

        return output.to(input_dtype)
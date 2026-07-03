import torch
from collections.abc import Iterable

def gradient_clipping(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float) -> None:
    total = 0.0
    eps = 1e-6  # 防止除以零的情况

    for p in parameters:
        if p.grad is not None:
            total = total + p.grad.data.norm(2).item() ** 2
    
    total = total ** 0.5

    if total > max_l2_norm:
        for p in parameters:
            if p.grad is not None:
                p.grad.data.mul_(max_l2_norm / (total + eps))
    
    return parameters
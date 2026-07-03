import torch

def softmax(x: torch.Tensor, i: int):
    # a tensor and a dimension 𝑖
    # 使用从第 i 维所有元素中减去第 i 维最大值的技巧，可以避免数值稳定性问题。
    max_val = torch.max(x, dim=i, keepdim=True).values
    x_stable = x - max_val
    exp_x = torch.exp(x_stable)
    sum_exp = torch.sum(exp_x, dim=i, keepdim=True)
    return exp_x / sum_exp
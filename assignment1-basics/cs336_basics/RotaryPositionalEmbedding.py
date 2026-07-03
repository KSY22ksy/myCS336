import torch
import torch.nn as nn

class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, d_k: int, theta: float, max_seq_len: int, device=None):
        super().__init__()
        # Θ value for the RoPE
        self.theta = theta
        # dimension of query and key vectors
        self.d_k = d_k
        # Maximum sequence length that will be input
        self.max_seq_len = max_seq_len

        # 以下是我自己的代码，ai说绝对不要在大模型里用 for 循环算张量故舍弃：
        # self.cos_vector = []
        # self.sin_vector = []
        # for i in range(self.max_seq_len):
        #     cos_v = []
        #     sin_v = []
        #     for k in range(1, int(self.d_k // 2) + 1):
        #         cos_v.append(math.cos(i * (self.theta ** (- ((2*k-2) / self.d_k)))))
        #         sin_v.append(math.sin(i * (self.theta ** (- ((2*k-2) / self.d_k)))))
        #     self.cos_vector.append(cos_v)
        #     self.sin_vector.append(sin_v)

        self.device = device if device is not None else None

        # AI给的参考代码：
        # 公式里的 (2k - 2) / d
        inv_freq = 1.0 / (self.theta ** (torch.arange(0, d_k, 2, device=device).float() / d_k))
        # 用一条张量直接代表所有位置 i (从 0 到 max_seq_len - 1)
        t = torch.arange(max_seq_len, device=device).float()

        # 利用“外积”，一步到位算出所有位置、所有维度的 theta 矩阵
        # t 是 [max_seq_len]，inv_freq 是 [d_k/2]
        # t.unsqueeze(1) 把它变成二维的列向量 [max_seq_len, 1]
        # inv_freq.unsqueeze(0) 变成行向量 [1, d_k/2]
        # 两者相乘（广播机制），直接得到一个 [max_seq_len, d_k/2] 的角度大矩阵！
        freqss = t.unsqueeze(1) @ inv_freq.unsqueeze(0)

        # 因为 RoPE 是两两配对，我们需要把 [max_seq_len, d_k/2] 变成 [max_seq_len, d_k]
        # 常见的高效做法是在最后一个维度上，把角度矩阵复制一份拼接起来
        emb = torch.repeat_interleave(freqss, 2, dim=-1)

        # 一次性求出所有的 cos 和 sin 并注册为不需要梯度的 Buffer
        # 这样它们就会自动听从 device=device 的指挥，老老实实呆在指定的设备上
        self.register_buffer("cos_cached", torch.cos(emb))
        self.register_buffer("sin_cached", torch.sin(emb))

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        # 1. 查表
        current_cos = self.cos_cached[token_positions]
        current_sin = self.sin_cached[token_positions]

        # 2. 头部补 1 广播（保持刚才已经调通的维度对齐逻辑）
        if x.ndim > current_cos.ndim:
            diff = x.ndim - current_cos.ndim
            for _ in range(diff):
                current_cos = current_cos.unsqueeze(0)
                current_sin = current_sin.unsqueeze(0)

        # 3. 【核心改动】严格按照 [θ1, θ1, θ2, θ2] 的挨着配对逻辑来做 rotate_half
        # 我们用步长（Stride）切片把奇偶位拎出来
        x_rotated = torch.empty_like(x)
        x_rotated[..., 0::2] = -x[..., 1::2] # 偶数位换成 -奇数位
        x_rotated[..., 1::2] = x[..., 0::2]  # 奇数位换成 偶数位

        # 4. 融合返回
        return (x * current_cos) + (x_rotated * current_sin)
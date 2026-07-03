import torch
import torch.nn as nn
from cs336_basics.ScaleDdotProductAttention import ScaleDdotProductAttention

class CausalMultiHeadSelfAttention(nn.Module):
    def __init__(self,d_model:int, num_heads:int):
        super().__init__()
        # Dimensionality of the Transformer block inputs
        self.d_model = d_model 
        # Number of heads to use in multi-head self-attention
        self.num_heads = num_heads

        # 𝑑𝑘 = 𝑑𝑣 = 𝑑model / h

        self.q = nn.Parameter(torch.empty(d_model, d_model))
        self.k = nn.Parameter(torch.empty(d_model, d_model))
        self.v = nn.Parameter(torch.empty(d_model, d_model))
        self.o = nn.Parameter(torch.empty(d_model, d_model))

    def forward(self, x:torch.Tensor):
        Q = x @ self.q.T
        K = x @ self.k.T
        V = x @ self.v.T

        *batch_dims, seq_len, _ = Q.shape
        # 先分片
        d_k = self.d_model // self.num_heads
        Q = Q.view(*batch_dims, seq_len, self.num_heads, d_k)
        Q = Q.transpose(-3, -2)
        K = K.view(*batch_dims, seq_len, self.num_heads, d_k)
        K = K.transpose(-3, -2)
        V = V.view(*batch_dims, seq_len, self.num_heads, d_k)
        V = V.transpose(-3, -2)
        # 再整掩码
        mask_first = torch.ones(seq_len, seq_len)
        mask = torch.tril(mask_first).bool()
        # 最后进行Attention
        result = ScaleDdotProductAttention(Q, K, V, mask)
        # 合并维度
        result = result.transpose(-3,-2)
        result = result.contiguous()
        result = result.view(*batch_dims, seq_len, self.d_model)
        # 乘w_o
        output = result @ self.o.T
        return output
        
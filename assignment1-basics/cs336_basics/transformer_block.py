import torch
import torch.nn as nn
from cs336_basics.RMSNorm import RMSNorm
from cs336_basics.RopeCausalMultiHeadSelfAttention import RopeCausalMultiHeadSelfAttention
from cs336_basics.SwiGLU import SwiGLU

class transformer_block(nn.Module):
    def __init__(self,d_model:int, num_heads:int, d_ff:int, max_seq_len: int, theta:float):
        super().__init__()
        # Dimensionality of the Transformer block inputs
        self.d_model = d_model 
        # Number of heads to use in multi-head self-attention
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.max_seq_len = max_seq_len
        self.theta = theta
        self.eps = 1e-5
        self.token_positions = torch.arange(max_seq_len)
        

        # 自注意力层权重
        self.attn_q_weight = nn.Parameter(torch.empty(d_model, d_model))
        self.attn_k_weight = nn.Parameter(torch.empty(d_model, d_model))
        self.attn_v_weight = nn.Parameter(torch.empty(d_model, d_model))
        self.attn_o_weight = nn.Parameter(torch.empty(d_model, d_model))

        # RMSNorm 权重 
        self.ln1_weight = nn.Parameter(torch.empty(d_model))
        self.ln2_weight = nn.Parameter(torch.empty(d_model))

        # FFN 权重
        self.ffn_w1_weight = nn.Parameter(torch.empty(d_ff, d_model))
        self.ffn_w2_weight = nn.Parameter(torch.empty(d_model, d_ff))
        self.ffn_w3_weight = nn.Parameter(torch.empty(d_ff, d_model))

        self.ln1 = RMSNorm(self.d_model, self.eps)
        self.ln2 = RMSNorm(self.d_model, self.eps)
        self.attn_layer = RopeCausalMultiHeadSelfAttention(self.d_model, self.num_heads, self.max_seq_len, self.theta, self.token_positions)
        self.ffn_layer = SwiGLU(self.d_model, self.d_ff)

    def load_weights(self, weights: dict):
        # 加载注意力权重
        self.attn_layer.q.data = weights['attn.q_proj.weight']
        self.attn_layer.k.data = weights['attn.k_proj.weight']
        self.attn_layer.v.data = weights['attn.v_proj.weight']
        self.attn_layer.o.data = weights['attn.output_proj.weight']
        
        # 加载 RMSNorm 权重
        self.ln1.weight.data = weights['ln1.weight']
        self.ln2.weight.data = weights['ln2.weight']
        
        # 加载 FFN 权重
        self.ffn_layer.w1.data = weights['ffn.w1.weight']
        self.ffn_layer.w2.data = weights['ffn.w2.weight']
        self.ffn_layer.w3.data = weights['ffn.w3.weight']


    def forward(self, x:torch.Tensor):
        seq_len = x.shape[1]
        current_token_positions = self.token_positions[:seq_len]
        if hasattr(self.attn_layer, 'token_positions'):
            self.attn_layer.token_positions = current_token_positions
        result_ln1 = self.ln1(x)
        # print(f"x shape: {x.shape}")
        # print(f"result_ln1 shape: {result_ln1.shape}")
        result_attn = self.attn_layer(result_ln1)
        result_add1 = x + result_attn
        result_ln2 = self.ln2(result_add1)
        result_ffn = self.ffn_layer(result_ln2)
        result_add2 = result_ffn + result_add1

        return result_add2
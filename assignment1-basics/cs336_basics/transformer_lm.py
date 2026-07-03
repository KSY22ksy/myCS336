import torch
import torch.nn as nn
from cs336_basics.transformer_block import transformer_block
from cs336_basics.Embedding import Embedding
from cs336_basics.RMSNorm import RMSNorm
from cs336_basics.Softmax import softmax
from cs336_basics.Linear import Linear

class transformer_lm(nn.Module):
    def __init__(self,vocab_size:int, context_length:int, d_model:int, num_layers:int, num_heads:int, d_ff:int, rope_theta:float):
        super().__init__()
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.d_model = d_model
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.rope_theta = rope_theta
        self.eps: float = 1e-5

        self.embedding_layer = Embedding(self.vocab_size,self.d_model)
        self.norm = RMSNorm(self.d_model,self.eps)
        self.linear = Linear(self.d_model,self.vocab_size)

        self.blocks = nn.ModuleList([
            transformer_block(self.d_model, self.num_heads, self.d_ff, self.context_length, self.rope_theta)
            for _ in range(self.num_layers)
        ])
       
        
    def load_weights(self, weights: dict):
        # 加载权重
        self.embedding_layer.weight.data = weights['token_embeddings.weight']
        self.norm.weight.data = weights['ln_final.weight']
        self.linear.weight.data = weights['lm_head.weight'].transpose(0, 1)
        # print(f"Linear层权重形状：{self.linear.weight.data.shape}")

        for i, attn_block in enumerate(self.blocks):
                # 提取出属于当前层的权重字典
                block_weights = {
                    'attn.q_proj.weight': weights[f'layers.{i}.attn.q_proj.weight'],
                    'attn.k_proj.weight': weights[f'layers.{i}.attn.k_proj.weight'],
                    'attn.v_proj.weight': weights[f'layers.{i}.attn.v_proj.weight'],
                    'attn.output_proj.weight': weights[f'layers.{i}.attn.output_proj.weight'],
                    'ln1.weight': weights[f'layers.{i}.ln1.weight'],
                    'ln2.weight': weights[f'layers.{i}.ln2.weight'],
                    'ffn.w1.weight': weights[f'layers.{i}.ffn.w1.weight'],
                    'ffn.w2.weight': weights[f'layers.{i}.ffn.w2.weight'],
                    'ffn.w3.weight': weights[f'layers.{i}.ffn.w3.weight'],
                }
                # 💡 直接调用子模块自己的加载函数
                attn_block.load_weights(block_weights)
        

    def forward(self, x:torch.Tensor):
        # x:（batch_size sequence_length)
        
        #print(f"输入形状：{x.shape}")
        result_token = self.embedding_layer(x)
        # (batch_size, sequence_length, d_model)
        #print(f"Token Embedding层的输出形状：{result_token.shape}")
        if torch.isnan(result_token).any():
            print("❌ 核心警报：Embedding 层出来就已经是 NaN 了！")
        hidden_states = result_token
        for i, block in enumerate(self.blocks):
            hidden_states = block(hidden_states)
            if torch.isnan(hidden_states).any():
                print(f"❌ 核心警报：第{i}个Transformer block层出来就已经是 NaN 了！")
        #print(f"Transformer block的输出形状：{hidden_states.shape}")
        result_norm = self.norm(hidden_states)
        #print(f"RMSNorm的输出形状：{result_norm.shape}")
        if torch.isnan(result_norm).any():
            print("❌ 核心警报：RMSNorm层出来就已经是 NaN 了！")
        result_linear = self.linear(result_norm)
        #print(f"Output Embedding的输出形状：{result_linear.shape}")
        if torch.isnan(result_linear).any():
            print("❌ 核心警报：Output Embedding层出来就已经是 NaN 了！")
        
        
        # final_result = softmax(result_linear,-1)
        # print(f"Softmax的输出形状：{final_result.shape}")

        #return final_result
        return result_linear

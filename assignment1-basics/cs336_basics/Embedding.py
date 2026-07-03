import torch
import torch.nn as nn

# 前向方法应该通过使用形状为 (vocab_size, d_model) 的 torch.LongTensor
# 形状为 (batch_size, sequence_length) 的标记 ID 集合来索引嵌入矩阵，从而为每个标记 ID 选择嵌入向量。


class Embedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        super().__init__()
        # Size of the vocabulary
        self.num_embeddings = num_embeddings
        # Dimension of the embedding vectors
        self.embedding_dim = embedding_dim
        self.device = device if device is not None else None
        self.dtype = dtype if dtype is not None else None

        weight_tensor = torch.empty(num_embeddings, embedding_dim, device=device, dtype=dtype)
        torch.nn.init.trunc_normal_(weight_tensor)
        self.weight = nn.Parameter(weight_tensor)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        
        return self.weight[token_ids]
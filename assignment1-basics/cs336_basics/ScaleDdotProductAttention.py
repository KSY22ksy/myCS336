import torch
from cs336_basics.Softmax import softmax
import math
def ScaleDdotProductAttention(Q:torch.Tensor, K:torch.Tensor ,V:torch.Tensor ,mask:torch.Tensor):
    d_k = Q.shape[-1]
    # 算原始得分
    pre_grade = (Q @ K.transpose(-2, -1)) / math.sqrt(d_k)
    # 加入掩码
    if mask is not None:
        special_matrix = torch.where(mask, 0.0, float('-inf'))
        masked_grade = pre_grade + special_matrix
    else:
        masked_grade = pre_grade
    # 进行softmax
    softmaxed_grade = softmax(masked_grade, -1)
    # 乘以V融合输出
    result = softmaxed_grade @ V
    return result
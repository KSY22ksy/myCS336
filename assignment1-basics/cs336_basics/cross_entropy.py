import torch

def cross_entropy(x:torch.Tensor,targets:torch.Tensor):
    print(f"输入的形状：{x.shape}")
    print(f"targets的形状：{targets.shape}")
    # x的形状：batch_size, vocab_size 
    # targets的形状：batch_size
    # 返回参数的形状：btach_size 

    # o_i[a]
    a = torch.max(x,dim = -1,keepdim=True).values
    # 减去最大值
    x_stable = x - a
    # 对全部x进行exp
    x_exp = torch.exp(x_stable)
    # 对全部x进行求和
    sum_exp = torch.sum(x_exp,dim=-1)
    # log操作
    log_sum_exp = torch.log(sum_exp) + a.squeeze(-1)
    print(f"log_sum_exp的形状：{log_sum_exp.shape}")

    targets_2d = targets.unsqueeze(-1)
    target_logits_2d = torch.gather(x,-1,index=targets_2d)
    target_logits = target_logits_2d.squeeze(-1)
    print(f"target_logits的形状：{target_logits.shape}")

    loss_per_sample = log_sum_exp - target_logits
    return loss_per_sample.mean()


    



   
    
import math
import torch


class adamw(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            alpha = group['lr']      
            beta1, beta2 = group['betas']
            eps = group['eps']
            lam = group['weight_decay'] 

            for p in group["params"]:
                if p.grad is None:
                    continue
                
                if p not in self.state:
                    self.state[p] = {
                        'step': 0,
                        'exp_avg': torch.zeros_like(p),
                        'exp_avg_sq': torch.zeros_like(p)
                    }
                
                state = self.state[p]
                grad = p.grad

                # 更新步数
                state['step'] += 1
                t = state['step']
                
                
                # 第 7 行: α_t ← α * sqrt(1-β₂^t) / (1-β₁^t)
                bias_correction1 = 1 - beta1 ** t
                bias_correction2 = 1 - beta2 ** t
                alpha_t = alpha * math.sqrt(bias_correction2) / bias_correction1
                
                # 第 8 行: θ ← θ - αλθ (权重衰减)
                p.add_(p, alpha=-alpha * lam)

                # 第 9 行: m ← β₁m + (1-β₁)g
                state['exp_avg'].mul_(beta1).add_(grad, alpha=1 - beta1)

                # 第 10 行: v ← β₂v + (1-β₂)g²
                state['exp_avg_sq'].mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                
                # 第 11 行: θ ← θ - α_t * m / (√v + ε)
                denom = state['exp_avg_sq'].sqrt().add_(eps)
                p.addcdiv_(state['exp_avg'], denom, value=-alpha_t)
                # tensor.addcdiv_(tensor1, tensor2, value=1.0):原地执行 tensor = tensor + value * (tensor1 / tensor2)

        return loss
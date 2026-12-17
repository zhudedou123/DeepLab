# -*- coding: utf-8 -*-
r"""手写带动量的 SGD（不调用 torch.optim.SGD）。

SGD 的更新公式：    p = p - lr * grad
加动量后（v 是「梯度累积」）：
    v = momentum * v + grad
    p = p - lr * v
理解：v 相当于对历史梯度做指数滑动平均，方向一致的梯度越走越快，
      来回震荡的梯度会互相抵消，所以收敛更稳。

PyTorch 的优化器都是 torch.optim.Optimizer 的子类，必须实现两样东西：
  1. __init__：保存超参数到 defaults（lr / momentum ...）；
  2. step()：遍历 param_groups，用每个参数的 grad 更新它（并用 self.state 存动量）。
"""
import torch
from torch.optim import Optimizer


class MomentumSGD(Optimizer):
    def __init__(self, params, lr: float = 1e-3, momentum: float = 0.9,
                 weight_decay: float = 0.0, dampening: float = 0.0):
        if lr < 0.0:
            raise ValueError(f"学习率必须 >= 0，收到 {lr}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"动量必须在 [0,1) 内，收到 {momentum}")
        defaults = dict(lr=lr, momentum=momentum,
                        weight_decay=weight_decay, dampening=dampening)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            weight_decay = group["weight_decay"]
            dampening = group["dampening"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if weight_decay != 0:
                    # L2 正则：把参数本身也加进梯度，等价于往 0 拉
                    grad = grad.add(p, alpha=weight_decay)
                state = self.state[p]
                if momentum == 0:
                    p.add_(grad, alpha=-lr)
                    continue
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p)
                buf = state["momentum_buffer"]
                buf.mul_(momentum).add_(grad, alpha=1.0 - dampening)
                p.add_(buf, alpha=-lr)
        return loss


OPTIMIZERS = [{
    "key": "momentum_sgd",
    "title": "手写 SGD + 动量（0.9）",
    "cls": MomentumSGD,
    "desc": "自己实现的带动量随机梯度下降：v = 0.9v + grad，p -= lr*v。",
}]



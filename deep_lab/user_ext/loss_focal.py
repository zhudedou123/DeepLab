# -*- coding: utf-8 -*-
r"""手写 Focal Loss（分类任务）。

公式：FL = -alpha * (1 - p_t)^gamma * log(p_t)
    p_t = 模型给「正确类别」的概率。
gamma 越大，模型越会把权重让给「还分错的难样本」，语义分割 / 类别不均衡时常用。

和普通交叉熵的区别：
  - 交叉熵：每个样本权重一样；
  - Focal：已经分得很对的样本（p_t 接近 1）权重接近 0，只盯住难样本。
"""
import torch
import torch.nn as nn


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, alpha: float = 1.0):
        super().__init__()
        self.gamma = float(gamma)
        self.alpha = float(alpha)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # 分类任务：logits (B,C)，target (B,) 是类别索引
        target = target.long().view(-1)
        log_prob = torch.log_softmax(logits, dim=1)
        # 取出每个样本「正确类别」的 log 概率
        log_pt = log_prob.gather(1, target.unsqueeze(1)).squeeze(1)
        pt = log_pt.exp()
        loss = -self.alpha * (1.0 - pt) ** self.gamma * log_pt
        return loss.mean()


LOSSES = [{
    "key": "focal_custom",
    "task": "classify",
    "title": "Focal Loss（手写版 γ=2）",
    "factory": lambda: FocalLoss(gamma=2.0),
    "desc": "自己实现的 Focal 损失：降低易分样本权重，缓解类别不均衡。",
}]

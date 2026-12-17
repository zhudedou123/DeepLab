# -*- coding: utf-8 -*-
r"""手写 Huber 损失（回归任务）。

公式（误差 e = pred - target）：
    |e| <= delta 时： loss = 0.5 * e^2      （像 MSE，梯度随误差变小）
    |e| >  delta 时： loss = delta * (|e| - 0.5 * delta)  （像 L1，抗离群点）

自己写损失函数只需要两件事：
  1. 继承 torch.nn.Module，实现 forward(pred, target)，返回一个标量 loss；
  2. 把这个类包装成 LOSSES 列表里的一项（见文件末尾）。
"""
import torch
import torch.nn as nn


class HuberLoss(nn.Module):
    """手写 Huber 损失（没有调用 nn.SmoothL1Loss，纯公式实现）。"""

    def __init__(self, delta: float = 1.0):
        super().__init__()
        self.delta = float(delta)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # 平台回归任务传进来的 target 形状是 (B,1)，和 pred 对齐一下
        target = target.float().view_as(pred)
        diff = pred - target
        abs_diff = diff.abs()
        # 小误差部分：min(|e|, delta)，参与平方项
        quadratic = torch.clamp(abs_diff, max=self.delta)
        # 大误差超出 delta 的部分，只按线性惩罚
        linear = abs_diff - quadratic
        loss = 0.5 * quadratic ** 2 + self.delta * linear
        return loss.mean()   # 一定要返回标量（对 batch 取平均）


LOSSES = [{
    "key": "huber_custom",
    "task": "regress",
    "title": "Huber（手写版 δ=1）",
    "factory": lambda: HuberLoss(delta=1.0),
    "desc": "自己实现的 Huber 损失：小误差平方、大误差线性，比 MSE 更抗离群点。",
}]

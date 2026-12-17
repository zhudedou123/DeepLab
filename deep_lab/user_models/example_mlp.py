# -*- coding: utf-8 -*-
"""示例：后台代码定义的 MLP（可直接复制修改成你自己的网络）。

用法：把本文件复制为 my_net.py，改 TITLE / DESC / build()，重启 Flask 即可。
"""
import torch
import torch.nn as nn

TITLE = "示例：MLP（后台代码）"
DESC = "两层隐藏层的 MLP：自动展平输入（图像按像素展平），适合向量数据或比较简单的图像"
TASKS = ["classify", "regress"]   # 只支持分类/回归；分割任务需要输出 (B, 类别数, H, W)


class _MyMLP(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, out_dim),
        )

    def forward(self, x):
        return self.net(x.flatten(1))


def build(input_shape, num_classes, task):
    """input_shape: (C,H,W) 或 (D,)，返回一个 nn.Module。"""
    in_dim = 1
    for s in input_shape:
        in_dim *= int(s)
    out_dim = int(num_classes) if task == "classify" else 1
    return _MyMLP(in_dim, out_dim)

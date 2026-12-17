# -*- coding: utf-8 -*-
"""示例：用后台代码写一个「单层全连接线性回归」。

线性回归公式：
    y = W · x + b        （x 是标准化后的输入特征，y 是标准化后的目标值）

代码里只有一层 nn.Linear(in_dim, 1)：没有隐藏层、没有激活函数，
就是最原始的线性回归（和「逐层搭建」里的「线性回归（单层）」等价，
区别只是这里用代码写出来，方便你对照公式看每一部分落在哪行代码）。

用法：本文件放在 deep_lab/user_models/ 目录下，重启 Flask 后，
训练实验页的「模型」里选「自定义代码模型」就能看到「示例：单层线性回归」。
"""
import torch
import torch.nn as nn

TITLE = "示例：单层线性回归（后台代码）"
DESC = "只有一层全连接：y = Wx + b，没有隐藏层和激活函数；只支持回归任务，可对照线性回归公式看"
TASKS = ["regress"]   # 只支持回归；分类/分割请在 TASKS 里声明并改输出维度

# 训练超参数（可选）：写在这里，训练时平台直接用代码里的值，网页上不再显示可调表单
OPTIMIZER = "adam"
LOSS = "mse"
LR = 0.01
EPOCHS = 30
BATCH_SIZE = 16


class _LinearRegression(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        # 一层全连接：in_dim 个输入特征 → 1 个输出值
        # 权重 W 形状 (1, in_dim)，偏置 b 形状 (1,)
        # 这一层就是公式 y = W·x + b 里的 W 和 b
        self.fc = nn.Linear(in_dim, 1)

    def forward(self, x):
        # 图像数据先展平成一维；表格数据本来就是 (B, D)
        # 输出形状必须是 (B, 1)，平台回归训练要用它和标准化后的目标算 MSE
        return self.fc(x.flatten(1))


def build(input_shape, num_classes, task):
    """平台调用入口：返回一个 nn.Module。

    input_shape: 向量数据是 (D,)；图像数据是 (C, H, W)
    num_classes: 分类任务的类别数（回归任务用不到）
    task: "classify" / "regress" / "segment"
    """
    if task != "regress":
        raise ValueError(
            "单层线性回归只做回归任务（输出 (B, 1)）；"
            "分类请用「逻辑回归 / Softmax」模板，或把最后一层输出维度改成类别数。"
        )
    in_dim = 1
    for s in input_shape:
        in_dim *= int(s)
    return _LinearRegression(in_dim)
# -*- coding: utf-8 -*-
"""自定义模型模板（文件名以 _ 开头 → 平台不会自动注册，可放心当模板用）。

用法：
  1. 把这个文件复制成 deep_lab/user_models/my_net.py（名字决定模型 key，别以 _ 开头）；
  2. 改 TITLE / DESC / TASKS，把你的网络写在 build() 里；
  3. 重启 Flask（PyCharm 里重新运行 deep_lab/app.py）；
  4. 打开「训练实验」→ 选数据集 → 模型区「🧪 自定义代码模型（个人实验）」里点它。

接口约定（详见 deep_lab/core/user_models.py 顶部注释）：
  - 必须提供 def build(input_shape, num_classes, task) -> torch.nn.Module
  - 平台负责：实例化、搬 GPU/CPU、训练循环、评估、画图；你只管网络结构
  - input_shape：图像 (C,H,W)，向量 (D,)，分割 (3,H,W)
  - task："classify" / "regress" / "segment"
  - 输出形状（平台会校验）：
      classify → (B, num_classes)   回归 → (B, 1)   分割 → (B, num_classes, H, W) logits
  - 分类/回归输出不要加 softmax/sigmoid；分割也不要加 softmax（损失函数内部会做）
  - 可选 TASKS = [...] 声明支持的任类；不写 = 全部任务都可用
"""
import torch
import torch.nn as nn

# 网页上显示的名字（必填）
TITLE = "MLP多层感知机"
# 一句话介绍（可选）
DESC = "普通的MLP，隐藏层128神经元，函数relu"
# 声明这个模型支持哪些任务：classify / regress / segment（可选，不写=全部）
TASKS = ["regress"]

# 训练超参数（可选）：写在这里，训练时平台直接用代码里的值，网页上不再显示可调表单。
# 可写：OPTIMIZER / LOSS / LR / WEIGHT_DECAY / EPOCHS / BATCH_SIZE / TRAIN_LIMIT
OPTIMIZER = "adam"
LOSS = "mse"
LR = 0.01
EPOCHS = 30
BATCH_SIZE = 256


class myMLP(nn.Module):
    """TODO: 把你的网络结构写在这里。下面是图像分类 CNN 的小例子。"""

    def __init__(self, in_dim,out_dim = 1):
        super().__init__()
        self.linear = nn.Sequential(
            nn.Linear(in_dim,128),
            nn.ReLU(),
            nn.Linear(128,out_dim)
        )

    def forward(self, x):
        return self.linear(x.flatten(1))


def build(input_shape, num_classes, task):
    """input_shape: (C,H,W) 或 (D,)，返回一个 nn.Module。"""
    in_dim = 1
    for s in input_shape:
        in_dim *= int(s)
    out_dim = int(num_classes) if task == "classify" else 1
    return myMLP(in_dim, out_dim)


# ============================================================================
# 语义分割模板（想接自己的分割模型就照这个结构写）：
#   直接复制 deep_lab/user_models/example_seg.py 改一改即可；
#   要点：输出 (B, num_classes, H, W) 的 logits（不要全局池化、不要 softmax）。
# ============================================================================

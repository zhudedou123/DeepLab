# -*- coding: utf-8 -*-
"""示例：后台代码定义的 CNN（可直接复制修改成你自己的网络）。

亮点：不依赖输入图片尺寸（用自适应池化），28x28 / 64x64 都能跑。
"""
import torch
import torch.nn as nn

TITLE = "示例：CNN（后台代码）"
DESC = "三层卷积 + 自适应池化的 CNN，能处理不同尺寸的图片，适合 MNIST / Fashion-MNIST 等图像任务"
TASKS = ["classify", "regress"]   # 只支持分类/回归；分割任务需要输出 (B, 类别数, H, W)
IMAGE_ONLY = True                  # 卷积网络只能吃图像输入，表格数据下网页会隐藏它


class _MyCNN(nn.Module):
    def __init__(self, in_ch, out_dim):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_ch, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, out_dim),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build(input_shape, num_classes, task):
    if len(input_shape) != 3:
        raise ValueError("这个示例 CNN 只支持图像数据集（输入需要是 (C,H,W)）")
    out_dim = int(num_classes) if task == "classify" else 1
    return _MyCNN(int(input_shape[0]), out_dim)

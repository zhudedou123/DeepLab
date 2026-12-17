# -*- coding: utf-8 -*-
"""示例：后台代码定义的语义分割网络（编码-解码 + 跳跃连接）。

这是给「自定义代码模型」用的分割模板：复制成 my_seg.py 改一改，
就能接入自己的分割网络（接口约定见 deep_lab/core/user_models.py）。

关键约定：
  - build() 返回的模型输入 (B, 3, H, W)，输出 (B, num_classes, H, W) 的 logits；
  - 不要做全局池化/展平，也不要加 softmax（训练时交叉熵内部会做）；
  - H、W 需要能被 4 整除（本示例下采样两次）。
"""
import torch
import torch.nn as nn

TITLE = "示例：分割小网络（后台代码）"
DESC = "编码-解码 + 跳跃连接的轻量分割网络，输出逐像素类别；可复制成 my_seg.py 改成自己的分割网络"
TASKS = ["segment"]   # 只用于语义分割数据集（SW / QTPL / 演示集）


class _MySegNet(nn.Module):
    def __init__(self, in_ch=3, num_classes=2, base=16):
        super().__init__()
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_ch, base, 3, padding=1), nn.BatchNorm2d(base), nn.ReLU(inplace=True),
            nn.Conv2d(base, base, 3, padding=1), nn.BatchNorm2d(base), nn.ReLU(inplace=True),
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(base, base * 2, 3, padding=1), nn.BatchNorm2d(base * 2), nn.ReLU(inplace=True),
            nn.Conv2d(base * 2, base * 2, 3, padding=1), nn.BatchNorm2d(base * 2), nn.ReLU(inplace=True),
        )
        self.bottleneck = nn.Sequential(
            nn.Conv2d(base * 2, base * 4, 3, padding=1), nn.BatchNorm2d(base * 4), nn.ReLU(inplace=True),
        )
        self.up1 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec1 = nn.Sequential(
            nn.Conv2d(base * 4, base * 2, 3, padding=1), nn.BatchNorm2d(base * 2), nn.ReLU(inplace=True),
        )
        self.up2 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec2 = nn.Sequential(
            nn.Conv2d(base * 2, base, 3, padding=1), nn.BatchNorm2d(base), nn.ReLU(inplace=True),
        )
        self.head = nn.Conv2d(base, num_classes, 1)   # 每个像素的类别分数（logits）

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(nn.functional.max_pool2d(e1, 2))
        b = self.bottleneck(nn.functional.max_pool2d(e2, 2))
        d1 = self.dec1(torch.cat([self.up1(b), e2], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d1), e1], dim=1))
        return self.head(d2)


def build(input_shape, num_classes, task):
    """input_shape: (C,H,W)；输出 (B,num_classes,H,W) logits。"""
    if task != "segment":
        raise ValueError("这个模型是语义分割模型，请选择「分割」数据集")
    if len(input_shape) != 3:
        raise ValueError("分割模型需要图像数据集（输入是 (C,H,W)）")
    _, h, w = (int(v) for v in input_shape)
    if h % 4 or w % 4:
        raise ValueError(f"本示例分割网络要求高宽能被 4 整除，当前输入 {h}×{w}")
    return _MySegNet(int(input_shape[0]), int(num_classes), base=16)

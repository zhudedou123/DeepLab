# -*- coding: utf-8 -*-
"""模型构建模块：按前端传入的结构配置动态搭建 MLP / CNN。

结构配置示例：
    MLP: {"hidden": [128, 64], "activation": "relu", "dropout": 0.2, "batch_norm": False}
    CNN: {"convs": [{"out": 8, "k": 3, "pool": 2}, ...], "fc": [64],
          "activation": "relu", "dropout": 0.2, "batch_norm": False}
"""
from __future__ import annotations

import math

import torch
from torch import nn

from . import registry

ACT_MAP = {
    "relu": nn.ReLU,
    "leaky_relu": lambda: nn.LeakyReLU(0.1),
    "gelu": nn.GELU,
    "tanh": nn.Tanh,
    "sigmoid": nn.Sigmoid,
    "elu": nn.ELU,
}


def _act(name: str) -> nn.Module:
    return ACT_MAP.get(name or "relu", nn.ReLU)()


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# MLP
# ---------------------------------------------------------------------------
class MLPModel(nn.Module):
    def __init__(self, input_dim: int, hidden: list[int], out_dim: int,
                 activation: str = "relu", dropout: float = 0.0,
                 batch_norm: bool = False):
        super().__init__()
        layers: list[nn.Module] = [nn.Flatten()]
        last = input_dim
        for h in hidden:
            h = int(h)
            layers.append(nn.Linear(last, h))
            if batch_norm:
                layers.append(nn.BatchNorm1d(h))
            layers.append(_act(activation))
            if dropout and dropout > 0:
                layers.append(nn.Dropout(float(dropout)))
            last = h
        layers.append(nn.Linear(last, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ---------------------------------------------------------------------------
# CNN
# ---------------------------------------------------------------------------
class CNNModel(nn.Module):
    def __init__(self, in_ch: int, convs: list[dict], fc: list[int], out_dim: int,
                 activation: str = "relu", dropout: float = 0.0,
                 batch_norm: bool = False):
        super().__init__()
        blocks: list[nn.Module] = []
        ch = in_ch
        for c in convs:
            out_ch = int(c.get("out", 8))
            k = int(c.get("k", 3))
            pad = k // 2
            blocks.append(nn.Conv2d(ch, out_ch, kernel_size=k, padding=pad))
            if batch_norm:
                blocks.append(nn.BatchNorm2d(out_ch))
            blocks.append(_act(activation))
            if int(c.get("pool", 0)) > 0:
                blocks.append(nn.MaxPool2d(int(c["pool"])))
            ch = out_ch
        self.features = nn.Sequential(*blocks)

        head: list[nn.Module] = [nn.AdaptiveAvgPool2d(1), nn.Flatten()]
        last = ch
        for h in fc:
            h = int(h)
            head.append(nn.Linear(last, h))
            head.append(_act(activation))
            if dropout and dropout > 0:
                head.append(nn.Dropout(float(dropout)))
            last = h
        head.append(nn.Linear(last, out_dim))
        self.head = nn.Sequential(*head)

    def forward(self, x):
        return self.head(self.features(x))


# ---------------------------------------------------------------------------
# U-Net（语义分割）：编码器下采样 + 解码器上采样 + 跳跃连接
# ---------------------------------------------------------------------------
class DoubleConv(nn.Module):
    """U-Net 的基本块：Conv-BN-ReLU × 2。"""

    def __init__(self, in_ch: int, out_ch: int, batch_norm: bool = True):
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=not batch_norm)]
        if batch_norm:
            layers.append(nn.BatchNorm2d(out_ch))
        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=not batch_norm))
        if batch_norm:
            layers.append(nn.BatchNorm2d(out_ch))
        layers.append(nn.ReLU(inplace=True))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    """经典 U-Net：3 层下采样 → 瓶颈 → 3 层上采样，跳跃连接拼接浅层特征。"""

    def __init__(self, in_ch: int = 3, num_classes: int = 2, base: int = 16,
                 depth: int = 3, batch_norm: bool = True):
        super().__init__()
        self.depth = int(depth)
        chans = [int(base) * (2 ** i) for i in range(self.depth + 1)]
        self.encoders = nn.ModuleList()
        prev = int(in_ch)
        for c in chans[:-1]:
            self.encoders.append(DoubleConv(prev, c, batch_norm))
            prev = c
        self.bottleneck = DoubleConv(prev, chans[-1], batch_norm)
        self.upconvs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for i in range(self.depth - 1, -1, -1):
            self.upconvs.append(nn.ConvTranspose2d(chans[i + 1], chans[i], kernel_size=2, stride=2))
            self.decoders.append(DoubleConv(chans[i] * 2, chans[i], batch_norm))
        self.out_conv = nn.Conv2d(chans[0], max(2, int(num_classes)), kernel_size=1)

    def forward(self, x):
        skips = []
        for enc in self.encoders:
            x = enc(x)
            skips.append(x)
            x = nn.functional.max_pool2d(x, 2)
        x = self.bottleneck(x)
        for up, dec, skip in zip(self.upconvs, self.decoders, reversed(skips)):
            x = up(x)
            if x.shape[-2:] != skip.shape[-2:]:
                x = nn.functional.interpolate(x, size=skip.shape[-2:], mode="bilinear",
                                              align_corners=False)
            x = dec(torch.cat([skip, x], dim=1))
        return self.out_conv(x)


# ---------------------------------------------------------------------------
# 逐层搭建（seq）：按学习层次一层一层叠加
#   不加隐藏层 → 线性回归 / 逻辑回归（单层）
#   加全连接层 → 二层 / 三层 / 深层 MLP
#   加卷积层   → CNN（仅图像数据集）
# ---------------------------------------------------------------------------
def build_sequential(task: str, spec: dict, input_shape: tuple,
                     num_classes: int) -> tuple[nn.Module, dict]:
    spec = spec or {}
    layers: list[dict] = []
    for item in list(spec.get("layers") or [])[:16]:
        if not isinstance(item, dict):
            continue
        kind = str(item.get("kind") or "dense")
        if kind == "dense":
            units = int(item.get("units", 64) or 64)
            if not (1 <= units <= 8192):
                continue
            layers.append({"kind": "dense", "units": units,
                           "act": str(item.get("act") or "relu")})
        elif kind == "conv":
            out_ch = int(item.get("out", 16) or 16)
            if not (1 <= out_ch <= 2048):
                continue
            layers.append({"kind": "conv", "out": out_ch,
                           "k": max(1, min(int(item.get("k", 3) or 3), 9)),
                           "pool": max(1, min(int(item.get("pool", 2) or 2), 4))})
        elif kind == "dropout":
            p = float(item.get("p", 0.2) or 0.0)
            layers.append({"kind": "dropout", "p": max(0.0, min(p, 0.9))})
        elif kind == "bn":
            layers.append({"kind": "bn"})

    out_dim = num_classes if task == "classify" else 1
    is_image = len(input_shape) == 3
    modules: list[nn.Module] = []
    shape: list[int] = list(input_shape)
    n_hidden = 0
    n_conv = 0

    for lay in layers:
        if lay["kind"] == "dense":
            if len(shape) == 3:
                if n_conv > 0:
                    # 前面的卷积结果 → 自适应池化压平后接全连接（每通道一个数）
                    modules.append(nn.AdaptiveAvgPool2d(1))
                    modules.append(nn.Flatten())
                    shape = [shape[0]]
                else:
                    # 原始图像输入直接接全连接 → 整图展平（如 1×28×28 → 784），
                    # 不能池化成 1 个像素，否则模型只看得到整图平均亮度
                    modules.append(nn.Flatten())
                    shape = [shape[0] * shape[1] * shape[2]]
            modules.append(nn.Linear(shape[0], lay["units"]))
            if lay["act"]:
                modules.append(_act(lay["act"]))
            shape = [lay["units"]]
            n_hidden += 1
        elif lay["kind"] == "conv":
            if not is_image:
                raise ValueError("卷积层只能用于图像数据集（MNIST / Fashion-MNIST 等）")
            if len(shape) != 3:
                raise ValueError("卷积层必须放在所有全连接层之前")
            c, h, w = shape
            modules.append(nn.Conv2d(c, lay["out"], kernel_size=lay["k"],
                                     padding=lay["k"] // 2))
            modules.append(nn.ReLU())
            pool = lay["pool"]
            if pool > 1 and min(h, w) > pool:
                modules.append(nn.MaxPool2d(pool))
                h, w = max(1, h // pool), max(1, w // pool)
            shape = [lay["out"], h, w]
            n_hidden += 1
            n_conv += 1
        elif lay["kind"] == "dropout":
            if lay["p"] > 0:
                modules.append(nn.Dropout(lay["p"]))
        elif lay["kind"] == "bn":
            if len(shape) == 3:
                modules.append(nn.BatchNorm2d(shape[0]))
            else:
                modules.append(nn.BatchNorm1d(shape[0]))

    # 输出层：由任务类型自动决定（分类 = 类别数，回归 = 1 个数值）
    if len(shape) == 3:
        if n_conv > 0:
            modules.append(nn.AdaptiveAvgPool2d(1))
            modules.append(nn.Flatten())
            shape = [shape[0]]
        else:
            # 没有任何卷积/全连接隐藏层，直接对原始图像做单层回归/分类 → 展平
            modules.append(nn.Flatten())
            shape = [shape[0] * shape[1] * shape[2]]
    in_dim = shape[0]
    modules.append(nn.Linear(in_dim, out_dim))
    model = nn.Sequential(*modules)

    # ---- 层次描述（留给前端/结果页展示）----
    if n_conv > 0:
        arch = f"CNN 卷积网络（{n_conv} 个卷积层）"
    elif n_hidden == 0:
        arch = ("线性回归（单层）" if task == "regress"
                else "逻辑回归 / Softmax 回归（单层）")
    elif n_hidden == 1:
        arch = "二层神经网络（1 层隐藏层）"
    elif n_hidden == 2:
        arch = "三层神经网络（2 层隐藏层）"
    else:
        arch = f"深层神经网络（{n_hidden} 层隐藏层）"
    pieces = []
    for lay in layers:
        if lay["kind"] == "dense":
            pieces.append(f"Dense {lay['units']}({lay['act']})")
        elif lay["kind"] == "conv":
            pieces.append(f"Conv {lay['out']}ch(k{lay['k']},池{lay['pool']})")
        elif lay["kind"] == "dropout":
            pieces.append(f"Dropout {lay['p']}")
        elif lay["kind"] == "bn":
            pieces.append("BatchNorm")
    in_desc = "×".join(str(int(v)) for v in input_shape)
    body = " → ".join(pieces) if pieces else "无隐藏层"
    desc = f"{arch}：输入 {in_desc} → {body} → 输出 {out_dim}"
    info = {
        "model_type": "seq",
        "desc": desc,
        "architecture": arch,
        "params": count_parameters(model),
        "layers": describe_layers(model),
    }
    return model, info


# ---------------------------------------------------------------------------
# 自定义模型输出校验：尽早发现「输出形状不对」，避免训练到一半才报看不懂的错
# ---------------------------------------------------------------------------
def _validate_model_output(model, task: str, input_shape: tuple, num_classes: int, label: str):
    """用假数据跑一次 forward，检查输出形状是否与任务匹配；不匹配时抛中文错误。"""
    import torch

    if len(input_shape) == 3:
        dummy = torch.zeros(2, *(int(v) for v in input_shape))
    else:
        dummy = torch.zeros(2, int(input_shape[0]))
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            out = model(dummy)
    except Exception as exc:
        raise ValueError(f"{label} 前向计算失败：{type(exc).__name__}: {exc}") from exc
    finally:
        model.train(was_training)

    if not torch.is_tensor(out):
        raise ValueError(f"{label} 的 forward() 必须返回 torch.Tensor，实际返回 {type(out).__name__}")

    if task == "segment":
        expected = (2, int(num_classes), int(input_shape[1]), int(input_shape[2]))
        if out.dim() != 4 or tuple(out.shape[1:]) != expected[1:]:
            raise ValueError(
                f"{label} 的输出形状是 {tuple(out.shape)}，但语义分割要求 "
                f"(B, 类别数, H, W) = {expected} 的 logits。请检查 build()："
                "分割模型不要做全局池化/展平，最后一层应是 Conv2d(c, num_classes, 1)，"
                "输出每个像素的类别分数（参考 user_models/example_seg.py 或 models.py 的 UNet）。"
            )
    elif task == "classify":
        if out.dim() != 2 or out.size(1) != int(num_classes):
            raise ValueError(
                f"{label} 的输出形状是 {tuple(out.shape)}，分类任务要求 (B, 类别数) = (B, {num_classes})。"
                "请检查 build() 是否把 out_dim 写成 num_classes。"
            )
    else:  # regress
        if not (out.dim() == 2 and out.size(1) == 1) and out.dim() != 1:
            raise ValueError(
                f"{label} 的输出形状是 {tuple(out.shape)}，回归任务要求 (B, 1) 或 (B,)。"
            )
    return out


# ---------------------------------------------------------------------------
# 统一构建入口
# ---------------------------------------------------------------------------
def build_model(task: str, model_type: str, spec: dict,
                input_shape: tuple, num_classes: int) -> tuple[nn.Module, dict]:
    """返回 (model, info)，info 里含参数量与结构描述，供结果页展示。"""
    spec = spec or {}
    if task == "segment" and model_type in ("seq", "layers", "mlp", "cnn"):
        raise ValueError(
            "语义分割任务请使用「U-Net」或「自定义代码模型」；"
            "逐层搭建的 MLP / CNN 输出的是整张图的类别，不能做逐像素分割。"
        )
    if model_type in ("seq", "layers"):
        return build_sequential(task, spec, input_shape, num_classes)

    # ---- 自定义代码模型：结构完全由 deep_lab/user_models/ 里的 build() 决定 ----
    if model_type == "custom":
        from . import user_models  # 局部导入，避免平台其它模块被用户代码影响

        user_key = str(spec.get("user_key") or "").strip()
        entry = user_models.get(user_key)
        allowed_tasks = entry.get("tasks")
        if allowed_tasks and task not in allowed_tasks:
            raise ValueError(
                f"自定义模型 {user_key!r}（{entry['title']}）在文件里声明只支持任务 "
                f"{allowed_tasks}，不能用于 {task} 任务。"
                "如果它确实支持语义分割，请在模型文件里加上 TASKS = [\"segment\"]。"
            )
        try:
            model = entry["builder"](tuple(input_shape), int(num_classes), task)
        except Exception as exc:
            raise ValueError(
                f"自定义模型 {user_key!r} 的 build() 执行失败：{type(exc).__name__}: {exc}"
            ) from exc
        if not isinstance(model, nn.Module):
            raise ValueError(
                f"自定义模型 {user_key!r} 的 build() 必须返回 torch.nn.Module，"
                f"实际返回了 {type(model).__name__}"
            )
        _validate_model_output(model, task, input_shape, int(num_classes),
                               f"自定义模型 {user_key!r}（{entry['title']}）")
        info = {
            "model_type": "custom",
            "desc": f"自定义代码模型：{entry['title']}（{entry['file']}）",
            "params": count_parameters(model),
            "layers": describe_layers(model),
        }
        return model, info

    # ---- U-Net：语义分割专用，结构由 base 通道数决定 ----
    if model_type == "unet":
        if task != "segment":
            raise ValueError("U-Net 只能用于语义分割任务，请选择「SEG 分割」数据集")
        if len(input_shape) != 3:
            raise ValueError("U-Net 需要图像数据集（3 维输入）")
        in_ch, h_in, w_in = (int(v) for v in input_shape)
        base = int(spec.get("base", 16) or 16)
        base = max(8, min(base, 128))
        depth = 3
        size = 2 ** depth
        if h_in % size or w_in % size:
            raise ValueError(f"U-Net 要求图像高宽都能被 {size} 整除，当前输入 {h_in}×{w_in}")
        n_cls = max(2, int(num_classes or 2))
        model = UNet(in_ch, n_cls, base, depth)
        desc = (f"U-Net：输入 {in_ch}×{h_in}×{w_in} → 编码 {depth} 层（基础通道 {base}）"
                f" → 解码 {depth} 层 + 跳跃连接 → 输出 {n_cls} 类逐像素概率")
        info = {
            "model_type": "unet",
            "desc": desc,
            "architecture": f"U-Net（base {base}，{depth} 层下采样/上采样）",
            "params": count_parameters(model),
            "layers": describe_layers(model),
        }
        return model, info

    activation = spec.get("activation", "relu")
    dropout = float(spec.get("dropout", 0.0) or 0.0)
    batch_norm = bool(spec.get("batch_norm", False))
    out_dim = num_classes if task == "classify" else 1

    if model_type == "mlp":
        input_dim = int(math.prod(input_shape))
        hidden = [int(h) for h in spec.get("hidden", [])][:8]
        hidden = [h for h in hidden if 1 <= h <= 4096]
        model = MLPModel(input_dim, hidden, out_dim, activation, dropout, batch_norm)
        desc = f"MLP：输入 {input_dim} 维 → " + " → ".join(str(h) for h in hidden) + f" → 输出 {out_dim}"
    elif model_type == "cnn":
        if len(input_shape) != 3:
            raise ValueError("CNN 需要图像数据集（3 维输入），当前数据集是向量数据")
        in_ch, h_in, w_in = input_shape
        convs = spec.get("convs") or []
        convs = [
            {"out": int(c.get("out", 8)), "k": int(c.get("k", 3)),
             "pool": int(c.get("pool", 2))}
            for c in convs
            if int(c.get("out", 8)) > 0
        ][:6]
        fc = [int(h) for h in spec.get("fc", [])][:3]
        model = CNNModel(in_ch, convs, fc, out_dim, activation, dropout, batch_norm)
        layers = "、".join(f"{c['out']}通道(核{c['k']},池{c['pool']})" for c in convs)
        desc = f"CNN：{layers} → 全连接 {'/'.join(str(h) for h in fc) or '无'} → 输出 {out_dim}"
    else:
        raise ValueError(f"未知模型类型: {model_type}")

    info = {
        "model_type": model_type,
        "desc": desc,
        "params": count_parameters(model),
        "layers": describe_layers(model),
    }
    return model, info


def describe_layers(model: nn.Module, max_items: int = 30) -> list[dict]:
    """把模型展开成「层名 / 类型 / 输出尺寸 / 参数量」列表，便于前端展示。"""
    rows: list[dict] = []
    for name, module in model.named_modules():
        if name == "" or len(rows) >= max_items:
            continue
        if isinstance(module, nn.Sequential):
            continue
        params = sum(p.numel() for p in module.parameters(recurse=False))
        rows.append({
            "name": name,
            "type": module.__class__.__name__,
            "params": int(params),
        })
    return rows

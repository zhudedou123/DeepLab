# -*- coding: utf-8 -*-
"""注册表：数据集 / 模型 / 指标 / 损失 / 优化器。

设计目标——**可扩展**：
    想加一个新的数据集？在 datasets.py 里写一个 load_xxx 函数，再
    调用 register_dataset("xxx", ...) 一行注册即可，前端下拉框自动出现。
    想加一个新的指标？在 metrics.py 里写函数 + register_metric 一行。

前端通过 GET /api/meta 拿到全部注册信息，不需要改前端代码。
"""
from typing import Callable


class RegistryEntry(dict):
    """简单的 dict 子类，方便属性访问。"""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


# key -> RegistryEntry
DATASETS: dict[str, RegistryEntry] = {}
METRICS: dict[str, RegistryEntry] = {}
LOSSES: dict[str, RegistryEntry] = {}
OPTIMIZERS: dict[str, RegistryEntry] = {}
ACTIVATIONS: dict[str, Callable] = {}

MODEL_TYPES = [
    {
        "key": "mlp",
        "title": "MLP 多层感知机",
        "desc": "自动展平输入，按 hidden 列表逐层堆叠全连接层。适合一维特征数据和简单图像。",
        "fields": [
            {"key": "hidden", "label": "隐藏层结构（每层神经元数）", "type": "int_list",
             "default": [128, 64], "hint": "层数 = 列表长度，例如 [128, 64, 32] 表示 3 层隐藏层"},
        ],
    },
    {
        "key": "cnn",
        "title": "CNN 卷积神经网络",
        "desc": "卷积块逐层堆叠，最后自适应池化 + 全连接输出。需要图像输入（C×H×W）。",
        "fields": [
            {"key": "convs", "label": "卷积层结构（通道数）", "type": "conv_list",
             "default": [{"out": 8, "k": 3, "pool": 2}, {"out": 16, "k": 3, "pool": 2}],
             "hint": "每项 = 一层卷积：out 输出通道、k 卷积核、pool 池化倍数（1 表示不池化）"},
            {"key": "fc", "label": "分类头隐藏层（每层神经元数）", "type": "int_list",
             "default": [64], "hint": "卷积之后的全连接层，最后一层由任务自动决定"},
        ],
    },
    {
        "key": "unet",
        "title": "U-Net 语义分割网络",
        "desc": "编码器逐层下采样提取特征，解码器逐层上采样恢复分辨率，跳跃连接把浅层细节接回来，"
                "输出与原图同尺寸的逐像素类别。语义分割的经典模型。",
        "fields": [
            {"key": "base", "label": "基础通道数", "type": "int", "default": 16,
             "hint": "16 = 轻量（最快）；32 = 更强但更慢"},
        ],
    },
]


# 模型模板：前端按「学习层次」一键套用，也可以在模板基础上逐层增删
#   学习路径：线性回归/逻辑回归（单层）→ MLP 加隐藏层 → CNN 卷积
MODEL_TEMPLATES = [
    {
        "key": "linear_reg", "title": "线性回归（单层）",
        "desc": "没有任何隐藏层，输入直接连到 1 个输出：y = Wx + b。学习层次的地基。",
        "task": "regress", "image_only": False, "layers": [],
    },
    {
        "key": "logistic", "title": "逻辑回归 / Softmax",
        "desc": "没有隐藏层，输入直接连到类别输出，等价于单层神经网络分类器。",
        "task": "classify", "image_only": False, "layers": [],
    },
    {
        "key": "mlp1", "title": "二层 MLP（1 个隐藏层）",
        "desc": "加 1 个 64 神经元的隐藏层 + 激活函数，模型能学非线性关系。",
        "task": "any", "image_only": False,
        "layers": [{"kind": "dense", "units": 64, "act": "relu"}],
    },
    {
        "key": "mlp2", "title": "三层 MLP（2 个隐藏层）",
        "desc": "128 → 64 两层隐藏层，容量更大，适合中等难度分类。",
        "task": "any", "image_only": False,
        "layers": [{"kind": "dense", "units": 128, "act": "relu"},
                   {"kind": "dense", "units": 64, "act": "relu"}],
    },
    {
        "key": "mlp3", "title": "深层 MLP（3 个隐藏层）",
        "desc": "256 → 128 → 64，层数更多、表达能力更强，也更容易过拟合（可加 Dropout）。",
        "task": "any", "image_only": False,
        "layers": [{"kind": "dense", "units": 256, "act": "relu"},
                   {"kind": "dense", "units": 128, "act": "relu"},
                   {"kind": "dense", "units": 64, "act": "relu"}],
    },
    {
        "key": "cnn_basic", "title": "CNN 基础（2 层卷积）",
        "desc": "两层卷积 + 池化提取图像特征，再接输出层。图像任务的第一站。",
        "task": "any", "image_only": True,
        "layers": [{"kind": "conv", "out": 8, "k": 3, "pool": 2},
                   {"kind": "conv", "out": 16, "k": 3, "pool": 2}],
    },
    {
        "key": "cnn_deep", "title": "CNN 加深（3 层卷积）",
        "desc": "16 → 32 → 64 通道逐层加宽，感受野更大，适合更难的图像分类。",
        "task": "any", "image_only": True,
        "layers": [{"kind": "conv", "out": 16, "k": 3, "pool": 2},
                   {"kind": "conv", "out": 32, "k": 3, "pool": 2},
                   {"kind": "conv", "out": 64, "k": 3, "pool": 2}],
    },
    # ---- 语义分割（segment）：U-Net 编码-解码模型 ----
    {
        "key": "unet_small", "title": "U-Net 轻量（base 16）",
        "desc": "3 层下采样 + 3 层上采样 + 跳跃连接，基础通道 16，训练快，分割入门首选。",
        "task": "segment", "image_only": True, "unet_base": 16, "layers": [],
    },
    {
        "key": "unet_deep", "title": "U-Net 加深（base 32）",
        "desc": "基础通道翻倍到 32，特征表达更强、也更容易过拟合，用来对比轻量版。",
        "task": "segment", "image_only": True, "unet_base": 32, "layers": [],
    },
]


def register_dataset(key: str, title: str, task: str, loader: Callable, desc: str = "",
                     kind: str = "vector", builtin: bool = True,
                     tags: list[str] | None = None, **extra) -> None:
    """注册一个数据集加载器。

    loader: 无参函数（或接受 **kw 的函数），返回 DatasetBundle / SegDatasetBundle。
    task: "classify" 分类 / "regress" 回归 / "segment" 语义分割。
    kind: "vector" 一维特征 / "image" 图像（C,H,W）/ "image_seg" 图像分割。
    tags: 前端展示/搜索用的标签，例如 ["分类", "数字", "入门", "教育"]。
    """
    DATASETS[key] = RegistryEntry(
        key=key, title=title, task=task, loader=loader, desc=desc,
        kind=kind, builtin=builtin, tags=list(tags or []), **extra,
    )


def dataset_specs() -> list[dict]:
    """返回给前端的公开描述（不含 loader 函数本身）。"""
    out = []
    for key, ds in DATASETS.items():
        out.append({
            "key": key,
            "title": ds["title"],
            "task": ds["task"],
            "kind": ds["kind"],
            "desc": ds.get("desc", ""),
            "builtin": ds.get("builtin", True),
            "tags": list(ds.get("tags", [])),
            "extra": {k: v for k, v in ds.items()
                      if k not in ("key", "title", "task", "loader", "desc",
                                   "kind", "builtin", "tags")},
        })
    return out


def register_metric(key: str, task: str, title: str, fn: Callable, desc: str = "", **extra) -> None:
    METRICS[key] = RegistryEntry(key=key, task=task, title=title, fn=fn, desc=desc, **extra)


def metric_specs(task: str | None = None) -> list[dict]:
    return [
        {"key": m["key"], "task": m["task"], "title": m["title"], "desc": m.get("desc", ""),
         "percent": bool(m.get("percent", False))}
        for m in METRICS.values() if task is None or m["task"] == task
    ]


def register_loss(key: str, task: str, title: str, factory: Callable, desc: str = "") -> None:
    """factory(**kwargs) -> nn.Module 实例。"""
    LOSSES[key] = RegistryEntry(key=key, task=task, title=title, factory=factory, desc=desc)


def loss_specs(task: str | None = None) -> list[dict]:
    return [
        {"key": l["key"], "task": l["task"], "title": l["title"], "desc": l.get("desc", "")}
        for l in LOSSES.values() if task is None or l["task"] == task
    ]


def register_optimizer(key: str, title: str, cls: Callable, desc: str = "") -> None:
    OPTIMIZERS[key] = RegistryEntry(key=key, title=title, cls=cls, desc=desc)


def optimizer_specs() -> list[dict]:
    return [
        {"key": o["key"], "title": o["title"], "desc": o.get("desc", "")}
        for o in OPTIMIZERS.values()
    ]


def get_loss(key: str):
    if key not in LOSSES:
        raise KeyError(f"未知损失函数: {key}")
    return LOSSES[key]


def get_optimizer(key: str):
    if key not in OPTIMIZERS:
        raise KeyError(f"未知优化器: {key}")
    return OPTIMIZERS[key]


def get_metric(key: str):
    if key not in METRICS:
        raise KeyError(f"未知评估指标: {key}")
    return METRICS[key]

# -*- coding: utf-8 -*-
"""数据集模块：内置数据集加载 + 自定义数据集导入 + 统一的数据包结构。

扩展新数据集 = 写一个 load_xxx() 函数 + 一行 register_dataset(...)。
"""
from __future__ import annotations

import json
import random
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .. import config
from . import registry

# 进程内数据集缓存（图像数据集较大，避免每次训练重复读盘）
_CACHE: "OrderedDict[str, DatasetBundle]" = OrderedDict()
_CACHE_MAX = 3


@dataclass
class DatasetBundle:
    """统一的数据包：训练/测试张量 + 任务类型 + 元信息。"""

    key: str
    title: str
    task: str                      # "classify" | "regress"
    kind: str                      # "vector" | "image"
    input_shape: tuple             # 一维 (D,)；图像 (C, H, W)
    X_train: Tensor
    y_train: Tensor
    X_test: Tensor
    y_test: Tensor
    num_classes: int = 0
    class_names: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)   # 标准化参数、来源等

    # ---- 给前端/结果页用的摘要 ------------------------------------------------
    def summary(self) -> dict:
        d = {
            "key": self.key,
            "title": self.title,
            "task": self.task,
            "kind": self.kind,
            "input_shape": list(self.input_shape),
            "train_size": int(self.X_train.shape[0]),
            "test_size": int(self.X_test.shape[0]),
            "num_classes": self.num_classes,
            "class_names": self.class_names[:20],
            "meta": {k: v for k, v in self.meta.items() if k != "raw"},
        }
        if self.task == "regress":
            y_real = self._y_real(self.y_test)
            d["target_range"] = [float(y_real.min()), float(y_real.max())]
            d["target_unit"] = self.meta.get("target_unit", "")
        return d

    def _y_real(self, y: Tensor) -> np.ndarray:
        """把标准化后的回归目标还原成真实单位。"""
        y = y.detach().cpu().numpy().reshape(-1)
        mean = self.meta.get("y_mean", 0.0)
        std = self.meta.get("y_std", 1.0)
        return y * std + mean


# ---- 通用工具 ----------------------------------------------------------------
def _to_float_tensor(x) -> Tensor:
    return torch.as_tensor(np.asarray(x), dtype=torch.float32)


def _normalize_images(x: Tensor) -> Tensor:
    """uint8 [0,255] -> [-1,1]。"""
    if x.dtype != torch.float32:
        x = x.float()
    if x.max() > 1.0:
        x = x / 255.0
    return (x - 0.5) / 0.5


def _normalize_vectors(x: Tensor, meta_source: dict, prefix: str) -> Tensor:
    """用训练集统计量做 z-score 标准化，参数写回 meta_source。"""
    x = x.float()
    mean = x.mean(dim=0)
    std = x.std(dim=0)
    std = torch.where(std < 1e-8, torch.ones_like(std), std)
    meta_source[f"{prefix}_mean"] = [round(float(v), 6) for v in mean]
    meta_source[f"{prefix}_std"] = [round(float(v), 6) for v in std]
    return (x - mean) / std


def _regress_target(y: Tensor, meta_source: dict) -> Tensor:
    """回归目标标准化（训练更稳），参数写回 meta。"""
    y = y.float().reshape(-1, 1)
    mean = float(y.mean())
    std = float(y.std())
    if std < 1e-8:
        std = 1.0
    meta_source["y_mean"] = round(mean, 6)
    meta_source["y_std"] = round(std, 6)
    return (y - mean) / std


def _split_numpy(X, y, train_ratio: float, seed: int = 42):
    """按比例随机切分（分类任务做分层尽量简单，直接用随机打乱）。"""
    n = len(X)
    idx = np.arange(n)
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)
    n_train = int(n * train_ratio)
    return idx[:n_train], idx[n_train:]


def _load_cached(key: str, loader) -> DatasetBundle:
    if key in _CACHE:
        _CACHE.move_to_end(key)
        return _CACHE[key]
    bundle = loader()
    _CACHE[key] = bundle
    _CACHE.move_to_end(key)
    while len(_CACHE) > _CACHE_MAX:
        _CACHE.popitem(last=False)
    return bundle


def clear_cache():
    _CACHE.clear()


def get_dataset_bundle(key: str) -> DatasetBundle:
    if key not in registry.DATASETS:
        raise KeyError(f"未知数据集: {key}")
    ds = registry.DATASETS[key]
    return _load_cached(key, lambda: ds["loader"]())


# ============================================================================
# 内置数据集
# ============================================================================
FEATURE_NAMES = ["面积(㎡)", "房龄(年)", "房间数", "楼层", "距地铁(km)",
                 "学区评分", "装修等级", "商圈距离(km)"]
CLASSIC_CITY = "长三角某城市"


def load_synth_reg() -> DatasetBundle:
    """合成房价数据：8 个可解释特征 + 线性关系 + 噪声，用于演示线性回归/MLP 回归。"""
    rng = np.random.default_rng(config.SEED)
    n = 2400
    area = rng.uniform(40, 180, n).round(1)
    age = rng.integers(0, 31, n).astype(float)
    rooms = rng.integers(1, 6, n).astype(float)
    floor = rng.integers(1, 33, n).astype(float)
    metro = rng.uniform(0.2, 6.0, n).round(2)
    school = rng.uniform(1, 10, n).round(2)
    decorate = rng.integers(1, 4, n).astype(float)      # 1 简装 2 精装 3 豪装
    mall = rng.uniform(0.3, 8.0, n).round(2)

    # 真实规律（万元）：面积是主要因素，房龄/地铁/学区/装修贡献次之
    price = (
        3.2 * area
        + 5.0 * rooms
        - 2.5 * age
        + 0.8 * floor
        - 18.0 * metro
        + 22.0 * school
        + 15.0 * decorate
        - 6.0 * mall
        + 120.0
        + rng.normal(0, 18, n)          # 噪声
    )
    price = np.clip(price, 150, 1100)
    X = np.stack([area, age, rooms, floor, metro, school, decorate, mall], axis=1)

    tr_idx, te_idx = _split_numpy(X, price, 0.8)
    meta = {"feature_names": FEATURE_NAMES, "target_unit": "万元",
            "target_name": "房价", "source": "合成数据（模拟真实市场规律）",
            "city": CLASSIC_CITY}
    meta_x = {}
    X_train = _normalize_vectors(_to_float_tensor(X[tr_idx]), meta_x, "x")
    X_test = ((_to_float_tensor(X[te_idx]) - torch.tensor(meta_x["x_mean"]))
              / torch.tensor(meta_x["x_std"]))
    y_train = _regress_target(_to_float_tensor(price[tr_idx]), meta)
    y_test = _regress_target(_to_float_tensor(price[te_idx]), meta)
    meta.update(meta_x)
    return DatasetBundle(
        key="synth_reg", title="房价回归（合成数据）", task="regress", kind="vector",
        input_shape=(8,), X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test,
        meta=meta,
    )


def _load_torchvision(cls, root: Path, train: bool):
    return cls(root=str(root), train=train, download=True)


def load_mnist() -> DatasetBundle:
    from torchvision import datasets

    root = config.BUILTIN_DATA_DIR
    train_ds = _load_torchvision(datasets.MNIST, root, True)
    test_ds = _load_torchvision(datasets.MNIST, root, False)
    X_train = _normalize_images(train_ds.data.unsqueeze(1))
    X_test = _normalize_images(test_ds.data.unsqueeze(1))
    y_train = train_ds.targets.long()
    y_test = test_ds.targets.long()
    return DatasetBundle(
        key="mnist", title="MNIST 手写数字", task="classify", kind="image",
        input_shape=(1, 28, 28), X_train=X_train, y_train=y_train,
        X_test=X_test, y_test=y_test, num_classes=10,
        class_names=[str(i) for i in range(10)],
        meta={"source": "torchvision.datasets.MNIST（离线文件放在 deep_lab/data/MNIST）"},
    )


def load_fashion_mnist() -> DatasetBundle:
    from torchvision import datasets

    root = config.BUILTIN_DATA_DIR
    train_ds = _load_torchvision(datasets.FashionMNIST, root, True)
    test_ds = _load_torchvision(datasets.FashionMNIST, root, False)
    X_train = _normalize_images(train_ds.data.unsqueeze(1))
    X_test = _normalize_images(test_ds.data.unsqueeze(1))
    y_train = train_ds.targets.long()
    y_test = test_ds.targets.long()
    names = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat",
             "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
    return DatasetBundle(
        key="fashion", title="Fashion-MNIST 服饰分类", task="classify", kind="image",
        input_shape=(1, 28, 28), X_train=X_train, y_train=y_train,
        X_test=X_test, y_test=y_test, num_classes=10, class_names=names,
        meta={"source": "torchvision.datasets.FashionMNIST（离线文件放在 deep_lab/data/FashionMNIST，缺失时自动下载）",
              "class_names_cn": ["T恤", "裤子", "套头衫", "连衣裙", "外套",
                                 "凉鞋", "衬衫", "运动鞋", "包", "短靴"]},
    )


# ============================================================================
# 经典表格数据集（内置 CSV 离线副本，按学习层次组织）
#   数据来自 sklearn 内置数据集，导出成 CSV 放进 data/builtin/，
#   平台运行时不依赖 scikit-learn，也不需要联网下载。
# ============================================================================
def _load_builtin_table(key: str, title: str, task: str, source: str,
                        target_name: str, target_unit: str = "") -> DatasetBundle:
    """读取 data/builtin/<key>.csv：前 N-1 列为特征，最后一列为目标。"""
    import pandas as pd

    path = config.BUILTIN_CSV_DIR / f"{key}.csv"
    if not path.exists():
        raise FileNotFoundError(f"内置数据文件缺失: {path}")
    df = pd.read_csv(path)
    target_col = df.columns[-1]
    feat_cols = [c for c in df.columns if c != target_col]
    X = df[feat_cols].to_numpy(dtype=np.float32)
    raw_y = df[target_col]

    meta = {"feature_names": [str(c) for c in feat_cols],
            "target_name": target_name,
            "source": source}
    tr_idx, te_idx = _split_numpy(X, raw_y, config.CUSTOM_TRAIN_RATIO, seed=config.SEED)
    X_train = _to_float_tensor(X[tr_idx])
    X_test = _to_float_tensor(X[te_idx])
    meta_x: dict = {}
    X_train = _normalize_vectors(X_train, meta_x, "x")
    X_test = (X_test - torch.tensor(meta_x["x_mean"])) / torch.tensor(meta_x["x_std"])
    meta.update(meta_x)

    if task == "regress":
        y_all = pd.to_numeric(raw_y, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        y_train = _regress_target(_to_float_tensor(y_all[tr_idx]), meta)
        y_test = _regress_target(_to_float_tensor(y_all[te_idx]), meta)
        meta["target_unit"] = target_unit
        return DatasetBundle(
            key=key, title=title, task="regress", kind="vector",
            input_shape=(len(feat_cols),), X_train=X_train, y_train=y_train,
            X_test=X_test, y_test=y_test, meta=meta,
        )

    y_all = raw_y.astype(str).to_numpy()
    classes, y_idx = np.unique(y_all, return_inverse=True)
    meta["class_names"] = [str(c) for c in classes]
    return DatasetBundle(
        key=key, title=title, task="classify", kind="vector",
        input_shape=(len(feat_cols),), X_train=X_train,
        y_train=torch.as_tensor(y_idx[tr_idx], dtype=torch.long),
        X_test=X_test, y_test=torch.as_tensor(y_idx[te_idx], dtype=torch.long),
        num_classes=len(classes), class_names=[str(c) for c in classes], meta=meta,
    )


def load_iris() -> DatasetBundle:
    return _load_builtin_table(
        "iris", "鸢尾花 Iris 三分类", "classify",
        "sklearn.datasets.load_iris（Fisher 1936 经典数据，离线副本）",
        target_name="品种")


def load_wine() -> DatasetBundle:
    return _load_builtin_table(
        "wine", "葡萄酒 Wine 三分类", "classify",
        "sklearn.datasets.load_wine（UCI Wine 经典数据，离线副本）",
        target_name="酒类")


def load_breast_cancer() -> DatasetBundle:
    return _load_builtin_table(
        "breast_cancer", "乳腺癌诊断 二分类", "classify",
        "sklearn.datasets.load_breast_cancer（UCI WDBC 经典数据，离线副本）",
        target_name="诊断结果")


def load_digits() -> DatasetBundle:
    return _load_builtin_table(
        "digits", "手写数字 8×8（Digits）", "classify",
        "sklearn.datasets.load_digits（UCI 手写数字，离线副本）",
        target_name="数字")


def load_diabetes() -> DatasetBundle:
    return _load_builtin_table(
        "diabetes", "糖尿病进展回归", "regress",
        "sklearn.datasets.load_diabetes（Efron 2004 经典回归数据，离线副本）",
        target_name="一年后疾病进展")


def load_custom_csv(key: str) -> DatasetBundle:
    """加载用户上传的 CSV 数据集。

    文件：data/datasets/<key>.csv
    元信息：data/datasets/<key>.meta.json
        {"key","title","task","target_col","desc","created","n_samples"}
    规则：目标列以外的所有数值列作为特征。
    """
    import pandas as pd

    ds_dir = config.DATASETS_DIR
    csv_path = ds_dir / f"{key}.csv"
    meta_path = ds_dir / f"{key}.meta.json"
    if not csv_path.exists():
        raise FileNotFoundError(f"数据集文件不存在: {csv_path}")
    meta_file = json.loads(meta_path.read_text("utf-8")) if meta_path.exists() else {}
    task = meta_file.get("task", "classify")
    target_col = meta_file.get("target_col")

    df = pd.read_csv(csv_path)
    if target_col is None or target_col not in df.columns:
        target_col = df.columns[-1]
    feat_cols = [c for c in df.columns if c != target_col]
    X = df[feat_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
    raw_y = df[target_col]

    meta = {
        "feature_names": [str(c) for c in feat_cols],
        "target_name": str(target_col),
        "source": "用户上传 CSV",
    }
    tr_idx, te_idx = _split_numpy(X, raw_y, 0.8, seed=config.SEED)
    X_train = _to_float_tensor(X[tr_idx])
    X_test = _to_float_tensor(X[te_idx])

    if task == "regress":
        y_all = pd.to_numeric(raw_y, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        meta["target_unit"] = meta_file.get("target_unit", "")
        y_train = _regress_target(_to_float_tensor(y_all[tr_idx]), meta)
        y_test = _regress_target(_to_float_tensor(y_all[te_idx]), meta)
        bundle = DatasetBundle(
            key=key, title=meta_file.get("title", key), task="regress", kind="vector",
            input_shape=(len(feat_cols),), X_train=X_train, y_train=y_train,
            X_test=X_test, y_test=y_test, meta=meta,
        )
    else:
        y_all = raw_y.astype(str).to_numpy()
        classes, y_idx = np.unique(y_all, return_inverse=True)
        meta["class_names"] = [str(c) for c in classes]
        y_train = torch.as_tensor(y_idx[tr_idx], dtype=torch.long)
        y_test = torch.as_tensor(y_idx[te_idx], dtype=torch.long)
        bundle = DatasetBundle(
            key=key, title=meta_file.get("title", key), task="classify", kind="vector",
            input_shape=(len(feat_cols),), X_train=X_train, y_train=y_train,
            X_test=X_test, y_test=y_test, num_classes=len(classes),
            class_names=[str(c) for c in classes], meta=meta,
        )
    # 向量特征标准化：注意必须用训练集统计量
    meta_x = {}
    X_train_n = _normalize_vectors(X_train, meta_x, "x")
    X_test_n = (X_test - torch.tensor(meta_x["x_mean"]) ) / torch.tensor(meta_x["x_std"])
    bundle.meta.update(meta_x)
    bundle.X_train, bundle.X_test = X_train_n, X_test_n
    return bundle


# ============================================================================
# 注册内置数据集
# ============================================================================
def _register_image_folders():
    """注册 data/ 下按「子文件夹 = 类别」组织的图片数据集（目录存在才注册）。"""
    from . import image_datasets

    image_datasets.register_all()

def _register_builtin():
    # 标签规则：任务维度（分类/回归）+ 数据形态（表格/图像/数字）+ 难度（入门/进阶）+ 应用场景
    # ① 入门：线性回归 / 逻辑回归 / Softmax 回归（特征少、线性可分性好）
    registry.register_dataset(
        "iris", "鸢尾花 Iris 三分类", "classify", load_iris,
        desc="150 个样本、4 个特征（萼片/花瓣长宽）、3 类鸢尾花。1936 年 Fisher 经典数据集，"
             "逻辑回归就能到 ~96%，是学习分类基础层次的第一站。",
        kind="vector", tags=["分类", "表格", "入门", "生物"],
    )
    registry.register_dataset(
        "wine", "葡萄酒 Wine 三分类", "classify", load_wine,
        desc="178 个样本、13 个化学特征、3 类葡萄酒。UCI 经典表格分类数据，"
             "逻辑回归 / MLP 都适合，可以对比单层与多层的差别。",
        kind="vector", tags=["分类", "表格", "入门", "化学"],
    )
    # ② 进阶：加隐藏层 / 更深网络
    registry.register_dataset(
        "breast_cancer", "乳腺癌诊断 二分类", "classify", load_breast_cancer,
        desc="569 个样本、30 个细胞核特征、2 类（恶性/良性）。UCI 乳腺癌诊断经典数据，"
             "逻辑回归约 ~95%，加 1~2 个隐藏层可再提升。",
        kind="vector", tags=["分类", "表格", "进阶", "医疗"],
    )
    registry.register_dataset(
        "digits", "手写数字 8×8（Digits）", "classify", load_digits,
        desc="1797 个 8×8 手写数字样本（64 维输入）、10 类。比 MNIST 小、训练快，"
             "用 MLP 练手非常合适。",
        kind="vector", tags=["分类", "数字", "入门", "教育"],
    )
    registry.register_dataset(
        "diabetes", "糖尿病进展回归", "regress", load_diabetes,
        desc="442 个样本、10 个生理指标、回归任务（预测一年后疾病进展）。"
             "sklearn 经典回归数据，线性回归即可得到合理结果，MLP 可拟合非线性。",
        kind="vector", tags=["回归", "表格", "进阶", "医疗"],
    )
    registry.register_dataset(
        "synth_reg", "房价回归（合成数据）", "regress", load_synth_reg,
        desc="8 个可解释特征（面积/房龄/房间数/楼层/地铁/学区/装修/商圈），"
             "目标为房价（万元）。适合演示线性回归与 MLP 回归的差异。",
        kind="vector", unit="万元", tags=["回归", "表格", "入门", "金融"],
    )
    # ③ 图像：CNN 卷积网络
    registry.register_dataset(
        "mnist", "MNIST 手写数字", "classify", load_mnist,
        desc="10 类手写数字 0-9，60000 训练 / 10000 测试，28×28 灰度图。"
             "CNN 约 99%，MLP 约 97%。",
        kind="image", tags=["分类", "数字", "入门", "教育"],
    )
    registry.register_dataset(
        "fashion", "Fashion-MNIST 服饰分类", "classify", load_fashion_mnist,
        desc="10 类服饰单品，60000 训练 / 10000 测试，28×28 灰度图。"
             "比 MNIST 更难，CNN 约 91%。",
        kind="image", tags=["分类", "图像", "进阶", "教育"],
    )


def _register_custom_datasets():
    """扫描 data/datasets/ 下所有自定义数据集并注册。"""
    ds_dir = config.DATASETS_DIR
    for meta_path in sorted(ds_dir.glob("*.meta.json")):
        try:
            meta = json.loads(meta_path.read_text("utf-8"))
        except Exception:
            continue
        key = meta.get("key") or meta_path.stem.replace(".meta", "")
        if key in registry.DATASETS:
            continue

        def _loader(_key=key):
            return load_custom_csv(_key)

        task = meta.get("task", "classify")
        tags = meta.get("tags") or [("回归" if task == "regress" else "分类"), "表格", "自定义"]
        registry.register_dataset(
            key, meta.get("title", key), task, _loader,
            desc=meta.get("desc", "用户上传的数据集"),
            kind="vector", builtin=False, tags=tags,
        )


def _register_seg_datasets():
    """语义分割数据集（SW / QTPL / 合成演示 / data/seg 自定义）——懒加载、只存路径。"""
    from . import seg_datasets

    try:
        seg_datasets.register_all()
    except Exception as exc:  # 分割数据集异常不应拖垮整个平台
        print("[datasets] 分割数据集注册失败：%s: %s" % (type(exc).__name__, exc))


register_all = lambda: (_register_builtin(), _register_custom_datasets(),
                        _register_image_folders(), _register_seg_datasets())

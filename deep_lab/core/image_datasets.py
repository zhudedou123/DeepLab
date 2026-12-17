# -*- coding: utf-8 -*-
"""图片文件夹数据集：把「一个子文件夹 = 一个类别」的图片目录接入平台。

适用数据：ImageNet 子集 / Tiny-ImageNet / Imagenette / 自己拍的分类图片 /
          SW、QTPL 等「一张图 = 一个类别（可能多类）」的数据集。

默认存放位置（项目内 data/ 目录，存在才注册）：
    deep_lab/data/imagenet/     ← 子文件夹名 = 类别名
        n01440764/xxx.JPEG
        n01443537/xxx.JPEG
        ...
    deep_lab/data/sw/
    deep_lab/data/qtpl/

重启服务（python deep_lab/app.py）后：目录存在且至少有 2 个类别子文件夹时，
前端数据集下拉框自动出现；没放数据的目录不会注册，不影响其它功能。

几点说明：
  1. 图片会被统一缩放到 img_size（默认 64x64），第一次加载后缓存到
     deep_lab/data/cache/，下次启动直接读缓存；数据目录改动后缓存自动失效。
  2. max_per_class / max_classes 是速度保护：ImageNet 全量太大，
     只取前若干个类别、每类若干张，保证网页上点一下就能跑完。
  3. 想加新数据集：在 CANDIDATES 里加一行即可（或者改 root 指向任意目录）。
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch

from .. import config
from . import registry
from .datasets import DatasetBundle, _normalize_images

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".gif"}
BASE_ROOT = config.BUILTIN_DATA_DIR       # .../deep_lab/data/
TRAIN_RATIO = 0.8

# 图片文件夹数据集默认「全量参与训练」，但为了避免一次读入几十万张把内存撑爆，
# 设置总图片数上限；超出时按类别均衡截断（在数据集简介里会标注 truncated）。
# 如果机器内存大，可以把这个数字调大（例如 20000）；调小可加快首次加载。
MAX_TOTAL_IMAGES = 6000

# ---- 候选数据集：目录存在才会自动注册 --------------------------------------
CANDIDATES = [
    {
        "key": "imagenet_mini",
        "title": "ImageNet 子集（文件夹）",
        "folder": "imagenet",
        "img_size": (64, 64),
        "max_per_class": 0,      # 0 = 每类不限张数（全量参与训练）
        "max_classes": None,     # None = 不限制类别数
        "tags": ["分类", "图像", "进阶", "通用"],
        "desc": "ImageNet 子集（图片文件夹）：把图片按「子文件夹 = 类别」放进 data/imagenet/，"
                "首次加载会缩放为 64x64 并缓存。默认读取全部类别、全部图片参与训练，"
                "只受总量上限 MAX_TOTAL_IMAGES（默认 6000 张，可在 image_datasets.py 调整）约束；"
                "预览只展示 12 张。推荐用 Tiny-ImageNet（200 类）或 Imagenette（10 类）这样的子集。",
    },
    {
        "key": "sw",
        "title": "SW 数据集（文件夹）",
        "folder": "sw",
        "img_size": (64, 64),
        "max_per_class": 0,      # 0 = 全量
        "max_classes": None,
        "tags": ["分类", "图像", "进阶", "自定义"],
        "desc": "SW 数据集：按「子文件夹 = 类别」组织放到 data/sw/ 即可，类别数、样本数自动统计；"
                "所有图片都参与训练（预览只展示 12 张），总量上限见 image_datasets.py 的 MAX_TOTAL_IMAGES。",
    },
    {
        "key": "qtpl",
        "title": "QTPL 数据集（文件夹）",
        "folder": "qtpl",
        "img_size": (64, 64),
        "max_per_class": 0,      # 0 = 全量
        "max_classes": None,
        "tags": ["分类", "图像", "进阶", "自定义"],
        "desc": "QTPL 数据集：按「子文件夹 = 类别」组织放到 data/qtpl/ 即可，类别数、样本数自动统计；"
                "所有图片都参与训练（预览只展示 12 张），总量上限见 image_datasets.py 的 MAX_TOTAL_IMAGES。",
    },
]


# ---- 文件扫描 ----------------------------------------------------------------
def _list_images(folder: Path) -> list[Path]:
    try:
        return sorted(p for p in folder.iterdir()
                      if p.is_file() and p.suffix.lower() in IMG_EXTS)
    except OSError:
        return []


def _sub_dirs(root: Path) -> list[Path]:
    try:
        return sorted((p for p in root.iterdir()
                       if p.is_dir() and not p.name.startswith(".")),
                      key=lambda p: p.name)
    except OSError:
        return []


def _dir_signature(root: Path) -> float:
    """目录签名：根目录 + 每个类别子目录的修改时间取最大值。

    往某个类别里加/删图片会改变该子目录的 mtime，缓存随之失效；
    只 stat 子目录、不遍历图片，1000 个类别的目录也很快。
    """
    stamps = [root.stat().st_mtime]
    for d in _sub_dirs(root):
        try:
            stamps.append(d.stat().st_mtime)
        except OSError:
            pass
    return round(max(stamps), 3)


# ---- 缓存 --------------------------------------------------------------------
def _cache_path(key: str, img_size: tuple[int, int]) -> Path:
    return config.CACHE_DIR / f"imgds_{key}_{img_size[0]}x{img_size[1]}.npz"


def _cache_key(spec: dict, root: Path, img_size) -> dict:
    return {
        "root": str(root.resolve()),
        "img_size": list(img_size),
        "max_per_class": int(spec.get("max_per_class") or 0),
        "max_classes": spec.get("max_classes"),
        "max_total": MAX_TOTAL_IMAGES,
        "sign": _dir_signature(root),
    }


def _read_cache(path: Path, expected: dict):
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(z["meta"].item())
            if meta.get("sig") != expected:
                return None
            X = z["X"]
            y = z["y"]
            classes = list(z["classes"].tolist())
        return X, y, classes
    except Exception:
        return None


def _write_cache(path: Path, sig: dict, X, y, classes):
    try:
        np.savez(
            path,
            X=X,
            y=y,
            classes=np.asarray(classes, dtype=object),
            meta=np.asarray(json.dumps({"sig": sig, "classes": classes}, ensure_ascii=False)),
        )
    except Exception as exc:  # 缓存失败不影响正常使用
        print(f"[image_datasets] 缓存写入失败（不影响使用）：{exc}")


# ---- 读取 + 切分 --------------------------------------------------------------
def _collect(root: Path, classes: list[str], img_size, cap: int, rng: random.Random,
             max_total: int = 0):
    """读取图片：cap>0 时每类最多 cap 张；max_total>0 时总量超限按类别均衡截断。"""
    from PIL import Image

    w, h = img_size
    xs: list[np.ndarray] = []
    ys: list[int] = []
    skipped = 0
    for ci, cname in enumerate(classes):
        files = _list_images(root / cname)
        if cap and len(files) > cap:
            rng.shuffle(files)
            files = files[:cap]
        for p in files:
            try:
                with Image.open(p) as im:
                    arr = np.asarray(im.convert("RGB").resize((w, h)), dtype=np.uint8)
                xs.append(arr)
                ys.append(ci)
            except Exception:
                skipped += 1
    if not xs:
        raise ValueError(f"没有找到可用的图片：{root}（支持 {'/'.join(sorted(IMG_EXTS))}）")
    X = np.stack(xs, 0)
    y = np.asarray(ys, np.int64)
    if max_total and len(y) > int(max_total):
        # 总量超限：给每个类别相同配额，避免某一类被整体切掉
        keep: list[int] = []
        by_cls: dict[int, list[int]] = {}
        for i, c in enumerate(y.tolist()):
            by_cls.setdefault(int(c), []).append(i)
        quota = max(1, int(max_total) // max(1, len(by_cls)))
        for c in sorted(by_cls):
            idxs = by_cls[c][:]
            rng.shuffle(idxs)
            keep.extend(idxs[:quota])
        keep = sorted(keep)[: int(max_total)]
        X = X[keep]
        y = y[keep]
    return X, y, skipped


def _split_stratified(y: np.ndarray, rng: random.Random):
    """按类别分层切分：每类 80% 训练 / 20% 测试，类别比例不被打乱。"""
    train_idx: list[int] = []
    test_idx: list[int] = []
    for cls in np.unique(y):
        idx = np.flatnonzero(y == cls).tolist()
        rng.shuffle(idx)
        n_train = max(1, int(round(len(idx) * TRAIN_RATIO)))
        if len(idx) - n_train <= 0 and len(idx) > 1:
            n_train = len(idx) - 1
        train_idx.extend(idx[:n_train])
        test_idx.extend(idx[n_train:])
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    if not test_idx and len(train_idx) > 1:
        test_idx.append(train_idx.pop())
    return train_idx, test_idx


def _to_images(X_u8: np.ndarray, idx: list[int]) -> torch.Tensor:
    """uint8 (N,H,W,3) -> float32 (n,3,H,W)，并归一化到 [-1,1]。"""
    x = torch.from_numpy(X_u8[idx]).permute(0, 3, 1, 2).contiguous()
    return _normalize_images(x)


# ---- 加载一个图片文件夹数据集 --------------------------------------------------
def build_bundle(spec: dict) -> DatasetBundle:
    root = Path(spec.get("root") or (BASE_ROOT / str(spec["folder"])))
    img_size = tuple(int(v) for v in (spec.get("img_size") or (64, 64)))
    cap = int(spec.get("max_per_class") or 0)
    max_classes = spec.get("max_classes")

    if not root.is_dir():
        raise FileNotFoundError(
            f"数据集目录不存在：{root}\n"
            f"请把图片按「子文件夹 = 类别」放到这里后重启服务。"
        )
    classes = [d.name for d in _sub_dirs(root) if _list_images(d)]
    if max_classes:
        classes = classes[: int(max_classes)]
    if len(classes) < 2:
        raise ValueError(f"目录里至少需要 2 个类别子文件夹：{root}（当前识别到 {len(classes)} 个）")

    sig = _cache_key(spec, root, img_size)
    cache_file = _cache_path(str(spec["key"]), img_size)
    cached = _read_cache(cache_file, sig)
    if cached is not None:
        X_u8, y, classes = cached
    else:
        rng = random.Random(config.SEED)
        X_u8, y, skipped = _collect(root, classes, img_size, cap, rng, MAX_TOTAL_IMAGES)
        _write_cache(cache_file, sig, X_u8, y, classes)
        if skipped:
            print(f"[image_datasets] {spec['key']}：{skipped} 张图片无法读取，已跳过")

    rng = random.Random(config.SEED)
    train_idx, test_idx = _split_stratified(y, rng)
    w, h = img_size
    meta = {
        "source": f"{root}（{'缓存' if cached is not None else '首次读取'}）",
        "class_names": classes,
        "image_size": [h, w],
        "per_class_cap": cap,
        "total_images": int(len(y)),
        "max_total_images": MAX_TOTAL_IMAGES,
        "truncated": bool(MAX_TOTAL_IMAGES and len(y) >= MAX_TOTAL_IMAGES),
    }
    return DatasetBundle(
        key=str(spec["key"]), title=str(spec["title"]), task="classify", kind="image",
        input_shape=(3, h, w),
        X_train=_to_images(X_u8, train_idx), y_train=torch.as_tensor(y[train_idx], dtype=torch.long),
        X_test=_to_images(X_u8, test_idx), y_test=torch.as_tensor(y[test_idx], dtype=torch.long),
        num_classes=len(classes), class_names=classes, meta=meta,
    )


# ---- 注册：目录存在才注册 ------------------------------------------------------
def register_all():
    for spec in CANDIDATES:
        root = Path(spec.get("root") or (BASE_ROOT / str(spec["folder"])))
        try:
            if not root.is_dir():
                continue
            n_classes = len([d for d in _sub_dirs(root) if _list_images(d)])
        except OSError:
            continue
        if n_classes < 2:
            continue
        registry.register_dataset(
            str(spec["key"]), str(spec["title"]), "classify",
            (lambda s=spec: build_bundle(s)),
            desc=str(spec.get("desc", "")), kind="image", builtin=False,
            tags=list(spec.get("tags") or ["分类", "图像", "自定义"]),
        )
        print(f"[image_datasets] 已注册图片数据集：{spec['title']}（{n_classes} 个类别，{root}）")

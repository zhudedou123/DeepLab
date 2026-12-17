# -*- coding: utf-8 -*-
"""语义分割数据集：把「原图 / 掩码」成对的数据集接入平台。

支持的数据格式（目录结构）：
    <root>/images/train/*.jpg    <root>/masks/train/*.png
    <root>/images/val/*.jpg      <root>/masks/val/*.png
    <root>/images/test/*.jpg     <root>/masks/test/*.png

默认会自动搜索这些目录（存在才注册，不存在自动跳过）：
    deep_lab/data/seg/SW_Split_Dataset     SW 水体分割（14076 训练 / 1760 测试）
    deep_lab/data/seg/QTPL_Split_Dataset   QTPL 二类分割（5416 训练 / 677 测试）
    D:/data/... 或 /mnt/d/data/...         兼容已有数据目录
    deep_lab/data/seg/<名字>/...           自己新加的分割数据集

和分类数据集不同：分割数据量大，本模块**不把图片读进内存**，只保存
文件路径清单；训练时由 SegPairDataset 按需读盘（懒加载）并做数据增强。
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .. import config
from . import registry

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
MASK_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

# 掩码配色：第 0 类背景，第 1 类水体/目标……（预览页与结果页共用）
PALETTE = [(38, 42, 48), (52, 152, 219), (46, 204, 113), (231, 76, 60),
           (241, 196, 15), (155, 89, 182), (26, 188, 156), (230, 126, 34)]


def colorize_mask(mask, num_classes=None):
    """把单通道类别掩码 -> RGB 彩色图（H,W,3 uint8）。"""
    mask = np.asarray(mask).astype(np.int64)
    n = int(mask.max()) + 1 if mask.size else 1
    total = max(int(num_classes or 0), n, 2)
    palette = list(PALETTE)
    while len(palette) < total:
        palette.append((120, 120, 120))
    colors = np.array(palette[:total], dtype=np.uint8)
    mask = np.clip(mask, 0, total - 1)
    return colors[mask]


def png_data_url(arr):
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def jpeg_data_url(arr, quality=85):
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


# ============================================================================
# 数据包（只存路径，懒加载）
# ============================================================================
@dataclass
class SegDatasetBundle:
    """分割数据包：只保存文件路径清单（懒加载），不占内存。"""

    key: str
    title: str
    task: str                       # 固定 "segment"
    kind: str                       # 固定 "image_seg"
    input_shape: tuple              # (3, H, W)
    num_classes: int
    class_names: list
    train_pairs: list               # [(image_path, mask_path), ...]
    test_pairs: list
    img_size: tuple                 # (W, H)
    meta: dict = field(default_factory=dict)

    def summary(self):
        return {
            "key": self.key,
            "title": self.title,
            "task": self.task,
            "kind": self.kind,
            "input_shape": list(self.input_shape),
            "train_size": len(self.train_pairs),
            "test_size": len(self.test_pairs),
            "num_classes": self.num_classes,
            "class_names": list(self.class_names[:20]),
            "meta": {k: v for k, v in self.meta.items() if k != "raw"},
        }

    def preview_pairs(self, n=6):
        """数据集预览：前 n 对训练样本（原图 / 彩色掩码 / 叠加图）。"""
        out = []
        for ipath, mpath in self.train_pairs[:n]:
            img, mask = _load_pair(ipath, mpath, self.img_size, self.num_classes, train=False)
            color = colorize_mask(mask, self.num_classes)
            overlay = (img.astype(np.float32) * 0.55 + color.astype(np.float32) * 0.45)
            overlay = overlay.clip(0, 255).astype(np.uint8)
            out.append({
                "image": jpeg_data_url(img),
                "mask": png_data_url(color),
                "overlay": jpeg_data_url(overlay),
            })
        return out


# ============================================================================
# 读取 / 增强
# ============================================================================
def _load_pair(ipath, mpath, img_size, num_classes, train):
    from PIL import Image

    w, h = int(img_size[0]), int(img_size[1])
    with Image.open(ipath) as im:
        img = np.asarray(im.convert("RGB").resize((w, h), Image.BILINEAR))
    with Image.open(mpath) as mp:
        m = np.asarray(mp)
    if m.ndim == 3:
        m = m[..., 0]
    if int(num_classes) <= 2:
        m = (m > 0).astype(np.uint8)
    else:
        m = np.clip(m, 0, int(num_classes) - 1).astype(np.uint8)
    if m.shape[:2] != (h, w):
        m = np.asarray(Image.fromarray(m, mode="L").resize((w, h), Image.NEAREST))
    if train:  # 数据增强：原图与掩码同步翻转
        if random.random() < 0.5:
            img = img[:, ::-1]
            m = m[:, ::-1]
        if random.random() < 0.5:
            img = img[::-1]
            m = m[::-1]
    return np.ascontiguousarray(img), np.ascontiguousarray(m)


class SegPairDataset(Dataset):
    """按需读盘的分割数据集：返回 (image[3,H,W] in [-1,1], mask[H,W] long)。"""

    def __init__(self, pairs, img_size, num_classes, train=False):
        self.pairs = list(pairs)
        self.img_size = tuple(img_size)
        self.num_classes = int(num_classes)
        self.train = bool(train)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        ipath, mpath = self.pairs[idx]
        img, mask = _load_pair(ipath, mpath, self.img_size, self.num_classes, self.train)
        arr = np.ascontiguousarray(np.transpose(img, (2, 0, 1)))
        x = torch.from_numpy(arr.copy()).float() / 255.0
        x = (x - 0.5) / 0.5
        y = torch.from_numpy(np.ascontiguousarray(mask).astype(np.int64))
        return x, y


# ============================================================================
# 目录扫描 / 切分
# ============================================================================
def _scan_dir(folder, exts):
    """用 os.scandir 扫目录（利用 d_type，避免每个文件一次 stat）。

    WSL 下 /mnt/d 是 9p 网络盘，逐文件 stat 很慢；分割数据集动辄上万张图，
    这里必须用 DirEntry.is_file()（大多数文件系统不需要额外系统调用）。
    """
    if not os.path.isdir(folder):
        return []
    out = []
    try:
        with os.scandir(folder) as it:
            for e in it:
                if e.name.startswith("."):
                    continue
                if os.path.splitext(e.name)[1].lower() not in exts:
                    continue
                try:
                    if not e.is_file():
                        continue
                except OSError:
                    continue
                out.append(e.path)
    except OSError:
        return []
    out.sort()
    return out


def _list_files(folder):
    return _scan_dir(folder, IMG_EXTS)


def _match_pairs(img_dir, mask_dir):
    """按文件名配对 images/x.jpg ↔ masks/x.png。"""
    masks = {}
    for p in _scan_dir(mask_dir, MASK_EXTS):
        masks[os.path.splitext(os.path.basename(p))[0]] = p
    pairs = []
    for p in _list_files(img_dir):
        mp = masks.get(os.path.splitext(os.path.basename(p))[0])
        if mp is not None:
            pairs.append((p, mp))
    return pairs


def _shuffle_split(pairs, ratio, seed):
    idx = list(range(len(pairs)))
    random.Random(seed).shuffle(idx)
    if len(idx) <= 1:
        return pairs, []
    n = int(len(idx) * ratio)
    n = min(max(n, 1), len(idx) - 1)
    return [pairs[i] for i in idx[:n]], [pairs[i] for i in idx[n:]]


def _resolve_root(spec):
    if spec.get("root"):
        p = Path(spec["root"])
        return p if p.is_dir() else None
    folder = spec.get("folder")
    for base in config.SEG_DATA_ROOTS:
        try:
            p = Path(base) / folder
            if p.is_dir():
                return p
        except OSError:
            continue
    return None


_SPLIT_SUBDIRS = ["", "images", "masks", "images/train", "images/val", "images/test",
                  "masks/train", "masks/val", "masks/test"]


def _splits_cache_file(root):
    cache_dir = Path(config.CACHE_DIR)
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    tag = hashlib.md5(str(root).encode("utf-8")).hexdigest()[:12]
    return cache_dir / ("seg_index_%s.json" % tag)


def _dir_signature(root):
    """用各层目录的 mtime 判断缓存是否过期（新增/删除文件会更新所在目录 mtime）。"""
    sig = []
    for sub in _SPLIT_SUBDIRS:
        p = root / sub if sub else root
        try:
            sig.append([sub, int(p.stat().st_mtime)])
        except OSError:
            sig.append([sub, -1])
    return sig


def _collect_splits(root, seed):
    """返回 (train_pairs, test_pairs, info)；有 val 时并入训练集。

    结果会缓存到 data/cache/seg_index_<hash>.json：启动时只需 stat 9 个目录，
    不用在 /mnt/d 上逐个文件扫描（上万张图时那会慢到分钟级）。
    """
    cache_file = _splits_cache_file(root)
    sig = _dir_signature(root) if cache_file is not None else None
    if sig is not None:
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if cached.get("sig") == sig and cached.get("train") is not None:
                return ([(str(a), str(b)) for a, b in cached["train"]],
                        [(str(a), str(b)) for a, b in cached["test"]],
                        dict(cached.get("info") or {}))
        except (OSError, ValueError, KeyError, TypeError):
            pass  # 缓存损坏就重新扫描

    img_dir, mask_dir = root / "images", root / "masks"
    train = _match_pairs(img_dir / "train", mask_dir / "train")
    val = _match_pairs(img_dir / "val", mask_dir / "val")
    test = _match_pairs(img_dir / "test", mask_dir / "test")
    info = {"layout": "split", "val_pairs": len(val)}
    if not train:  # 扁平结构：images/ 与 masks/ 直接放图片
        flat = _match_pairs(img_dir, mask_dir)
        if not flat:
            raise ValueError(
                "没有找到成对的图片与掩码：%s\n"
                "目录结构应为：images/train/*.jpg + masks/train/*.png（掩码文件名与图片同名）"
                % root
            )
        train, test = _shuffle_split(flat, 0.85, seed)
        info = {"layout": "flat", "val_pairs": 0}
    if not test:
        train, test = _shuffle_split(train, 0.85, seed)
        info["layout"] = "split-no-test"
    train_all = train + val

    if cache_file is not None and sig is not None:
        try:
            cache_file.write_text(json.dumps({
                "root": str(root), "sig": sig, "seed": int(seed), "info": info,
                "train": [list(p) for p in train_all],
                "test": [list(p) for p in test],
            }, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass
    return train_all, test, info


# ============================================================================
# 内置合成演示数据集
# ============================================================================
def _ensure_demo(root):
    marker = root / ".ready"
    if marker.exists():
        return
    from PIL import Image

    rng = np.random.default_rng(config.SEED)
    H = W = 128
    gy, gx = np.mgrid[0:H, 0:W]
    for split, n in (("train", 240), ("test", 60)):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "masks" / split).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            base = float(rng.integers(35, 110))
            img = np.zeros((H, W, 3), np.float32)
            img[..., 0] = base + gx / W * 34.0
            img[..., 1] = base + gy / H * 30.0
            img[..., 2] = base + 18.0
            img += rng.normal(0, 7.0, (H, W, 3))
            mask = np.zeros((H, W), np.uint8)
            color = np.array([int(c) for c in PALETTE[1]], np.float32)
            color = np.clip(color + rng.normal(0, 22, 3), 0, 255)
            cx = int(rng.integers(28, W - 28))
            cy = int(rng.integers(28, H - 28))
            if rng.random() < 0.55:
                rx = int(rng.integers(12, 34))
                ry = int(rng.integers(12, 34))
                sel = ((gx - cx) ** 2) / (rx * rx) + ((gy - cy) ** 2) / (ry * ry) <= 1.0
            else:
                rw = int(rng.integers(16, 52))
                rh = int(rng.integers(16, 52))
                sel = (np.abs(gx - cx) <= rw // 2) & (np.abs(gy - cy) <= rh // 2)
            img[sel] = color
            mask[sel] = 255
            img = np.clip(img, 0, 255).astype(np.uint8)
            Image.fromarray(img).save(root / "images" / split / ("%04d.png" % i))
            Image.fromarray(mask).save(root / "masks" / split / ("%04d.png" % i))
    marker.write_text("ok", encoding="utf-8")


# ============================================================================
# 候选数据集（目录存在才注册）
# ============================================================================
CANDIDATES = [
    {
        "key": "sw_seg",
        "title": "SW 水体分割",
        "folder": "SW_Split_Dataset",
        "img_size": (256, 256),
        "class_names": ["背景", "水体"],
        "tags": ["分割", "图像", "进阶", "水利"],
        "desc": "SW 水面分割数据集：原图/掩码成对，256×256，训练 14076 张、测试 1760 张。"
                "任务是逐像素判断「这是不是水体」，用 U-Net 这类编码-解码网络训练，"
                "评估看 mIoU（平均交并比）和 OA（像素准确率）。数据放在 deep_lab/data/seg/SW_Split_Dataset 或 D:/data/SW_Split_Dataset。",
    },
    {
        "key": "qtpl_seg",
        "title": "QTPL 二类分割",
        "folder": "QTPL_Split_Dataset",
        "img_size": (256, 256),
        "class_names": ["背景", "目标"],
        "tags": ["分割", "图像", "进阶", "遥感"],
        "desc": "QTPL 二类分割数据集：原图/掩码成对，256×256，训练 5416 张、测试 677 张。"
                "任务为逐像素二分类，适合对比不同 U-Net 深度 / 损失函数的效果。"
                "数据放在 deep_lab/data/seg/QTPL_Split_Dataset 或 D:/data/QTPL_Split_Dataset。",
    },
]

DEMO_SPEC = {
    "key": "seg_demo",
    "title": "合成形状分割（演示）",
    "folder": "seg_demo",
    "img_size": (128, 128),
    "class_names": ["背景", "目标"],
    "tags": ["分割", "图像", "入门", "教育"],
    "desc": "平台内置的合成分割数据集（240 张训练 / 60 张测试，128×128）："
            "随机颜色的圆形或矩形目标 + 噪声背景，掩码只有「背景 / 目标」两类。"
            "用来快速跑通分割训练流程，再换成 SW / QTPL 等真实数据。",
}

DEMO_ROOT = Path(config.BUILTIN_DATA_DIR) / "seg_demo"


# ============================================================================
# 构建数据包
# ============================================================================
def build_bundle(spec):
    root = DEMO_ROOT if spec.get("key") == "seg_demo" else _resolve_root(spec)
    if root is None:
        raise FileNotFoundError(
            "分割数据集目录不存在：%s\n"
            "请把数据放到 images/train、masks/train、images/test、masks/test 结构下。" % spec.get("folder")
        )
    if spec.get("key") == "seg_demo":
        _ensure_demo(root)
    img_size = tuple(int(v) for v in (spec.get("img_size") or config.SEG_IMAGE_SIZE))
    train, test, info = _collect_splits(root, config.SEED)
    if not train or not test:
        raise ValueError("分割数据集里没有可用的训练/测试样本：%s" % root)
    class_names = [str(c) for c in (spec.get("class_names") or ["背景", "目标"])]
    num_classes = len(class_names)
    h, w = img_size[1], img_size[0]
    meta = {
        "source": str(root),
        "image_size": [h, w],
        "val_included": info.get("val_pairs", 0),
        "layout": info.get("layout"),
        "note": "二类分割：掩码 >0 视为目标类；val 已并入训练集" if num_classes <= 2 else "多类分割",
    }
    return SegDatasetBundle(
        key=str(spec["key"]), title=str(spec["title"]), task="segment", kind="image_seg",
        input_shape=(3, h, w), num_classes=num_classes, class_names=class_names,
        train_pairs=train, test_pairs=test, img_size=img_size, meta=meta,
    )


# ============================================================================
# 注册（启动时调用）
# ============================================================================
def _register_one(spec, root, n_pairs):
    registry.register_dataset(
        str(spec["key"]), str(spec["title"]), "segment",
        (lambda s=spec: build_bundle(s)),
        desc=str(spec.get("desc", "")), kind="image_seg", builtin=bool(spec.get("builtin", False)),
        tags=list(spec.get("tags") or ["分割", "图像", "自定义"]),
        class_names=list(spec.get("class_names") or []),
        image_size=list(spec.get("img_size") or config.SEG_IMAGE_SIZE),
        train_pairs=int(n_pairs),
    )


def register_all():
    """注册内置 SW / QTPL / 合成演示分割数据集，以及 data/seg/ 下的自定义数据集。"""
    for spec in CANDIDATES:
        root = _resolve_root(spec)
        if root is None:
            continue
        try:
            # 走 _collect_splits：命中磁盘索引缓存时只需 stat 9 个目录
            n_pairs = len(_collect_splits(root, config.SEED)[0])
        except (OSError, ValueError):
            continue
        if n_pairs < 8:
            print("[seg_datasets] 跳过 %s：训练样本不足（%d）" % (spec["title"], n_pairs))
            continue
        _register_one(spec, root, n_pairs)
        print("[seg_datasets] 已注册分割数据集：%s（%d 对训练图片，%s）" % (spec["title"], n_pairs, root))

    # 内置合成演示数据（首次自动生成）
    try:
        if not DEMO_ROOT.is_dir():
            _ensure_demo(DEMO_ROOT)
        n_demo = len(_collect_splits(DEMO_ROOT, config.SEED)[0])
        if n_demo >= 8:
            demo = dict(DEMO_SPEC)
            demo["builtin"] = True
            _register_one(demo, DEMO_ROOT, n_demo)
            print("[seg_datasets] 已注册分割数据集：%s（%d 对训练图片）" % (demo["title"], n_demo))
    except Exception as exc:
        print("[seg_datasets] 合成演示数据集生成失败：%s: %s" % (type(exc).__name__, exc))

    # 自定义：data/seg/<名字>/{images,masks}/...
    seg_dir = Path(config.BUILTIN_DATA_DIR) / "seg"
    if seg_dir.is_dir():
        for sub in sorted(p for p in seg_dir.iterdir() if p.is_dir() and not p.name.startswith(".")):
            try:
                n_pairs = len(_collect_splits(sub, config.SEED)[0])
            except (OSError, ValueError):
                continue
            if n_pairs < 8:
                print("[seg_datasets] 跳过自定义分割集 %s：训练样本不足（%d）" % (sub.name, n_pairs))
                continue
            spec = {
                "key": "seg_" + "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in sub.name),
                "title": sub.name + "（自定义分割）",
                "root": str(sub),
                "img_size": config.SEG_IMAGE_SIZE,
                "class_names": ["背景", "目标"],
                "tags": ["分割", "图像", "自定义"],
                "desc": "用户自定义分割数据集：%s（images/ 与 masks/ 结构自动识别）。" % sub,
                "builtin": False,
            }
            _register_one(spec, sub, n_pairs)
            print("[seg_datasets] 已注册自定义分割数据集：%s（%d 对训练图片）" % (spec["title"], n_pairs))

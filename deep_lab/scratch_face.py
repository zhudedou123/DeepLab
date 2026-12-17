# -*- coding: utf-8 -*-
r"""从零训练的 CNN 人脸分类器（对照组）。

和「预训练特征提取」相反：这里真的从头训练一个网络。
    face_data 照片（排除「陌生人」）
      -> MTCNN 裁出 160x160 人脸
      -> 缩放到 96x96
      -> 3 层卷积 + 2 层全连接 CNN 从头学
      -> 输出「是哪个人的概率」（num_classes 分类）

训练完把权重存到 data/scratch_face/face_cnn.pt，页面上的摄像头识别直接加载它。
它本质是个 N 类分类器：只能从训练过的人里挑一个，没有拒识能力——
这正是和预训练特征提取对照的意义。
"""
from __future__ import annotations

import io
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from . import config, pretrained

# ---- 训练配置（页面⑤展示用）-----------------------------------------------
IMG_SIZE = 96
EPOCHS = 25
BATCH_SIZE = 16
LR = 1e-3
WEIGHT_DECAY = 1e-4
VAL_RATIO = 0.2
SEED = 42

# ---- 摄像头识别配置 --------------------------------------------------------
MIN_FACE_PROB = 0.80        # 与预训练页保持一致：检测置信度 >= 80% 才框
MAX_FACES = 5               # 一帧最多处理几张脸
LOW_CONF = 0.55             # softmax 置信度低于这个值，前端把框标成橙色（仍然给出预测名字）

CKPT_DIR = Path(config.DATA_DIR) / "scratch_face"
CKPT_PATH = CKPT_DIR / "face_cnn.pt"

_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_DESC = "3 层卷积（16/32/64 通道）+ 2 层全连接（128 / 类别数），从零训练"


class ScratchCNN(nn.Module):
    """输入 3x96x96，输出 num_classes 个分数。"""

    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),   # 96 -> 48
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),  # 48 -> 24
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),  # 24 -> 12
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 12 * 12, 128), nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ---- 全局状态（Flask 多线程共享，读写都加锁）--------------------------------
_LOCK = threading.RLock()
_MODEL = None
_NAMES: list[str] = []
_META: dict = {}

_STATUS = {
    "available": True,
    "ready": False,            # 是否已有训练好的模型（加载 ckpt 或刚训练完）
    "training": False,
    "progress": 0,             # 0~100
    "status": "还没训练",
    "error": None,
    "names": [],
    "classes": 0,
    "samples": 0,              # 实际参与训练的裁脸样本数
    "train_samples": 0,
    "val_samples": 0,
    "detect_fail": 0,          # 检测不到脸而跳过的照片数
    "val_acc": None,           # 验证（留出照片）准确率
    "train_acc": None,
    "params": 0,
    "epochs": EPOCHS,
    "device": _DEVICE,
    "trained_at": None,
    "elapsed": None,
    "history": [],             # [{"epoch", "loss", "train_acc", "val_acc"}]
    "model_desc": MODEL_DESC,
}


def _set_state(**kw):
    with _LOCK:
        _STATUS.update(kw)


def _copy_status() -> dict:
    with _LOCK:
        st = dict(_STATUS)
        st["names"] = list(_STATUS.get("names") or [])
        st["history"] = [dict(h) for h in (_STATUS.get("history") or [])]
        return st


def _load_ckpt_locked():
    """把磁盘上的权重加载进内存（调用方必须已持有 _LOCK）。"""
    global _MODEL, _NAMES, _META
    if _MODEL is not None:
        return
    if not CKPT_PATH.exists():
        raise RuntimeError("从零 CNN 还没训练：先在上面点【训练从零 CNN】")
    ckpt = torch.load(str(CKPT_PATH), map_location="cpu", weights_only=False)
    names = list(ckpt.get("names") or [])
    if not names:
        raise RuntimeError("模型文件损坏：没有类别名单，请重新训练")
    model = ScratchCNN(len(names))
    model.load_state_dict(ckpt["state"])
    model.eval()
    _MODEL = model.to(_DEVICE)
    _NAMES = names
    _META = {k: v for k, v in ckpt.items() if k != "state"}


def _try_load_ckpt() -> None:
    """页面轮询状态时顺手把旧模型加载进来（失败不抛异常，交给页面提示）。"""
    try:
        with _LOCK:
            _load_ckpt_locked()
            _STATUS.update({
                "ready": True,
                "error": None,
                "status": "训练完成：验证准确率 %.1f%%（%d 人 / %d 张样本）"
                          % (float(_META.get("val_acc") or 0) * 100,
                             len(_NAMES), int(_META.get("samples") or 0)),
                "names": list(_NAMES),
                "classes": len(_NAMES),
                "samples": int(_META.get("samples") or 0),
                "train_samples": int(_META.get("train_samples") or 0),
                "val_samples": int(_META.get("val_samples") or 0),
                "detect_fail": int(_META.get("detect_fail") or 0),
                "val_acc": _META.get("val_acc"),
                "train_acc": _META.get("train_acc"),
                "params": int(_META.get("params") or 0),
                "epochs": int(_META.get("epochs") or EPOCHS),
                "trained_at": _META.get("trained_at"),
                "elapsed": _META.get("elapsed"),
                "history": list(_META.get("history") or []),
            })
    except Exception as exc:  # noqa: BLE001 - 状态接口不能因此 500
        with _LOCK:
            _STATUS["error"] = "%s: %s" % (type(exc).__name__, exc)


def get_status() -> dict:
    """给页面轮询：没训练过但有模型文件时自动加载。"""
    with _LOCK:
        busy = _STATUS["training"]
    if not busy and _MODEL is None and CKPT_PATH.exists():
        _try_load_ckpt()
    return _copy_status()


def start_train(epochs: int | None = None) -> bool:
    """启动后台训练线程；已有任务在跑时返回 False。"""
    with _LOCK:
        if _STATUS["training"]:
            return False
        if not pretrained.FACE_OK:
            _STATUS.update({
                "available": False,
                "error": "人脸引擎不可用：" + str(pretrained.FACE_ERROR),
                "status": "无法训练：人脸引擎不可用",
            })
            return False
        _STATUS.update({
            "training": True,
            "ready": False,
            "progress": 0,
            "status": "准备训练数据…",
            "error": None,
            "val_acc": None,
            "train_acc": None,
            "history": [],
        })
    threading.Thread(target=_train_worker, args=(int(epochs or EPOCHS),), daemon=True).start()
    return True


# ---------------- 训练数据准备 ----------------
def _prep_sample(eng, path: Path):
    """一张照片 -> 96x96 标准化人脸张量；检测不到返回 None。"""
    from PIL import Image, ImageOps

    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    crop = eng._detect_crop(img)          # (3,160,160)，已做 facenet 标准化（约 [-1,1]）
    if crop is None:
        return None
    x = Fn.interpolate(crop.unsqueeze(0), size=(IMG_SIZE, IMG_SIZE),
                       mode="bilinear", align_corners=False)[0]
    return x.clamp(-1.0, 1.0)


def _augment(x: torch.Tensor) -> torch.Tensor:
    """训练时的随机增强：水平翻转 + 随机平移 + 随机遮挡（都在张量上做，很快）。"""
    if torch.rand(1).item() < 0.5:
        x = torch.flip(x, dims=[2])
    pad = 6
    x = Fn.pad(x.unsqueeze(0), (pad, pad, pad, pad), mode="reflect").squeeze(0)
    top = int(torch.randint(0, 2 * pad + 1, (1,)).item())
    left = int(torch.randint(0, 2 * pad + 1, (1,)).item())
    x = x[:, top:top + IMG_SIZE, left:left + IMG_SIZE]
    if torch.rand(1).item() < 0.3:
        h = int(torch.randint(8, 24, (1,)).item())
        w = int(torch.randint(8, 24, (1,)).item())
        y = int(torch.randint(0, IMG_SIZE - h, (1,)).item())
        x0 = int(torch.randint(0, IMG_SIZE - w, (1,)).item())
        x[:, y:y + h, x0:x0 + w] = float(x.mean())
    return x


def _accuracy(model, X: torch.Tensor, y: torch.Tensor) -> float:
    model.eval()
    correct = 0
    with torch.no_grad():
        for i in range(0, len(X), 64):
            out = model(X[i:i + 64].to(_DEVICE))
            correct += int((out.argmax(1) == y[i:i + 64].to(_DEVICE)).sum().item())
    return correct / max(1, len(X))


# ---------------- 训练线程 ----------------
def _train_worker(epochs: int):
    started = time.time()
    try:
        from .face_engine import UNKNOWN_NAMES, list_photos

        eng = pretrained.get_engine()
        eng._ensure_models()                       # 确保 MTCNN 已加载

        _set_state(status="准备训练数据：扫描 face_data…", progress=2)
        data_dir = Path(config.FACE_DATA_DIR)
        dirs = [d for d in sorted(data_dir.iterdir())
                if d.is_dir() and d.name not in UNKNOWN_NAMES and list_photos(d)]
        if len(dirs) < 2:
            raise RuntimeError("face_data 里至少要有 2 个人的照片才能训练分类器")
        names = [d.name for d in dirs]
        photos = [(d.name, p) for d in dirs for p in list_photos(d)]
        total = len(photos)

        X, Y, detect_fail = [], [], 0
        for i, (name, p) in enumerate(photos):
            x = _prep_sample(eng, p)
            if x is None:
                detect_fail += 1
            else:
                X.append(x)
                Y.append(names.index(name))
            if i % 5 == 0 or i == total - 1:
                _set_state(
                    progress=3 + int((i + 1) / total * 32),
                    status="准备训练数据：%d/%d 张照片，已得到 %d 张人脸"
                           % (i + 1, total, len(X)),
                    detect_fail=detect_fail,
                )
        n = len(X)
        if n < max(10, len(names) * 2):
            raise RuntimeError("能检测到人脸的照片太少（%d 张），没法训练" % n)

        Xs = torch.stack(X)                        # (n,3,96,96)
        Ys = torch.tensor(Y, dtype=torch.long)

        # 按人分层切分：每人留 20% 当验证集（至少 1 张）
        tr_idx, va_idx = [], []
        labels = Ys.tolist()
        for c in range(len(names)):
            idx = [i for i, v in enumerate(labels) if v == c]
            perm = np.random.RandomState(SEED + c).permutation(len(idx)).tolist()
            n_val = max(1, int(round(len(idx) * VAL_RATIO)))
            n_val = min(n_val, len(idx) - 1)
            va_idx += [idx[k] for k in perm[:n_val]]
            tr_idx += [idx[k] for k in perm[n_val:]]
        Xtr, Ytr = Xs[tr_idx], Ys[tr_idx]
        Xva, Yva = Xs[va_idx], Ys[va_idx]
        _set_state(
            progress=35,
            status="开始训练：%d 人 / %d 张训练 + %d 张验证，%d 轮" % (len(names), len(Xtr), len(Xva), epochs),
            samples=n, classes=len(names), names=names,
            train_samples=len(Xtr), val_samples=len(Xva),
        )

        model = ScratchCNN(len(names)).to(_DEVICE)
        opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        criterion = nn.CrossEntropyLoss()
        best_acc, best_state, best_ep, best_train_acc = -1.0, None, 0, 0.0
        history = []

        for ep in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(len(Xtr))
            total_loss, correct = 0.0, 0
            for i in range(0, len(Xtr), BATCH_SIZE):
                idx = perm[i:i + BATCH_SIZE]
                xb = torch.stack([_augment(Xtr[j]) for j in idx]).to(_DEVICE)
                yb = Ytr[idx].to(_DEVICE)
                opt.zero_grad()
                out = model(xb)
                loss = criterion(out, yb)
                loss.backward()
                opt.step()
                total_loss += loss.item() * len(idx)
                correct += int((out.argmax(1) == yb).sum().item())
            train_acc = correct / max(1, len(Xtr))
            val_acc = _accuracy(model, Xva, Yva)
            history.append({"epoch": ep, "loss": round(total_loss / max(1, len(Xtr)), 4),
                            "train_acc": round(train_acc, 4), "val_acc": round(val_acc, 4)})
            if val_acc > best_acc:
                best_acc, best_ep = val_acc, ep
                best_train_acc = train_acc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            _set_state(
                progress=35 + int(ep / epochs * 62),
                history=list(history),
                val_acc=round(val_acc, 4),
                train_acc=round(train_acc, 4),
                status="训练中：第 %d/%d 轮，训练准确率 %.1f%%，验证准确率 %.1f%%（最好 %.1f%%）"
                       % (ep, epochs, train_acc * 100, val_acc * 100, best_acc * 100),
            )

        # 用验证集上最好的一轮权重做最终模型
        model.load_state_dict(best_state)
        model.eval()
        final_val = _accuracy(model, Xva, Yva)
        params = int(sum(p.numel() for p in model.parameters()))
        elapsed = round(time.time() - started, 1)
        ckpt = {
            "state": best_state,
            "names": names,
            "val_acc": round(final_val, 4),
            "train_acc": round(best_train_acc, 4),
            "best_epoch": best_ep,
            "samples": n,
            "train_samples": len(Xtr),
            "val_samples": len(Xva),
            "detect_fail": detect_fail,
            "params": params,
            "epochs": epochs,
            "history": history,
            "elapsed": elapsed,
            "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model_desc": MODEL_DESC,
        }
        CKPT_DIR.mkdir(parents=True, exist_ok=True)
        torch.save(ckpt, str(CKPT_PATH))

        global _MODEL, _NAMES, _META
        with _LOCK:
            _MODEL = model
            _NAMES = names
            _META = ckpt
            _STATUS.update({
                "training": False,
                "ready": True,
                "progress": 100,
                "error": None,
                "status": "训练完成：验证准确率 %.1f%%（%d 人 / %d 张样本，耗时 %.0f 秒）"
                          % (final_val * 100, len(names), n, elapsed),
                "names": list(names),
                "classes": len(names),
                "samples": n,
                "train_samples": len(Xtr),
                "val_samples": len(Xva),
                "detect_fail": detect_fail,
                "val_acc": round(final_val, 4),
                "train_acc": round(best_train_acc, 4),
                "params": params,
                "epochs": epochs,
                "trained_at": ckpt["trained_at"],
                "elapsed": elapsed,
                "history": list(history),
            })
    except Exception as exc:  # noqa: BLE001 - 训练失败要把原因写回状态
        _set_state(
            training=False,
            progress=0,
            status="训练失败：%s: %s" % (type(exc).__name__, exc),
            error="%s: %s" % (type(exc).__name__, exc),
        )


# ---------------- 摄像头识别 ----------------
def recognize_bytes(data: bytes) -> list[dict]:
    """一帧图片（二进制）-> 多张人脸的分类结果。

    检测复用 MTCNN（和预训练模式完全一样的找脸/裁脸流程），
    识别用这里从零训练的 CNN：输出每张脸属于各个人名的 softmax 概率。
    """
    from PIL import Image, ImageOps

    eng = pretrained.get_engine()
    eng._ensure_models()

    with _LOCK:
        busy = _STATUS["training"]
        if busy:
            raise RuntimeError("从零 CNN 正在训练（%d%%），训练完再切换到它" % int(_STATUS.get("progress") or 0))
        _load_ckpt_locked()
        model = _MODEL
        names = list(_NAMES)
    if model is None or not names:
        raise RuntimeError("从零 CNN 还没训练：先点【训练从零 CNN】")

    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except Exception as exc:
        raise ValueError("图片数据无法解析：%s: %s" % (type(exc).__name__, exc))
    if max(img.size) > 1280:
        img.thumbnail((1280, 1280), Image.LANCZOS)
    img_bgr = np.array(img)[:, :, ::-1]

    boxes, probs = eng.mtcnn.detect(img)
    if boxes is None or len(boxes) == 0:
        raise RuntimeError("未检测到人脸，请正对镜头")

    cand = []
    for i, b in enumerate(boxes):
        p = float(probs[i]) if probs[i] is not None else 0.0
        if p < MIN_FACE_PROB:
            continue
        x1, y1, x2, y2 = [int(v) for v in b]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(img.width, x2), min(img.height, y2)
        if x2 - x1 < 20 or y2 - y1 < 20:
            continue
        cand.append((p, i, x1, y1, x2, y2))
    if not cand:
        raise RuntimeError("画面里有人脸，但检测置信度都低于 %d%%，请靠近一点或换个光线"
                           % int(MIN_FACE_PROB * 100))
    cand.sort(key=lambda t: t[0], reverse=True)
    cand = cand[:MAX_FACES]

    crops = []
    for p, i, x1, y1, x2, y2 in cand:
        crop = eng.mtcnn.extract(img, boxes[i:i + 1], None)
        if crop is not None and crop.dim() == 3:
            crop = crop.unsqueeze(0)
        if crop is not None:
            crop = Fn.interpolate(crop, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
        crops.append(crop)
    valid = [c for c in crops if c is not None]
    if not valid:
        raise RuntimeError("检测到的人脸太小，请靠近镜头")

    with torch.no_grad():
        logits = model(torch.cat(valid, 0).to(_DEVICE))
        probs_cls = torch.softmax(logits, dim=1).cpu()
        it = iter(probs_cls)
        prob_list = [None if c is None else next(it) for c in crops]

    results = []
    for (p, i, x1, y1, x2, y2), pr in zip(cand, prob_list):
        if pr is None:
            continue
        ranked = sorted(enumerate(pr.tolist()), key=lambda kv: kv[1], reverse=True)
        top3 = [{"name": names[j], "sim": round(float(v), 4)} for j, v in ranked[:3]]
        k, conf = ranked[0]
        results.append({
            "name": names[k],
            "known": bool(conf >= LOW_CONF),
            "sim": round(float(conf), 4),
            "conf": round(float(conf), 4),
            "prob": round(float(p), 4),
            "box": [x1, y1, x2 - x1, y2 - y1],
            "top3": top3,
            "engine": "cnn",
        })
    if not results:
        raise RuntimeError("检测到的人脸太小，请靠近镜头")
    return results

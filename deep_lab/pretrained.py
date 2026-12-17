# -*- coding: utf-8 -*-
"""预训练模型模块：迁移学习人脸识别引擎（本目录 face_engine.py）。

这里不训练任何东西——直接加载 VGGFace2 预训练的 InceptionResnetV1，
把每张脸变成 512 维特征，再用余弦相似度比对。它和「从零训练」形成对照。
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np

from . import config

try:
    from .face_engine import FaceEngine
    FACE_OK = True
    FACE_ERROR = ""
except Exception as exc:  # pragma: no cover - 依赖缺失时页面给出提示
    FaceEngine = None
    FACE_OK = False
    FACE_ERROR = f"{type(exc).__name__}: {exc}"

_ENGINE = None


def get_engine():
    global _ENGINE
    if _ENGINE is None:
        if not FACE_OK:
            raise RuntimeError(f"人脸引擎不可用：{FACE_ERROR}")
        _ENGINE = FaceEngine(config.FACE_DATA_DIR)
    return _ENGINE


def status() -> dict:
    """引擎状态：是否就绪、建库进度、人数、照片数、阈值等。"""
    if not FACE_OK:
        return {"available": False, "error": FACE_ERROR}
    eng = get_engine()
    people = sorted((eng.people or {}).items(), key=lambda kv: -kv[1])
    return {
        "available": True,
        "ready": eng.ready,
        "building": eng.building,
        "progress": eng.progress,
        "status": eng.status,
        "error": eng.error,
        "people": [{"name": n, "photos": c} for n, c in people],
        "people_count": len(people),
        "photos_total": int(sum(c for _, c in people)),
        "threshold": eng.threshold,
        "device": eng.device,
        "build_elapsed": round(float(eng.build_elapsed or 0), 1),
        "eval": dict(eng.eval_state or {}),
        "model": "MTCNN + InceptionResnetV1（VGGFace2，330 万张脸预训练）",
        "feature_dim": 512,
    }


def start_build() -> bool:
    return get_engine().start_build()


def start_eval() -> bool:
    return get_engine().start_eval()


# 检测置信度低于这个值的人脸不返回（摄像头上很常见的误检、侧脸、远处路人都会被过滤）
MIN_FACE_PROB = 0.80
# 一帧最多处理几张脸（避免人多的画面拖慢速度）
MAX_FACES = 5


def recognize_bytes(data: bytes) -> list[dict]:
    """给一张图片的二进制数据，返回识别结果列表（可能多张脸）。"""
    from PIL import Image

    eng = get_engine()
    img = Image.open(io.BytesIO(data)).convert("RGB")
    arr = np.array(img)[:, :, ::-1]                 # RGB -> BGR，face_engine 期望 BGR
    results, err = eng.recognize(arr, min_prob=MIN_FACE_PROB, max_faces=MAX_FACES)
    results = results or []
    if not results:
        raise RuntimeError(err or "未检测到人脸，请换一张正脸照片试试")
    out = []
    for r in results:
        name = r.get("name", "陌生人")
        known = bool(r.get("known", False))
        b = r.get("box") or [0, 0, 0, 0]
        out.append({
            "name": name if known else "陌生人",
            "known": known,
            "sim": round(float(r.get("sim", 0.0)), 4),
            "prob": round(float(r.get("prob", 0.0)), 4),
            "box": [int(v) for v in b],
            "top3": [{"name": t.get("name", ""), "sim": round(float(t.get("sim", 0.0)), 4)}
                     for t in (r.get("top3") or [])],
        })
    return out

def collect_sample(name: str, data: bytes) -> dict:
    """把摄像头拍的一帧保存成 face_data/<name>/webcam_NNN.jpg，作为特征库样本。

    - 先做一次人脸检测：画面里没脸就不保存，避免污染特征库；
    - 文件名 webcam_001.jpg 递增，不覆盖已有照片；
    - 保存后需要重建特征库才会生效（前端会提示）。
    """
    import re
    from PIL import Image, ImageOps

    eng = get_engine()
    if not FACE_OK:
        raise RuntimeError("人脸引擎不可用：" + FACE_ERROR)

    # 1) 名字清洗：去掉路径分隔符等非法字符，防止写到 face_data 之外
    label = re.sub(r'[\\/:*?"<>|\s]+', "_", (name or "").strip())
    label = label.strip("._")[:24]
    if not label:
        raise ValueError("请先填写姓名（会作为 face_data 下的文件夹名）")
    from .face_engine import UNKNOWN_NAMES
    if label in UNKNOWN_NAMES:
        raise ValueError("这个姓名是「陌生人」测试集专用，换一个名字吧")
    if len(data) > 12 * 1024 * 1024:
        raise ValueError("图片太大（超过 12MB）")

    # 2) 解码 + 人脸检测
    try:
        img = Image.open(io.BytesIO(data))
        img = ImageOps.exif_transpose(img).convert("RGB")
    except Exception as exc:
        raise ValueError("图片数据无法解析：%s: %s" % (type(exc).__name__, exc))

    try:
        crop = eng._detect_crop(img)
    except Exception as exc:
        raise RuntimeError("人脸检测失败：%s: %s" % (type(exc).__name__, exc))
    if crop is None:
        raise ValueError("画面里没有检测到人脸：请正对镜头、光线充足后再拍")

    # 3) 限制存储尺寸并保存
    if max(img.size) > 1280:
        img.thumbnail((1280, 1280), Image.LANCZOS)
    folder = Path(eng.data_dir) / label
    folder.mkdir(parents=True, exist_ok=True)
    idx = 1
    while True:
        path = folder / ("webcam_%03d.jpg" % idx)
        if not path.exists():
            break
        idx += 1
    img.save(path, "JPEG", quality=92)

    count = 0
    for p in folder.iterdir():
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
            count += 1
    return {
        "name": label,
        "file": path.name,
        "count": count,
        "path": str(path),
        "need_rebuild": True,
    }

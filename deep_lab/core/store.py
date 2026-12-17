# -*- coding: utf-8 -*-
"""实验记录持久化：每次训练的结果存到 runs/<run_id>/ 下。

目录结构：
    runs/<run_id>/result.json   # 完整结果（前端结果页/历史页读取）
    runs/<run_id>/meta.json     # 摘要（列表页快速读取，不用解析大文件）
"""
from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path

from .. import config


def ensure_dirs():
    for d in (config.DATA_DIR, config.DATASETS_DIR, config.RUNS_DIR, config.CACHE_DIR):
        Path(d).mkdir(parents=True, exist_ok=True)


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())


def run_dir(run_id: str) -> Path:
    return Path(config.RUNS_DIR) / run_id


def _json_safe(obj):
    """把 NaN / Inf 转成 None，避免写出浏览器解析不了的非法 JSON（NaN）。"""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if hasattr(obj, "item") and callable(getattr(obj, "item")):  # numpy 标量
        try:
            return _json_safe(obj.item())
        except Exception:
            return obj
    if hasattr(obj, "tolist") and callable(getattr(obj, "tolist")):  # numpy 数组
        try:
            return _json_safe(obj.tolist())
        except Exception:
            return obj
    return obj


def save_result(run_id: str, result: dict) -> None:
    d = run_dir(run_id)
    d.mkdir(parents=True, exist_ok=True)
    result.setdefault("run_id", run_id)
    result.setdefault("created_at", _now())
    payload = _json_safe(result)
    (d / "result.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
    (d / "meta.json").write_text(
        json.dumps(_json_safe(summarize(result)), ensure_ascii=False, indent=1,
                   allow_nan=False), encoding="utf-8")


def summarize(result: dict) -> dict:
    cfg = result.get("config") or {}
    metrics = result.get("metrics") or {}
    primary = result.get("primary_metric")
    primary_value = None
    if primary and primary in metrics:
        primary_value = metrics[primary].get("value")
    return {
        "run_id": result.get("run_id"),
        "created_at": result.get("created_at"),
        "dataset": (result.get("dataset") or {}).get("title", cfg.get("dataset", "")),
        "dataset_key": cfg.get("dataset", ""),
        "task": result.get("task"),
        "model_type": (result.get("model") or {}).get("model_type"),
        "params": (result.get("model") or {}).get("params"),
        "primary_metric": primary,
        "primary_value": primary_value,
        "duration_sec": result.get("duration_sec"),
    }


def load_result(run_id: str) -> dict | None:
    p = run_dir(run_id) / "result.json"
    if not p.exists():
        return None
    return json.loads(p.read_text("utf-8"))


_META_CACHE = {"mtime": None, "items": []}


def _all_run_meta() -> list[dict]:
    """读取所有实验 meta（按 created_at 倒序）。

    带目录 mtime 缓存：新增 / 删除实验目录都会改变 runs 目录的 mtime，
    所以历史记录变多时也不会每次都把所有 meta.json 重新读一遍。
    """
    runs_dir = Path(config.RUNS_DIR)
    if not runs_dir.exists():
        return []
    try:
        mtime = runs_dir.stat().st_mtime_ns
    except OSError:
        mtime = None
    cache = _META_CACHE
    if cache["mtime"] is not None and cache["mtime"] == mtime:
        return cache["items"]
    items = []
    for d in runs_dir.iterdir():
        if not d.is_dir():
            continue
        meta_path = d / "meta.json"
        if meta_path.exists():
            try:
                items.append(json.loads(meta_path.read_text("utf-8")))
            except Exception:
                continue
    items.sort(key=lambda m: m.get("created_at") or "", reverse=True)
    cache["mtime"] = mtime
    cache["items"] = items
    return items


def count_runs() -> int:
    return len(_all_run_meta())


def list_runs(limit: int = 50, offset: int = 0) -> list[dict]:
    items = _all_run_meta()
    return items[offset:offset + limit]


def list_runs_page(page: int = 1, size: int = 10) -> tuple[list[dict], int]:
    """分页取实验记录，返回 (当前页记录, 总条数)。"""
    items = _all_run_meta()
    total = len(items)
    start = max(0, (page - 1) * size)
    return items[start:start + size], total


def delete_run(run_id: str) -> bool:
    d = run_dir(run_id)
    if d.exists():
        shutil.rmtree(d, ignore_errors=True)
        return True
    return False
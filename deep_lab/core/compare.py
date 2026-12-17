# -*- coding: utf-8 -*-
"""对比实验：在同一个数据集上先后训练两个实验，完成后在页面里并排比较。

用法：
    mgr = CompareManager()
    compare_id = mgr.start({"dataset": "digits", "a": cfg_a, "b": cfg_b})
    mgr.status(compare_id)   # 轮询进度（A 0~50，B 50~100）
    mgr.get(compare_id)      # 完整记录（含两侧 run_id，可再去 /api/run/<id> 取结果）

设计：
    - 两个实验共用同一个数据集（payload 顶层 dataset 强制覆盖 a/b 的 dataset）；
    - 模型、学习层次、超参、指标都可以不同；
    - 先完整训练 A，再训练 B；每侧训练完立刻落盘成一条普通实验（进实验历史）；
    - A 失败则整体失败、B 不开始；B 失败则整体仍算完成（A 可看，B 带 error）；
    - 对比记录存 data/compares/<id>.json（去掉逐轮 history，体积小）。
"""
from __future__ import annotations

import copy
import json
import threading
import traceback
import uuid
from datetime import datetime

from .. import config
from . import registry, store, trainer


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class CompareManager:
    MAX_KEEP = 50

    def __init__(self):
        self._lock = threading.Lock()
        self._records: dict[str, dict] = {}
        self._stop_events: dict[str, threading.Event] = {}
        self._dir = config.COMPARES_DIR
        self._dir.mkdir(parents=True, exist_ok=True)

    # ---- 创建 / 启动 -------------------------------------------------------
    def start(self, payload: dict) -> str:
        payload = payload or {}
        dataset = str(payload.get("dataset") or "").strip()
        if not dataset:
            raise ValueError("请先选择一个数据集")
        raw_a = payload.get("a")
        raw_b = payload.get("b")
        if not isinstance(raw_a, dict) or not raw_a:
            raise ValueError("缺少实验 A 的配置（a）")
        if not isinstance(raw_b, dict) or not raw_b:
            raise ValueError("缺少实验 B 的配置（b）")
        raw_a = dict(raw_a)
        raw_b = dict(raw_b)
        # 对比实验强制共用同一个数据集
        raw_a["dataset"] = dataset
        raw_b["dataset"] = dataset
        # 先校验两份配置：任何一份不合法都立刻抛给接口层（不创建任务）
        cfg_a = trainer.TrainConfig.from_dict(raw_a)
        cfg_b = trainer.TrainConfig.from_dict(raw_b)

        spec = registry.DATASETS.get(dataset)
        title = spec["title"] if spec else dataset
        task = spec["task"] if spec else None

        compare_id = uuid.uuid4().hex[:12]
        stop_event = threading.Event()
        record = {
            "id": compare_id,
            "status": "pending",
            "stage": "排队中",
            "progress": 0,
            "message": "对比任务已创建：先训练实验 A，再训练实验 B",
            "dataset_key": dataset,
            "dataset_title": title,
            "task": task,
            "current": None,
            "created_at": _now(),
            "started_at": None,
            "finished_at": None,
            "error": None,
            "a": self._side("实验 A", cfg_a, waiting="等待开始"),
            "b": self._side("实验 B", cfg_b, waiting="等待实验 A 完成"),
        }
        with self._lock:
            self._records[compare_id] = record
            self._stop_events[compare_id] = stop_event
            self._trim()
        thread = threading.Thread(
            target=self._run_compare, args=(compare_id, raw_a, raw_b, stop_event),
            daemon=True, name="compare-" + compare_id)
        thread.start()
        return compare_id

    @staticmethod
    def _side(label: str, cfg: trainer.TrainConfig, waiting: str) -> dict:
        return {
            "label": label,
            "status": "pending",
            "stage": "等待中",
            "progress": 0,
            "message": waiting,
            "epoch": 0,
            "epochs": cfg.epochs,
            "history": [],
            "model_desc": None,
            "params": None,
            "primary_metric": None,
            "primary_title": None,
            "primary_value": None,
            "primary_percent": False,
            "duration_sec": None,
            "run_id": None,
            "error": None,
            "config": {**cfg.__dict__},
        }

    # ---- 后台执行：先 A 后 B -------------------------------------------------
    def _run_compare(self, compare_id: str, raw_a: dict, raw_b: dict,
                     stop_event: threading.Event):
        record = self._records[compare_id]
        with self._lock:
            record["status"] = "running"
            record["started_at"] = _now()
            record["current"] = "a"
            record["stage"] = "实验 A · 准备数据"
            record["message"] = "正在训练实验 A"

        for side, raw_cfg in (("a", raw_a), ("b", raw_b)):
            tag = "A" if side == "a" else "B"
            base = 0 if side == "a" else 50
            if stop_event.is_set():
                self._finish_cancelled(compare_id, record, side, tag)
                return

            side_rec = record[side]
            with self._lock:
                record["current"] = side
                record["stage"] = "实验 %s · 准备数据" % tag
                record["message"] = "正在训练实验 %s" % tag
                side_rec["status"] = "running"
                side_rec["stage"] = "准备数据"
                side_rec["message"] = "正在加载数据…"
                side_rec["error"] = None

            run_id = uuid.uuid4().hex[:12]

            def on_progress(info: dict, side=side, tag=tag, base=base):
                with self._lock:
                    rec = self._records.get(compare_id)
                    if rec is None:
                        return
                    s = rec[side]
                    s["status"] = "running"
                    s["stage"] = info.get("stage", s["stage"])
                    s["message"] = info.get("message", s["message"])
                    s["progress"] = max(0, min(100, int(info.get("progress") or 0)))
                    if info.get("epoch") is not None:
                        s["epoch"] = info["epoch"]
                    if info.get("epochs") is not None:
                        s["epochs"] = info["epochs"]
                    if info.get("history") is not None:
                        s["history"] = list(info["history"])
                    rec["status"] = "running"
                    rec["stage"] = "实验 %s · %s" % (tag, s["stage"])
                    rec["message"] = "实验 %s：%s" % (tag, s["message"])
                    rec["progress"] = min(99, base + int(s["progress"] * 0.5))

            try:
                result = trainer.train_once(
                    raw_cfg, progress_cb=on_progress, stop_check=stop_event.is_set)
                result["run_id"] = run_id
                result["created_at"] = _now()
                store.save_result(run_id, result)   # 两侧实验都进「实验历史」

                model = result.get("model") or {}
                metrics = result.get("metrics") or {}
                pm = result.get("primary_metric")
                prim = metrics.get(pm) or {}
                cfg_out = result.get("config") or {}
                with self._lock:
                    s = record[side]
                    s["status"] = "completed"
                    s["stage"] = "完成"
                    s["progress"] = 100
                    s["message"] = "训练完成"
                    s["epoch"] = cfg_out.get("epochs", s["epochs"])
                    s["epochs"] = cfg_out.get("epochs", s["epochs"])
                    s["history"] = list(result.get("history") or [])
                    s["run_id"] = run_id
                    s["model_desc"] = model.get("desc") or model.get("architecture") or ""
                    s["params"] = model.get("params")
                    s["primary_metric"] = pm
                    s["primary_title"] = prim.get("title") or pm
                    s["primary_value"] = prim.get("value")
                    s["primary_percent"] = bool(prim.get("percent"))
                    s["duration_sec"] = result.get("duration_sec")
                    s["config"] = cfg_out or s["config"]
                    record["progress"] = 50 if side == "a" else 100
                self._save_record(compare_id)
            except trainer.JobCancelled:
                self._finish_cancelled(compare_id, record, side, tag)
                return
            except Exception as exc:  # noqa: BLE001 - 单侧失败要记录给前端
                tb = traceback.format_exc()
                print("[compare %s] 实验 %s 训练失败:\n%s" % (compare_id, tag, tb))
                err = "%s: %s" % (type(exc).__name__, exc)
                with self._lock:
                    s = record[side]
                    s["status"] = "failed"
                    s["stage"] = "失败"
                    s["error"] = err
                    s["message"] = "训练失败"
                    if side == "a":
                        record["status"] = "failed"
                        record["stage"] = "失败"
                        record["progress"] = 0
                        record["error"] = "实验 A 训练失败：" + err
                        record["message"] = "实验 A 训练失败，实验 B 未开始"
                        record["current"] = None
                        record["finished_at"] = _now()
                    else:
                        record["status"] = "completed"
                        record["stage"] = "完成（实验 B 失败）"
                        record["progress"] = 100
                        record["error"] = "实验 B 训练失败：" + err
                        record["message"] = "实验 A 已完成，但实验 B 训练失败"
                        record["current"] = None
                        record["finished_at"] = _now()
                self._save_record(compare_id)
                if side == "a":
                    return

        with self._lock:
            record["status"] = "completed"
            record["stage"] = "完成"
            record["progress"] = 100
            record["message"] = "两个实验都已完成，可以查看对比结果"
            record["current"] = None
            record["finished_at"] = _now()
        self._save_record(compare_id)

    def _finish_cancelled(self, compare_id: str, record: dict, side: str, tag: str):
        with self._lock:
            s = record[side]
            if s["status"] not in ("completed", "failed"):
                s["status"] = "cancelled"
                s["stage"] = "已取消"
                s["message"] = "任务被用户取消"
            record["status"] = "cancelled"
            record["stage"] = "已取消"
            record["current"] = None
            if side == "a":
                record["message"] = "实验 A 被取消，实验 B 未开始"
            else:
                record["message"] = "实验 %s 被取消" % tag
            record["finished_at"] = _now()
        self._save_record(compare_id)

    # ---- 落盘 / 读取 -------------------------------------------------------
    @staticmethod
    def _trim_record(record: dict) -> dict:
        out = {k: v for k, v in record.items() if k not in ("a", "b")}
        for side in ("a", "b"):
            s = record.get(side) or {}
            out[side] = {k: v for k, v in s.items() if k != "history"}
        return out

    def _save_record(self, compare_id: str):
        with self._lock:
            rec = self._records.get(compare_id)
            if rec is None:
                return
            data = copy.deepcopy(rec)
        path = self._dir / ("%s.json" % compare_id)
        tmp = self._dir / ("%s.json.tmp" % compare_id)
        try:
            tmp.write_text(
                json.dumps(self._trim_record(data), ensure_ascii=False, indent=1),
                encoding="utf-8")
            tmp.replace(path)
        except Exception as exc:  # noqa: BLE001 - 落盘失败不影响内存里的任务
            print("[compare %s] 保存对比记录失败：%s: %s" % (compare_id, type(exc).__name__, exc))

    def _load_saved(self, compare_id: str) -> dict | None:
        path = self._dir / ("%s.json" % compare_id)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return None
        # 服务重启时正在跑的任务：内存没了，标记为中断，避免页面一直显示"训练中"
        if data.get("status") in ("pending", "running", "cancelling"):
            data["status"] = "failed"
            data["stage"] = "中断"
            data["message"] = "服务重启导致对比任务中断，请重新发起"
            data["error"] = data.get("error") or "服务重启导致对比任务中断"
        return data

    # ---- 查询 / 取消 -------------------------------------------------------
    def status(self, compare_id: str) -> dict | None:
        with self._lock:
            rec = self._records.get(compare_id)
            if rec is not None:
                return copy.deepcopy(rec)
        return self._load_saved(compare_id)

    def get(self, compare_id: str) -> dict | None:
        return self.status(compare_id)

    def cancel(self, compare_id: str) -> bool:
        with self._lock:
            rec = self._records.get(compare_id)
            ev = self._stop_events.get(compare_id)
            if rec is None or ev is None:
                return False
            if rec["status"] in ("completed", "failed", "cancelled"):
                return False
            rec["status"] = "cancelling"
            rec["stage"] = "取消中"
            rec["message"] = "正在取消当前实验…"
            ev.set()
            return True

    def list_saved(self, limit: int = 20) -> list[dict]:
        try:
            files = sorted(self._dir.glob("*.json"),
                           key=lambda p: p.stat().st_mtime, reverse=True)
        except OSError:
            files = []
        out = []
        for path in files[: max(0, limit)]:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                continue
            a = data.get("a") or {}
            b = data.get("b") or {}
            out.append({
                "id": data.get("id") or path.stem,
                "dataset_title": data.get("dataset_title") or data.get("dataset_key") or "-",
                "dataset_key": data.get("dataset_key"),
                "task": data.get("task"),
                "status": data.get("status"),
                "created_at": data.get("created_at"),
                "a": self._side_brief(a),
                "b": self._side_brief(b),
            })
        return out

    @staticmethod
    def _side_brief(s: dict) -> dict:
        return {
            "label": s.get("label"),
            "run_id": s.get("run_id"),
            "model_desc": s.get("model_desc"),
            "primary_metric": s.get("primary_metric"),
            "primary_title": s.get("primary_title"),
            "primary_value": s.get("primary_value"),
            "primary_percent": bool(s.get("primary_percent")),
            "status": s.get("status"),
            "error": s.get("error"),
        }

    def _trim(self):
        """内存里只保留最近 MAX_KEEP 个对比任务（已结束的才淘汰）。"""
        if len(self._records) <= self.MAX_KEEP:
            return
        ordered = sorted(self._records.values(), key=lambda r: r["created_at"])
        for r in ordered[: len(self._records) - self.MAX_KEEP]:
            if r["status"] in ("completed", "failed", "cancelled"):
                self._records.pop(r["id"], None)
                self._stop_events.pop(r["id"], None)

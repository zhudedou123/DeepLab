# -*- coding: utf-8 -*-
"""后台训练任务管理：Web 页面发起训练后不阻塞请求，前端轮询进度。

用法：
    mgr = JobManager()
    job_id = mgr.start(config_dict)
    mgr.status(job_id)   # -> {"status": "running", "progress": 42, ...}
    mgr.result(job_id)   # -> 训练结果（完成后）
"""
from __future__ import annotations

import threading
import traceback
import uuid
from datetime import datetime

from .. import config
from . import store, trainer


class JobManager:
    MAX_KEEP = 100

    def __init__(self):
        self._lock = threading.Lock()
        self._jobs: dict[str, dict] = {}
        self._stop_events: dict[str, threading.Event] = {}

    # ---- 创建 / 启动 -------------------------------------------------------
    def start(self, raw_config: dict) -> str:
        # 先校验配置，配置错误立即抛给接口层（不创建任务）
        cfg = trainer.TrainConfig.from_dict(raw_config)
        job_id = uuid.uuid4().hex[:12]
        stop_event = threading.Event()
        job = {
            "id": job_id,
            "status": "pending",
            "stage": "排队中",
            "progress": 0,
            "message": "任务已创建",
            "config": {**cfg.__dict__},
            "history": [],
            "epoch": 0,
            "epochs": cfg.epochs,
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "started_at": None,
            "finished_at": None,
            "result": None,
            "error": None,
        }
        with self._lock:
            self._jobs[job_id] = job
            self._stop_events[job_id] = stop_event
            self._trim()

        thread = threading.Thread(
            target=self._run_job, args=(job_id, raw_config, stop_event),
            daemon=True, name=f"job-{job_id}")
        thread.start()
        return job_id

    def _run_job(self, job_id: str, raw_config: dict, stop_event: threading.Event):
        job = self._jobs[job_id]

        def on_progress(info: dict):
            with self._lock:
                job["status"] = "running"
                job["stage"] = info.get("stage", job["stage"])
                job["progress"] = info.get("progress", job["progress"])
                job["message"] = info.get("message", job["message"])
                if info.get("epoch") is not None:
                    job["epoch"] = info["epoch"]
                if info.get("epochs") is not None:
                    job["epochs"] = info["epochs"]
                if info.get("history") is not None:
                    job["history"] = info["history"]

        with self._lock:
            job["status"] = "running"
            job["started_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        try:
            result = trainer.train_once(
                raw_config, progress_cb=on_progress,
                stop_check=stop_event.is_set)

            result["run_id"] = job_id
            store.save_result(job_id, result)

            with self._lock:
                job["status"] = "completed"
                job["stage"] = "完成"
                job["progress"] = 100
                job["message"] = "训练完成"
                job["result"] = result
                job["finished_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        except trainer.JobCancelled:
            with self._lock:
                job["status"] = "cancelled"
                job["stage"] = "已取消"
                job["message"] = "任务被用户取消"
                job["finished_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        except Exception as exc:  # 训练异常 → 记录错误信息给前端
            tb = traceback.format_exc()
            print(f"[job {job_id}] 训练失败:\n{tb}")
            with self._lock:
                job["status"] = "failed"
                job["stage"] = "失败"
                job["error"] = f"{type(exc).__name__}: {exc}"
                job["message"] = "训练失败，请查看错误信息"
                job["finished_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # ---- 查询 --------------------------------------------------------------
    def status(self, job_id: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            return {
                "id": job["id"],
                "status": job["status"],
                "stage": job["stage"],
                "progress": job["progress"],
                "message": job["message"],
                "epoch": job["epoch"],
                "epochs": job["epochs"],
                "history": list(job["history"]),
                "config": job["config"],
                "created_at": job["created_at"],
                "started_at": job["started_at"],
                "finished_at": job["finished_at"],
                "error": job["error"],
                "has_result": job["result"] is not None,
            }

    def result(self, job_id: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None and job["result"] is not None:
                return job["result"]
        # 进程重启后从磁盘恢复
        return store.load_result(job_id)

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            stop_event = self._stop_events.get(job_id)
            if job is None or stop_event is None:
                return False
            if job["status"] in ("completed", "failed", "cancelled"):
                return False
            job["status"] = "cancelling"
            job["stage"] = "取消中"
            stop_event.set()
            return True

    def list_jobs(self, limit: int = 20) -> list[dict]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda j: j["created_at"], reverse=True)
            return [{
                "id": j["id"], "status": j["status"], "stage": j["stage"],
                "progress": j["progress"], "created_at": j["created_at"],
                "dataset": j["config"].get("dataset"),
                "model_type": j["config"].get("model_type"),
            } for j in jobs[:limit]]

    def _trim(self):
        """内存里只保留最近 MAX_KEEP 个任务。"""
        if len(self._jobs) <= self.MAX_KEEP:
            return
        ordered = sorted(self._jobs.values(), key=lambda j: j["created_at"])
        for j in ordered[: len(self._jobs) - self.MAX_KEEP]:
            if j["status"] in ("completed", "failed", "cancelled"):
                self._jobs.pop(j["id"], None)
                self._stop_events.pop(j["id"], None)

# -*- coding: utf-8 -*-
r"""DeepLab Web 服务入口。

运行（PyCharm 里直接运行，或命令行）：
    cd DeepLab          # 仓库根目录
    python deep_lab/app.py
浏览器打开 http://127.0.0.1:5001
"""
from __future__ import annotations

import base64
import io
import json
import math
import sys
import time
from pathlib import Path

# 允许 "python deep_lab/app.py" 直接运行：把仓库根目录（DeepLab）加入搜索路径
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flask import Flask, jsonify, request, send_from_directory
from flask.json.provider import DefaultJSONProvider

from deep_lab import config
from deep_lab.core import datasets as ds_mod
from deep_lab.core import compare, jobs, metrics as metrics_mod, registry, store, trainer
from deep_lab.core import user_ext, user_models
from deep_lab import pretrained
from deep_lab import scratch_face

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = Flask(__name__, static_folder=str(STATIC_DIR))
app.config["JSON_AS_ASCII"] = False


# ---- JSON 安全序列化：NaN / Infinity 不是合法 JSON，浏览器会解析失败 --------
def _json_safe(obj):
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


class _SafeJSONProvider(DefaultJSONProvider):
    def dumps(self, obj, **kwargs):
        return super().dumps(_json_safe(obj), **kwargs)


app.json = _SafeJSONProvider(app)

# ---- 启动初始化：注册全部内置能力 --------------------------------------------
ds_mod.register_all()
metrics_mod.register_all()
trainer.register_all()
USER_MODEL_ERRORS = user_models.register_all()
for _msg in USER_MODEL_ERRORS:
    print(f"[user_models] 警告：{_msg}")
# 个人扩展：损失函数 / 优化器 / 评估指标（deep_lab/user_ext/ 下的 .py 文件）
USER_EXT_ERRORS = user_ext.register_all()
for _msg in USER_EXT_ERRORS:
    print(f"[user_ext] 警告：{_msg}")
store.ensure_dirs()
JOB_MGR = jobs.JobManager()
COMPARE_MGR = compare.CompareManager()

# 人脸特征库：服务启动后在后台线程自动构建，不阻塞网页访问
if pretrained.FACE_OK:
    try:
        pretrained.start_build()
    except Exception as _exc:  # 没有 face_data 或依赖缺失时不影响其它功能
        print("[pretrained] 自动建库跳过：%s: %s" % (type(_exc).__name__, _exc))


# ============================================================================
# 页面
# ============================================================================
@app.get("/")
def page_index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.get("/<page>.html")
def page_html(page: str):
    return send_from_directory(STATIC_DIR, f"{page}.html")


@app.get("/static/<path:filename>")
def static_files(filename: str):
    return send_from_directory(STATIC_DIR, filename)


# ============================================================================
# 元信息 / 数据集
# ============================================================================
@app.get("/api/meta")
def api_meta():
    return jsonify({
        "platform": config.PLATFORM_NAME,
        "version": config.PLATFORM_VERSION,
        "datasets": registry.dataset_specs(),
        "model_types": registry.MODEL_TYPES,
        "model_templates": registry.MODEL_TEMPLATES,
        "user_models": user_models.specs(),
        "losses": registry.loss_specs(),
        "optimizers": registry.optimizer_specs(),
        "metrics": registry.metric_specs(),
        "defaults": {
            "epochs": config.DEFAULT_EPOCHS,
            "batch_size": config.DEFAULT_BATCH,
            "lr": config.DEFAULT_LR,
            "optimizer": config.DEFAULT_OPTIMIZER,
            "activation": config.DEFAULT_ACTIVATION,
        },
        # 语义分割数据量大、每轮更慢，给一套更合适的默认超参
        "task_defaults": {"segment": dict(getattr(config, "SEG_DEFAULT", {}))},
        "pretrained_available": pretrained.FACE_OK,
    })


@app.get("/api/dataset/<key>/preview")
def api_dataset_preview(key: str):
    try:
        bundle = ds_mod.get_dataset_bundle(key)
    except Exception as exc:
        return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 400
    data = bundle.summary()
    preview = {"images": [], "rows": [], "labels": []}
    try:
        if bundle.kind == "image":
            idx = list(range(min(12, bundle.X_train.shape[0])))
            preview["images"] = _tensor_images_to_base64(bundle.X_train[idx])
            names = bundle.class_names or [str(i) for i in range(bundle.num_classes)]
            preview["labels"] = [names[int(bundle.y_train[i])] for i in idx]
        elif bundle.task == "segment":
            # 分割数据集：预览前 6 张原图 / 彩色掩码 / 叠加图
            preview["seg_pairs"] = bundle.preview_pairs(6)
        else:
            feat_names = bundle.meta.get("feature_names") or []
            if bundle.task == "regress":
                y_real = bundle._y_real(bundle.y_train[:8])
                for i in range(min(8, bundle.X_train.shape[0])):
                    preview["rows"].append({
                        "features": [round(float(v), 3) for v in bundle.X_train[i]],
                        "target": round(float(y_real[i]), 1),
                    })
                preview["target_name"] = bundle.meta.get("target_name", "目标")
                preview["target_unit"] = bundle.meta.get("target_unit", "")
            else:
                names = bundle.class_names or [str(i) for i in range(bundle.num_classes)]
                for i in range(min(8, bundle.X_train.shape[0])):
                    preview["rows"].append({
                        "features": [round(float(v), 3) for v in bundle.X_train[i]],
                        "target": names[int(bundle.y_train[i])],
                    })
                preview["target_name"] = bundle.meta.get("target_name", "类别")
            preview["feature_names"] = feat_names
    except Exception as exc:
        preview["error"] = f"预览失败：{type(exc).__name__}: {exc}"
    data["preview"] = preview
    return jsonify(data)


@app.post("/api/datasets/upload")
def api_dataset_upload():
    """上传 CSV 数据集：特征列 + 目标列。

    表单字段：file（csv 文件）、title（必填）、task（classify/regress）、
             target_col、desc、tags（逗号/空格分隔，可选）
    """
    import re
    import pandas as pd

    f = request.files.get("file")
    if f is None:
        return jsonify({"error": "请选择要上传的 CSV 文件"}), 400
    title = (request.form.get("title") or "").strip()
    if not title:
        return jsonify({"error": "请先给数据集起个名字"}), 400
    task = request.form.get("task") or "classify"
    target_col = (request.form.get("target_col") or "").strip()
    desc = (request.form.get("desc") or "").strip()
    if task not in ("classify", "regress"):
        return jsonify({"error": "任务类型只能是 classify 或 regress"}), 400
    # 标签：支持中英文逗号、顿号、分号、斜杠、空白分隔；去重、最多 6 个
    tags: list[str] = []
    for item in re.split(r"[,，、;；/\s]+", request.form.get("tags") or ""):
        item = item.strip()[:12]
        if item and item not in tags:
            tags.append(item)
    tags = tags[:6] or [("回归" if task == "regress" else "分类"), "表格", "自定义"]

    raw = f.read()
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:
        return jsonify({"error": f"CSV 解析失败：{exc}"}), 400
    if df.shape[1] < 2:
        return jsonify({"error": "CSV 至少需要 2 列（特征 + 目标）"}), 400
    if not target_col:
        target_col = df.columns[-1]
    if target_col not in df.columns:
        return jsonify({"error": f"目标列不存在：{target_col}"}), 400

    key = re.sub(r"[^0-9a-zA-Z_\u4e00-\u9fff]", "_", title or "custom")[:40] or "custom"
    ds_dir = Path(config.DATASETS_DIR)
    ds_dir.mkdir(parents=True, exist_ok=True)
    csv_path = ds_dir / f"{key}.csv"
    csv_path.write_bytes(raw)
    meta = {
        "key": key,
        "title": title or key,
        "task": task,
        "target_col": target_col,
        "desc": desc or f"用户上传数据集：{title}",
        "tags": tags,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_samples": int(df.shape[0]),
        "n_features": int(df.shape[1] - 1),
    }
    (ds_dir / f"{key}.meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")

    # 重新扫描自定义数据集（覆盖旧注册 + 清缓存）
    registry.DATASETS.pop(key, None)
    ds_mod._register_custom_datasets()
    ds_mod.clear_cache()
    return jsonify({"ok": True, "dataset": meta})


# ============================================================================
# 训练任务
# ============================================================================
@app.post("/api/job/start")
def api_job_start():
    payload = request.get_json(silent=True) or {}
    try:
        job_id = JOB_MGR.start(payload)
    except Exception as exc:
        return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 400
    return jsonify({"job_id": job_id})


@app.get("/api/job/<job_id>/status")
def api_job_status(job_id: str):
    st = JOB_MGR.status(job_id)
    if st is None:
        return jsonify({"error": "任务不存在"}), 404
    return jsonify(st)


@app.post("/api/job/<job_id>/cancel")
def api_job_cancel(job_id: str):
    return jsonify({"ok": JOB_MGR.cancel(job_id)})


@app.get("/api/job/<job_id>/result")
def api_job_result(job_id: str):
    result = JOB_MGR.result(job_id)
    if result is None:
        return jsonify({"error": "结果尚未生成"}), 404
    return jsonify(result)


# ============================================================================
# 实验历史
# ============================================================================
@app.get("/api/runs")
def api_runs():
    # 分页取实验历史：默认每页 10 条，页面用 page=1/2/… 翻页
    try:
        page = int(request.args.get("page", 1))
        size = int(request.args.get("size", 10))
    except (TypeError, ValueError):
        page, size = 1, 10
    page = max(1, page)
    size = min(100, max(1, size))
    total = store.count_runs()
    pages = max(1, math.ceil(total / size))
    page = min(page, pages)
    runs = store.list_runs(limit=size, offset=(page - 1) * size)
    return jsonify({
        "runs": runs,
        "total": total,
        "page": page,
        "size": size,
        "pages": pages,
    })


@app.get("/api/run/<run_id>")
def api_run(run_id: str):
    result = store.load_result(run_id)
    if result is None:
        return jsonify({"error": "实验不存在"}), 404
    return jsonify(result)


@app.delete("/api/run/<run_id>")
def api_run_delete(run_id: str):
    return jsonify({"ok": store.delete_run(run_id)})


# ============================================================================
# 对比实验：同一数据集上先后训练两个实验，再在页面里并排比较
# ============================================================================
@app.post("/api/compare/start")
def api_compare_start():
    payload = request.get_json(silent=True) or {}
    try:
        compare_id = COMPARE_MGR.start(payload)
    except Exception as exc:
        return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 400
    return jsonify({"compare_id": compare_id})


@app.get("/api/compare/<compare_id>/status")
def api_compare_status(compare_id: str):
    st = COMPARE_MGR.status(compare_id)
    if st is None:
        return jsonify({"error": "对比任务不存在"}), 404
    return jsonify(st)


@app.get("/api/compare/<compare_id>")
def api_compare_get(compare_id: str):
    rec = COMPARE_MGR.get(compare_id)
    if rec is None:
        return jsonify({"error": "对比任务不存在"}), 404
    return jsonify(rec)


@app.post("/api/compare/<compare_id>/cancel")
def api_compare_cancel(compare_id: str):
    return jsonify({"ok": COMPARE_MGR.cancel(compare_id)})


@app.get("/api/compares")
def api_compares():
    try:
        limit = int(request.args.get("limit", 20))
    except (TypeError, ValueError):
        limit = 20
    limit = min(100, max(1, limit))
    return jsonify({"compares": COMPARE_MGR.list_saved(limit=limit)})


# ============================================================================
# 预训练模型
# ============================================================================
@app.get("/api/pretrained/status")
def api_pt_status():
    try:
        st = pretrained.status()
        try:
            st["scratch"] = scratch_face.get_status()
        except Exception as exc:  # noqa: BLE001 - 对照组状态坏了不能拖垮整个页面
            st["scratch"] = {"available": False, "ready": False, "training": False,
                             "status": "从零 CNN 状态异常",
                             "error": f"{type(exc).__name__}: {exc}"}
        return jsonify(st)
    except Exception as exc:
        return jsonify({"available": False, "error": f"{type(exc).__name__}: {exc}"}), 500


@app.post("/api/pretrained/build")
def api_pt_build():
    try:
        ok = pretrained.start_build()
        return jsonify({"ok": ok, "message": "已开始构建特征库" if ok else "已有任务在进行"})
    except Exception as exc:
        return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 500


@app.post("/api/pretrained/eval")
def api_pt_eval():
    try:
        ok = pretrained.start_eval()
        return jsonify({"ok": ok, "message": "已开始评估" if ok else "已有任务在进行"})
    except Exception as exc:
        return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 500


@app.post("/api/pretrained/recognize")
def api_pt_recognize():
    f = request.files.get("file")
    if f is None:
        return jsonify({"error": "请上传一张照片"}), 400
    try:
        results = pretrained.recognize_bytes(f.read())
        return jsonify({"ok": True, "results": results})
    except Exception as exc:
        # 摄像头实时识别里「这一帧没脸 / 脸置信度不够」是正常情况：返回空结果 + 友好提示，
        # 而不是抛 500（否则页面会一直看到 RuntimeError 字样）。
        msg = str(exc)
        if "未检测到人脸" in msg:
            return jsonify({"ok": True, "results": [],
                            "message": "画面里没有检测到人脸，靠近一点或换到光线好的地方。"})
        if "置信度" in msg:
            return jsonify({"ok": True, "results": [], "message": msg})
        return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 500


# ---- 对照组：从零训练 CNN ---------------------------------------------------
@app.get("/api/pretrained/scratch/status")
def api_scratch_status():
    try:
        return jsonify(scratch_face.get_status())
    except Exception as exc:
        return jsonify({"available": False, "ready": False, "training": False,
                        "error": f"{type(exc).__name__}: {exc}"}), 500


@app.post("/api/pretrained/scratch/train")
def api_scratch_train():
    body = request.get_json(silent=True) or {}
    try:
        epochs = int(body.get("epochs") or 0) or None
        ok = scratch_face.start_train(epochs)
        return jsonify({
            "ok": ok,
            "started": ok,
            "message": "已开始从零训练 CNN，大概 1 分钟，进度见下面的进度条"
                       if ok else "正在训练中，请等它跑完",
        })
    except Exception as exc:
        return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 500


@app.post("/api/pretrained/scratch/recognize")
def api_scratch_recognize():
    f = request.files.get("file")
    if f is None:
        return jsonify({"error": "请上传一张照片"}), 400
    try:
        t0 = time.time()
        results = scratch_face.recognize_bytes(f.read())
        return jsonify({"ok": True, "results": results, "method": "cnn",
                        "elapsed_ms": round((time.time() - t0) * 1000)})
    except Exception as exc:
        msg = str(exc)
        if ("未检测到人脸" in msg) or ("还没训练" in msg) or ("正在训练" in msg):
            return jsonify({"ok": True, "results": [], "message": msg, "method": "cnn"})
        return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 500


@app.post("/api/pretrained/collect")
def api_pt_collect():
    """摄像头拍照录入：把一帧画面存成 face_data/<name>/webcam_NNN.jpg 样本。"""
    data = request.get_json(silent=True) or {}
    name = data.get("name", "")
    image = data.get("image", "")
    if not image:
        return jsonify({"error": "缺少摄像头画面（image 为空）"}), 400
    if "," in image:
        image = image.split(",", 1)[1]
    try:
        raw = base64.b64decode(image)
    except Exception:
        return jsonify({"error": "图片数据格式不正确（base64 解码失败）"}), 400
    try:
        info = pretrained.collect_sample(name, raw)
        return jsonify({
            "ok": True,
            "name": info["name"],
            "file": info["file"],
            "count": info["count"],
            "path": info["path"],
            "need_rebuild": info["need_rebuild"],
            "message": "已保存 %s（%s 共 %d 张），点【重建特征库】后生效"
                       % (info["file"], info["name"], info["count"]),
        })
    except Exception as exc:
        return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 500


# ============================================================================
# 工具
# ============================================================================
def _tensor_images_to_base64(X) -> list[str]:
    """把标准化图片张量转成 base64 PNG，供前端预览。"""
    import numpy as np
    from PIL import Image

    out = []
    for i in range(X.shape[0]):
        img = X[i]
        if img.dim() != 3:
            continue
        arr = (img.detach().cpu().numpy() * 0.5 + 0.5).clip(0, 1)
        arr = (arr * 255).astype(np.uint8)
        if arr.shape[0] == 1:
            arr = arr[0]
        else:
            arr = np.transpose(arr, (1, 2, 0))
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG")
        out.append("data:image/png;base64," + base64.b64encode(buf.getvalue()).decode())
    return out


if __name__ == "__main__":
    print("=" * 60)
    print(f"  {config.PLATFORM_NAME}  v{config.PLATFORM_VERSION}")
    print("  浏览器打开： http://127.0.0.1:5001")
    print("  按 Ctrl+C 停止服务")
    print("=" * 60)
    app.run(host="127.0.0.1", port=5001, debug=False, threaded=True)
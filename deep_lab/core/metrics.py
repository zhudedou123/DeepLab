# -*- coding: utf-8 -*-
"""评估指标：分类 / 回归。

后端统一约定：指标函数 (y_true, y_pred) -> float。
- 分类：y_true 是类别索引 (N,)，y_pred 是 argmax 后的类别索引 (N,)。
- 回归：y_true / y_pred 都是一维浮点数组（已反标准化到真实单位）。
"""
import numpy as np

from . import registry


# ---- 分类指标 ----------------------------------------------------------------
def _acc(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.size == 0:
        return 0.0
    return float((y_true == y_pred).mean())


def _precision_macro(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    classes = np.unique(y_true)
    scores = []
    for c in classes:
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        scores.append(tp / (tp + fp) if (tp + fp) > 0 else 0.0)
    return float(np.mean(scores)) if scores else 0.0


def _recall_macro(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    classes = np.unique(y_true)
    scores = []
    for c in classes:
        tp = np.sum((y_pred == c) & (y_true == c))
        fn = np.sum((y_pred != c) & (y_true == c))
        scores.append(tp / (tp + fn) if (tp + fn) > 0 else 0.0)
    return float(np.mean(scores)) if scores else 0.0


def _f1_macro(y_true, y_pred):
    p = _precision_macro(y_true, y_pred)
    r = _recall_macro(y_true, y_pred)
    return float(2 * p * r / (p + r)) if (p + r) > 0 else 0.0


# ---- 回归指标 ----------------------------------------------------------------
def _mse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return float(np.mean((y_true - y_pred) ** 2)) if y_true.size else 0.0


def _rmse(y_true, y_pred):
    return float(np.sqrt(_mse(y_true, y_pred)))


def _mae(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return float(np.mean(np.abs(y_true - y_pred))) if y_true.size else 0.0


def _r2(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0


# ---- 语义分割指标（输入是像素混淆矩阵，而不是逐样本预测） --------------------
SEG_METRIC_META = {
    "miou": ("平均交并比 mIoU", True),
    "oa": ("像素准确率 OA", True),
    "precision_seg": ("精确率 Precision（逐像素）", True),
    "recall_seg": ("召回率 Recall（逐像素）", True),
    "f1_seg": ("F1 分数（逐像素）", True),
}
SEG_METRIC_SOURCE = {"miou": "miou", "oa": "oa", "precision_seg": "precision",
                     "recall_seg": "recall", "f1_seg": "f1"}


def _cm_stats(cm):
    """由像素混淆矩阵算各类 IoU / precision / recall / f1，以及 mIoU 和 OA。"""
    cm = np.asarray(cm, dtype=np.float64)
    empty = {"iou": None, "precision": None, "recall": None, "f1": None,
             "miou": None, "oa": None}
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1] or cm.sum() <= 0:
        return empty
    n = cm.shape[0]
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    union = tp + fp + fn
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(union > 0, tp / union, np.nan)
        precision = np.where(tp + fp > 0, tp / (tp + fp), np.nan)
        recall = np.where(tp + fn > 0, tp / (tp + fn), np.nan)
        f1 = np.where((precision + recall) > 0,
                      2 * precision * recall / (precision + recall), np.nan)

    def _mean(a):
        a = np.asarray(a, dtype=np.float64)
        a = a[np.isfinite(a)]
        return float(a.mean()) if a.size else None

    return {"iou": iou, "precision": precision, "recall": recall, "f1": f1,
            "miou": _mean(iou), "oa": float(tp.sum() / cm.sum())}


def _seg_scalar(stats, key):
    src = SEG_METRIC_SOURCE.get(key)
    val = stats.get(src) if src else None
    if val is None:
        return None
    if isinstance(val, np.ndarray):
        arr = np.asarray(val, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        return float(arr.mean()) if arr.size else None
    return float(val)


def seg_metrics_from_cm(cm, keys=None):
    """混淆矩阵 -> {指标 key: {value, title, percent}}（值可能为 None）。"""
    stats = _cm_stats(cm)
    keys = list(keys) if keys else list(SEG_METRIC_META)
    out = {}
    for k in keys:
        meta = SEG_METRIC_META.get(k)
        if not meta:
            continue
        out[k] = {"value": _seg_scalar(stats, k), "title": meta[0], "percent": meta[1]}
    return out


def seg_per_class(cm, class_names=None):
    """每个类别的 IoU / precision / recall / F1 / 像素数（结果页表格用）。"""
    stats = _cm_stats(cm)
    cm = np.asarray(cm, dtype=np.float64)
    n = cm.shape[0] if cm.ndim == 2 else 0
    names = list(class_names or [])
    names = [str(names[i]) if i < len(names) else str(i) for i in range(n)]
    out = []
    for i in range(n):
        def _v(v):
            if v is None:
                return None
            x = float(v[i]) if np.ndim(v) > 0 else float(v)
            return None if not np.isfinite(x) else round(x, 6)
        out.append({
            "name": names[i],
            "iou": _v(stats["iou"]),
            "precision": _v(stats["precision"]),
            "recall": _v(stats["recall"]),
            "f1": _v(stats["f1"]),
            "support": int(cm[i].sum()),
        })
    return out


def seg_iou_of(gt, pred, num_classes):
    """单张分割图的 mIoU（马赛克可视化旁边显示用）。"""
    gt = np.asarray(gt).reshape(-1).astype(np.int64)
    pred = np.asarray(pred).reshape(-1).astype(np.int64)
    c = max(2, int(num_classes or 2))
    ok = (gt >= 0) & (gt < c) & (pred >= 0) & (pred < c)
    if not ok.any():
        return 0.0
    cm = np.bincount(gt[ok] * c + pred[ok], minlength=c * c).reshape(c, c)
    stats = _cm_stats(cm)
    return float(stats["miou"]) if stats["miou"] is not None else 0.0


def seg_metric_fn(key):
    """注册到 registry.METRICS 的分割指标函数：输入混淆矩阵。"""

    def fn(cm, _y_pred=None):
        info = seg_metrics_from_cm(cm, [key]).get(key) or {}
        val = info.get("value")
        return 0.0 if val is None else float(val)

    return fn


def register_all():
    """模块加载时注册全部指标。"""
    register_metric = registry.register_metric
    # 分类
    register_metric("acc", "classify", "准确率 Accuracy", _acc,
                    "预测正确的样本占比，最直观的分类指标。", percent=True)
    register_metric("precision", "classify", "精确率 Precision（宏平均）", _precision_macro,
                    "各类别 precision 的平均，衡量“报出来的有多少是对的”。", percent=True)
    register_metric("recall", "classify", "召回率 Recall（宏平均）", _recall_macro,
                    "各类别 recall 的平均，衡量“该找到的找到了多少”。", percent=True)
    register_metric("f1", "classify", "F1 分数（宏平均）", _f1_macro,
                    "precision 与 recall 的调和平均，类别不均衡时更客观。", percent=True)
    # 回归
    register_metric("mse", "regress", "均方误差 MSE", _mse,
                    "预测值-真实值平方的平均，单位是目标值单位的平方。")
    register_metric("rmse", "regress", "均方根误差 RMSE", _rmse,
                    "MSE 开根号，单位与目标值相同，直观表示“平均差多少”。")
    register_metric("mae", "regress", "平均绝对误差 MAE", _mae,
                    "预测值-真实值绝对值的平均，单位与目标值相同，抗离群值。")
    register_metric("r2", "regress", "决定系数 R²", _r2,
                    "1 表示完美预测，0 表示和“取平均值”一样差，越接近 1 越好。")
    # 语义分割（指标函数接收像素混淆矩阵）
    seg_meta = {
        "miou": ("mIoU（平均交并比）",
                 "每个类别 IoU（交集/并集）的平均，语义分割最常用的主指标，越高越好。"),
        "oa": ("OA（像素准确率）",
               "所有像素中预测正确的比例，直观但类别不均衡时偏乐观。"),
        "precision_seg": ("Precision（逐像素）",
                          "预测为某类的像素中真正属于该类的比例，各类别平均。"),
        "recall_seg": ("Recall（逐像素）",
                       "真实属于某类的像素中被预测出来的比例，各类别平均。"),
        "f1_seg": ("F1（逐像素）",
                   "分割版 F1，precision 与 recall 的调和平均，类别不均衡时更客观。"),
    }
    for _key, (_title, _desc) in seg_meta.items():
        register_metric(_key, "segment", _title, seg_metric_fn(_key), _desc, percent=True)

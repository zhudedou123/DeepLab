# -*- coding: utf-8 -*-
r"""自定义回归指标：MAPE（平均绝对百分比误差）。

公式：MAPE = mean( |y_true - y_pred| / |y_true| )
平台约定：指标函数签名为 fn(y_true, y_pred) -> float，
          回归任务传进来的已经是「真实单位」的一维 numpy 数组。
返回 0.12 表示平均误差 12% 左右（percent=True 时页面显示成百分比）。
"""
import numpy as np


def mape(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if y_true.size == 0:
        return 0.0
    # 真实值为 0 的样本没法算百分比，先剔掉
    mask = np.abs(y_true) > 1e-8
    if not mask.any():
        return 0.0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])))


METRICS = [{
    "key": "mape",
    "task": "regress",
    "title": "平均绝对百分比误差 MAPE",
    "fn": mape,
    "desc": "自己实现：误差占真实值的百分比平均，越小越好（0.1 = 10%）。",
    "percent": True,
}]

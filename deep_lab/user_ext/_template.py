# -*- coding: utf-8 -*-
r"""扩展模板：复制这个文件、去掉开头的下划线再改内容，平台就会自动注册。

文件里可以声明三类列表（没有的就不写）：

    LOSSES = [{
        "key": "my_huber",              # 唯一英文标识，网页提交配置时用它
        "task": "regress",              # classify / regress / segment
        "title": "我的 Huber 损失",      # 网页下拉框里显示的名字
        "factory": lambda: MyHuber(),   # 无参函数，返回一个 nn.Module 实例
        "desc": "一句话介绍",            # 可选
    }]

    OPTIMIZERS = [{
        "key": "my_sgd",
        "title": "我的 SGD",
        "cls": MySGD,                   # torch.optim.Optimizer 子类（或现成的优化器类）
        "desc": "一句话介绍",            # 可选
    }]

    METRICS = [{
        "key": "my_mape",
        "task": "regress",
        "title": "我的 MAPE",
        "fn": my_mape,                  # (y_true, y_pred) -> float
        "desc": "一句话介绍",            # 可选
        "percent": True,                # 可选：True 表示按百分比显示
    }]

约定见 deep_lab/core/user_ext.py 顶部说明。本模板以下划线 _ 开头，不会被打包注册；
复制成 my_ext.py 后把下面的列表填上即可。
"""
# import torch
# import torch.nn as nn

LOSSES = []
OPTIMIZERS = []
METRICS = []

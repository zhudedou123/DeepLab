# -*- coding: utf-8 -*-
r"""个人自定义模型接口：把「模型结构」完全交给你自己的 Python 代码。

用法（3 步）：
  1. 在 deep_lab/user_models/ 目录下新建一个 .py 文件（例如 my_net.py）；
  2. 文件里写三样东西：
         TITLE = "我的网络"                        # 必填：网页上显示的名字
         DESC  = "一句话介绍这个模型"               # 可选：网页上的说明
         def build(input_shape, num_classes, task):
             ...
             return 一个 torch.nn.Module          # 必填：模型对象
  3. 重启 Flask（或刷新 /api/meta 后的页面），网页「训练实验」的
     「自定义代码模型（个人实验）」区域就会出现它。

平台只负责：实例化模型、训练循环（forward → loss → backward → step）、
评估与画图。网络结构、层数、模块怎么堆，全部由你的 build() 决定，
与网页上「逐层搭建 / 学习层次模板」互不影响。

约定细节：
  - input_shape：tuple，图像是 (C,H,W)，向量是 (D,)；
  - num_classes：分类任务的类别数 / 分割任务的类别数；回归任务输出 1 维即可；
  - task："classify"（分类）、"regress"（回归）或 "segment"（语义分割）；
  - build() 必须返回 torch.nn.Module（nn.Sequential 也可以）；
  - 语义分割任务（task == "segment"）要求模型输出 (B, num_classes, H, W) 的
    logits（不要加 softmax），例如 U-Net；参考 user_models/example_seg.py；
  - 可选声明 TASKS = ["classify", "regress"]（或 ["segment"]）告诉网页这个模型
    支持哪些任务；不声明则视为全部任务都支持（填错会在训练时报清晰错误）；
  - 可选声明 IMAGE_ONLY = True：表示只能处理图像数据集（如卷积网络），在表格
    数据下网页会把这个模型隐藏起来，避免选了之后训练报错；
  - 可选声明训练超参数，训练时就用这里写的值（网页上不再显示超参数表单，
    只保留评估指标）。可声明的常量：
        OPTIMIZER    = "adam"     # 优化器：adam / sgd / adamw / rmsprop
        LOSS         = "mse"      # 损失函数：mse / cross_entropy / ce_seg ...
        LR           = 0.01       # 学习率
        WEIGHT_DECAY = 0.0        # 权重衰减（正则项）
        EPOCHS       = 30         # 训练轮数
        BATCH_SIZE   = 16         # 批大小
        TRAIN_LIMIT  = 0          # 训练样本上限，0 = 全部
    没声明的项使用平台默认值；
  - 文件名以 _ 开头的会被跳过（可用作公共工具模块）。
"""
from __future__ import annotations

import importlib.util
import traceback
from pathlib import Path

# 模型文件目录：deep_lab/user_models/
USER_MODELS_DIR = Path(__file__).resolve().parent.parent / "user_models"

# key -> {"key","title","desc","file","builder","train"}
USER_MODELS: dict[str, dict] = {}

# 模型文件里可选声明的训练超参数常量 -> TrainConfig 字段名
_TRAIN_CONSTANTS = {
    "OPTIMIZER": ("optimizer", str),
    "LOSS": ("loss", str),
    "LR": ("lr", float),
    "WEIGHT_DECAY": ("weight_decay", float),
    "EPOCHS": ("epochs", int),
    "BATCH_SIZE": ("batch_size", int),
    "TRAIN_LIMIT": ("train_limit", int),
}


def _read_train_config(mod) -> dict:
    """读取模型文件里可选声明的训练超参数字典（没声明就是空 dict）。"""
    out: dict = {}
    for const_name, (field, caster) in _TRAIN_CONSTANTS.items():
        raw = getattr(mod, const_name, None)
        if raw is None:
            continue
        try:
            val = caster(raw)
        except (TypeError, ValueError):
            print(f"[user_models] 忽略无效的训练常量 {const_name}={raw!r}（类型不对）")
            continue
        out[field] = val
    return out


def _load_module(path: Path):
    """按文件路径加载一个 Python 模块（不污染 sys.modules）。"""
    spec = importlib.util.spec_from_file_location("deeplab_user_model_" + path.stem, path)
    if spec is None or spec.loader is None:
        raise ImportError("无法加载文件（spec 为空）")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def register_all() -> list[str]:
    """扫描 user_models/ 下所有 *.py 并注册；返回错误信息列表（坏文件不影响其它模型）。"""
    USER_MODELS.clear()
    errors: list[str] = []
    if not USER_MODELS_DIR.is_dir():
        return errors
    for path in sorted(USER_MODELS_DIR.glob("*.py")):
        if path.name.startswith("_") or path.name == "__init__.py":
            continue
        try:
            mod = _load_module(path)
            build = getattr(mod, "build", None)
            if not callable(build):
                errors.append(f"{path.name}: 缺少 build(input_shape, num_classes, task) 函数")
                continue
            key = path.stem
            title = str(getattr(mod, "TITLE", "") or key)
            desc = str(getattr(mod, "DESC", "") or "个人实验模型（结构由后台代码决定）")
            raw_tasks = getattr(mod, "TASKS", None)
            if raw_tasks is None:
                tasks = None          # 未声明 = 全部任务（运行时校验输出形状兜底）
            elif isinstance(raw_tasks, str):
                tasks = [raw_tasks]
            else:
                tasks = [str(t) for t in raw_tasks]
            train_cfg = _read_train_config(mod)
            image_only = bool(getattr(mod, "IMAGE_ONLY", False))
            USER_MODELS[key] = {
                "key": key,
                "title": title,
                "desc": desc,
                "tasks": tasks,
                "image_only": image_only,
                "file": str(path),
                "builder": build,
                "train": train_cfg,
            }
            print(f"[user_models] 已注册自定义模型：{title}（{path.name}）")
        except Exception as exc:  # 单个文件写错不拖垮整个平台
            errors.append(f"{path.name}: {type(exc).__name__}: {exc}")
            traceback.print_exc()
    return errors


def specs() -> list[dict]:
    """给前端 /api/meta 用的模型清单（去掉不可序列化的 builder）。"""
    return [{k: v for k, v in m.items() if k != "builder"} for m in USER_MODELS.values()]


def get(key: str) -> dict:
    """按 key 取模型条目，取不到时给出可读的中文错误。"""
    entry = USER_MODELS.get(key)
    if entry is None:
        names = "、".join(USER_MODELS) or "（空）"
        raise KeyError(
            f"未找到自定义模型：{key!r}。"
            f"请检查 deep_lab/user_models/ 下的 .py 文件，当前已注册：{names}"
        )
    return entry

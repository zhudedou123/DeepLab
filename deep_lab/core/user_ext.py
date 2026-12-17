# -*- coding: utf-8 -*-
r"""个人扩展接口：损失函数 / 优化器 / 评估指标（不改框架代码，放文件即可注册）。

用法（3 步）：
  1. 在 deep_lab/user_ext/ 目录下新建一个 .py 文件（例如 my_loss.py）；
  2. 文件里声明下面三类列表中的一个或多个（没有的就不写）：
         LOSSES     = [{...}]   # 损失函数
         OPTIMIZERS = [{...}]   # 优化器
         METRICS    = [{...}]   # 评估指标
  3. 重启 Flask（python deep_lab/app.py）。平台启动时扫描这个目录，
     注册成功后网页的下拉框 / 指标复选框里自动出现，不需要改前端。

各项字段：
  LOSSES      每项：key（唯一英文标识）、task（classify/regress/segment）、
              title（网页显示名）、factory（无参函数，返回 nn.Module 实例）、
              desc（可选说明）
  OPTIMIZERS  每项：key、title、cls（优化器类，可以是 torch.optim.Adam，
              也可以是你自己写的 torch.optim.Optimizer 子类）、desc
  METRICS     每项：key、task、title、fn（函数 (y_true, y_pred) -> float）、
              desc、percent（可选，True 表示按百分比显示）

平台怎么调用你的代码（约定）：
  - 损失函数：分类 criterion(logits(B,C), target(B,))
              回归 criterion(pred(B,1), target(B,1))
              返回 batch 平均后的标量 loss；自己在内部 .mean()，不要自己 backward。
  - 优化器：训练器会调用 cls(model.parameters(), lr=..., weight_decay=...)；
            如果是 torch.optim.Optimizer 子类，按 PyTorch 规范实现 step() 即可。
  - 指标：分类传 argmax 后的类别索引；回归传真实单位的一维数组。
  - 文件名以 _ 开头的会被跳过（可当模板 / 公共模块）。
"""
from __future__ import annotations

import importlib.util
import traceback
from pathlib import Path

from . import registry

# 扩展文件目录：deep_lab/user_ext/
USER_EXT_DIR = Path(__file__).resolve().parent.parent / "user_ext"

# 每类扩展允许出现的字段（多余字段会忽略并提示）
_ALLOWED = {
    "LOSSES": ("key", "task", "title", "factory", "desc"),
    "OPTIMIZERS": ("key", "title", "cls", "desc"),
    "METRICS": ("key", "task", "title", "fn", "desc", "percent"),
}
_REQUIRED = {
    "LOSSES": ("key", "task", "title", "factory"),
    "OPTIMIZERS": ("key", "title", "cls"),
    "METRICS": ("key", "task", "title", "fn"),
}


def _load_module(path: Path):
    """按文件路径加载一个 Python 模块（不污染 sys.modules）。"""
    spec = importlib.util.spec_from_file_location("deeplab_user_ext_" + path.stem, path)
    if spec is None or spec.loader is None:
        raise ImportError("无法加载文件（spec 为空）")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _register_items(mod, path: Path, errors: list[str]) -> int:
    count = 0
    for kind, need in _REQUIRED.items():
        items = getattr(mod, kind, None) or []
        if not isinstance(items, (list, tuple)):
            errors.append(f"{path.name}: {kind} 必须是列表")
            continue
        for index, raw in enumerate(items):
            label = f"{kind}[{index}]"
            try:
                if not isinstance(raw, dict):
                    raise TypeError("每一项必须是 dict")
                missing = [f for f in need if f not in raw]
                if missing:
                    raise KeyError("缺少字段：" + "、".join(missing))
                item = {k: raw[k] for k in _ALLOWED[kind] if k in raw}
                extra = [k for k in raw if k not in _ALLOWED[kind]]
                if extra:
                    print(f"[user_ext] {path.name} / {label} 忽略未知字段：{extra}")
                key = str(item["key"]).strip()
                if not key:
                    raise ValueError("key 不能为空")
                pool = {"LOSSES": registry.LOSSES, "OPTIMIZERS": registry.OPTIMIZERS,
                        "METRICS": registry.METRICS}[kind]
                if key in pool:
                    raise ValueError(f"key {key!r} 已存在（内置或其它扩展文件占用），换个名字")
                item["key"] = key
                if kind == "LOSSES":
                    registry.register_loss(**item)
                    print(f"[user_ext] 已注册损失函数：{item['title']}（{key}，{path.name}）")
                elif kind == "OPTIMIZERS":
                    registry.register_optimizer(**item)
                    print(f"[user_ext] 已注册优化器：{item['title']}（{key}，{path.name}）")
                else:
                    registry.register_metric(**item)
                    print(f"[user_ext] 已注册评估指标：{item['title']}（{key}，{path.name}）")
                count += 1
            except Exception as exc:  # 单项写错不影响其它扩展
                errors.append(f"{path.name} / {label}: {type(exc).__name__}: {exc}")
    return count


def register_all() -> list[str]:
    """扫描 user_ext/ 下所有 *.py 并注册；返回错误信息列表（坏文件不影响平台启动）。"""
    errors: list[str] = []
    if not USER_EXT_DIR.is_dir():
        return errors
    total = 0
    for path in sorted(USER_EXT_DIR.glob("*.py")):
        if path.name.startswith("_") or path.name == "__init__.py":
            continue
        try:
            mod = _load_module(path)
            total += _register_items(mod, path, errors)
        except Exception as exc:  # 语法 / 导入错误只影响当前文件
            errors.append(f"{path.name}: {type(exc).__name__}: {exc}")
            traceback.print_exc()
    if total:
        print(f"[user_ext] 共注册 {total} 项个人扩展（损失 / 优化器 / 指标）")
    return errors

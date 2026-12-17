# -*- coding: utf-8 -*-
"""通用训练器：一份代码同时训练分类模型和回归模型。

设计要点：
- 训练流程与「数据集 / 模型 / 指标 / 损失 / 优化器」全部解耦，
  任何一项都通过注册表按 key 取得，因此平台是可扩展的。
- 训练过程中通过 progress_cb 回报进度，Web 端轮询显示。
- 返回的 result 字典就是前端「实验结果」页面的全部数据来源。
"""
from __future__ import annotations

import io
import random
import time
from dataclasses import dataclass, field, asdict

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .. import config
from . import datasets as ds_mod
from . import metrics as metrics_mod
from . import models as models_mod
from . import registry
from . import user_models as um_mod


class JobCancelled(Exception):
    """用户取消任务时抛出。"""


# ---- 语义分割损失 ------------------------------------------------------------
class DiceLoss(nn.Module):
    """Dice 损失：直接优化预测区域与真实区域的重合度，对小目标更敏感。"""

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = float(smooth)

    def forward(self, logits, target):
        num_classes = int(logits.shape[1])
        probs = torch.softmax(logits, dim=1)
        target = target.long().clamp(0, num_classes - 1)
        onehot = torch.zeros_like(probs)
        onehot.scatter_(1, target.unsqueeze(1), 1.0)
        dims = (0, 2, 3)
        inter = (probs * onehot).sum(dims)
        union = probs.sum(dims) + onehot.sum(dims)
        dice = (2.0 * inter + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


class CEDiceLoss(nn.Module):
    """交叉熵 + Dice 组合损失（分割任务常用的稳妥选择）。"""

    def __init__(self, ce_weight: float = 1.0, dice_weight: float = 1.0):
        super().__init__()
        self.ce = nn.CrossEntropyLoss()
        self.dice = DiceLoss()
        self.ce_weight = float(ce_weight)
        self.dice_weight = float(dice_weight)

    def forward(self, logits, target):
        target = target.long()
        return (self.ce_weight * self.ce(logits, target)
                + self.dice_weight * self.dice(logits, target))


# ============================================================================
# 损失函数 & 优化器（注册到注册表，前端自动列出）
# ============================================================================
def register_all():
    register_loss = registry.register_loss
    register_loss("cross_entropy", "classify", "交叉熵 CrossEntropy",
                  lambda: nn.CrossEntropyLoss(),
                  "分类任务标准损失，输出各类别概率分布与真实类别之间的差距。")
    register_loss("mse", "regress", "均方误差 MSE",
                  lambda: nn.MSELoss(),
                  "回归任务最常用，误差平方平均，对大误差惩罚重。")
    register_loss("l1", "regress", "平均绝对误差 L1",
                  lambda: nn.L1Loss(),
                  "回归损失，对离群值更稳健。")
    register_loss("smooth_l1", "regress", "平滑 L1（Huber）",
                  lambda: nn.SmoothL1Loss(),
                  "小误差时像 MSE、大误差时像 L1，兼顾稳定与抗离群。")

    # 语义分割损失
    register_loss("ce_seg", "segment", "交叉熵（逐像素）",
                  lambda: nn.CrossEntropyLoss(),
                  "把每个像素当成一个分类样本来算交叉熵，分割任务的标准损失。")
    register_loss("dice", "segment", "Dice 损失",
                  DiceLoss,
                  "直接优化预测区域与真实区域的重合度（1 - Dice），小目标更敏感。")
    register_loss("ce_dice", "segment", "交叉熵 + Dice",
                  CEDiceLoss,
                  "交叉熵与 Dice 加权组合，兼顾像素级正确率和区域重合度。")

    register_optimizer = registry.register_optimizer
    register_optimizer("adam", "Adam", torch.optim.Adam,
                       "自适应学习率，默认首选，收敛快、对超参不敏感。")
    register_optimizer("adamw", "AdamW", torch.optim.AdamW,
                       "Adam + 权重衰减解耦，正则更合理，大模型常用。")
    register_optimizer("sgd", "SGD（含动量）", torch.optim.SGD,
                       "随机梯度下降，经典算法，配合动量后也常用。")
    register_optimizer("rmsprop", "RMSProp", torch.optim.RMSprop,
                       "按梯度平方的滑动平均调整步长，RNN 时代的经典优化器。")


# ============================================================================
# 训练配置
# ============================================================================
@dataclass
class TrainConfig:
    dataset: str
    model_type: str = "mlp"
    model_spec: dict = field(default_factory=dict)
    loss: str = "auto"                 # auto → 按任务自动选择
    optimizer: str = "adam"
    lr: float = 1e-3
    weight_decay: float = 0.0
    epochs: int = 5
    batch_size: int = 64
    metrics: list = field(default_factory=list)   # 空 = 默认指标
    train_limit: int = 0              # 训练样本上限，0 = 全部
    seed: int = 42

    @classmethod
    def from_dict(cls, raw: dict) -> "TrainConfig":
        d = dict(raw or {})
        cfg = cls(
            dataset=str(d.get("dataset", "")),
            model_type=str(d.get("model_type", "mlp")),
            model_spec=d.get("model_spec") or {},
            loss=str(d.get("loss") or "auto"),
            optimizer=str(d.get("optimizer") or "adam"),
            lr=float(d.get("lr", 1e-3)),
            weight_decay=float(d.get("weight_decay", 0.0)),
            epochs=int(d.get("epochs", 5)),
            batch_size=int(d.get("batch_size", 64)),
            metrics=list(d.get("metrics") or []),
            train_limit=int(d.get("train_limit", 0)),
            seed=int(d.get("seed", config.SEED)),
        )
        # 合法范围保护，防止前端误传导致训练崩溃
        cfg.epochs = max(1, min(cfg.epochs, 200))
        cfg.batch_size = max(1, min(cfg.batch_size, 2048))
        cfg.lr = max(1e-6, min(cfg.lr, 10.0))
        cfg.weight_decay = max(0.0, min(cfg.weight_decay, 1.0))
        cfg.train_limit = max(0, cfg.train_limit)
        if not cfg.dataset or cfg.dataset not in registry.DATASETS:
            raise ValueError("请先选择一个有效的数据集")
        return cfg


def _apply_user_model_train(cfg: TrainConfig, task: str) -> None:
    """自定义代码模型：训练超参数字段与损失函数优先采用模型文件里声明的常量。

    模型文件里没声明的字段保持网页/默认值；损失函数如果声明的和当前任务不匹配，
    忽略声明、交回「按任务自动选择」，避免在回归数据集上用交叉熵这种错误配置。
    """
    if cfg.model_type != "custom":
        return
    key = str((cfg.model_spec or {}).get("user_key") or "")
    if not key:
        return
    try:
        entry = um_mod.get(key)
    except KeyError:
        return  # build_model 会给出更完整的中文报错
    train = entry.get("train") or {}
    if not train:
        return
    for field_name in ("optimizer", "lr", "weight_decay", "epochs", "batch_size", "train_limit"):
        if field_name in train:
            setattr(cfg, field_name, train[field_name])
    loss_key = train.get("loss")
    if loss_key:
        try:
            loss_entry = registry.get_loss(str(loss_key))
        except KeyError:
            print(f"[trainer] 自定义模型 {key} 声明的损失函数 {loss_key!r} 未注册，改用自动选择")
        else:
            if loss_entry["task"] != task:
                print(f"[trainer] 自定义模型 {key} 声明的损失函数 {loss_key!r} 属于 "
                      f"{loss_entry['task']} 任务，与当前 {task} 任务不匹配，改用自动选择")
            else:
                cfg.loss = str(loss_key)
    # 再按合法范围钳一次，防止模型文件里写了个离谱的值把训练跑崩
    cfg.epochs = max(1, min(int(cfg.epochs), 200))
    cfg.batch_size = max(1, min(int(cfg.batch_size), 2048))
    cfg.lr = max(1e-6, min(float(cfg.lr), 10.0))
    cfg.weight_decay = max(0.0, min(float(cfg.weight_decay), 1.0))
    cfg.train_limit = max(0, int(cfg.train_limit))
    print(f"[trainer] 自定义模型 {key} 的代码内训练配置：{train}")


def pick_device() -> torch.device:
    if config.DEVICE != "auto":
        return torch.device(config.DEVICE)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _default_metrics(task: str) -> list[str]:
    if task == "classify":
        return ["acc"]
    if task == "segment":
        return ["miou", "oa", "f1_seg"]
    return ["mse", "rmse", "mae", "r2"]


# ============================================================================
# 训练器
# ============================================================================
class Trainer:
    def __init__(self, cfg: TrainConfig, progress_cb=None, stop_check=None):
        self.cfg = cfg
        self.progress_cb = progress_cb or (lambda info: None)
        self.stop_check = stop_check or (lambda: False)
        self.history: list[dict] = []
        self.t0 = time.perf_counter()

    # ---- 进度回报 ----------------------------------------------------------
    def _progress(self, stage: str, progress: float, message: str = "", **extra):
        info = {"stage": stage, "progress": int(max(0, min(100, progress))),
                "message": message}
        info.update(extra)
        try:
            self.progress_cb(info)
        except Exception:
            pass
        if self.stop_check():
            raise JobCancelled()

    # ---- 主流程 ------------------------------------------------------------
    def run(self) -> dict:
        cfg = self.cfg
        self._progress("准备数据", 2, f"加载数据集：{cfg.dataset}")
        bundle = ds_mod.get_dataset_bundle(cfg.dataset)
        task = bundle.task
        # 自定义代码模型：超参数与损失函数以模型文件里声明的常量为准
        _apply_user_model_train(cfg, task)
        device = pick_device()

        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)

        # 语义分割：数据是「原图 + 掩码」文件对，走专门的懒加载训练分支
        if task == "segment":
            return self._run_segment(bundle, device)

        X_train, y_train = bundle.X_train, bundle.y_train
        if cfg.train_limit and X_train.shape[0] > cfg.train_limit:
            X_train = X_train[: cfg.train_limit]
            y_train = y_train[: cfg.train_limit]
        train_ds = TensorDataset(X_train, y_train)
        test_ds = TensorDataset(bundle.X_test, bundle.y_test)
        train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                                  drop_last=len(train_ds) > cfg.batch_size)
        test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False)

        self._progress("构建模型", 5, "按学习层次逐层搭建模型")
        model, model_info = models_mod.build_model(
            task, cfg.model_type, cfg.model_spec, bundle.input_shape, bundle.num_classes)
        model = model.to(device)

        loss_key = cfg.loss
        if not loss_key or loss_key == "auto":
            loss_key = "cross_entropy" if task == "classify" else "mse"
        loss_entry = registry.get_loss(loss_key)
        criterion = loss_entry["factory"]()
        opt_entry = registry.get_optimizer(cfg.optimizer)
        opt_cls = opt_entry["cls"]
        try:
            optimizer = opt_cls(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        except TypeError:
            optimizer = opt_cls(model.parameters(), lr=cfg.lr)

        metric_keys = cfg.metrics or _default_metrics(task)
        metric_keys = [k for k in metric_keys if k in registry.METRICS]
        if not metric_keys:
            metric_keys = _default_metrics(task)

        total_steps = cfg.epochs * max(1, len(train_loader))
        step = 0
        for epoch in range(1, cfg.epochs + 1):
            model.train()
            epoch_loss, n_batch = 0.0, 0
            for xb, yb in train_loader:
                if self.stop_check():
                    raise JobCancelled()
                xb = xb.to(device)
                yb = yb.to(device)
                optimizer.zero_grad()
                out = model(xb)
                if task == "classify":
                    loss = criterion(out, yb.long())
                else:
                    loss = criterion(out, yb.float().view(-1, 1))
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.item())
                n_batch += 1
                step += 1
                if step % 10 == 0:
                    self._progress("训练中", 5 + 85.0 * step / total_steps,
                                   f"第 {epoch}/{cfg.epochs} 轮",
                                   epoch=epoch, epochs=cfg.epochs,
                                   train_loss=round(epoch_loss / max(n_batch, 1), 6),
                                   history=self.history)

            # 每个 epoch 在测试集上评估
            y_true, y_pred, test_loss = self._evaluate(
                model, test_loader, task, device, bundle, criterion)
            ep_metrics = self._compute_metrics(metric_keys, y_true, y_pred, task)
            self.history.append({
                "epoch": epoch,
                "train_loss": round(epoch_loss / max(n_batch, 1), 6),
                "test_loss": round(test_loss, 6),
                "metrics": ep_metrics,
            })
            self._progress("训练中", 5 + 85.0 * step / total_steps,
                           f"第 {epoch}/{cfg.epochs} 轮完成",
                           epoch=epoch, epochs=cfg.epochs, history=self.history)

        # ---- 最终评估 ------------------------------------------------------
        self._progress("评估", 92, "在测试集上计算最终指标")
        y_true, y_pred, _ = self._evaluate(model, test_loader, task, device, bundle, criterion)
        final_metrics = self._compute_metrics(metric_keys, y_true, y_pred, task)

        result = {
            "dataset": bundle.summary(),
            "model": model_info,
            "config": {**asdict(cfg), "loss": loss_key},
            "device": str(device),
            "history": self.history,
            "metrics": final_metrics,
            "primary_metric": metric_keys[0],
            "train_size": int(X_train.shape[0]),
            "test_size": int(bundle.X_test.shape[0]),
            "duration_sec": round(time.perf_counter() - self.t0, 2),
            "task": task,
        }
        result.update(self._collect_extras(task, bundle, y_true, y_pred, device))
        self._progress("完成", 100, "训练完成")
        return result

    # ---- 语义分割训练（懒加载数据 + 像素混淆矩阵评估） ------------------------
    def _run_segment(self, bundle, device) -> dict:
        from . import seg_datasets

        cfg = self.cfg
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        random.seed(cfg.seed)

        # 训练 / 测试样本：分割数据量大，只存路径，按需读盘
        train_pairs = list(bundle.train_pairs)
        if cfg.train_limit and len(train_pairs) > cfg.train_limit:
            rng = np.random.RandomState(cfg.seed)
            idx = sorted(int(i) for i in rng.permutation(len(train_pairs))[: cfg.train_limit])
            train_pairs = [train_pairs[i] for i in idx]
        test_pairs = list(bundle.test_pairs)
        eval_cap = int(getattr(config, "SEG_MAX_EVAL", 2000) or 0)
        if eval_cap and len(test_pairs) > eval_cap:
            stride = max(1, len(test_pairs) // eval_cap)
            test_pairs = test_pairs[::stride][:eval_cap]

        img_size = tuple(bundle.img_size)
        num_classes = max(2, int(bundle.num_classes or 2))
        max_batch = int(getattr(config, "SEG_MAX_BATCH", 24) or 24)
        batch = max(1, min(int(cfg.batch_size), max_batch))
        workers = int(getattr(config, "SEG_NUM_WORKERS", 2) or 0)
        if len(train_pairs) < 32:
            workers = 0
        pin = device.type == "cuda"

        train_ds = seg_datasets.SegPairDataset(train_pairs, img_size, num_classes, train=True)
        test_ds = seg_datasets.SegPairDataset(test_pairs, img_size, num_classes, train=False)
        train_loader = DataLoader(train_ds, batch_size=batch, shuffle=True,
                                  num_workers=workers, pin_memory=pin)
        test_loader = DataLoader(test_ds, batch_size=batch, shuffle=False,
                                 num_workers=workers, pin_memory=pin)

        self._progress("构建模型", 5, "搭建 U-Net 编码-解码网络")
        model, model_info = models_mod.build_model(
            "segment", cfg.model_type, cfg.model_spec, bundle.input_shape, num_classes)
        model = model.to(device)

        loss_key = cfg.loss
        if not loss_key or loss_key == "auto":
            loss_key = "ce_seg"
        try:
            criterion = registry.get_loss(loss_key)["factory"]()
        except TypeError:
            criterion = registry.get_loss(loss_key)["factory"](num_classes)
        opt_cls = registry.get_optimizer(cfg.optimizer)["cls"]
        try:
            optimizer = opt_cls(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        except TypeError:
            optimizer = opt_cls(model.parameters(), lr=cfg.lr)

        metric_keys = cfg.metrics or _default_metrics("segment")
        metric_keys = [k for k in metric_keys
                       if k in registry.METRICS and registry.METRICS[k].get("task") == "segment"]
        if not metric_keys:
            metric_keys = _default_metrics("segment")

        total_batches = max(1, len(train_loader)) * cfg.epochs
        step = 0
        for epoch in range(1, cfg.epochs + 1):
            model.train()
            epoch_loss, n_batch = 0.0, 0
            for xb, yb in train_loader:
                if self.stop_check():
                    raise JobCancelled()
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                optimizer.zero_grad()
                out = model(xb)
                loss = criterion(out, yb.long())
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.item())
                n_batch += 1
                step += 1
                if step % 5 == 0:
                    self._progress(
                        "训练中", 5 + 85.0 * step / total_batches,
                        f"第 {epoch}/{cfg.epochs} 轮（batch {n_batch}/{len(train_loader)}）",
                        epoch=epoch, epochs=cfg.epochs,
                        train_loss=round(epoch_loss / max(n_batch, 1), 6),
                        history=self.history)
            cm, test_loss = self._eval_segment(model, test_loader, device, num_classes, criterion)
            ep_metrics = self._seg_metrics(metric_keys, cm)
            self.history.append({
                "epoch": epoch,
                "train_loss": round(epoch_loss / max(n_batch, 1), 6),
                "test_loss": round(test_loss, 6),
                "metrics": ep_metrics,
            })
            self._progress("训练中", 5 + 85.0 * step / total_batches,
                           f"第 {epoch}/{cfg.epochs} 轮完成",
                           epoch=epoch, epochs=cfg.epochs, history=self.history)

        self._progress("评估", 92, "在测试集上计算 mIoU / OA")
        cm, _ = self._eval_segment(model, test_loader, device, num_classes, criterion)
        final_metrics = self._seg_metrics(metric_keys, cm)

        result = {
            "dataset": bundle.summary(),
            "model": model_info,
            "config": {**asdict(cfg), "loss": loss_key, "batch_size": batch},
            "device": str(device),
            "history": self.history,
            "metrics": final_metrics,
            "primary_metric": metric_keys[0],
            "train_size": len(train_pairs),
            "test_size": len(test_pairs),
            "duration_sec": round(time.perf_counter() - self.t0, 2),
            "task": "segment",
        }
        result.update(self._collect_seg_extras(model, test_loader, device, bundle, cm))
        self._progress("完成", 100, "训练完成")
        return result

    def _eval_segment(self, model, loader, device, num_classes, criterion):
        """在测试集上累加像素混淆矩阵，返回 (cm, 平均损失)。"""
        model.eval()
        cm = np.zeros((num_classes, num_classes), dtype=np.int64)
        losses, n_batch = 0.0, 0
        with torch.no_grad():
            for xb, yb in loader:
                xb = xb.to(device)
                yb = yb.to(device)
                out = model(xb)
                loss = criterion(out, yb.long())
                losses += float(loss.item())
                n_batch += 1
                pred = out.argmax(dim=1)
                t = yb.reshape(-1).detach().cpu().numpy().astype(np.int64)
                p = pred.reshape(-1).detach().cpu().numpy().astype(np.int64)
                ok = (t >= 0) & (t < num_classes) & (p >= 0) & (p < num_classes)
                if ok.any():
                    idx = t[ok] * num_classes + p[ok]
                    cm += np.bincount(idx, minlength=num_classes * num_classes
                                      ).reshape(num_classes, num_classes)
        return cm, losses / max(n_batch, 1)

    def _seg_metrics(self, keys, cm):
        stats = metrics_mod.seg_metrics_from_cm(cm, keys)
        out = {}
        for k in keys:
            info = stats.get(k) or {}
            val = info.get("value")
            out[k] = {"value": None if val is None else round(float(val), 6),
                      "title": info.get("title", k)}
        return out

    def _collect_seg_extras(self, model, loader, device, bundle, cm):
        from . import seg_datasets

        num_classes = max(2, int(bundle.num_classes or 2))
        extras = {
            "confusion": cm.tolist(),
            "class_names": list(bundle.class_names),
            "per_class": metrics_mod.seg_per_class(cm, bundle.class_names),
            "image_size": list(bundle.img_size),
            "test_images": len(bundle.test_pairs),
        }
        samples = []
        n_want = int(getattr(config, "SEG_EVAL_SAMPLES", 6) or 6)
        if len(loader) and n_want > 0:
            model.eval()
            with torch.no_grad():
                xb, yb = next(iter(loader))
                out = model(xb.to(device))
                pred = out.argmax(dim=1).detach().cpu().numpy()
                gt = yb.numpy()
                imgs = xb.numpy()
            n = min(len(pred), n_want)
            for i in range(n):
                img = np.transpose(imgs[i], (1, 2, 0))
                img = ((img * 0.5 + 0.5) * 255.0).clip(0, 255).astype(np.uint8)
                gt_i = gt[i].astype(np.int64)
                pr_i = pred[i].astype(np.int64)
                samples.append({
                    "image": seg_datasets.jpeg_data_url(img),
                    "gt": seg_datasets.png_data_url(seg_datasets.colorize_mask(gt_i, num_classes)),
                    "pred": seg_datasets.png_data_url(seg_datasets.colorize_mask(pr_i, num_classes)),
                    "iou": round(metrics_mod.seg_iou_of(gt_i, pr_i, num_classes), 4),
                })
        extras["seg_samples"] = samples
        return extras

    # ---- 评估 --------------------------------------------------------------
    def _evaluate(self, model, loader, task, device, bundle, criterion):
        model.eval()
        y_true_list, y_pred_list = [], []
        losses, n_batch = 0.0, 0
        with torch.no_grad():
            for xb, yb in loader:
                xb = xb.to(device)
                yb = yb.to(device)
                out = model(xb)
                if task == "classify":
                    loss = criterion(out, yb.long())
                    pred = out.argmax(dim=1)
                else:
                    loss = criterion(out, yb.float().view(-1, 1))
                    pred = out.detach().cpu().numpy().reshape(-1)
                losses += float(loss.item())
                n_batch += 1
                y_true_list.append(yb.detach().cpu().numpy())
                y_pred_list.append(pred.detach().cpu().numpy() if torch.is_tensor(pred)
                                   else np.asarray(pred))
        y_true = np.concatenate(y_true_list)
        y_pred = np.concatenate(y_pred_list)
        if task == "regress":
            # 还原到真实单位（万元等），指标才有可解释性
            y_mean = bundle.meta.get("y_mean", 0.0)
            y_std = bundle.meta.get("y_std", 1.0)
            y_true = y_true.reshape(-1) * y_std + y_mean
            y_pred = y_pred.reshape(-1) * y_std + y_mean
        return y_true, y_pred, losses / max(n_batch, 1)

    def _compute_metrics(self, keys, y_true, y_pred, task) -> dict:
        out = {}
        for k in keys:
            entry = registry.get_metric(k)
            if entry["task"] != task:
                continue
            try:
                val = entry["fn"](y_true, y_pred)
            except Exception as exc:  # 指标计算异常不应中断训练
                val = None
                print(f"[metrics] {k} 计算失败: {exc}")
            out[k] = {"value": None if val is None else round(float(val), 6),
                      "title": entry["title"],
                      "percent": bool(entry.get("percent", False))}
        return out

    # ---- 结果附加信息（前端可视化用） --------------------------------------
    def _collect_extras(self, task, bundle, y_true, y_pred, device) -> dict:
        extras: dict = {}
        if task == "classify":
            num_classes = bundle.num_classes or int(max(y_true.max(), y_pred.max()) + 1)
            cm = np.zeros((num_classes, num_classes), dtype=int)
            ok = (y_true.astype(int) >= 0) & (y_true.astype(int) < num_classes)
            for t, p in zip(y_true[ok].astype(int), y_pred[ok].astype(int)):
                cm[t, p] += 1
            names = bundle.class_names or [str(i) for i in range(num_classes)]
            extras["confusion"] = cm.tolist()
            extras["class_names"] = names
            # 错误样例：最多 9 张图（image 数据集）或索引
            wrong = np.where(y_true.astype(int) != y_pred.astype(int))[0][:9]
            extras["wrong_index"] = wrong.tolist()
            if bundle.kind == "image" and len(wrong):
                extras["wrong_images"] = self._images_to_base64(bundle.X_test, wrong)
                extras["wrong_true"] = [str(names[int(y_true[i])]) for i in wrong]
                extras["wrong_pred"] = [str(names[int(y_pred[i])]) for i in wrong]
        else:
            n = min(200, len(y_true))
            idx = np.linspace(0, len(y_true) - 1, n).astype(int) if len(y_true) > n else np.arange(len(y_true))
            extras["scatter"] = {
                "true": [round(float(v), 3) for v in y_true[idx]],
                "pred": [round(float(v), 3) for v in y_pred[idx]],
                "unit": bundle.meta.get("target_unit", ""),
            }
        return extras

    @staticmethod
    def _images_to_base64(X: torch.Tensor, indices: np.ndarray) -> list[str]:
        """把测试集里的图片转成 base64 PNG 缩略图，供前端展示错误样例。"""
        import base64
        from PIL import Image

        out = []
        for i in indices:
            img = X[int(i)]
            if img.dim() == 3:
                arr = (img.detach().cpu().numpy() * 0.5 + 0.5).clip(0, 1)
                arr = (arr * 255).astype(np.uint8)
                if arr.shape[0] == 1:
                    arr = arr[0]
                else:
                    arr = np.transpose(arr, (1, 2, 0))
            else:  # 一维特征数据集不生成图
                continue
            pil = Image.fromarray(arr)
            buf = io.BytesIO()
            pil.save(buf, format="PNG")
            out.append("data:image/png;base64," + base64.b64encode(buf.getvalue()).decode())
        return out


# ============================================================================
# 便捷函数：供脚本/测试直接调用
# ============================================================================
def train_once(raw_config: dict, progress_cb=None, stop_check=None) -> dict:
    cfg = TrainConfig.from_dict(raw_config)
    trainer = Trainer(cfg, progress_cb=progress_cb, stop_check=stop_check)
    return trainer.run()

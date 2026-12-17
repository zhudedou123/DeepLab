# -*- coding: utf-8 -*-
"""DeepLab 全局配置。

所有路径/常量集中在这里，其他模块只 import 不硬编码。

数据说明：
    所有数据都放在项目自身的 deep_lab/data/ 下（builtin / MNIST / FashionMNIST /
    seg_demo / face_data / runs ...）。
    SW / QTPL 两个大体积原始分割数据集是可选项：默认从 D:/data（WSL 为
    /mnt/d/data）读取；想彻底带走，可复制到 deep_lab/data/seg/<名字>/。
"""
from pathlib import Path

# ---- 目录结构 ----------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent          # .../DeepLab/deep_lab
DATA_DIR = BASE_DIR / "data"                        # 平台自身数据（独立版：数据都在这里）

BUILTIN_CSV_DIR = DATA_DIR / "builtin"              # 内置经典数据集（离线 CSV 副本）
DATASETS_DIR = DATA_DIR / "datasets"                # 用户上传的数据集（csv + meta）
RUNS_DIR = DATA_DIR / "runs"                        # 每次实验的输出目录
COMPARES_DIR = DATA_DIR / "compares"                # 对比实验记录（成对保存 A/B 两次实验）
EXPERIMENTS_FILE = DATA_DIR / "experiments.json"    # 实验历史索引
CACHE_DIR = DATA_DIR / "cache"

# 公共图片数据集（MNIST / Fashion-MNIST / seg_demo）放在 data/ 下：
#     data/MNIST/ 、data/FashionMNIST/ 、data/seg_demo/
BUILTIN_DATA_DIR = DATA_DIR
# 人脸照片目录：data/face_data/<人名>/*.jpg（「陌生人」子目录用于拒识测试）
FACE_DATA_DIR = DATA_DIR / "face_data"

for _d in (DATA_DIR, BUILTIN_CSV_DIR, DATASETS_DIR, RUNS_DIR, COMPARES_DIR, CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---- 训练默认值 --------------------------------------------------------------
SEED = 42
DEVICE = "auto"          # auto: 有 CUDA 用 CUDA
DEFAULT_EPOCHS = 20
DEFAULT_BATCH = 256
DEFAULT_LR = 1e-2
DEFAULT_OPTIMIZER = "adam"
DEFAULT_ACTIVATION = "relu"

# 自定义数据集切分比例
CUSTOM_TRAIN_RATIO = 0.8
CUSTOM_VAL_RATIO = 0.1

# 评估集最多计算"每类准确率/混淆矩阵"的样本量（防大测试集拖慢）
MAX_EVAL_SAMPLES = 20000

# ---- 语义分割（segment） ------------------------------------------------------
# 分割数据集根目录（按顺序找 <root>/<数据集文件夹>，存在才注册，不存在自动跳过）：
#   1) 项目内 deep_lab/data/seg/      推荐：把 SW/QTPL 放这里，整个项目可整体移动
#   2) D:\data（Windows） / /mnt/d/data（WSL）  兼容已有数据目录
SEG_DATA_ROOTS = [DATA_DIR / "seg", Path(r"D:\data"), Path("/mnt/d/data")]
SEG_IMAGE_SIZE = (256, 256)      # 统一缩放尺寸（原图 256×256）
SEG_MAX_EVAL = 2000              # 每轮评估最多用多少张测试图（防太慢）
SEG_EVAL_SAMPLES = 6             # 结果页展示的可视化样本数
SEG_NUM_WORKERS = 2              # DataLoader 读图线程数（0 = 主进程读）
SEG_MAX_BATCH = 24               # 分割任务批大小上限（防显存爆）
SEG_DEFAULT = {"epochs": 8, "batch_size": 8, "lr": 0.001, "train_limit": 2000}

PLATFORM_NAME = "DeepLab 深度学习实验平台"
PLATFORM_VERSION = "1.0.0"

# DeepLab —— 基于深度学习的可视化实验平台

> 把深度学习变成一个可以亲手调的实验台：选数据集 → 搭网络 → 调超参 → 看结果，全部在浏览器里点鼠标完成。

DeepLab 是一个本地运行的深度学习实验平台（Flask + PyTorch + 原生 HTML/CSS/JS）。它把「改脚本 → 记参数 → 手动画图 → 自己贴结果」的重复劳动，变成网页上的四步配置：**选数据集、搭模型、调超参、看结果**。支持**分类 / 回归 / 语义分割**三类任务，内置 11 个数据集（含 MNIST、Fashion-MNIST 与水体分割等），训练过程异步执行、进度实时可见，训练结束自动产出曲线、混淆矩阵、错误样例和实验档案；还带一个**预训练人脸识别专区**和**A/B 对比实验**。

## 功能亮点

- **三类任务一套流程**：分类（准确率 / F1 / 混淆矩阵 / 错误样例）、回归（R² / RMSE / MAE / 预测散点）、语义分割（mIoU / OA / 每类 IoU / 掩码样例）。
- **内置数据集可扩展**：8 个经典数据集（鸢尾花、葡萄酒、乳腺癌、糖尿病、合成房价、8×8 手写数字、MNIST、Fashion-MNIST）+ 合成形状分割演示，接入 SW 水体 / QTPL 二类分割后共 11 个；支持上传自己的 CSV / 图片文件夹。
- **网络可逐层搭建**：全连接、卷积、Dropout、BatchNorm、U-Net；提供「学习层次」模板（线性回归 → 逻辑回归 → MLP → CNN → U-Net）；也支持在 `user_models/` 放一个 `.py` 接入自定义模型。
- **超参与指标可视化调节**：5 种优化器、9 种损失、14 个评估指标，全部在页面上选。
- **结果自动出图 + 自动存档**：每次训练自动写入 `data/runs/<run_id>/`，实验历史分页回看，任意两次实验可并排对比。
- **对比实验（A/B）**：同一数据集，A、B 各自选模型和超参，先后训练，训练完自动进入对比页看指标差、曲线、配置差异和混淆矩阵。
- **预训练人脸识别**：MTCNN 找脸 + InceptionResnetV1（VGGFace2）512 维特征 + 余弦相似度，支持摄像头实时识别和陌生人拒识；同时提供「从零训练 CNN」对照组，直观比较两种技术路线。
- **本地优先、零前端框架**：页面是纯 HTML/CSS/JS + Canvas 画图，数据与实验记录都在本机 `deep_lab/data/` 下，不依赖任何云服务。

## 界面截图

> 截图来自本机真实运行；人脸相关页面中的姓名已做匿名化处理。clone 后没有 `face_data/`、`runs/` 等数据，页面会是干净的初始状态。

| 首页 | 训练实验配置 |
|---|---|
| ![首页](docs/screenshots/home.png) | ![训练实验配置](docs/screenshots/lab.png) |

| 实验结果（MNIST CNN 95.97%） | 对比实验（A/B） |
|---|---|
| ![实验结果](docs/screenshots/result.png) | ![对比实验](docs/screenshots/compare.png) |

| 实验历史（分页） | 预训练人脸识别 |
|---|---|
| ![实验历史](docs/screenshots/history.png) | ![预训练人脸识别](docs/screenshots/pretrained.png) |

## 快速开始

### 环境要求

- Python 3.10+（本项目在 Python 3.12 上验证）
- Windows / WSL2 / Linux 均可；GPU（CUDA）可选，没有 GPU 也能跑，只是训练慢一些
- 依赖见 `requirements.txt`：Flask、numpy、pandas、Pillow、PyTorch、torchvision、facenet-pytorch

### 安装

```bash
cd DeepLab
python -m venv .venv
# Windows:  .venv\Scripts\activate
# WSL/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

国内下载慢可以用清华镜像：`pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple`。

### 启动

```bash
# 在仓库根目录（DeepLab/）执行
python deep_lab/app.py
```

浏览器打开 **http://127.0.0.1:5001** 即可。也可以：

- `bash start.sh`（用 `PYTHON` 环境变量指定解释器，例如 `PYTHON=/path/to/venv/bin/python bash start.sh`）；
- PyCharm：打开 `DeepLab` 目录，解释器选装好依赖的环境，直接运行 `deep_lab/app.py`。

首次运行说明：

- **MNIST / Fashion-MNIST**：第一次选择时会由 torchvision 自动下载到 `deep_lab/data/`（需要联网；也可以提前把离线文件放进去，见下文「数据准备」）；
- **合成形状分割演示**：首次启动自动生成，无需准备；
- **SW / QTPL 水体分割**：数据体积较大，不随仓库分发；把数据放到 `deep_lab/data/seg/`（或 `D:/data`、`/mnt/d/data`）后自动出现在数据集列表，找不到则静默跳过；
- **预训练人脸专区**：先把照片放到 `deep_lab/data/face_data/<人名>/`，再启动或点页面上的「构建 / 重建特征库」；首次使用会自动下载 VGGFace2 预训练权重（约 107 MB，需联网）。

### 数据准备

| 目录 | 用途 | 是否随仓库提供 |
|---|---|---|
| `deep_lab/data/builtin/` | 5 个经典数据集的 CSV（iris / wine / breast_cancer / diabetes / digits） | ✅ 提供 |
| `deep_lab/data/MNIST/`、`deep_lab/data/FashionMNIST/` | 图像分类数据，torchvision 格式 | 自动下载 / 自备离线文件 |
| `deep_lab/data/seg_demo/` | 合成形状分割演示集（60 对 128×128 图） | 自动生成 |
| `deep_lab/data/seg/SW_Split_Dataset/`、`.../QTPL_Split_Dataset/` | SW 水体 / QTPL 二类分割数据 | 可选，需自行放置 |
| `deep_lab/data/imagenet/`、`sw/`、`qtpl/` | 图片文件夹数据集（按类别分子目录） | 可选，有则自动注册 |
| `deep_lab/data/face_data/<人名>/*.jpg` | 人脸照片；`陌生人/` 不参与建库，只用于拒识评估 | 自备（隐私数据，不入库） |
| `deep_lab/data/datasets/` | 页面上传 CSV 后落盘的位置 | 运行时生成 |
| `deep_lab/data/runs/`、`compares/`、`cache/`、`scratch_face/` | 实验记录、对比记录、缓存、从零 CNN 权重 | 运行时生成 |

自定义 CSV：页面上点「上传 CSV 数据集」，至少两列（若干特征列 + 一列目标），填名字、标签、任务类型、目标列即可，上传后自动注册并可直接训练。

## 页面与功能

| 页面 | 说明 |
|---|---|
| 首页 `index.html` | 平台定位、四项核心能力、最近实验入口 |
| 训练实验 `lab.html` | 四步配置：选数据集 → 搭模型 → 调超参 → 选指标；支持**单实验**与**对比实验**两种模式；提交后进度条与每轮损失实时刷新 |
| 实验历史 `history.html` | 所有实验按时间倒序，每页 10 条、支持翻页；可勾选两条直接进入对比；可查看 / 删除 |
| 结果页 `result.html` | 指标卡、损失曲线、指标曲线、混淆矩阵、错误样例、回归散点、分割样例、每轮记录表、完整实验配置 |
| 对比实验 `compare.html` | A/B 主指标对比与胜负、指标差、损失曲线、主指标逐轮曲线、配置 diff、分类混淆矩阵 / 回归散点 / 分割每类 IoU |
| 预训练模型 `pretrained.html` | 特征库状态与重建、评估、上传照片识别、从零 CNN 对照组、全屏摄像头实时识别（多脸、拍照录入） |

一次实验的链路：页面把配置打包成 JSON `POST /api/job/start` → 后台线程训练并逐轮上报进度 → 结果写入 `data/runs/<run_id>/result.json` → 前端轮询状态，完成后跳到结果页。数据与接口都是 JSON，前后端彻底分离。

## 数据集一览

| key | 名称 | 任务 | 来源 / 说明 |
|---|---|---|---|
| `iris` | 鸢尾花 Iris 三分类 | 分类 | 内置 CSV，150 条 × 4 特征 |
| `wine` | 葡萄酒 Wine 三分类 | 分类 | 内置 CSV，178 条 × 13 特征 |
| `breast_cancer` | 乳腺癌诊断 二分类 | 分类 | 内置 CSV，569 条 × 30 特征 |
| `diabetes` | 糖尿病进展回归 | 回归 | 内置 CSV，442 条 × 10 特征 |
| `synth_reg` | 房价回归（合成数据） | 回归 | 代码生成，8 个可解释特征，1920 训练 / 480 测试 |
| `digits` | 手写数字 8×8（Digits） | 分类 | 1797 条 × 64 维，10 类 |
| `mnist` | MNIST 手写数字 | 分类 | 60000 训练 / 10000 测试，28×28 灰度 |
| `fashion` | Fashion-MNIST 服饰分类 | 分类 | 60000 训练 / 10000 测试，28×28 灰度，10 类 |
| `sw_seg` | SW 水体分割 | 语义分割 | 需 `SW_Split_Dataset`（放 `deep_lab/data/seg/` 或 `D:/data`） |
| `qtpl_seg` | QTPL 二类分割 | 语义分割 | 需 `QTPL_Split_Dataset`（放 `deep_lab/data/seg/` 或 `D:/data`） |
| `seg_demo` | 合成形状分割（演示） | 语义分割 | 首次启动自动生成，60 对 128×128 图 |

数据集卡片支持按名字 / 标签搜索和筛选（如「分类 / 表格 / 图像 / 分割 / 入门」）。**clone 后没有 SW / QTPL 原始数据时默认显示 9 个**（8 个经典 + seg_demo），放入数据后自动变成 11 个。

## 模型与超参

**学习层次模板**（点一下直接套用）：

- `linear_reg` 线性回归（单层） · `logistic` 逻辑回归 · `mlp1` 二层 MLP（1 隐藏层） · `mlp2` 三层 MLP（2 隐藏层） · `mlp3` 深层 MLP（3 隐藏层）
- `cnn_basic` CNN 基础（2 层卷积） · `cnn_deep` CNN 加深（3 层卷积）
- `unet_small` U-Net（base 16） · `unet_deep` U-Net 加深

**逐层搭建**：可加「全连接 / 卷积 / Dropout / BatchNorm」，每层单独设神经元数、通道数、卷积核、池化、激活；输出层自动按任务生成（分类 → 类别数 + Softmax/交叉熵；回归 → 1 个数值；分割 → 类别数 × H × W）。

**超参**：优化器（Adam / AdamW / SGD / RMSprop / 手写动量 SGD）、损失（交叉熵 / MSE / L1 / SmoothL1 / 分割交叉熵 / Dice / CE+Dice）、学习率、权重衰减、训练轮数、批大小、训练样本上限、随机种子。

**指标**：分类（准确率、精确率、召回率、F1）、回归（MSE、RMSE、MAE、R²、MAPE）、分割（mIoU、OA、每类 IoU/精确率/召回率/F1）。

**自定义模型**：在 `deep_lab/user_models/` 新建一个 `.py`，按约定提供 `TITLE`、`DESC`、`TASKS` 和 `build(input_shape, num_classes, task)`（可选 `OPTIMIZER`、`LOSS`、`LR`、`WEIGHT_DECAY`、`EPOCHS`、`BATCH_SIZE`、`TRAIN_LIMIT`），重启后自动出现在模型下拉框；示例见 `user_models/example_*.py`。

**自定义扩展**：`deep_lab/user_ext/` 下放 `.py`，声明 `LOSSES` / `OPTIMIZERS` / `METRICS`，重启后自动注册（含手写动量 SGD、Huber / Focal 损失、MAPE 指标等示例）。

## 对比实验（A/B）

- 入口三个：训练页顶部「实验模式 → 对比实验（A/B 先后训练）」；实验历史页勾选两条 →「对比所选」；顶栏「对比实验」。
- 同一数据集；A、B 各自选模型、层数、超参（比如 A 加权重衰减 / B 不加，A 用 MLP / B 用 CNN）；点「开始对比训练」后先训 A 再训 B，进度条两侧分别显示，完成后自动跳到对比页。
- 对比页内容：主指标对比与差值 / 胜负判定、损失曲线四线对比、主指标逐轮曲线、配置差异表（不同的行高亮标「不同」）、分类混淆矩阵并排、回归散点并排、分割每类 IoU 对比。
- 对比不产生额外实验记录：A、B 两次训练各自保存在实验历史中；对比记录在 `data/compares/<compare_id>.json`。

## 预训练人脸识别

技术路线：**MTCNN 检测 → 对齐裁剪到 160×160 → InceptionResnetV1（VGGFace2 预训练）提 512 维特征 → 每人所有照片特征取平均建库 → 余弦相似度最近邻 → 阈值 0.40 判已知 / 陌生人**。全程只做推理、不训练；加人只需加照片 + 重建特征库（约 40 秒）。

- **数据**：`deep_lab/data/face_data/<人名>/*.jpg`；`陌生人/` 文件夹自动排除建库，只用于拒识评估。
- **页面**：① 特征库状态 / 重建 / 运行评估；② 上传照片识别；③ 从零 CNN 对照组；④ 全屏摄像头实时识别（多脸、检测置信度 ≥ 80% 的框出并分别标名，支持「拍照录入」把当前帧存为样本）；⑤ 从零 CNN 训练。
- **从零 CNN 对照（`scratch_face.py`）**：3 层卷积 + 2 层全连接（约 120 万参数），输入 96×96，softmax 分类，无拒识能力；它与预训练模式**共用同一个 MTCNN 找脸/画框**（所以框的位置一致是设计如此，公平对比的是识别器：余弦相似度 vs softmax 置信度）。
- **权重下载**：facenet-pytorch 的 MTCNN 权重随包安装；InceptionResnetV1 的 VGGFace2 权重首次运行时自动下载到 `~/.cache/torch/checkpoints/`。
- **实测参考**（6 人 225 张时）：留出照片识别准确率 **97.67%**（42/43）、陌生人拒识率 **97.50%**（39/40）；从零 CNN 对照验证准确率 96.1%。换数据 / 加人后以页面「运行评估」为准。
- **隐私提醒**：`face_data/` 已在 `.gitignore` 中，人脸照片不会、也不应该提交到 GitHub。

## 项目结构

```text
DeepLab/
├── README.md
├── requirements.txt
├── start.sh                  # 启动脚本（可选）
├── LICENSE                   # MIT
├── .gitignore
├── docs/screenshots/         # README 使用的界面截图
├── legacy/                   # 早期独立脚本（不参与平台运行）
│   ├── face_recog.py         # 从零训练 CNN 人脸识别（命令行 / 摄像头版）
│   └── prepare_faces.py      # 手机照片整理：旋转纠正、重命名、按人分文件夹
└── deep_lab/                 # 平台主体（Python 包）
    ├── app.py                # Flask 入口：页面路由 + /api/* 接口
    ├── config.py             # 路径、随机种子、默认超参、设备
    ├── face_engine.py        # 预训练人脸引擎：MTCNN + InceptionResnetV1 + 余弦相似度
    ├── pretrained.py         # 人脸专区训练/识别接口封装
    ├── scratch_face.py       # 从零 CNN 对照组：训练 + 摄像头识别
    ├── core/
    │   ├── registry.py       # 注册表：数据集 / 模型 / 损失 / 指标 / 优化器
    │   ├── datasets.py       # 表格/图像数据集加载、上传 CSV、预览
    │   ├── image_datasets.py # 图片文件夹数据集
    │   ├── seg_datasets.py   # 分割数据集（SW / QTPL / 演示集自动生成）
    │   ├── models.py         # MLP / CNN / U-Net、逐层搭建、模型校验
    │   ├── trainer.py        # 训练循环、损失与优化器、评估、分割训练
    │   ├── metrics.py        # 分类 / 回归 / 分割指标与可视化所需数据
    │   ├── jobs.py           # 后台训练任务管理（线程、进度、取消）
    │   ├── store.py          # 实验记录读写、历史分页
    │   ├── compare.py        # A/B 对比任务管理
    │   ├── user_models.py    # 扫描 user_models/ 自定义模型
    │   └── user_ext.py       # 扫描 user_ext/ 自定义损失/优化器/指标
    ├── static/               # 纯 HTML + CSS + JS（无前端框架）
    │   ├── index.html / lab.html / history.html / result.html / compare.html / pretrained.html
    │   ├── common.js、style.css、img/
    ├── user_models/          # 自定义模型示例（MLP、CNN、线性回归、分割小网络…）
    ├── user_ext/             # 自定义损失、优化器、指标示例
    └── data/                 # 运行时数据（大部分不入库）
        ├── builtin/          # 5 个经典数据集 CSV（随仓库提供）
        ├── MNIST/ FashionMNIST/ seg_demo/   # 自动下载 / 自动生成
        ├── face_data/        # 人脸照片（不入库）
        ├── runs/ compares/ datasets/ cache/ scratch_face/   # 生成物（不入库）
```

`legacy/` 说明：`face_recog.py` 是早期从零训练 CNN 做 4 人识别的命令行版（Haar 级联找脸 + 3 层卷积 + 全连接），`prepare_faces.py` 用来把照片整理成 `face_data/<人名>/01.jpg…`；它们不参与平台运行，仅作过程留档。`face_recog.py` 的 Haar 检测可选依赖 `opencv-python`，缺检测器时会自动退化为整图模式。

## 二次开发与维护

- **加数据集**：表格数据把 CSV 放 `deep_lab/data/builtin/` 并在 `core/datasets.py` 注册（或直接在页面上传）；分割数据集放到 `data/seg/<名字>/` 并在 `core/seg_datasets.py` 加一条 spec；图片分类放 `data/imagenet/<类别>/*.jpg` 自动注册。
- **加模型**：`user_models/` 新建 `.py`（无需改框架）；接自己的模型时，按 `build(input_shape, num_classes, task)` 约定实现网络即可复用训练、结果、对比、历史全套流程。
- **加损失 / 优化器 / 指标**：`user_ext/` 新建 `.py`。
- **改页面**：`static/` 直接改，刷新浏览器即可（只有 `static/` 不需要重启；改了 `.py` 或模板需要重启服务）。
- **改默认值 / 端口**：默认超参、设备在 `config.py`；端口在 `app.py` 末尾的 `app.run(..., port=5001)`。
- **数据位置**：全部集中在 `deep_lab/data/`；换机器只需拷代码 + 按需拷数据。

## 常见问题

- **端口被占用**：改 `app.py` 末尾的 `port`，或结束占用 5001 的进程后重启。
- **预训练人脸一直「构建中」/ 不可用**：确认 `deep_lab/data/face_data/<人名>/` 里有照片；建库约 40 秒，页面有进度；首次还要下载 107 MB 权重（需联网）。
- **MNIST / Fashion-MNIST 下载慢或失败**：手动下载 torchvision 格式的离线文件放到 `deep_lab/data/MNIST`、`deep_lab/data/FashionMNIST`，或换网络重试；平台启动时不依赖它们，选中数据集时才读取。
- **SW / QTPL 没出现**：数据目录不在 `deep_lab/data/seg/`、`D:/data`、`/mnt/d/data`；缺失时自动跳过，不影响其它数据集。
- **图片数据集没出现**：目录不存在或没有按类别分子目录。
- **改了代码不生效**：后端 `.py` 改动需重启 `app.py`；只改 `static/` 刷新页面即可。
- **没有 GPU**：`config.py` 的 `DEVICE = "auto"` 会自动回退 CPU；有 CUDA 时优先用 GPU。
- **实验太多 / 历史太长**：页面可删除单条；也可直接删 `data/runs/` 下的目录；历史每页 10 条、自动分页。
- **数据集预览失败**：对应数据文件缺失或路径变了（例如分割数据被移走），换一个数据集或恢复目录。

## 第三方依赖与许可

- 本项目代码以 MIT 许可开源（见 `LICENSE`）。
- 第三方依赖：facenet-pytorch 为 MIT；PyTorch / torchvision / Flask 等遵循各自开源许可。
- VGGFace2 预训练权重仅供非商业研究 / 教学使用，**不随本仓库分发**，首次运行由用户本机从 facenet-pytorch 的 release 下载。
- 仓库不包含任何人脸照片；`deep_lab/data/face_data/` 被 `.gitignore` 忽略，请勿将个人照片提交到公开仓库。

## 致谢

感谢开源社区：PyTorch、torchvision、Flask、facenet-pytorch、scikit-learn 等。

## License

MIT © 2026 zhudedou123

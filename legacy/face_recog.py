# -*- coding: utf-8 -*-
"""
人脸识别小项目
用 CNN 特征提取 + 全连接分类，认识固定的几个人（你自己 + 朋友）

两种模式（自动选择，不用管）：
  模式1 自动裁脸：OpenCV 可用时，检测每张脸并裁出 96x96 样本（多人合照也能框出每张脸）
  模式2 整图模式：OpenCV 不可用时，直接用整张照片（请保证照片是脸占大部分的大头照）

流程：
  1) 读 deep_lab/data/face_data/人名/*.jpg 原始照片（可用 legacy/prepare_faces.py 提前整理）
  2) 处理成 96x96 样本，存到 deep_lab/data/outputs_face/crops/
  3) 训练一个小 CNN（3 层卷积 + 全连接）
  4) 放一张 test_photo.jpg，脚本会画出识别结果
"""
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image, ImageDraw, ImageFont, ImageOps

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# ---------- 0. 中文字体（标题不乱码） ----------
FONT_CANDIDATES = [
    "/mnt/c/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/msyh.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
]
_font_path = None
for _fp in FONT_CANDIDATES:
    if os.path.exists(_fp):
        fm.fontManager.addfont(_fp)
        plt.rcParams["font.family"] = fm.FontProperties(fname=_fp).get_name()
        _font_path = _fp
        break
plt.rcParams["axes.unicode_minus"] = False

# ---------- 1. 配置 ----------
BASE = Path(__file__).resolve().parent
ROOT = BASE.parent                   # 仓库根目录（DeepLab/）
DATA_DIR = ROOT / "deep_lab" / "data" / "face_data"   # 放照片：data/face_data/张三/01.jpg ...
OUT = ROOT / "deep_lab" / "data" / "outputs_face"
OUT.mkdir(parents=True, exist_ok=True)
CROP_DIR = OUT / "crops"

IMG_SIZE = 96          # 统一缩到这个尺寸
CENTER_CROP = 0.62        # 整图模式：只保留中心 62% 区域（大头照脸在中间，裁掉四周背景）
EPOCHS = 60
BATCH = 32
LR = 1e-3
SEED = 42
VAL_SPLIT = 0.2        # 每人 20% 的照片做验证（不参与训练）
MIN_CROPS = 10         # 每人至少这么多张样本，否则警告
DETECT_MIN_NEIGHBORS = 3   # 人脸检测参数：邻域（越小越敏感，漏检越少）
DETECT_MIN_SIZE = 30       # 人脸检测参数：最小脸尺寸 px（越小越敏感）
DETECT_SCALE = 1.05        # 人脸检测参数：缩放步长（越小越精细、越慢）
UNKNOWN_CONF = 0.7       # 识别置信度低于它，就报「陌生人」（不硬猜）
SOFTMAX_T = 1.5         # 温度缩放：推理时 logits 除以它，降低模型的「过度自信」
MIN_SKIN = 0.12       # 检测框内肤色占比低于它 = 误检（背景/衣服不是脸）

torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

# ---------- 2. 人脸检测：能用 OpenCV 就用，不能用退回整图模式 ----------
def _detector_ok():
    try:
        import cv2
        return hasattr(cv2, "CascadeClassifier")
    except ImportError:
        return False

DETECTOR_OK = _detector_ok()

def load_image_rgb(path):
    """用 PIL 读图并纠正旋转，返回 RGB numpy 数组（不依赖 OpenCV）"""
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)
    return np.asarray(img.convert("RGB"))

def imread_unicode(path):
    """读图（支持中文路径），仅裁脸模式用"""
    import cv2
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)

def imwrite_unicode(path, img_bgr):
    """存图（支持中文路径），仅裁脸模式用"""
    import cv2
    ok, buf = cv2.imencode(".jpg", img_bgr)
    if ok:
        buf.tofile(str(path))

def skin_ratio(img_bgr):
    """估算 BGR 图里肤色像素占比（YCrCb 色彩空间，简单版肤色检测）"""
    import cv2
    ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
    mask = cv2.inRange(ycrcb, (0, 137, 77), (255, 177, 127))  # 常见肤色的 Cr/Cb 范围
    return float(mask.mean() / 255.0)

def _iou(a, b):
    """两个框 (x0,y0,x1,y1) 的重叠率 IoU（0~1，1=完全重合）"""
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix = max(0, min(ax1, bx1) - max(ax0, bx0))
    iy = max(0, min(ay1, by1) - max(ay0, by0))
    inter = ix * iy
    aa = (ax1 - ax0) * (ay1 - ay0)
    bb = (bx1 - bx0) * (by1 - by0)
    return inter / (aa + bb - inter) if (aa + bb - inter) > 0 else 0.0

def detect_faces(img_bgr, max_faces=2, min_size=None):
    """OpenCV 检测人脸，返回 [(rgb_crop96, (x0,y0,x1,y1)), ...]
    1) 肤色过滤：框里几乎没有肤色 = 背景/衣服误检，扔掉
    2) 去重叠：同一张脸被 Haar 检两次时两个框高度重叠，只留大的
    3) 按面积从大到小排序，最多保留 max_faces 张"""
    import cv2
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = detector.detectMultiScale(gray, scaleFactor=DETECT_SCALE,
                                      minNeighbors=DETECT_MIN_NEIGHBORS,
                                      minSize=(min_size or DETECT_MIN_SIZE, min_size or DETECT_MIN_SIZE))
    h, w = gray.shape
    results = []
    for (x, y, fw, fh) in faces:
        pad = int(0.25 * fw)                       # 往外扩一点：额头+下巴
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(w, x + fw + pad), min(h, y + fh + pad)
        crop = img_bgr[y0:y1, x0:x1]
        if skin_ratio(crop) < MIN_SKIN:   # 框里几乎没肤色 -> 背景/衣服误检，扔掉
            continue
        crop = cv2.resize(crop, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        results.append((crop_rgb, (x0, y0, x1, y1)))
    # 按面积从大到小排序
    results.sort(key=lambda c: (c[1][2] - c[1][0]) * (c[1][3] - c[1][1]), reverse=True)
    # 去重叠：与已保留的框 IoU>0.3 说明是同一张脸被检两次，跳过
    kept = []
    for c in results:
        if any(_iou(c[1], k[1]) > 0.3 for k in kept):
            continue
        kept.append(c)
    return kept[:max_faces]

def resize_rgb96(img_rgb):
    """把任意尺寸的 RGB 图缩到 96x96（整图模式用）"""
    return np.asarray(Image.fromarray(img_rgb).resize(
        (IMG_SIZE, IMG_SIZE), Image.LANCZOS))

def center_crop_rgb(img_rgb, ratio=CENTER_CROP):
    """裁掉四周背景，只保留中心 ratio 比例的区域（大头照的脸在中心）"""
    h, w = img_rgb.shape[:2]
    nh, nw = int(h * ratio), int(w * ratio)
    y0, x0 = (h - nh) // 2, (w - nw) // 2
    return img_rgb[y0:y0 + nh, x0:x0 + nw]

def prepare_data():
    """处理 face_data/人名/*.jpg，返回 (items, names)"""
    if not DATA_DIR.exists():
        print("=" * 60)
        print(f"找不到数据文件夹：{DATA_DIR}")
        print("请这样建：face_data/张三/01.jpg、face_data/李四/01.jpg ...")
        print("每个文件夹放这个人的照片（30~80 张，正脸为主）。")
        print("=" * 60)
        return None, None

    people = sorted([p for p in DATA_DIR.iterdir() if p.is_dir()])
    if not people:
        print("face_data 里没有子文件夹。请按 人名 建文件夹再放照片。")
        return None, None

    mode = "裁脸模式" if DETECTOR_OK else "整图模式（请保证照片是脸占大部分的大头照）"
    print(f"[模式] {mode}")

    items = []   # (样本图路径, 标签)
    names = []   # 标签 -> 人名
    for pid, person in enumerate(people):
        names.append(person.name)
        photos = sorted([p for p in person.iterdir()
                         if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp")])
        if not photos:
            print(f"[跳过] {person.name}: 没有照片")
            continue
        out_person = CROP_DIR / person.name
        out_person.mkdir(parents=True, exist_ok=True)
        n_crop = 0
        for pi, ph in enumerate(photos):
            if DETECTOR_OK:
                img = imread_unicode(ph)
                if img is None:
                    continue
                crops = detect_faces(img, max_faces=1)  # 每张只取最大框（用户保证每张只有一张脸）
                if not crops:
                    # 兜底：Haar 没找到脸，退回中心裁剪（大头照脸在中间）
                    try:
                        img_rgb = load_image_rgb(ph)
                        crops = [(resize_rgb96(center_crop_rgb(img_rgb)), None)]
                        print(f"  [兜底] {ph.name}：未检出人脸，用中心裁剪")
                    except Exception as e:
                        print(f"  [失败] {ph.name}：{e}")
                        continue
            else:
                try:
                    img_rgb = load_image_rgb(ph)
                except Exception as e:
                    print(f"  [失败] {ph.name}：{e}")
                    continue
                crops = [(resize_rgb96(center_crop_rgb(img_rgb)), None)]
            for ci, (crop_rgb, _box) in enumerate(crops):
                if DETECTOR_OK:
                    save_path = out_person / f"{pi:03d}_{ci}.jpg"
                    imwrite_unicode(save_path, np.asarray(cv2_bgr(crop_rgb)))
                else:
                    save_path = out_person / f"{pi:03d}.jpg"
                    Image.fromarray(crop_rgb).save(save_path, "JPEG", quality=95)
                items.append((save_path, pid))
                n_crop += 1
        print(f"{person.name}: {len(photos)} 张照片 -> {n_crop} 张样本")
        if n_crop < MIN_CROPS:
            print(f"  [警告] 样本太少，建议多拍一些、让脸更大更清晰。")

    if len(items) < 20:
        print("样本总数太少，先多拍点照片再来吧。")
        return None, None
    return items, names

def cv2_bgr(rgb):
    import cv2
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

# ---------- 3. 数据切分 + 数据集 ----------
def split_items(items):
    """每人内部随机切 80/20，保证验证集里每个人至少有一张"""
    by_label = {}
    for it in items:
        by_label.setdefault(it[1], []).append(it)
    train, val = [], []
    for label, its in by_label.items():
        random.shuffle(its)
        n_val = max(1, int(len(its) * VAL_SPLIT))
        val += its[:n_val]
        train += its[n_val:]
    random.shuffle(train)
    random.shuffle(val)
    return train, val

class FaceDS(Dataset):
    def __init__(self, items, transform):
        self.items = items
        self.transform = transform
    def __len__(self):
        return len(self.items)
    def __getitem__(self, i):
        path, y = self.items[i]
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, y

train_tf = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.6, 1.0), ratio=(0.9, 1.1)),  # 随机取景，防"背答案"
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomAffine(degrees=12, translate=(0.08, 0.08), scale=(0.85, 1.15)),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])
val_tf = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])

# ---------- 4. 模型（3 层卷积 + 全连接，防过拟合） ----------
class FaceCNN(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        # 16/32/64 通道 + 256 特征：人多时容量才够，参数约 130 万
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),   # 96->48
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),  # 48->24
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),  # 24->12
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 12 * 12, 256), nn.ReLU(),   # 特征 128 -> 256，人多才够用
            nn.Dropout(0.3),          # 丢 30%，样本少不能太狠
            nn.Linear(256, n_classes),
        )
    def forward(self, x):
        return self.head(self.features(x))

# ---------- 5. 训练 ----------
def weighted_criterion(items, device):
    """类别加权损失：样本少的人损失权重更大，抵消样本不均衡
    （防止模型对拿不准的画面偏向样本多的人）"""
    from collections import Counter
    counts = Counter(y for _, y in items)
    n = len(counts)
    total = sum(counts.values())
    w = torch.tensor([total / (n * counts[i]) for i in range(n)],
                     dtype=torch.float32, device=device)
    return nn.CrossEntropyLoss(weight=w)

def train_model(model, train_loader, val_loader, device, on_epoch=None):
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)  # L2 正则
    criterion = weighted_criterion(train_loader.dataset.items, device)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)  # 学习率逐渐减小，后期精修
    history = {"loss": [], "train_acc": [], "val_acc": []}
    best_acc, best_state = 0.0, None

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total, correct, loss_sum = 0, 0, 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(xb)
            total += len(xb)
            correct += (out.argmax(1) == yb).sum().item()
        train_acc = correct / total

        model.eval()
        v_correct, v_total = 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                out = model(xb)
                v_correct += (out.argmax(1) == yb).sum().item()
                v_total += len(xb)
        val_acc = v_correct / v_total

        history["loss"].append(loss_sum / total)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        scheduler.step()   # 每轮过后调小一点学习率
        print(f"epoch {epoch:2d} | 训练 acc {train_acc:.3f} | 验证 acc {val_acc:.3f}")
        if on_epoch is not None:
            on_epoch(epoch, history, best_acc)

    model.load_state_dict(best_state)
    return model, best_acc, history

def plot_curves(history, names):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(history["loss"], color="tab:blue")
    axes[0].set_title("训练损失（越小越好）")
    axes[0].set_xlabel("epoch")
    axes[1].plot(history["val_acc"], color="tab:green")
    axes[1].set_title("验证准确率（越高越好）")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylim(0, 1.05)
    fig.suptitle(f"共 {len(names)} 个人")
    fig.tight_layout()
    fig.savefig(OUT / "train_curves.png", dpi=150)
    plt.close(fig)

# ---------- 6. 用新照片识别 ----------
def report_per_class(model, val_loader, names, device):
    """打印每个人的验证准确率，并返回 {名字: {"correct","total","acc"}} 供报告网页用"""
    model.eval()
    correct = {i: 0 for i in range(len(names))}
    total = {i: 0 for i in range(len(names))}
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(device), yb.to(device)
            out = model(xb)
            pred = out.argmax(1)
            for i in range(len(yb)):
                y = int(yb[i])
                total[y] += 1
                if int(pred[i]) == y:
                    correct[y] += 1
    print("每人的验证准确率：")
    per_class = {}
    for i, nm in enumerate(names):
        if total[i] > 0:
            acc = correct[i] / total[i]
            per_class[nm] = {"correct": correct[i], "total": total[i], "acc": acc}
            print(f"  {nm}: {correct[i]}/{total[i]} = {acc:.0%}")
    return per_class

TEST_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def _save_annotated(img_rgb, annotated, save_path):
    """画名字（+框）并保存。annotated: [(box, name, conf), ...] 或 [(name, conf), ...]"""
    pil = Image.fromarray(img_rgb)
    draw = ImageDraw.Draw(pil)
    try:
        font = ImageFont.truetype(_font_path, 40) if _font_path else ImageFont.load_default()
    except Exception:
        font = ImageFont.load_default()
    for item in annotated:
        if len(item) == 3:
            box, name, conf = item
            x0, y0, x1, y1 = box
            draw.rectangle([x0, y0, x1, y1], outline=(0, 255, 0), width=4)
            draw.text((x0, max(0, y0 - 36)), f"{name} {conf:.0%}",
                      fill=(0, 255, 0), font=font)
        else:
            name, conf = item
            draw.text((20, 20), f"{name} {conf:.0%}", fill=(0, 255, 0), font=font)
    pil.save(save_path)

def _predict_one_file(model, names, device, path, save_path):
    """识别单张照片，结果画在图上并保存（自动选裁脸/整图模式）"""
    if DETECTOR_OK:
        img_bgr = imread_unicode(path)
        if img_bgr is None:
            print(f"  {path.name} 打不开。")
            return
        results = detect_faces(img_bgr)
        model.eval()
        import cv2
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        annotated = []
        if not results:
            # 兜底：没检测到人脸，退回中心裁剪预测
            try:
                img_fb = load_image_rgb(path)
            except Exception as e:
                print(f"  {path.name} 打不开：{e}")
                return
            t = val_tf(Image.fromarray(resize_rgb96(center_crop_rgb(img_fb)))).unsqueeze(0).to(device)
            with torch.no_grad():
                prob = torch.softmax(model(t) / SOFTMAX_T, dim=1)[0]
                idx = int(prob.argmax())
                conf = float(prob[idx])
                name = names[idx] if conf >= UNKNOWN_CONF else "陌生人"
            print(f"  [兜底] 没检测到人脸，用中心裁剪 -> {name}（置信度 {conf:.1%}）")
            Image.fromarray(resize_rgb96(center_crop_rgb(img_fb))).save(save_path)
            print(f"  已保存：{save_path}")
            return
        with torch.no_grad():
            for crop_rgb, box in results:
                t = val_tf(Image.fromarray(crop_rgb)).unsqueeze(0).to(device)
                prob = torch.softmax(model(t) / SOFTMAX_T, dim=1)[0]
                idx = int(prob.argmax())
                conf = float(prob[idx])
                name = names[idx] if conf >= UNKNOWN_CONF else "陌生人"
                annotated.append((box, name, conf))
                print(f"  检测到一张脸 -> {name}（置信度 {conf:.1%}）")
        _save_annotated(img_rgb, annotated, save_path)
        print(f"  已保存：{save_path}")
    else:
        # 整图模式：整张照片缩放后预测（请用单人照）
        try:
            img_rgb = load_image_rgb(path)
        except Exception as e:
            print(f"  {path.name} 打不开：{e}")
            return
        model.eval()
        t = val_tf(Image.fromarray(resize_rgb96(center_crop_rgb(img_rgb)))).unsqueeze(0).to(device)
        with torch.no_grad():
            prob = torch.softmax(model(t) / SOFTMAX_T, dim=1)[0]
            idx = int(prob.argmax())
            conf = float(prob[idx])
            name = names[idx] if conf >= UNKNOWN_CONF else "陌生人"
        print(f"  {path.name} -> {name}（置信度 {conf:.1%}）")
        _save_annotated(img_rgb, [(name, conf)], save_path)
        print(f"  已保存：{save_path}")

def predict_photo(model, names, device):
    # 方式一：test_photos/ 文件夹里放多张新照片，自动一张张识别
    folder = BASE / "test_photos"
    if folder.exists() and any(p.suffix.lower() in TEST_IMG_EXTS for p in folder.iterdir()):
        print(f"[测试文件夹] 识别 {folder} 里的所有照片 ...")
        out_dir = OUT / "test_results"
        out_dir.mkdir(exist_ok=True)
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() not in TEST_IMG_EXTS:
                continue
            print(f"--- {p.name} ---")
            _predict_one_file(model, names, device, p, out_dir / f"{p.stem}_result.png")
        print(f"全部识别结果已保存到：{out_dir}")
        return

    # 方式二（旧）：单张 test_photo.jpg
    test_path = BASE / "test_photo.jpg"
    if not test_path.exists():
        print(f"（可选）把新照片放进 {BASE / 'test_photos'} 文件夹，"
              f"或放单张 {test_path}，脚本会自动识别。")
        return
    print("识别 test_photo.jpg ...")
    _predict_one_file(model, names, device, test_path, OUT / "test_result.png")

# ---------- 7. 主流程 ----------
def main():
    if not DETECTOR_OK:
        print("=" * 60)
        print("[整图模式] 没找到 OpenCV 人脸检测器（cv2.CascadeClassifier 不可用），")
        print("  改用整张照片训练和识别。请保证你的照片是脸占大部分的大头照！")
        print("  想恢复自动裁脸（多人合照也能框出每张脸），装标准版 OpenCV：")
        print("    pip uninstall -y opencv opencv-python opencv-contrib-python")
        print("    pip install opencv-python -i https://pypi.tuna.tsinghua.edu.cn/simple")
        print("=" * 60)
        print()

    items, names = prepare_data()
    if items is None:
        return
    train_items, val_items = split_items(items)
    print(f"样本共 {len(items)} 张 | 训练 {len(train_items)} | 验证 {len(val_items)}")
    print("人名顺序:", names)

    train_ds = FaceDS(train_items, train_tf)
    val_ds = FaceDS(val_items, val_tf)
    train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("用", device)
    model = FaceCNN(len(names)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量：{n_params:,}")

    model, best_acc, history = train_model(model, train_loader, val_loader, device)
    per_class = report_per_class(model, val_loader, names, device)
    plot_curves(history, names)
    torch.save({"state": model.state_dict(), "names": names}, OUT / "face_cnn.pt")

    print("=" * 60)
    print(f"训练完成！最好验证准确率：{best_acc:.1%}")
    print(f"模型已保存：{OUT / 'face_cnn.pt'}")
    print(f"训练曲线：{OUT / 'train_curves.png'}")
    print("=" * 60)
    predict_photo(model, names, device)

    # 生成训练报告网页（数据内嵌、双击即开、离线可看）
    try:
        from report_html import export_html_report
        report_path = export_html_report(
            OUT, title="人脸识别训练报告",
            names=names, history=history, best_acc=best_acc, n_params=n_params,
            per_class=per_class, curve_png=OUT / "train_curves.png",
            test_dir=OUT / "test_results",
            model_desc="FaceCNN：3 层卷积(8/16/32 通道)+批归一化+最大池化 → 全连接 64 → Dropout(0.5) → 输出层",
            sample_count=len(items),
        )
        print(f"训练报告网页已生成（双击打开）：{report_path}")
    except Exception as e:
        print(f"生成训练报告网页失败（不影响训练）：{e}")

if __name__ == "__main__":
    ckpt_path = OUT / "face_cnn.pt"
    if len(sys.argv) > 1 and sys.argv[1] == "test" and ckpt_path.exists():
        # 只测试，不重新训练：python face_recog.py test
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        names = ckpt["names"]
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = FaceCNN(len(names)).to(device)
        model.load_state_dict(ckpt["state"])
        print("已加载模型，开始识别 ...")
        predict_photo(model, names, device)
    else:
        main()

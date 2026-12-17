# -*- coding: utf-8 -*-
"""迁移学习人脸识别引擎（网页版）——不训练分类器

原理：
  1. MTCNN 检测人脸
  2. InceptionResnetV1（VGGFace2 预训练，330 万张脸）把每张脸压成 512 维特征
  3. 同一个人的多张照片取平均，得到这个人的"特征指纹"
  4. 新照片提特征，和每个人的指纹算余弦相似度
  5. 最高相似度 >= 阈值 -> 认识；否则 -> 陌生人

特点：加人只需加文件夹 + 重建特征库（几秒~几十秒），不用训练。
"""
import random
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn
from PIL import Image, ImageOps

try:
    from facenet_pytorch import MTCNN, InceptionResnetV1, fixed_image_standardization
    FACENET_OK = True
except ImportError:
    FACENET_OK = False

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
UNKNOWN_NAMES = {"陌生人", "unknown", "未知", "未知人"}
TEST_RATIO = 0.2
SEED = 42


def list_photos(folder):
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(f for f in folder.iterdir() if f.is_file() and f.suffix.lower() in IMG_EXTS)


class FaceEngine:
    """线程安全的特征库引擎：建库 / 识别 / 评估"""

    def __init__(self, data_dir, device=None, threshold=0.40):
        self.data_dir = Path(data_dir)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.threshold = threshold

        self._lock = threading.Lock()        # 保护模型前向与特征库读写
        self._build_lock = threading.Lock()

        self.mtcnn = None
        self.resnet = None
        self.gallery = {}                    # 人名 -> (512,)
        self.people = {}                     # 人名 -> 建库照片数
        self.ready = False
        self.building = False
        self.progress = 0
        self.status = "未建库"
        self.error = None
        self.build_elapsed = 0.0
        self.eval_state = {"running": False, "done": False, "error": None,
                           "acc": None, "per_class": {}, "unknown_reject": None,
                           "test_total": 0, "unknown_total": 0, "detect_fail": 0}

    # ---------------- 模型 ----------------
    def _ensure_models(self):
        with self._lock:
            if self.mtcnn is not None:
                return
            if not FACENET_OK:
                raise RuntimeError("缺少 facenet-pytorch，请先安装：pip install facenet-pytorch --no-deps")
            self.status = "加载预训练模型..."
            self.mtcnn = MTCNN(keep_all=False, device=self.device)
            self.resnet = InceptionResnetV1(pretrained="vggface2").eval().to(self.device)

    # ---------------- 图片预处理 ----------------
    @staticmethod
    def _pad_img(img, ratio):
        w, h = img.size
        W, H = int(w * (1 + 2 * ratio)), int(h * (1 + 2 * ratio))
        canvas = Image.new("RGB", (W, H), (128, 128, 128))
        canvas.paste(img, ((W - w) // 2, (H - h) // 2))
        return canvas

    @staticmethod
    def _whole_face_tensor(img):
        arr = np.asarray(img.resize((160, 160), Image.BILINEAR))
        face = torch.from_numpy(arr.astype(np.float32)).permute(2, 0, 1)
        return fixed_image_standardization(face)

    def _detect_crop(self, img):
        """MTCNN 检测；小图（摄像头采集的 96x96 裁脸图）检测失败时加边重试，最后整图当脸"""
        crop = self.mtcnn(img)
        if crop is not None:
            return crop
        if min(img.size) <= 200:
            for ratio in (0.25, 0.5, 1.0):
                crop = self.mtcnn(self._pad_img(img, ratio))
                if crop is not None:
                    return crop
            return self._whole_face_tensor(img)
        return None

    def _feature_from_image(self, img):
        """PIL Image -> 归一化 512 维特征；检测不到脸返回 None"""
        crop = self._detect_crop(img)
        if crop is None:
            return None
        with self._lock:
            with torch.no_grad():
                v = self.resnet(crop.unsqueeze(0).to(self.device))
        return Fn.normalize(v, dim=1).cpu()[0]

    def _feature_from_path(self, path):
        img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        return self._feature_from_image(img)

    # ---------------- 建库 ----------------
    def start_build(self):
        if self.building or self.eval_state["running"]:
            return False
        threading.Thread(target=self._build_worker, daemon=True).start()
        return True

    def _build_worker(self):
        self.building = True
        self.ready = False
        self.error = None
        self.progress = 0
        started = time.time()
        try:
            self._ensure_models()
            dirs = [d for d in sorted(self.data_dir.iterdir()) if d.is_dir()] if self.data_dir.is_dir() else []
            todo = [(d, list_photos(d)) for d in dirs
                    if d.name not in UNKNOWN_NAMES and list_photos(d)]
            total = sum(len(ph) for _, ph in todo)
            if not total:
                raise RuntimeError("数据集为空：face_data 里没有按人名命名的照片文件夹")
            done = 0
            gallery, people = {}, {}
            for d, photos in todo:
                self.status = "提取特征：" + d.name
                vecs = []
                for p in photos:
                    try:
                        v = self._feature_from_path(p)
                    except Exception:
                        v = None
                    if v is not None:
                        vecs.append(v)
                    done += 1
                    self.progress = int(done / total * 100)
                if vecs:
                    gallery[d.name] = Fn.normalize(torch.stack(vecs).mean(0), dim=0)
                    people[d.name] = len(vecs)
            with self._lock:
                self.gallery = gallery
                self.people = people
            self.ready = True
            self.status = "就绪：%d 人 / %d 张照片" % (len(gallery), sum(people.values()))
        except Exception as e:
            self.error = "%s: %s" % (type(e).__name__, e)
            self.status = "建库失败：" + self.error
        finally:
            self.building = False
            self.progress = 100
            self.build_elapsed = time.time() - started

    # ---------------- 识别 ----------------
    def recognize(self, img_bgr, min_prob=0.80, max_faces=5):
        """BGR numpy 图 -> (results, err)

        results: [{name, sim, known, prob, box:[x,y,w,h], top3:[{name, sim}]}]
        只保留 MTCNN 检测置信度 >= min_prob 的人脸（多张脸时全部返回，按置信度降序），
        最多 max_faces 张；box 格式是 [x, y, 宽, 高]。
        """
        if not self.ready:
            if self.building:
                return [], "特征库正在构建（%d%%），请稍候..." % self.progress
            if self.error:
                return [], "特征库构建失败：" + (self.error or "未知错误")
            return [], "特征库还没建立，请先在「特征库」页点【重建特征库】"
        img = Image.fromarray(np.ascontiguousarray(img_bgr[:, :, ::-1]))
        boxes, probs = self.mtcnn.detect(img)
        if boxes is None or len(boxes) == 0:
            return [], "未检测到人脸，请正对镜头"
        # 1) 先按检测置信度过滤 + 排序，多张脸都保留
        cand = []
        for i, b in enumerate(boxes):
            p = float(probs[i]) if probs[i] is not None else 0.0
            if p < min_prob:
                continue
            x1, y1, x2, y2 = [int(v) for v in b]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(img.width, x2), min(img.height, y2)
            if x2 - x1 < 20 or y2 - y1 < 20:
                continue
            cand.append((p, i, x1, y1, x2, y2))
        if not cand:
            return [], "画面里有人脸，但检测置信度都低于 %d%%，请靠近一点或换个光线" % int(min_prob * 100)
        cand.sort(key=lambda t: t[0], reverse=True)
        cand = cand[:max_faces]
        # 2) 逐张裁脸（MTCNN keep_all=False，extract 一次只返回一张）
        crops = []
        for p, i, x1, y1, x2, y2 in cand:
            crop = self.mtcnn.extract(img, boxes[i:i + 1], None)
            if crop is not None and crop.dim() == 3:   # (3,160,160)
                crop = crop.unsqueeze(0)
            crops.append(crop)
        # 3) 所有脸拼成一个 batch，只跑一次 ResNet（多脸时明显更快）
        valid = [c for c in crops if c is not None]
        if not valid:
            return [], "检测到的人脸太小，请靠近镜头"
        with self._lock:
            with torch.no_grad():
                vs = Fn.normalize(self.resnet(torch.cat(valid, dim=0).to(self.device)), dim=1).cpu()
                it = iter(vs)
                feats = [None if c is None else next(it) for c in crops]
                results = []
                for (p, i, x1, y1, x2, y2), v in zip(cand, feats):
                    if v is None:
                        continue
                    scores = {n: float(torch.dot(v, g).item()) for n, g in self.gallery.items()}
                    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
                    top3 = [{"name": n, "sim": round(float(s), 4)} for n, s in ranked[:3]]
                    best_name, best_sim = ranked[0]
                    known = best_sim >= self.threshold
                    results.append({
                        "name": best_name if known else "陌生人",
                        "sim": round(float(best_sim), 4),
                        "known": bool(known),
                        "prob": round(float(p), 4),
                        "box": [x1, y1, x2 - x1, y2 - y1],
                        "top3": top3,
                    })
        if not results:
            return [], "检测到的人脸太小，请靠近镜头"
        return results, None

    # ---------------- 评估（80%% 建库 / 20%% 考试 + 陌生人拒识） ----------------
    def start_eval(self):
        if self.eval_state["running"] or self.building:
            return False
        threading.Thread(target=self._eval_worker, daemon=True).start()
        return True

    def _eval_worker(self):
        st = self.eval_state
        st.update({"running": True, "done": False, "error": None, "acc": None,
                   "per_class": {}, "unknown_reject": None, "test_total": 0,
                   "unknown_total": 0, "detect_fail": 0})
        try:
            self._ensure_models()
            rng = random.Random(SEED)
            dirs = [d for d in sorted(self.data_dir.iterdir()) if d.is_dir()] if self.data_dir.is_dir() else []
            gallery, tests, unknown_tests = {}, [], []
            for d in dirs:
                photos = list_photos(d)
                if not photos:
                    continue
                if d.name in UNKNOWN_NAMES:
                    unknown_tests.extend(photos)
                    continue
                rng.shuffle(photos)
                n_test = max(1, int(len(photos) * TEST_RATIO))
                test_ph, train_ph = photos[:n_test], photos[n_test:]
                vecs = []
                for p in train_ph:
                    try:
                        v = self._feature_from_path(p)
                    except Exception:
                        v = None
                    if v is not None:
                        vecs.append(v)
                if not vecs:
                    continue
                gallery[d.name] = Fn.normalize(torch.stack(vecs).mean(0), dim=0)
                tests.extend((p, d.name) for p in test_ph)
            correct = total = detect_fail = 0
            per = {n: [0, 0] for n in gallery}
            for p, true_n in tests:
                try:
                    v = self._feature_from_path(p)
                except Exception:
                    v = None
                if v is None:
                    detect_fail += 1
                    continue
                total += 1
                per[true_n][1] += 1
                scores = {n: float(torch.dot(v, g).item()) for n, g in gallery.items()}
                pred = max(scores, key=scores.get)
                if pred == true_n:
                    correct += 1
                    per[true_n][0] += 1
            rejected = unknown_total = 0
            for p in unknown_tests:
                try:
                    v = self._feature_from_path(p)
                except Exception:
                    v = None
                if v is None:
                    continue
                unknown_total += 1
                scores = {n: float(torch.dot(v, g).item()) for n, g in gallery.items()}
                if max(scores.values()) < self.threshold:
                    rejected += 1
            st.update({
                "acc": correct / total if total else 0.0,
                "per_class": {n: {"correct": c, "total": t} for n, (c, t) in per.items() if t},
                "unknown_reject": (rejected / unknown_total) if unknown_total else None,
                "test_total": total,
                "unknown_total": unknown_total,
                "detect_fail": detect_fail,
            })
        except Exception as e:
            st["error"] = "%s: %s" % (type(e).__name__, e)
        finally:
            st["running"] = False
            st["done"] = True

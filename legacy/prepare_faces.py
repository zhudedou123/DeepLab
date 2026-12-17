# -*- coding: utf-8 -*-
"""
照片整理小工具（人脸识别项目专用）
把散乱的原始照片，自动整理成 face_data 需要的格式（输出到 deep_lab/data/face_data）：
    统一转成 .jpg、按人分文件夹、从 01.jpg 开始编号

★ 只需要改下面两个路径，然后直接运行 ★
    SRC_ROOT = "D:/photos"     ← 你的原始照片在哪个文件夹
    DST_ROOT = 默认已填好       ← 输出到 face_data（也可以改成别的）

两种模式（程序自动判断）：
    模式 A：原文件夹里有子文件夹（每个子文件夹 = 一个人）
            D:/photos/张三/IMG_001.png  →  face_data/张三/01.jpg
    模式 B：原文件夹里直接全是照片（整批算一个人）
            D:/photos/IMG_001.png  →  face_data/01.jpg
"""
import os
import sys
from pathlib import Path

from PIL import Image, ImageOps

# ================= 只需要改这里 =================
SRC_ROOT = "D:\photos"                                        # 原文件夹（你的照片）
DST_ROOT = str(Path(__file__).resolve().parent.parent / "deep_lab" / "data" / "face_data")  # 目标文件夹（默认 deep_lab/data/face_data）
# ================================================

SUPPORTED = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".gif"}


def to_wsl_path(p: str) -> str:
    """把 Windows 风格路径 D:/xxx 转成 WSL 路径 /mnt/d/xxx（在 Windows 上则原样）"""
    if os.name == "nt":
        return p
    p = p.replace("\\", "/")
    if len(p) >= 2 and p[1] == ":":
        p = "/mnt/" + p[0].lower() + p[2:]
    return p


def process_one_folder(src_dir: Path, dst_dir: Path) -> int:
    """把一个文件夹里的所有图片转成 jpg 并按 01、02... 编号，放到 dst_dir"""
    dst_dir.mkdir(parents=True, exist_ok=True)
    photos = []
    for p in sorted(src_dir.iterdir()):
        if p.suffix.lower() in SUPPORTED:
            photos.append(p)
        elif p.suffix.lower() == ".heic":
            print(f"  [跳过] {p.name}：HEIC 是 iPhone 格式，请先转成 jpg")
        elif p.is_file():
            print(f"  [跳过] {p.name}：不是图片")
    n = 0
    for i, p in enumerate(photos, 1):
        try:
            img = Image.open(p)
            img = ImageOps.exif_transpose(img)   # 自动纠正手机照片的旋转
            img = img.convert("RGB")
            out = dst_dir / f"{i:02d}.jpg"
            img.save(out, "JPEG", quality=95)
            n += 1
        except Exception as e:
            print(f"  [失败] {p.name}：{e}")
    return n


def main():
    src = Path(to_wsl_path(SRC_ROOT))
    dst = Path(to_wsl_path(DST_ROOT))
    if not src.exists():
        print(f"✗ 原文件夹不存在：{SRC_ROOT}")
        print("  请把 SRC_ROOT 改成你的照片所在的真实路径。")
        return
    dst.mkdir(parents=True, exist_ok=True)

    sub_dirs = [p for p in src.iterdir() if p.is_dir()]
    if sub_dirs:
        # 模式 A：每个子文件夹 = 一个人
        total = 0
        for person_dir in sorted(sub_dirs):
            out_dir = dst / person_dir.name
            print(f"处理 [{person_dir.name}] ...")
            n = process_one_folder(person_dir, out_dir)
            print(f"  -> {out_dir}  共 {n} 张")
            total += n
        print(f"\n全部完成，共处理 {total} 张。现在可以直接运行 face_recog.py 了！")
    else:
        # 模式 B：整批算一个人
        name = dst.name
        print(f"原文件夹下没有子文件夹，整批照片算作一个人（人名 = {name}）")
        if dst.name == "face_data":
            print("  提示：建议把 DST_ROOT 改成 face_data/人名，例如 deep_lab/data/face_data/张三")
        n = process_one_folder(src, dst)
        print(f"\n完成，共 {n} 张。现在可以直接运行 face_recog.py 了！")


if __name__ == "__main__":
    if len(sys.argv) >= 3:
        SRC_ROOT, DST_ROOT = sys.argv[1], sys.argv[2]
    main()

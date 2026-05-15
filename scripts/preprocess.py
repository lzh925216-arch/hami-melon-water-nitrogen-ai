"""
数据预处理脚本
- 叶片图像: 裁切/缩放/光照校正/数据增强
- 传感器数据: 时序对齐/缺失值填充/滑动窗口
- 标签生成: 从4×4处理参数生成弱监督标签
"""

import cv2
import numpy as np
from pathlib import Path
import pandas as pd
import json
from config import *


# ═══════════════════════════════
# 叶片图像预处理
# ═══════════════════════════════

def histogram_equalization(img):
    """自适应直方图均衡化——田间光照校正"""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)


def quality_check(img):
    """图像质量检测: 返回 (合格, 问题描述)"""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    if laplacian_var < 50:
        return False, f"模糊 (Laplacian var={laplacian_var:.1f})"

    mean_brightness = gray.mean()
    if mean_brightness < 30 or mean_brightness > 225:
        return False, f"曝光异常 (mean={mean_brightness:.0f})"

    return True, "OK"


def preprocess_leaf(image_path, output_dir, do_augment=False):
    """
    叶片预处理流水线:
    1. 读取 → 2. 质检 → 3. 光照校正 → 4. 缩放 → 5. (可选)增强
    """
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(str(image_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    ok, msg = quality_check(img)
    if not ok:
        return {"status": "rejected", "reason": msg}

    img = histogram_equalization(img)
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

    output_path = output_dir / f"{image_path.stem}_proc.jpg"
    cv2.imwrite(str(output_path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    results = [{"path": str(output_path), "augmented": False}]

    if do_augment:
        augmented = augment_image(img)
        for i, aug_img in enumerate(augmented):
            aug_path = output_dir / f"{image_path.stem}_aug{i}.jpg"
            cv2.imwrite(str(aug_path), cv2.cvtColor(aug_img, cv2.COLOR_RGB2BGR))
            results.append({"path": str(aug_path), "augmented": True})

    return {"status": "ok", "files": results}


def augment_image(img):
    """数据增强: 模拟田间光照和拍摄角度变化"""
    import albumentations as A
    transform = A.Compose([
        A.Rotate(limit=15, p=0.5),
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.15, p=0.8),
        A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=20, p=0.5),
        A.RandomShadow(shadow_roi=(0, 0.3, 1, 1), p=0.3),
    ])
    augmented = []
    for _ in range(4):  # 每张生成4个增强版本
        aug = transform(image=img)["image"]
        augmented.append(aug)
    return augmented


# ═══════════════════════════════
# 传感器数据预处理
# ═══════════════════════════════

def load_sensor_csv(csv_path):
    """
    读取传感器CSV文件
    列: timestamp, plot_id, depth, moisture, temperature, ec
    """
    df = pd.read_csv(csv_path, parse_dates=["timestamp"])
    df = df.sort_values(["plot_id", "depth", "timestamp"])
    return df


def resample_sensor(df, freq="1h"):
    """重采样到每小时均值"""
    return (df.set_index("timestamp")
            .groupby(["plot_id", "depth"])
            .resample(freq)
            .mean(numeric_only=True)
            .reset_index())


def build_sensor_window(df, plot_id, before_timestamp, window_hours=SENSOR_WINDOW_HOURS):
    """
    构建以 before_timestamp 为终点的滑动窗口 (3层深度 × 窗口小时数)
    返回: np.ndarray shape (3, window_hours)
    """
    start = before_timestamp - pd.Timedelta(hours=window_hours)
    mask = (
        (df["plot_id"] == plot_id)
        & (df["timestamp"] >= start)
        & (df["timestamp"] <= before_timestamp)
    )
    sub = df[mask]
    window = []
    for depth in SENSOR_DEPTHS:
        vals = sub[sub["depth"] == depth].set_index("timestamp")["moisture"]
        vals = vals.resample("1h").mean().interpolate().fillna(method="bfill")
        # 截断/填充到固定长度
        arr = vals.values[-window_hours:]
        if len(arr) < window_hours:
            arr = np.pad(arr, (window_hours - len(arr), 0), mode="edge")
        window.append(arr)
    return np.array(window, dtype=np.float32)


# ═══════════════════════════════
# 标签生成 (弱监督)
# ═══════════════════════════════

def plot_id_to_labels(plot_id):
    """从小区编号解析水氮等级"""
    # WxNy_Rz → water=x, nitrogen=y
    parts = plot_id.split("_")[0]  # WxNy
    w = int(parts[1])
    n = int(parts[3])
    return w, n


def generate_label_file(output_path=DATA_LABELS / "labels.json"):
    """生成48个小区的标签映射文件"""
    labels = {}
    for w in range(4):
        for n in range(4):
            for r in REPLICATES:
                plot_id = f"W{w}N{n}_R{r}"
                labels[plot_id] = {
                    "water_level": w,
                    "nitrogen_level": n,
                    "irrigation_mm": WATER_LEVELS[w]["irrigation_mm"],
                    "nitrogen_kgha": NITROGEN_LEVELS[n]["amount_kgha"],
                    "water_name": WATER_LEVELS[w]["name"],
                    "nitrogen_name": NITROGEN_LEVELS[n]["name"],
                }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(labels, f, ensure_ascii=False, indent=2)
    print(f"标签文件已生成: {output_path} ({len(labels)} 个小区)")
    return labels


if __name__ == "__main__":
    generate_label_file()

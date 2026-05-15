"""
配置文件 — 试验参数、模型超参数、路径
"""

from pathlib import Path

# ═══ 项目路径 ═══
ROOT = Path(__file__).resolve().parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_SENSOR = ROOT / "data" / "sensor"
DATA_LABELS = ROOT / "data" / "labels"
OUTPUT_WEIGHTS = ROOT / "outputs" / "weights"
OUTPUT_LOGS = ROOT / "outputs" / "logs"
OUTPUT_REPORTS = ROOT / "outputs" / "reports"

# ═══ 4×4 水氮试验设计 ═══
WATER_LEVELS = {
    0: {"name": "重度亏缺", "fc_pct": 40, "irrigation_mm": 160},
    1: {"name": "轻度亏缺", "fc_pct": 60, "irrigation_mm": 280},
    2: {"name": "正常灌溉", "fc_pct": 80, "irrigation_mm": 400},
    3: {"name": "充分灌溉", "fc_pct": 100, "irrigation_mm": 520},
}

NITROGEN_LEVELS = {
    0: {"name": "不施氮", "amount_kgha": 0},
    1: {"name": "低氮", "amount_kgha": 120},
    2: {"name": "中氮", "amount_kgha": 240},
    3: {"name": "过量施氮", "amount_kgha": 360},
}

TREATMENTS = []  # 16个处理
for w in range(4):
    for n in range(4):
        TREATMENTS.append(f"W{w}N{n}")

REPLICATES = [1, 2, 3]  # 3次重复
N_PLOTS = 48             # 16×3

GROWTH_STAGES = ["seedling", "vine", "fruit_set", "bulking", "maturity"]

# ═══ 传感器 ═══
SENSOR_DEPTHS = ["10cm", "20cm", "40cm"]
SENSOR_SAMPLE_RATE_MIN = 15       # 采样间隔 (分钟)
SENSOR_WINDOW_HOURS = 168         # 取最近7天 (小时)

# ═══ 图像 ═══
IMAGE_SIZE = 384
IMAGE_MEAN = [0.485, 0.456, 0.406]
IMAGE_STD = [0.229, 0.224, 0.225]

# ═══ 模型 ═══
MODEL = {
    "backbone": "efficientnet_b4",
    "pretrained": True,
    "feature_dim": 512,
    "lambda_contrastive": 0.1,    # 对比正则化权重
    "batch_size": 16,
    "epochs": 80,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "lr_scheduler": "cosine",
    "warmup_epochs": 5,
    "num_workers": 4,
}

LCPF = {
    "sensor_hidden": 128,
    "lambda_contrast": 0.05,      # 分层对比损失权重
    "batch_size": 8,
    "epochs": 60,
    "lr": 5e-4,
    "weight_decay": 1e-4,
}

# ═══ 数据划分 ═══
# 按小区划分防止数据泄漏
TRAIN_SPLIT = 0.7
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15

"""
批量推理: 巡检全部小区
用法: python models/batch_inference.py --date 2026-05-15
"""

import argparse
import json
import sys
from pathlib import Path
from datetime import date

# 项目根路径
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.inference import infer


def get_pending_images(date_str):
    """从 data/raw/ 获取指定日期待推理的图像列表"""
    raw_dir = PROJECT_ROOT / "data" / "raw" / date_str
    if not raw_dir.exists():
        print(f"[WARN] 目录不存在: {raw_dir}")
        return []

    images = []
    for img_path in sorted(raw_dir.glob("*.jpg")):
        # 文件名约定: WxNy_Rz_序号.jpg → 解析小区编号
        stem = img_path.stem
        parts = stem.split("_")
        if len(parts) >= 3:
            plot_id = f"{parts[0]}_{parts[1]}_{parts[2]}"
        else:
            plot_id = "unknown"
        images.append({"path": str(img_path), "plot_id": plot_id})
    return images


def run_batch(date_str, model_path="outputs/weights/best.pth"):
    images = get_pending_images(date_str)
    if not images:
        print(f"[INFO] {date_str} 无待推理图像")
        return []

    results = []
    for item in images:
        try:
            r = infer(item["path"], item["plot_id"], model_path)
            results.append(r)
            print(f"  {item['plot_id']}: 水{r['water_stress']['level']}/氮{r['nitrogen_stress']['level']}")
        except Exception as e:
            print(f"[ERR] {item['plot_id']}: {e}")
            results.append({"plot_id": item["plot_id"], "error": str(e)})

    # 保存结果
    out_path = PROJECT_ROOT / "outputs" / "reports" / f"batch_{date_str}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n[OK] 结果已保存至 {out_path}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default=str(date.today()), help="日期 YYYY-MM-DD")
    parser.add_argument("--model", default="outputs/weights/best.pth")
    args = parser.parse_args()

    run_batch(args.date, args.model)

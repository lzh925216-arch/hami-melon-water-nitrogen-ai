"""
单张叶片图像推理脚本
用法: python models/inference.py --image path/to/leaf.jpg --plot W1N2_R1
"""

import argparse
import torch
from pathlib import Path
from dual_head_classifier import DualHeadClassifier


def load_model(weight_path, device="cpu"):
    model = DualHeadClassifier()
    state = torch.load(weight_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def preprocess_image(image_path):
    """叶片图像预处理: 裁切/缩放/归一化"""
    import cv2
    import numpy as np
    from torchvision import transforms

    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"无法读取图像: {image_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((384, 384)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    return transform(img).unsqueeze(0)


STRESS_NAMES = {0: "无胁迫", 1: "轻度", 2: "中度", 3: "重度"}


def infer(image_path, plot_id, model_path="outputs/weights/best.pth"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(model_path, device)
    img_tensor = preprocess_image(image_path).to(device)

    with torch.no_grad():
        water_logits, nitrogen_logits = model(img_tensor)
        water_probs = torch.softmax(water_logits, dim=1)
        nitrogen_probs = torch.softmax(nitrogen_logits, dim=1)
        w_level = water_probs.argmax(dim=1).item()
        w_conf = water_probs.max(dim=1).values.item()
        n_level = nitrogen_probs.argmax(dim=1).item()
        n_conf = nitrogen_probs.max(dim=1).values.item()

    return {
        "plot_id": plot_id,
        "water_stress": {"level": w_level, "name": STRESS_NAMES[w_level], "confidence": round(w_conf, 3)},
        "nitrogen_stress": {"level": n_level, "name": STRESS_NAMES[n_level], "confidence": round(n_conf, 3)},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="叶片图像路径")
    parser.add_argument("--plot", default="unknown", help="小区编号")
    parser.add_argument("--model", default="outputs/weights/best.pth")
    args = parser.parse_args()

    result = infer(args.image, args.plot, args.model)
    print(result)

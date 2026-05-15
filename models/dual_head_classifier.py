"""
双头解耦分类网络 — 水氮胁迫视觉解耦识别
Dual-Head Decoupled Classifier with Contrastive Regularization Loss

输入: 哈密瓜叶片 RGB (384×384×3)
输出: 水分胁迫 0-3 级 + 氮素胁迫 0-3 级
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class DualHeadClassifier(nn.Module):
    """共享 backbone + 双分类头 + 对比正则化损失"""

    def __init__(self, backbone_name="efficientnet_b4", pretrained=True, feature_dim=512):
        super().__init__()
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0)
        backbone_out = self.backbone.num_features  # EfficientNet-B4 → 1792

        # 共享 neck
        self.shared_fc = nn.Sequential(
            nn.Linear(backbone_out, feature_dim),
            nn.BatchNorm1d(feature_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
        )

        # 水分胁迫分类头
        self.water_head = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 4),
        )

        # 氮素胁迫分类头
        self.nitrogen_head = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 4),
        )

        self.water_feat = None   # 水分头倒数第二层特征（用于对比损失）
        self.nitrogen_feat = None  # 氮素头倒数第二层特征

    def forward(self, x):
        x = self.backbone(x)              # (B, 1792)
        feat = self.shared_fc(x)          # (B, 512)

        # 水分分支
        w = self.water_head[:-1](feat)    # (B, 256) before dropout
        self.water_feat = w
        water_logits = self.water_head[-1](w)  # (B, 4)

        # 氮素分支
        n = self.nitrogen_head[:-1](feat)
        self.nitrogen_feat = n
        nitrogen_logits = self.nitrogen_head[-1](n)  # (B, 4)

        return water_logits, nitrogen_logits


def contrastive_regularization_loss(water_feat, nitrogen_feat,
                                     water_labels, nitrogen_labels, temperature=0.07):
    """
    对比正则化损失: 同水异氮→水分维度接近, 同氮异水→氮素维度接近
    """
    B = water_feat.size(0)
    device = water_feat.device

    # L2 normalize
    w_norm = F.normalize(water_feat, dim=1)
    n_norm = F.normalize(nitrogen_feat, dim=1)

    # 水分相似度矩阵: 同水等级=正样本对
    w_sim = torch.matmul(w_norm, w_norm.T) / temperature  # (B, B)
    w_mask = (water_labels.unsqueeze(0) == water_labels.unsqueeze(1)).float()
    w_mask.fill_diagonal_(0)

    # 氮素相似度矩阵
    n_sim = torch.matmul(n_norm, n_norm.T) / temperature
    n_mask = (nitrogen_labels.unsqueeze(0) == nitrogen_labels.unsqueeze(1)).float()
    n_mask.fill_diagonal_(0)

    def info_nce(sim, pos_mask):
        """简化 InfoNCE"""
        pos_sum = (torch.exp(sim) * pos_mask).sum(dim=1)
        neg_sum = (torch.exp(sim) * (1 - pos_mask)).sum(dim=1)
        valid = pos_mask.sum(dim=1) > 0
        if valid.sum() == 0:
            return torch.tensor(0.0, device=device)
        loss = -torch.log(pos_sum[valid] / (pos_sum[valid] + neg_sum[valid] + 1e-8))
        return loss.mean()

    loss_w = info_nce(w_sim, w_mask)
    loss_n = info_nce(n_sim, n_mask)

    return loss_w + loss_n


class DualHeadLoss(nn.Module):
    """总损失 = 交叉熵(水分) + 交叉熵(氮素) + λ × 对比正则化"""

    def __init__(self, lambda_contrastive=0.1):
        super().__init__()
        self.lambda_contrastive = lambda_contrastive
        self.ce = nn.CrossEntropyLoss()

    def forward(self, water_logits, nitrogen_logits, water_labels, nitrogen_labels,
                water_feat=None, nitrogen_feat=None):
        loss_ce_w = self.ce(water_logits, water_labels)
        loss_ce_n = self.ce(nitrogen_logits, nitrogen_labels)

        total = loss_ce_w + loss_ce_n

        if water_feat is not None and nitrogen_feat is not None and self.lambda_contrastive > 0:
            loss_contrast = contrastive_regularization_loss(
                water_feat, nitrogen_feat, water_labels, nitrogen_labels
            )
            total = total + self.lambda_contrastive * loss_contrast
            return total, loss_ce_w, loss_ce_n, loss_contrast

        return total, loss_ce_w, loss_ce_n, torch.tensor(0.0)

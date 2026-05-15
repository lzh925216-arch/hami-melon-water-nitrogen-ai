"""
LCPF-Net — 松耦合渐进式多模态融合网络
Loosely-Coupled Progressive Fusion Network

图像分支: EfficientNet-B4 提取叶片视觉特征 (保留 shallow/mid/deep 三层)
传感器分支: 1D-CNN + BiLSTM 提取土壤时序特征
融合方式: 三层交叉注意力 + 逐层对比损失
输出: 灌水量(mm) + 追氮量(kg/ha)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


# ═══════════════════════════════════════════
# 传感器分支: 1D-CNN + BiLSTM
# ═══════════════════════════════════════════
class SensorEncoder(nn.Module):
    """
    输入: (B, channels, seq_len) e.g. (B, 3, 168) — 3层深度×168小时
    输出: (B, 128) 时序特征
    """
    def __init__(self, in_channels=3, hidden=128, lstm_layers=2):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(32), nn.ReLU(inplace=True),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(64), nn.ReLU(inplace=True),
            nn.Conv1d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(128), nn.ReLU(inplace=True),
        )
        self.lstm = nn.LSTM(128, hidden, num_layers=lstm_layers,
                            batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden * 2, hidden)

    def forward(self, x):
        x = self.conv(x)              # (B, 128, T')
        x = x.permute(0, 2, 1)        # (B, T', 128)
        _, (h_n, _) = self.lstm(x)     # h_n: (4, B, 128)
        h = torch.cat([h_n[-2], h_n[-1]], dim=1)  # (B, 256)
        return self.fc(h)             # (B, 128)


# ═══════════════════════════════════════════
# 交叉注意力模块
# ═══════════════════════════════════════════
class CrossAttentionFusion(nn.Module):
    """图像特征作 Query, 传感器特征作 Key/Value"""
    def __init__(self, img_dim, sensor_dim=128, num_heads=4):
        super().__init__()
        self.attn = nn.MultiheadAttention(img_dim, num_heads, batch_first=True)
        self.sensor_proj = nn.Linear(sensor_dim, img_dim)
        self.norm = nn.LayerNorm(img_dim)

    def forward(self, img_feat, sensor_feat):
        """
        img_feat:  (B, N, img_dim)     图像 patch/token 特征
        sensor_feat: (B, sensor_dim)    传感器全局特征
        """
        K_V = self.sensor_proj(sensor_feat).unsqueeze(1)  # (B, 1, img_dim)
        fused, _ = self.attn(img_feat, K_V, K_V)
        return self.norm(fused + img_feat)


# ═══════════════════════════════════════════
# LCPF-Net 主网络
# ═══════════════════════════════════════════
class LCPFNet(nn.Module):
    """
    三阶段渐进融合:
      Stage 1 — shallow (纹理)  → 交叉注意力
      Stage 2 — mid    (形态)  → 交叉注意力
      Stage 3 — deep   (语义)  → 交叉注意力
    三层融合特征拼接 → 回归头输出灌水量+追氮量
    """

    def __init__(self, backbone_name="efficientnet_b4", pretrained=True, sensor_hidden=128):
        super().__init__()
        # 图像 backbone (保留中间层特征)
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained,
                                           features_only=True, out_indices=(1, 2, 3))
        # EfficientNet-B4 feature_only out_indices → channels: [24, 32, 56] 实际因版本而异
        # 此处使用自适应方案
        backbone_info = self.backbone.feature_info
        self.img_dims = [bi["num_chs"] for bi in backbone_info]

        # 传感器编码器
        self.sensor_encoder = SensorEncoder(hidden=sensor_hidden)

        # 三层交叉注意力融合
        self.fusion_shallow = CrossAttentionFusion(self.img_dims[0], sensor_hidden)
        self.fusion_mid = CrossAttentionFusion(self.img_dims[1], sensor_hidden)
        self.fusion_deep = CrossAttentionFusion(self.img_dims[2], sensor_hidden)

        # 融合后投影 (压缩空间维度)
        self.proj_shallow = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.proj_mid = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.proj_deep = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())

        fused_total_dim = sum(self.img_dims)

        # 回归头
        self.reg_head = nn.Sequential(
            nn.Linear(fused_total_dim, 256),
            nn.BatchNorm1d(256), nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128), nn.ReLU(inplace=True), nn.Dropout(0.3),
        )
        self.irrigation_head = nn.Linear(128, 1)   # 灌水量 (mm)
        self.nitrogen_head = nn.Linear(128, 1)     # 追氮量 (kg/ha)

        # 存储中间特征用于分层对比损失
        self.feat_shallow = None
        self.feat_mid = None
        self.feat_deep = None

    def forward(self, image, sensor_seq):
        """
        image:      (B, 3, H, W)
        sensor_seq: (B, channels, seq_len)  e.g. (B, 3, 168)
        """
        # 图像特征提取
        img_features = self.backbone(image)  # list of (B, C, H, W)
        f_shallow, f_mid, f_deep = img_features

        # 传感器特征
        sensor_feat = self.sensor_encoder(sensor_seq)  # (B, 128)

        # 三层渐进融合
        B, C_s, H_s, W_s = f_shallow.shape
        f_s_flat = f_shallow.flatten(2).permute(0, 2, 1)   # (B, H*W, C)
        f_s_fused = self.fusion_shallow(f_s_flat, sensor_feat)  # (B, H*W, C)
        self.feat_shallow = f_s_fused.mean(dim=1)  # (B, C) for contrastive loss

        B, C_m, H_m, W_m = f_mid.shape
        f_m_flat = f_mid.flatten(2).permute(0, 2, 1)
        f_m_fused = self.fusion_mid(f_m_flat, sensor_feat)
        self.feat_mid = f_m_fused.mean(dim=1)

        B, C_d, H_d, W_d = f_deep.shape
        f_d_flat = f_deep.flatten(2).permute(0, 2, 1)
        f_d_fused = self.fusion_deep(f_d_flat, sensor_feat)
        self.feat_deep = f_d_fused.mean(dim=1)

        # 池化 + 拼接
        # recover spatial shape for pooling
        f_s_2d = f_s_fused.permute(0, 2, 1).view(B, C_s, H_s, W_s)
        f_m_2d = f_m_fused.permute(0, 2, 1).view(B, C_m, H_m, W_m)
        f_d_2d = f_d_fused.permute(0, 2, 1).view(B, C_d, H_d, W_d)

        p_s = self.proj_shallow(f_s_2d)
        p_m = self.proj_mid(f_m_2d)
        p_d = self.proj_deep(f_d_2d)

        fused = torch.cat([p_s, p_m, p_d], dim=1)

        # 回归
        h = self.reg_head(fused)
        irrigation = self.irrigation_head(h).squeeze(-1)   # (B,)
        nitrogen = self.nitrogen_head(h).squeeze(-1)       # (B,)

        return irrigation, nitrogen


# ═══════════════════════════════════════════
# 分层对比损失 (跨模态对齐)
# ═══════════════════════════════════════════
def hierarchical_contrastive_loss(img_feats, sensor_feat, temperature=0.07):
    """
    img_feats: list of (B, C) from shallow/mid/deep
    sensor_feat: (B, 128)
    每层计算图像-传感器跨模态对比 + 三层间层级一致性
    """
    total_loss = 0.0
    for img_f in img_feats:
        # L2 normalize
        a = F.normalize(img_f, dim=1)
        b = F.normalize(sensor_feat, dim=1)
        # 跨模态对比: 对角线为正样本对
        sim = torch.matmul(a, b.T) / temperature  # (B, B)
        labels = torch.arange(sim.size(0), device=sim.device)
        loss = F.cross_entropy(sim, labels)
        total_loss += loss
    return total_loss / len(img_feats)


class LCPFLoss(nn.Module):
    """总损失 = MSE(灌水) + MSE(追氮) + λ × 分层对比"""

    def __init__(self, lambda_contrast=0.05):
        super().__init__()
        self.lambda_contrast = lambda_contrast
        self.mse = nn.MSELoss()

    def forward(self, pred_irr, pred_n, true_irr, true_n,
                img_feats=None, sensor_feat=None):
        loss_irr = self.mse(pred_irr, true_irr)
        loss_n = self.mse(pred_n, true_n)
        total = loss_irr + loss_n

        if img_feats is not None and sensor_feat is not None and self.lambda_contrast > 0:
            loss_contrast = hierarchical_contrastive_loss(img_feats, sensor_feat)
            total = total + self.lambda_contrast * loss_contrast
            return total, loss_irr, loss_n, loss_contrast

        return total, loss_irr, loss_n, torch.tensor(0.0)

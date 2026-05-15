# 哈密瓜水氮胁迫智能诊断与决策系统

基于深度视觉与多模态融合的哈密瓜水氮胁迫诊断，4×4水氮双因子大田试验（16处理×3重复=48小区）。

## 项目结构

```
data/raw/          — 原始叶片RGB图像
data/processed/    — 预处理后图像
data/sensor/       — 土壤传感器CSV导出
data/labels/       — 标注文件 (JSON/CSV)
models/            — 双头分类网络 + LCPF-Net多模态融合
notebooks/         — Jupyter探索分析
outputs/weights/   — 模型权重
outputs/reports/   — Agent生成的诊断报告
sql/               — 数据库建表SQL
scripts/           — 数据预处理/批处理脚本
paper/             — 论文手稿与图表
```

## 三个自定义 Agent Skill

| Skill | 触发 | 功能 |
|-------|------|------|
| `/leaf-diagnosis` | 提供叶片图片路径 | 水氮胁迫等级诊断 + 传感器交叉验证 |
| `/irrigation-decision` | 每日定时/手动 | 48小区巡检 + 灌水追氮决策排序 |
| `/field-query` | 自然语言提问 | 交互式查询任意小区/处理状态 |

## MCP 数据连接

- PostgreSQL → 试验元数据、标签、产量品质
- InfluxDB → 土壤水分/温度/EC时序、气象站

## 关键约束

- 期刊目标: Computers and Electronics in Agriculture
- 试验已布设传感器: TEROS 12 @ 10/20/40cm
- 叶片图像: 手机拍摄RGB, 白色背景板, 固定距离

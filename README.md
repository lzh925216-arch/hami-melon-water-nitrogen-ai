# 哈密瓜水氮胁迫智能诊断与决策系统

基于**深度视觉 + 多模态融合 + AI Agent** 的哈密瓜水氮胁迫智能诊断系统。

大田 4×4 水氮双因子试验（16 处理 × 3 重复 = 48 小区），从"拍一张叶片照片"到"可解释的灌溉施肥决策"的完整闭环。

## 核心创新点

1. **水氮视觉解耦识别** — 双头分类网络 + 对比正则化损失，16 种水氮组合细粒度区分
2. **LCPF-Net 多模态渐进式融合** — 三层交叉注意力融合图像+传感器，消融4种策略
3. **AI Agent 可解释决策闭环** — 推理溯源链，模型输出→可执行水肥管理建议

## 项目结构

```
├── models/              # 深度学习模型
│   ├── dual_head_classifier.py   # 双头解耦分类网络
│   ├── lcpf_net.py               # 渐进式多模态融合网络
│   ├── inference.py              # 单张叶片推理
│   └── batch_inference.py        # 48小区批量巡检
├── scripts/             # 数据预处理 & 训练脚本
├── sql/                 # PostgreSQL + InfluxDB 建表语句
├── .claude/             # Claude Code Agent Skills
│   ├── skills/          # 三个自定义 Skill
│   └── agents/          # Code Reviewer Agent
├── paper/               # 论文大纲
├── docker-compose.yml   # 一键启动数据库环境
└── .mcp.json            # MCP Server 配置
```

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 启动数据库
docker compose up -d

# 3. 生成标签文件
python scripts/preprocess.py

# 4. 在 Claude Code 中打开项目，使用 /leaf-diagnosis /irrigation-decision /field-query
```

## 目标期刊

Computers and Electronics in Agriculture

## License

MIT

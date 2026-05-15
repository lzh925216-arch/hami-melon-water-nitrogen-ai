#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""生成项目总结 Word 文档"""

from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def H(doc, text, level=1):
    return doc.add_heading(text, level=level)


def P(doc, text, bold=False, italic=False, size=11):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = bold
    run.italic = italic
    run.font.size = Pt(size)
    run.font.name = '微软雅黑'
    return p


def T(doc, headers, rows):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = 'Light Grid Accent 1'
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(headers):
        table.rows[0].cells[i].text = h
        for pp in table.rows[0].cells[i].paragraphs:
            pp.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in pp.runs:
                run.bold = True
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            table.rows[r + 1].cells[c].text = str(val)
    doc.add_paragraph()
    return table


def main():
    doc = Document()

    # ═══ 标题 ═══
    title = doc.add_heading('哈密瓜水氮胁迫智能诊断与决策系统', level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    P(doc, '基于深度视觉与多模态融合的 AI Agent 驱动精准水肥管理', italic=True, size=12)
    doc.add_paragraph()

    # ═══ 1. 项目概述 ═══
    H(doc, '一、项目概述')
    P(doc, (
        '针对大田哈密瓜水肥管理中缺水缺氮症状难以早期发现、难以精准区分的核心痛点，'
        '本项目构建了一套基于深度学习叶片图像识别 + 土壤传感器融合 + AI Agent 决策引擎的智能诊断系统。'
        '以大田 4×4 水氮双因子试验（16 处理 × 3 重复 = 48 小区）'
        '为数据来源与验证平台，实现从拍一张叶片照片到可解释的灌溉施肥决策的完整闭环。'
    ))

    # ═══ 2. 技术架构 ═══
    H(doc, '二、系统总体架构')
    P(doc, '系统采用三层递进架构：感知层 → 模型层 → Agent 决策层', bold=True)

    H(doc, '2.1 多源感知数据层', level=2)
    T(doc,
        ['数据类型', '设备/来源', '规格', '频率'],
        [
            ['叶片 RGB 图像', '手机/相机', '384px, 白色背景板, 固定距离40cm', '每生育期 x 每处理 x 3株'],
            ['土壤水分/温度/EC', 'TEROS 12 传感器', '10cm / 20cm / 40cm 三层', '每15分钟'],
            ['微型气象站', '田间气象站', '辐射/温湿度/风速/降雨', '每小时'],
            ['破坏性取样 (金标准)', '实验室测定', '叶面积/生物量/植株氮含量/叶片水势', '每生育期'],
            ['产量与品质', '收获期测定', '单果重/中心糖度/商品果率', '收获期'],
        ]
    )

    H(doc, '2.2 深度学习模型层', level=2)
    P(doc, (
        '模型层包含两个核心网络：\n'
        '① 双头解耦分类网络 — 输入叶片 RGB，输出水分胁迫等级 (0-3) 和氮素胁迫等级 (0-3)\n'
        '② LCPF-Net 多模态融合网络 — 输入叶片图像 + 传感器时序，'
        '输出建议灌水量 (mm) 和追氮量 (kg/ha)'
    ))

    H(doc, '2.3 AI Agent 决策层', level=2)
    T(doc,
        ['Agent', '触发方式', '输入', '输出'],
        [
            ['叶片诊断 Agent\n/leaf-diagnosis', '手动上传图片',
             '叶片RGB + 小区编号',
             '水氮胁迫等级 + 置信度 + 传感器交叉验证 + 诊断报告'],
            ['灌溉决策 Agent\n/irrigation-decision', '每日定时/手动',
             '48小区最新数据',
             '优先干预排序清单 + 灌水追氮量推荐 + 风险预警'],
            ['田间查询 Agent\n/field-query', '自然语言提问',
             '任意查询语句',
             '对比分析/趋势判断/预测 → 结构化报告'],
        ]
    )

    # ═══ 3. 试验设计 ═══
    H(doc, '三、4×4 水氮双因子试验设计')
    P(doc, '裂区设计，16 个处理 × 3 次重复 = 48 个小区，每个小区为独立灌水施肥单元。', bold=True)
    T(doc,
        ['', 'N0 (不施氮)', 'N1 (低氮 120 kg/ha)', 'N2 (中氮 240 kg/ha)', 'N3 (过量 360 kg/ha)'],
        [
            ['W0 (重度亏缺 40%FC)', 'W0N0', 'W0N1', 'W0N2', 'W0N3'],
            ['W1 (轻度亏缺 60%FC)', 'W1N0', 'W1N1', 'W1N2', 'W1N3'],
            ['W2 (正常灌溉 80%FC)', 'W2N0', 'W2N1', 'W2N2', 'W2N3'],
            ['W3 (充分灌溉 100%FC)', 'W3N0', 'W3N1', 'W3N2', 'W3N3'],
        ]
    )
    P(doc, 'FC = 田间持水量 (Field Capacity)。W0N0 为极端亏缺锚定点，W3N3 为奢侈处理参照。', size=9)

    # ═══ 4. 创新点 ═══
    H(doc, '四、三个核心创新点')

    H(doc, '创新点 1：水氮胁迫的视觉解耦识别', level=2)
    P(doc, (
        '【现有问题】缺水（叶片萎蔫、叶色变暗）和缺氮（叶片黄化、叶脉褪绿）'
        '在田间经常同时发生，传统图像分类无法区分水致氮亏缺与真氮亏缺。'
    ), bold=True)
    P(doc, (
        '【本文方案】\n'
        '• 双头解耦分类架构 (Dual-Head Decoupled Classification)：'
        '共享 EfficientNet-B4 backbone，分设水分头和氮素头，同步输出两个 4 级胁迫分类\n'
        '• 对比正则化损失 (Contrastive Regularization Loss)：'
        '强制同水分不同氮水平的叶片在特征空间中水分维度接近、氮维度分离（反之亦然）\n'
        '• 利用 4×4 全因子设计提供的 16 种水氮组合标签，让模型学到水、氮胁迫的独立视觉特征\n'
        '• 【创新性】首次在特征层面实现水氮解耦，可区分 16 种水氮组合的细粒度胁迫状态'
    ))

    H(doc, '创新点 2：松耦合多模态渐进式融合网络 (LCPF-Net)', level=2)
    P(doc, (
        '【现有问题】多数多模态融合将图像和传感器简单拼接，'
        '未考虑图像是瞬态快照、传感器是连续时序的时-空异构特性。'
    ), bold=True)
    P(doc, (
        '【本文方案】\n'
        '• 图像分支：EfficientNet-B4 保留 shallow/mid/deep 三层中间特征（纹理→形态→语义）\n'
        '• 传感器分支：1D-CNN + BiLSTM 提取三层土壤水分时序特征（168h 滑动窗口）\n'
        '• 三层交叉注意力融合：图像特征作 Query，传感器特征作 Key/Value，在三个层级分别融合\n'
        '• 分层对比损失：每个层级计算跨模态对比，确保融合不是表面的后期绑定\n'
        '• 消融实验对比 4 种融合策略（早融合/晚融合/单层注意力/LCPF-Net）\n'
        '• 【创新性】首次将分层交叉注意力机制引入作物胁迫多模态诊断'
    ))

    H(doc, '创新点 3：AI Agent 驱动的可解释决策闭环', level=2)
    P(doc, (
        '【现有问题】深度学习模型输出一个数字，'
        '农户和农技人员不知道为什么是这个建议、该不该信。'
    ), bold=True)
    P(doc, (
        '【本文方案】\n'
        '• 诊断 Agent：叶片图像推理 → 自动查询传感器数据交叉验证 '
        '→ 输出带置信度的诊断报告\n'
        '• 决策 Agent：48 小区每日自动巡检 → 胁迫排序 '
        '→ 多目标优化推荐灌水追氮量 → 风险预警\n'
        '• 交互 Agent：支持自然语言查询 → 自动翻译为模型调用链 → 结构化回答\n'
        '• 每个决策附带推理溯源链：列出图像依据 + 传感器依据 + 历史趋势\n'
        '• 【创新性】填补深度学习农业应用中可解释性与可操作性之间的鸿沟\n'
        '• 【实用性】将模型输出从一个数字升级为一份可执行的水肥管理建议'
    ))

    # ═══ 5. 数据库 ═══
    H(doc, '五、数据库设计')
    P(doc, (
        'PostgreSQL（试验元数据 + 标签 + 产量品质）+ InfluxDB（传感器时序数据），'
        '通过 MCP Server 让 Claude Code Agent 直接对话数据。'
    ), bold=True)
    T(doc,
        ['数据库', '表/Measurement', '内容', '用途'],
        [
            ['PostgreSQL', 'plots', '48小区试验设计参数', '小区元数据'],
            ['PostgreSQL', 'leaf_images', '叶片图像路径与拍摄信息', '图像管理'],
            ['PostgreSQL', 'destructive_samples', '破坏性取样数据', '金标准标签(训练目标)'],
            ['PostgreSQL', 'yield_quality', '产量与品质测定', '最终效果验证'],
            ['PostgreSQL', 'irrigation_fertilization_log', '灌溉施肥操作记录', '操作溯源'],
            ['PostgreSQL', 'ai_diagnosis_log', 'AI诊断与决策日志', '推理记录 + 效果追踪'],
            ['InfluxDB', 'soil_moisture', '三层土壤水分/温度/EC时序', '传感器交叉验证'],
            ['InfluxDB', 'weather_station', '田间气象数据', '风险预警输入'],
            ['InfluxDB', 'irrigation_events', '灌水事件时间戳', '灌水历史'],
        ]
    )

    # ═══ 6. Agent 工具链 ═══
    H(doc, '六、Claude Code Agent 工具链')
    T(doc,
        ['组件', '类型', '功能'],
        [
            ['/leaf-diagnosis', '自定义 Skill',
             '单张叶片 -> 水氮胁迫诊断报告(含传感器交叉验证+推理溯源)'],
            ['/irrigation-decision', '自定义 Skill',
             '48小区每日巡检 -> 优先干预排序+灌水追氮量推荐+风险预警'],
            ['/field-query', '自定义 Skill',
             '自然语言查询(对比/趋势/预测)+数据库自动检索+模型调用'],
            ['code-reviewer', '自定义 Agent (Haiku)',
             '审查 Python 代码，节省 Token 消耗'],
            ['InfluxDB MCP', 'MCP Server',
             '传感器时序数据自然语言查询'],
            ['PostgreSQL MCP', 'MCP Server',
             '试验数据自然语言查询'],
            ['Nature Skills', '已安装 Skill 套件',
             '论文写作/润色/图表/审稿回复(后续使用)'],
        ]
    )

    # ═══ 7. 验证指标 ═══
    H(doc, '七、预期验证指标体系')
    T(doc,
        ['指标类别', '具体指标', '目标值', '验证方法'],
        [
            ['分类性能', '水分4级 Accuracy', '> 90%', '5折交叉验证'],
            ['分类性能', '氮素4级 Accuracy', '> 88%', '5折交叉验证'],
            ['分类性能', '宏平均 F1', '> 0.85', '5折交叉验证'],
            ['回归性能', '灌水量 MAE', '< 5 mm', '留一处理交叉验证'],
            ['回归性能', '追氮量 MAE', '< 15 kg/ha', '留一处理交叉验证'],
            ['提前诊断', '较人工目视提前', '> 3 天', '时序回溯分析'],
            ['决策质量', 'AI推荐与最优处理一致性', '> 85%', '与4x4真值对比'],
            ['节水效率', '灌溉量较充分灌溉减少', '25-35%', '全生育期累计'],
            ['节氮效率', '施氮量较过量施氮减少', '20-30%', '全生育期累计'],
            ['产量保障', 'AI处理产量不低于充分处理', '≥ 95%', '收获期实测'],
            ['品质保障', 'AI处理糖度', '≥ 15.5 Brix', '收获期实测'],
        ]
    )

    # ═══ 8. 论文大纲 ═══
    H(doc, '八、论文大纲（目标期刊：Computers and Electronics in Agriculture）')
    sections = [
        ('1. Introduction', [
            '1.1 哈密瓜产业与水肥管理挑战',
            '1.2 深度学习在作物胁迫诊断中的进展',
            '1.3 多模态融合在精准农业中的应用',
            '1.4 AI Agent 在农业决策中的新兴角色',
            '1.5 研究目标（三个递进目标）',
        ]),
        ('2. Materials and Methods', [
            '2.1 4x4水氮双因子试验设计与数据采集',
            '2.2 水氮胁迫视觉解耦分类网络',
            '2.3 多模态渐进式融合网络 (LCPF-Net)',
            '2.4 AI Agent 决策引擎设计',
            '2.5 评价指标体系',
        ]),
        ('3. Results', [
            '3.1 水氮胁迫视觉分类性能',
            '3.2 多模态融合消融实验',
            '3.3 灌溉量与追氮量回归精度',
            '3.4 AI Agent 决策质量评估',
            '3.5 提前诊断能力验证',
            '3.6 节水节氮效率与产量品质',
        ]),
        ('4. Discussion', [
            '4.1 水氮视觉解耦的有效性与局限',
            '4.2 图像+传感器融合的边际收益',
            '4.3 AI Agent 可解释性对决策接受度的影响',
            '4.4 与现有研究对比',
            '4.5 局限性与未来工作',
        ]),
        ('5. Conclusion', ['研究贡献总结 + 应用前景']),
    ]
    for title, items in sections:
        H(doc, title, level=2)
        for item in items:
            P(doc, item, size=10)

    # ═══ 9. 文件清单 ═══
    H(doc, '九、项目文件清单')
    T(doc,
        ['文件', '说明'],
        [
            ['CLAUDE.md', '项目入口文件（Agent 自动加载）'],
            ['.mcp.json', 'PostgreSQL + InfluxDB MCP 配置'],
            ['docker-compose.yml', '一键启动数据库环境'],
            ['requirements.txt', 'Python 依赖'],
            ['sql/01_tables_postgres.sql', 'PostgreSQL 6表建表SQL + 索引 + 视图'],
            ['sql/02_init_influxdb.txt', 'InfluxDB 时序数据 schema'],
            ['models/config.py', '试验参数 + 超参数 + 路径配置'],
            ['models/dual_head_classifier.py', '双头解耦分类网络 + 对比正则化损失'],
            ['models/lcpf_net.py', '渐进式多模态融合网络 (三层交叉注意力)'],
            ['models/inference.py', '单张叶片推理脚本'],
            ['models/batch_inference.py', '48小区批量巡检脚本'],
            ['scripts/preprocess.py', '图像预处理 + 传感器时序 + 标签生成'],
            ['scripts/train_classifier.py', '分类网络训练脚本'],
            ['.claude/skills/leaf-diagnosis/SKILL.md', '叶片诊断 Agent'],
            ['.claude/skills/irrigation-decision/SKILL.md', '灌溉决策 Agent'],
            ['.claude/skills/field-query/SKILL.md', '田间查询 Agent'],
            ['.claude/agents/code-reviewer.md', '代码审查 Agent (Haiku 省Token)'],
            ['paper/outline.md', '论文大纲 (CEA 期刊)'],
        ]
    )

    # 保存
    output_path = ROOT / 'outputs' / '哈密瓜水氮胁迫智能诊断系统_项目总结.docx'
    doc.save(str(output_path))
    print(f'[OK] Word: {output_path}')


if __name__ == '__main__':
    main()

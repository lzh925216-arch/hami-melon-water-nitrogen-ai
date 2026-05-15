-- ============================================================
-- 哈密瓜水氮胁迫智能诊断系统 — PostgreSQL 试验数据库 Schema
-- ============================================================

-- 1. 试验小区主表
CREATE TABLE plots (
    plot_id       VARCHAR(10) PRIMARY KEY,   -- e.g. 'W0N0_R1', 'W2N1_R3'
    water_level   INTEGER NOT NULL CHECK (water_level BETWEEN 0 AND 3),
    nitrogen_level INTEGER NOT NULL CHECK (nitrogen_level BETWEEN 0 AND 3),
    replicate     INTEGER NOT NULL CHECK (replicate BETWEEN 1 AND 3),
    irrigation_mm NUMERIC(6,1),              -- 全生育期计划灌水总量 (mm)
    nitrogen_kgha NUMERIC(6,1),              -- 全生育期计划施氮总量 (kg/ha)
    row_spacing   NUMERIC(4,2),              -- 株距 (m)
    plant_spacing NUMERIC(4,2),              -- 行距 (m)
    plot_area_m2  NUMERIC(6,2),              -- 小区面积
    notes         TEXT,
    UNIQUE (water_level, nitrogen_level, replicate)
);

-- 2. 叶片图像记录表
CREATE TABLE leaf_images (
    image_id      SERIAL PRIMARY KEY,
    plot_id       VARCHAR(10) NOT NULL REFERENCES plots(plot_id),
    capture_date  DATE NOT NULL,
    growth_stage  VARCHAR(20) NOT NULL
        CHECK (growth_stage IN ('seedling','vine','fruit_set','bulking','maturity')),
    file_path     TEXT NOT NULL,              -- 相对路径
    plant_no      INTEGER,
    leaf_position VARCHAR(10),                -- top/middle/bottom
    light_condition VARCHAR(20),
    notes         TEXT
);

-- 3. 破坏性取样（金标准标签）
CREATE TABLE destructive_samples (
    sample_id     SERIAL PRIMARY KEY,
    plot_id       VARCHAR(10) NOT NULL REFERENCES plots(plot_id),
    sample_date   DATE NOT NULL,
    growth_stage  VARCHAR(20) NOT NULL,
    leaf_area_cm2         NUMERIC(7,2),
    leaf_water_potential_mpa NUMERIC(5,2),
    leaf_nitrogen_pct     NUMERIC(5,2),
    biomass_g             NUMERIC(8,2),
    spad_value            NUMERIC(5,1),
    plant_height_cm       NUMERIC(6,1),
    stem_diameter_mm      NUMERIC(5,2),
    notes                 TEXT
);

-- 4. 产量与品质
CREATE TABLE yield_quality (
    record_id    SERIAL PRIMARY KEY,
    plot_id      VARCHAR(10) NOT NULL REFERENCES plots(plot_id),
    harvest_date DATE NOT NULL,
    fruit_weight_g       NUMERIC(7,1),
    fruit_count          INTEGER,
    brix                 NUMERIC(4,1),        -- 中心可溶性固形物 (°Brix)
    flesh_firmness       NUMERIC(5,2),
    rind_thickness_mm    NUMERIC(5,2),
    marketable_rate      NUMERIC(4,1),        -- 商品果率 (%)
    total_yield_kgha     NUMERIC(8,1),
    notes                TEXT
);

-- 5. 灌溉施肥操作记录
CREATE TABLE irrigation_fertilization_log (
    log_id       SERIAL PRIMARY KEY,
    plot_id      VARCHAR(10) NOT NULL REFERENCES plots(plot_id),
    operation_date DATE NOT NULL,
    operation_type VARCHAR(20) NOT NULL
        CHECK (operation_type IN ('irrigation','fertilization','both')),
    irrigation_amount_mm NUMERIC(6,1),
    nitrogen_amount_kgha NUMERIC(6,1),
    fertilizer_type      VARCHAR(50),
    operator             VARCHAR(30),
    notes                TEXT
);

-- 6. AI 诊断与决策日志
CREATE TABLE ai_diagnosis_log (
    diagnosis_id  SERIAL PRIMARY KEY,
    plot_id       VARCHAR(10) NOT NULL REFERENCES plots(plot_id),
    image_id      INTEGER REFERENCES leaf_images(image_id),
    diagnosis_time TIMESTAMP DEFAULT NOW(),
    water_stress_level INTEGER CHECK (water_stress_level BETWEEN 0 AND 3),
    water_stress_conf  NUMERIC(4,3),
    nitrogen_stress_level INTEGER CHECK (nitrogen_stress_level BETWEEN 0 AND 3),
    nitrogen_stress_conf  NUMERIC(4,3),
    sensor_validated     BOOLEAN,
    recommended_irrigation_mm NUMERIC(6,1),
    recommended_nitrogen_kgha NUMERIC(6,1),
    agent_version     VARCHAR(20),
    reasoning_trace   TEXT,
    accepted          BOOLEAN,
    actual_outcome_notes TEXT
);

-- 索引
CREATE INDEX idx_leaf_images_plot ON leaf_images(plot_id);
CREATE INDEX idx_leaf_images_date ON leaf_images(capture_date);
CREATE INDEX idx_destructive_plot ON destructive_samples(plot_id);
CREATE INDEX idx_yield_plot ON yield_quality(plot_id);
CREATE INDEX idx_diagnosis_plot ON ai_diagnosis_log(plot_id);
CREATE INDEX idx_diagnosis_time ON ai_diagnosis_log(diagnosis_time);

-- 视图：各小区最新水氮胁迫状态
CREATE VIEW v_current_stress AS
SELECT DISTINCT ON (plot_id)
    plot_id, water_stress_level, nitrogen_stress_level,
    water_stress_conf, nitrogen_stress_conf,
    recommended_irrigation_mm, recommended_nitrogen_kgha,
    diagnosis_time, sensor_validated
FROM ai_diagnosis_log
ORDER BY plot_id, diagnosis_time DESC;

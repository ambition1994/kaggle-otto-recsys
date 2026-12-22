# Kaggle OTTO 推荐系统实战工作区

基于 **Kaggle OTTO – Multi-Objective Recommender System**（电商多目标会话推荐）构建的端到端推荐系统练手项目，覆盖工业界经典的 **多路召回 → 特征工程 → 多目标精排 → 融合后处理** 全链路。

## 1. 比赛任务与评估指标

- **数据规模**：约 1,290 万用户会话（session）、185 万商品（aid）、2.16 亿条交互日志（4 周训练集 + 1 周测试集）。
- **三种交互行为**：
  - `0: clicks`（点击）
  - `1: carts`（加购）
  - `2: orders`（下单）
- **预测目标**：给定每个测试会话截至当前的历史行为序列，分别为 `clicks`、`carts`、`orders` 预测未来最可能发生的 **Top-20 商品**。
- **官方指标（加权 Recall@20）**：
  $$\text{Score} = 0.10 \times \text{Recall@20}_{\text{clicks}} + 0.30 \times \text{Recall@20}_{\text{carts}} + 0.60 \times \text{Recall@20}_{\text{orders}}$$

## 2. 环境准备

本项目使用独立 Conda 环境 `otto`（Python 3.12）+ **Polars + Parquet** 面向本机 Apple Silicon（24GB 内存）做内存友好优化：

```bash
conda activate otto
```

## 3. 项目结构

```text
kaggle-otto-recsys/
├── configs/default.yaml          # 路径、切分、评估配置
├── docs/roadmap.md               # 分阶段推荐系统实战路线图
├── data/
│   ├── raw/                      # Parquet 原始数据（不入 Git）
│   ├── processed/                # 本地时间切分验证集（防穿越）
│   └── artifacts/                # 共现矩阵、候选集、特征、模型输出
├── src/otto_recsys/
│   ├── config.py                 # 常量与配置加载
│   ├── data/split.py             # 本地验证集构造（模拟测试集截断）
│   ├── metrics/recall.py         # 官方加权 Recall@K 评估器
│   ├── recall/baseline.py        # Stage 1 基线召回器
│   ├── features/                 # Stage 3 特征工程
│   └── ranker/                   # Stage 4 精排模型（GBDT / Deep）
└── scripts/
    ├── 00_download_data.py       # 通过 Kaggle API 拉取 Parquet 数据
    ├── 01_eda.py                 # Polars 快速 EDA
    ├── 02_make_val_split.py      # 构建本地验证集（支持 dev / full 模式）
    └── 03_run_baseline.py        # 跑通端到端 Baseline 并评测
```

## 4. 快速开始

```bash
conda activate otto

# 1. 查看数据探索统计（EDA）
python scripts/01_eda.py

# 2. 生成本地验证集（先用 --mode dev 抽样 10 万会话快速迭代，后续可切 --mode full）
python scripts/02_make_val_split.py --mode dev

# 3. 跑通 Stage 1 基线并拿到第一个本地 CV 分数
python scripts/03_run_baseline.py --mode dev
```

## 5. 实验记录表（Experiment Log）

| Stage | 实验名称 | 模式 | Clicks R@20 | Carts R@20 | Orders R@20 | **Weighted R@20** | 备注 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| Stage 1 | History Revisit + Popularity | dev | - | - | - | - | 待运行 |
| Stage 2 | Co-visitation Multi-Channel | dev | - | - | - | - | 规划中 |
| Stage 3+4 | LightGBM Ranker (3 objectives) | dev | - | - | - | - | 规划中 |

详细学习路径见 [docs/roadmap.md](docs/roadmap.md)。

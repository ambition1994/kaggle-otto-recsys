# Kaggle OTTO 推荐系统分阶段实战路线图

本路线图按照工业界推荐系统真实迭代顺序设计，每个阶段都可量化验证（基于统一的本地时间切分 CV 与加权 Recall@20 指标）。

---

## Stage 0：数据理解与无泄漏本地验证（EDA & Local CV）
- **核心目标**：建立与线上 LB 高度一致的本地验证体系，避免时间穿越（Data Leakage）。
- **关键要点**：
  - 训练集跨度 4 周（28 天），测试集为第 5 周（7 天）的截断会话。
  - 本地验证取前 3 周作为历史训练窗口，第 4 周作为验证窗口；对第 4 周的每个会话在随机截断点切分为 `val_sessions`（输入历史）与 `val_labels`（未来 clicks/carts/orders 真值）。
  - 注意 `clicks` 真值只取截断后的**下一次点击**，而 `carts` / `orders` 取截断后该会话内**所有加购/下单商品集合**。
- **产出**：`scripts/01_eda.py`、`scripts/02_make_val_split.py`。

---

## Stage 1：端到端强基线（History Revisit + Popularity）
- **核心目标**：10 分钟内跑通全流程并拿到首个可复现基线分数。
- **推荐系统直觉**：电商会话推荐中，“回访（re-visit）”极强——用户刚看过、加购过的商品极大概率再次点击或下单。
- **实现思路**：
  - 按会话内行为时间衰减 + 行为类型加权（如 `order > cart > click`）对历史商品打分；
  - 不足 20 个商品时，用最近一周全局热门商品（按目标分 `clicks/carts/orders` 热门）补齐。
- **参考分数区间**：本地加权 Recall@20 通常在 **0.46 ~ 0.50** 左右（纯靠历史回访就能拿到很高下限，这也是为什么特征工程里历史行为特征最重要）。

---

## Stage 2：多路召回（Multi-Channel Candidate Generation）
- **核心目标**：把候选集从 Top-20 扩充到 Top-50 ~ Top-150，重点拉高 **Recall@100 上限**（精排的天花板由召回决定）。
- **四路经典召回**：
  1. **历史行为路（Session History）**：去重历史商品，保留时间/频次/行为权重。
  2. **共现矩阵路（Co-visitation Matrices — OTTO 杀手锏）**：
     - `click2click`：24h 内同会话共现，时间衰减加权（服务 clicks）；
     - `click2cart_order`：同会话中由点击导向加购/下单的非对称共现，目标行为加权（服务 carts/orders）；
     - `buy2buy`：只统计加购/下单之间的强关联共现（高精准服务 orders）。
  3. **向量召回路（Item2Vec / BPR-MF + Faiss ANN）**：
     - 将会话序列视为句子训练 Skip-Gram（Word2Vec）或 BPR，用最后 N 个交互商品的平均/衰减向量做近邻检索，弥补冷门/长尾共现稀疏。
  4. **热门/趋势兜底路（Recency Popularity）**：
     - 近 3 天/7 天热门商品，保证短会话（仅 1~2 次点击）有高质量候选。
- **进阶目标**：多路合并后 Recall@100 达到 **0.65+**，纯规则融合 Recall@20 达到 **0.55 ~ 0.57**。

---

## Stage 3：特征工程（Feature Engineering for Ranking）
- **核心目标**：为每个 `(session, candidate_aid)` 构造高信息量特征，准备训练精排模型。
- **四类核心特征**：
  1. **User/Session 特征**：会话长度、活跃时长、clicks/carts/orders 数量及转化率、距最后行为间隔。
  2. **Item 特征**：商品总曝光/点击/加购/下单次数、加购率（cart/click）、下单转化率（order/click, order/cart）、近 7 天热度趋势。
  3. **Session-Item 交互特征（最重要）**：该商品在当前会话是否出现、出现次数、首次/末次位置、距会话末尾步数与时间差、最后一次行为类型、是否曾加购未下单。
  4. **召回打分与协同特征**：各路共现矩阵得分（sum / max / weighted-by-recency）、Item2Vec 余弦相似度（与最后 1/3/5 个商品的 max/mean）。

---

## Stage 4：多目标精排（GBDT Ranker & Deep Ranking）
- **核心目标**：分别针对 `clicks`、`carts`、`orders` 训练三个精排模型，从 Top-100 候选中精准排出 Top-20。
- **模型梯度**：
  1. **LightGBM**（`lambdarank` 或 `binary` + 负采样，按 session 分组 GroupKFold 防泄露）；
  2. **CatBoost / XGBoost** 做多模型异构对比；
  3. **深度学习精排拓展**（可选）：基于 PyTorch MPS（Apple M4 加速）训练 DIN / SASRec 或双塔特征融合模型，体验深度序列推荐与 GBDT 的差异与互补。
- **进阶目标**：加权 Recall@20 突破 **0.58 ~ 0.60**。

---

## Stage 5：多模型融合与后处理（Ensemble & Post-processing）
- **核心目标**：Rank Averaging / 概率加权融合（LGBM + CatBoost + Deep），分目标做网格搜索或 Optuna 权重优化，检验每一项改动的真实 CV 增益。

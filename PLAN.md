# Name That LLM 竞赛实施路线图

## 核心约束与交付规范

- **运行环境**：Windows 本地开发与训练，所有 Python 命令与依赖安装显式使用 `.\.venv\Scripts\python.exe`，严禁使用系统全局 Python
- **硬件与存储红线**：RTX 4060 Laptop（8GB 显存，支持 `bf16`）+ 24GB 内存 + 剩余约 88GB 磁盘；深度学习训练严禁保存优化器状态，强制 `save_total_limit=1`，仅导出 `fp16`/`bf16` 推理权重（`state_dict`）
- **评估与实验纪律**：以 `data/train_folds.csv` 的 5 折 `prompt_id` GroupKFold 的 Balanced Accuracy 为唯一准绳，严禁数据泄露与破坏性文本清洗（保留原始大小写与标点），坚持单变量实验
- **Kaggle 离线交付**：本地训练导出权重与 `src/infer.py` 后上传为 Kaggle Dataset，在 Kaggle 断网 Notebook 中以 `local_files_only=True` 加载推理，9 小时内输出 `submission.parquet`

---

## 分步推进路线图

### Step 1：数据体检（EDA）

- **目标**：运行体检脚本掌握 `data/train.csv` 的样本规模、18 类模型分布、文本长度分布以及关键标点指纹（em-dash `—`、弯引号 `’`/`“`、直引号 `'`/`"`、分号 `;`、冒号 `:`），为后续文风特征工程形成首批假设
- **预计创建/修改的文件清单**：
  - `AGENTS.md`（已更新竞赛规范）
  - `src/eda.py`（已创建）
  - `experiments/log.md`（后续记录 EDA 关键发现与特征假设）
- **验收标准**：
  - 成功运行 `.\.venv\Scripts\python.exe src\eda.py` 且无异常报错
  - 完整输出 18 个模型的样本计数、词数/字符数均值与中位数、5 类标点覆盖率统计表
  - 梳理出至少 3 条可验证的文风或长度特征假设
- **人工确认检查点**：
  - [ ] 已运行 `src/eda.py` 并查看完整体检报告
  - [ ] 确认 18 类标签分布、标点差异与后续特征方向

---

### Step 2：锁死 5 折 CV 与官方指标校验

- **目标**：固化按 `prompt_id` 分组的 5 折交叉验证切分与官方 Balanced Accuracy 评估口径（含 18 模型 Recall 与 6 大厂商分组诊断），确保后续所有特征与模型实验在同一基准下可复现对比
- **预计创建/修改的文件清单**：
  - `src/make_folds.py`（已创建）
  - `src/metrics.py`（已创建）
  - `data/train_folds.csv`（已生成并校验）
- **验收标准**：
  - `data/train_folds.csv` 行数与 `data/train.csv` 一致，包含 `fold` 列（`0`–`4`）
  - 严格校验 `prompt_id` 零跨折（同一 `prompt_id` 仅出现在单一折中）
  - `src/metrics.py` 能够正确计算总体 Balanced Accuracy、18 模型各自 Recall、跨厂准确率与厂内错误占比
- **人工确认检查点**：
  - [ ] 确认 `data/train_folds.csv` 校验通过且后续不再改动切分方式
  - [ ] 确认 6 大厂商分组定义与诊断指标符合预期

---

### Step 3：纯 CPU 字符/词级 TF-IDF + 文风基线 & 离线推理跑通首次 Kaggle 提交

- **目标**：不依赖 GPU 快速构建首个端到端基线（字符/词级 TF-IDF + 基础写作风格特征 + 线性分类器），完成 5 折训练与 OOF 评估；编写断网推理脚本 `src/infer.py` 并完成首次 Kaggle 提交，打通“本地训练 → 上传 Dataset → 断网 Notebook 推理 → 生成 `submission.parquet`”全链路
- **预计创建/修改的文件清单**：
  - `src/features_style.py`（基础标点、词长、格式统计特征提取）
  - `src/train_tfidf.py`（5 折独立 `fit` 特征与线性模型，保存各折向量化器/权重与 OOF 预测）
  - `src/infer.py`（离线加载本地/Kaggle Dataset 权重并对 `test.csv` 输出 `submission.parquet`）
  - `notebooks/kaggle_submit.ipynb`（Kaggle 断网推理调用入口模板）
  - `artifacts/tfidf_v1/`（基线模型产物）与 `outputs/oof_tfidf_v1.csv`
- **验收标准**：
  - 折内独立 `fit` 向量化器与缩放器，无验证集信息泄露
  - 输出 5 折 CV Balanced Accuracy 基准分与 6 大厂商诊断报告
  - 本地模拟断网路径可成功运行 `src/infer.py`，生成符合格式校验（无重复 ID、无空值、模型名合法）的 `submission.parquet`
  - Kaggle 首次提交成功并获得首个 Public Leaderboard 分数，记录推理耗时
- **人工确认检查点**：
  - [ ] 确认 TF-IDF 基线 5 折 OOF 分数与 `submission.parquet` 本地校验通过
  - [ ] 确认首次 Kaggle 断网 Notebook 提交成功并留存截图

---

### Step 4：基于 Bad Case 的特征迭代

- **目标**：对 Step 3 的 OOF 预测结果进行误差诊断（混淆矩阵、低 Recall 模型、6 大厂商“厂内错误占比”），围绕同厂相近模型混淆与跨提示词泛化问题，以单变量实验方式迭代特征与线性/树模型基线
- **预计创建/修改的文件清单**：
  - `src/error_analysis.py`（输出 Top 混淆模型对、厂内/跨厂误判样本与典型特征差异）
  - `src/features_style.py`（迭代补充段落结构、Markdown 排版、句子长度方差、词汇多样性等指纹）
  - `src/features_masked.py`（文本遮蔽风格特征：保留功能词与标点，遮蔽实词以剥离话题词干扰）
  - `src/train_tfidf.py`（对比正则化系数、分类器如 `LinearSVC` / `LogisticRegression` / `SGDClassifier`）
  - `experiments/log.md`（逐条记录单变量实验的 CV 变化）
- **验收标准**：
  - 每次实验仅变更单一变量，并在 `experiments/log.md` 记录改动前后的 5 折 Balanced Accuracy
  - 仅保留稳定提升 CV 的特征或超参数改动，剔除无效或过拟合特征
  - 相比 Step 3 基线实现可复现的 CV 提升，并导出更新后的特征模型产物与 OOF 概率/分数
- **人工确认检查点**：
  - [ ] 审阅 Bad Case 分析报告，确认特征迭代方向
  - [ ] 确认特征迭代版在 5 折 CV 上优于 Step 3 基线并完成一次 Kaggle 提交验证

---

### Step 5：本地 RTX 4060 适配的 Encoder-only 5 折微调

- **目标**：在 8GB 显存与 88GB 磁盘约束下完成预训练 Encoder-only 模型（如 `DeBERTa-v3-base` 或 `ModernBERT-base`）的 5 折微调，捕捉深层句法与语义生成习惯，并与传统文风模型形成模型多样性
- **预计创建/修改的文件清单**：
  - `src/dataset.py`（文本切分/截断策略与 PyTorch Dataset，保留文本原貌）
  - `src/train_encoder.py`（支持 `bf16`、梯度检查点、梯度累积、分层学习率/余弦退火、每折仅保存最佳 `fp16`/`bf16` `state_dict` 与 tokenizer）
  - `src/infer.py`（新增离线 Transformer 加载分支，强制 `local_files_only=True` 与批量推理）
  - `artifacts/encoder_<model_name>/`（5 折精简推理权重）与 `outputs/oof_encoder_<model_name>.csv`
- **验收标准**：
  - 单折训练峰值显存稳定控制在 8GB 以内（无 OOM）
  - 磁盘严控：不保存优化器状态，`save_total_limit=1`，单模型 5 折总权重体积可控
  - 5 折 OOF Balanced Accuracy 与各折 logits 完整落盘
  - `src/infer.py` 在 `local_files_only=True` 离线条件下跑通测试集推理，估算 Kaggle 9 小时内可充裕完成
- **人工确认检查点**：
  - [ ] 确认选定的 Encoder 基座模型、最大序列长度与显存/磁盘占用预算
  - [ ] 确认 5 折微调完成且离线推理脚本在断网模式下验证通过

---

### Step 6：外部数据验真与多模型融合/后处理

- **目标**：严格验证外部公开语料（如过滤防泄露标记后的风格语料）在固定官方 5 折 CV 上是否带来真实增益；将线性/文风模型与 Encoder-only 模型的 OOF 概率/Logits 进行多模型融合，并针对 Balanced Accuracy 做防过拟合后处理，完成最终提交
- **预计创建/修改的文件清单**：
  - `src/prepare_external.py`（外部语料过滤、去重与防重合校验，严禁污染官方验证折）
  - `src/blend.py`（5 折 OOF 融合权重优化 / 轻量 Stacking，以及针对 Balanced Accuracy 的类别先验/温度校准）
  - `src/infer.py`（最终多模型离线融合推理与格式校验）
  - `experiments/log.md`（记录外部数据验真结果、单模型与融合 CV 对比）
- **验收标准**：
  - 外部数据仅用于训练辅助特征或前置模型，绝不混入官方验证折，且只有当官方 5 折 CV 明确提升时才保留
  - 融合模型在 5 折 OOF Balanced Accuracy 上稳定优于所有单模型
  - 最终提交满足 Kaggle 断网 9 小时限制，输出合规 `submission.parquet`
  - 累计完成至少 5 次有效提交，并留存队伍页、提交历史、公榜与私榜截图用于课程报告
- **人工确认检查点**：
  - [ ] 确认外部数据验真结论（保留或放弃）
  - [ ] 确认最终融合方案、后处理阈值与最终提交的 1–2 个私榜结算版本

---

## 磁盘与显存红线管理简表

| 阶段 / 资源 | 硬性红线与控制策略 |
| :--- | :--- |
| **本地显存（8GB）** | 启用 `bf16` 混合精度 + `gradient_checkpointing` + 小 batch size 配合梯度累积；推理阶段启用 `torch.inference_mode()` |
| **本地磁盘（约 88GB）** | 严禁保存优化器与调度器状态；`save_total_limit=1`；每折训练完验证并保存最佳 `fp16`/`bf16` `state_dict` 后及时清理中间缓存与旧权重 |
| **Kaggle 推理（<= 9h）** | 离线加载权重必须显式传入 `local_files_only=True`；推理前按文本长度排序分批（Dynamic Padding）以压缩推理耗时，预留充足安全余量 |

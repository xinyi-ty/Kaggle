# Name That LLM — 18 分类文本溯源竞赛工程

## 项目背景与赛题目标

本项目为华南理工大学《数据挖掘》课程竞赛工程，参赛赛题为 Kaggle Code Competition **Name That LLM (Identify the Model Behind the Text)**

- **核心任务**：识别一段给定文本由 18 个前沿大语言模型中的哪一个生成（覆盖 OpenAI、Anthropic、Google、Zhipu、Alibaba、Moonshot 共 6 大厂商）
- **核心难点**：测试集的 `prompt_id` 与训练集完全不重合，模型不能依赖具体话题词记忆，必须捕捉跨话题的用词偏好、标点指纹、Markdown 排版与句法风格
- **官方评估指标**：**Balanced Accuracy**（18 个类别各自 Recall 的平均值）
- **最终交付模式**：本地训练并导出轻量推理权重与 `src/infer.py`，打包上传为私有 Kaggle Dataset，在 **关闭 Internet** 的 Kaggle Notebook 中离线加载并限时 9 小时内输出 `/kaggle/working/submission.parquet`

---

## 本地环境与工程约束

- **操作系统与 Python 环境**：Windows 本地使用纯 `.py` 脚本开发，所有命令与依赖安装必须显式使用 `.\.venv\Scripts\python.exe`，严禁使用系统全局 Python
- **硬件与存储约束**：RTX 4060 Laptop（8GB 显存，支持 `bf16`）+ 24GB 内存 + 剩余约 88GB 磁盘；后续深度模型训练严禁保存优化器状态，强制 `save_total_limit=1`，仅导出 `fp16`/`bf16` 推理权重
- **实验与防泄露规范**（详见 `AGENTS.md`）：
  - 原始数据 `data/train.csv`、`data/test.csv`、`data/sample_submission.parquet` 保持只读
  - 统一使用 `data/train_folds.csv` 中按 `prompt_id` 切分的固定 5 折 GroupKFold（`random_state=42`），严禁跨折泄露
  - 严禁对文本做去标点、强制转小写等破坏性清洗
  - 坚持单变量实验，仅保留稳定提升 5 折 OOF Balanced Accuracy 的改动
- **跨版本离线兼容规范**：本地 `.venv`（`numpy 2.5.5` / `scikit-learn 1.10.0`）与 Kaggle 容器（`scikit-learn 1.6.1`）版本存在差异，传统特征模型已禁用 `joblib`/`pickle`，采用纯 `.npz` + `.json` 导出并在推理端重建计算；深度模型必须显式传入 `local_files_only=True`

---

## 仓库目录结构

- `AGENTS.md`：项目工程红线与实验规范
- `PLAN.md`：Step 1 ~ Step 6 分步推进路线图与检查清单
- `src/eda.py`：官方训练数据体检脚本（类别分布、词数/字符数分布、关键标点覆盖率）
- `src/make_folds.py`：按 `prompt_id` 生成固定 5 折切分并校验零跨折，落盘至 `data/train_folds.csv`
- `src/metrics.py`：官方 Balanced Accuracy、18 模型各自 Recall 及 6 大厂商跨厂准确率/厂内错误占比诊断模块
- `src/features_style.py`：32 维写作风格统计特征纯函数模块（篇幅、词法、字符构成、换行/Markdown 排版、19 类标点频率）
- `src/train_tfidf.py`：Step 3 基线训练脚本，折内独立 `fit` 特征并导出纯 `fold_{k}_vocab.json` + `fold_{k}_weights.npz` 与 OOF 预测
- `src/infer.py`：零 pickle 依赖的离线分批推理脚本，执行 4 项强制断言校验并输出 `submission.parquet`
- `notebooks/kaggle_submit.ipynb`：Kaggle 断网提交 Notebook 调用模板
- `data/`、`artifacts/`、`outputs/`、`docs/`：本地数据、模型产物、OOF/提交包及学习文档目录（已由 `.gitignore` 忽略，不提交至远程仓库）

---

## 当前进展与基准结果

- **Step 1 & Step 2（已完成）**：完成数据校验与固定 5 折切分（`data/train_folds.csv` 共 2,699 条训练样本、150 个唯一 `prompt_id`、`MaxFoldsPerPrompt = 1`）
- **Step 3（已完成）**：跑通纯 CPU TF-IDF（Word 1–2 gram + Char 2–5 gram）+ 32 维 L2 对齐文风特征 + `LogisticRegression` 基线与 Kaggle 断网离线推理全链路
  - **5 折平均 Train BA**：`0.998703` | **5 折 OOF Balanced Accuracy**：`0.353746`
  - **6 大厂商跨厂准确率**：`0.698036` | **厂内错误占比**：`53.2683%`（`929/1744`）
- **下一步（Step 4）**：针对当前明显的过拟合与高厂内混淆问题，开展 Bad Case 分析与单变量特征迭代（文本遮蔽风格特征、正则化系数与分类器对比）

---

## 常用运行命令（PowerShell）

```powershell
# 1. 数据体检
.\.venv\Scripts\python.exe src\eda.py

# 2. 生成固定 5 折切分（若 data\train_folds.csv 尚未生成）
.\.venv\Scripts\python.exe src\make_folds.py

# 3. 训练 Step 3 TF-IDF + 文风基线（输出 OOF 与纯 npz+json 产物）
.\.venv\Scripts\python.exe src\train_tfidf.py

# 4. 本地离线推理验证（输出 Parquet 并执行 4 项强制校验）
.\.venv\Scripts\python.exe src\infer.py --test-path data\test.csv --artifact-dir artifacts\tfidf_v1 --output-path outputs\submission_local_check.parquet
```

# AGENTS.md — 毕业设计：基于视觉的加密网络流量分类方法研究

> 本文件面向 AI 编程助手。若你是第一次接触本项目，请先阅读本文件。

---

## 项目概述

本项目是一个**本科毕业设计论文**的配套实验代码库，研究主题为《基于视觉的加密网络流量分类方法研究》。

项目核心工作流为：
1. 使用 `nfstream` 从 ISCXVPN2016 数据集的 PCAP 文件中提取网络流统计特征；
2. 基于文件名模式自动标注流量类别（VPN/NonVPN × Chat/Email/File Transfer/Streaming/VoIP）；
3. 构建 10 分类细粒度标签（如 `NonVPN_VoIP`、`VPN_Chat`）；
4. 进行数据清洗、特征选择、探索性数据分析（EDA）、特征工程；
5. 实现 Filter-Extraction 级联降维（信息增益过滤 + PCA 正交重构）；
6. 对比 Random Forest、Linear SVM、XGBoost 在二分类（VPN 识别）和 10 分类（细粒度行为识别）上的效果。

**技术栈**：纯 Python 3 数据科学/机器学习项目，使用 Anaconda 虚拟环境 `bysj`。

---

## 项目结构

```
bysj_thesis/
├── data_processing/          # 核心处理脚本（10 步顺序流水线）
│   ├── 01_pcap_to_csv.py     # PCAP → CSV 特征提取
│   ├── 02_generate_labels.py # 自动生成标签，合并数据集
│   ├── 03_data_cleaning.py   # 数据清洗 + 构建 10 分类标签
│   ├── 04_feature_selection.py # 基于信息增益的特征筛选
│   ├── 05_eda_analysis.py    # 探索性数据分析 + 可视化
│   ├── 06_feature_analysis.py # 特征重要性评估 + 特征工程
│   ├── 07_feature_reduction.py # Filter-PCA 级联降维
│   ├── 08_reduction_evaluation.py # 降维效果评估
│   ├── 09_cross_model_evaluation.py # 跨模型降维效果验证
│   └── 10.py                 # 基线模型对比（RF / SVM / XGBoost）
├── dataset/                  # 原始数据集
│   ├── nonvpn_pcap/          # 非 VPN 流量 PCAP 文件（~98 个）
│   └── vpn_pcap/             # VPN 流量 PCAP 文件（~30 个）
├── output/                   # 所有中间及最终输出（按阶段分目录）
│   ├── csv/                  # 01 输出：nonvpn/ 和 vpn/ 子目录
│   ├── labeled/              # 02 输出：total_7classes.csv, total_5classes.csv
│   ├── cleaned/              # 03 输出：total_5classes_cleaned.csv
│   ├── selected/             # 04 输出：筛选后的数据集 + 特征重要性报告
│   ├── eda_analysis/         # 05 输出：SVG 图表 + 高相关性特征对 CSV
│   ├── feature_analysis/     # 06 输出：特征重要性图表 + 特征工程数据
│   ├── feature_reduction/    # 07-09 输出：降维数据集 + 评估表格 + SVG 图表
│   └── ml_models_comparison/ # 10 输出：模型对比结果 + 混淆矩阵 + ROC 曲线
├── trash/                    # "删除"的文件实际移至此处，用于回滚
├── .trae/rules/code-standards.md # 项目代码规范
├── .idea/                    # PyCharm / IntelliJ IDEA 配置
└── run_08.bat                # 08 脚本的 Windows 批处理运行示例
```

**无标准包管理文件**：本项目未发现 `requirements.txt`、`pyproject.toml`、`setup.py` 或 `Pipfile`。依赖通过 Anaconda 环境 `bysj` 管理。

---

## 依赖与环境

### Python 版本
- Python 3.12（通过 Anaconda 环境 `bysj` 运行，路径示例：`E:/anaconda/envs/bysj/python.exe`）

### 核心第三方库
| 库 | 用途 |
|---|---|
| `nfstream` | 网络流量特征提取（PCAP 解析） |
| `pandas` | 数据处理与 CSV 读写 |
| `numpy` | 数值计算 |
| `matplotlib` | 科研图表绘制 |
| `seaborn` | 高级统计可视化 |
| `scikit-learn` | 机器学习（PCA、特征选择、分类器、评估指标、RandomizedSearchCV） |
| `xgboost` | XGBoost 分类器（支持 GPU 加速 `device='cuda'`） |
| `joblib` | 模型/Scaler 序列化保存 |

### Windows 编码处理
由于运行在中文 Windows 环境，多个脚本头部包含以下代码以避免 GBK 编码错误：
```python
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
```

---

## 执行顺序与流水线

脚本之间存在严格的数据依赖关系，**必须按编号顺序执行**。每个脚本头部的 docstring 明确标注了：
- 本脚本功能
- 执行顺序（第 X 步，共 N 步）
- 前置步骤和后置步骤
- 输入路径和输出路径

| 步骤 | 脚本 | 输入 | 输出 |
|---|---|---|---|
| 1 | `01_pcap_to_csv.py` | `dataset/nonvpn_pcap/`, `dataset/vpn_pcap/` | `output/csv/nonvpn/`, `output/csv/vpn/` |
| 2 | `02_generate_labels.py` | `output/csv/` | `output/labeled/total_7classes.csv`, `total_5classes.csv` |
| 3 | `03_data_cleaning.py` | `output/labeled/total_5classes.csv` | `output/cleaned/total_5classes_cleaned.csv` |
| 4 | `04_feature_selection.py` | `output/cleaned/total_5classes_cleaned.csv` | `output/selected/total_5classes_selected.csv` |
| 5 | `05_eda_analysis.py` | `output/cleaned/total_5classes_cleaned.csv` | `output/eda_analysis/*.svg`, `high_correlation_pairs.csv` |
| 6 | `06_feature_analysis.py` | `output/cleaned/total_5classes_cleaned.csv` | `output/feature_analysis/*.svg`, `*.csv` |
| 7 | `07_feature_reduction.py` | `output/cleaned/total_5classes_cleaned.csv` | `output/feature_reduction/Dataset_Reduced_Cascade.csv`, `*.svg` |
| 8 | `08_reduction_evaluation.py` | `output/cleaned/...`, `output/feature_reduction/...` | `output/feature_reduction/Reduction_Effect_Comparison_*.csv` |
| 9 | `09_cross_model_evaluation.py` | `output/cleaned/...`, `output/feature_reduction/...` | `output/feature_reduction/Cross_Model_Reduction_Evaluation.csv` |
| 10 | `10.py` | `output/feature_reduction/Dataset_Reduced_Cascade.csv` | `output/ml_models_comparison/*.svg`, `*.csv`, `*.pkl`, `*.log` |

**关键约定**：
- 步骤 5-10 的输入均回溯到 `03` 生成的 `total_5classes_cleaned.csv`（或 `07` 的降维结果），而非前一步的输出。
- `10.py` 硬编码读取 `output/feature_reduction/Dataset_Reduced_Cascade.csv`。

---

## 代码风格与开发规范

本项目的具体规范记录于 `.trae/rules/code-standards.md`，核心要求如下：

### 1. 数据操作安全
- **禁止修改原表**：所有脚本绝不能在原始输入文件上直接修改。
- **必须生成副本**：处理结果必须输出为新文件，原始输入保持不变。
- **删除即归档**：删除的代码或数据文件不真正删除，而是移动到 `trash/` 目录，便于回滚。

### 2. 文件注释规范
- **文件头注释**：首行 docstring 必须说明文件功能、执行顺序、前置/后置步骤、输入/输出路径。
- **行内注释**：关键逻辑使用中文标注。
- **执行结果注释**：代码执行后，必须在文件末尾以三引号注释形式粘贴终端中的**完整实际输出**（一字不动，包括警告、错误、日志）。

### 3. 可视化规范
- **矢量图输出**：所有图表必须以 **SVG** 格式保存，确保高质量输出。
- **英文图表元素**：图表中的所有标签、标题、图例、坐标轴文字必须使用英文（防止中文乱码）。
- **科研风格**：使用 Arial 字体，DPI 300，移除顶部/右侧边框，使用虚线网格等学术出版风格。

### 4. 路径处理
- 脚本内统一使用 `BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))` 自动定位项目根目录，避免硬编码绝对路径。

---

## 核心算法与业务逻辑

### 特征体系（论文三大维度）
数据清洗（03）基于论文 3.2.1 节定义的特征白名单筛选，共 43 维有效特征：
- **时序特征**（15 维）：流时长、包到达间隔（PIAT）的 min/mean/max/stddev
- **空间特征**（18 维）：包数、字节数、包长（PS）、有效载荷的统计量
- **协议特征**（10 维）：protocol、ip_version、TCP 标志位（SYN/ACK/FIN/RST）统计

### 标签体系
- **二分类**：`vpn_status`（VPN / nonVPN）
- **5 大类行为**：Chat、Email、File Transfer、Streaming、VoIP（Browsing 和 P2P 在 03 中被过滤）
- **10 分类细粒度**：`FineGrained_Label` = `{NonVPN/VPN}_{行为类型}`，如 `NonVPN_VoIP`、`VPN_Chat`

### 级联降维（Filter-Extraction）
`07_feature_reduction.py` 实现的核心算法：
1. **Filter 阶段**：计算信息增益（互信息），基于 Pearson 相关系数阈值（默认 |r| > 0.95）剔除冗余特征，保留信息增益更高者。
2. **Extraction 阶段**：对保留特征进行 StandardScaler 标准化后，执行 PCA 保留 95% 方差。
3. 效果：43 维 → Filter 后约 33 维 → PCA 后约 15~16 维主成分。

### 模型对比（10.py）
在降维后的 15 维 PCA 数据集上，使用 `RandomizedSearchCV` 调参，对比三个模型：
- **Random Forest**：树模型，非线性，对类别不平衡使用 `class_weight='balanced'`
- **SVM (Linear)**：使用 `LinearSVC(dual=False)` 替代标准 SVC，避免大数据量下的 O(n³) 训练卡死
- **XGBoost**：梯度提升树，支持 GPU 加速（`device='cuda'`）

评估指标：Accuracy、Precision、Recall、Macro-F1、AUC、训练时间、混淆矩阵、ROC 曲线。

---

## 运行方式

### 单脚本运行（推荐）
使用 Anaconda 环境 `bysj` 的 Python 解释器逐个运行：
```powershell
E:/anaconda/envs/bysj/python.exe data_processing/01_pcap_to_csv.py
E:/anaconda/envs/bysj/python.exe data_processing/02_generate_labels.py
# ... 依此类推
```

### Windows 批处理示例
项目根目录下的 `run_08.bat` 是一个运行示例：
```bat
@echo off
E:\anaconda\envs\bysj\python.exe data_processing/08_reduction_evaluation.py > output/feature_reduction/run08_output.txt 2>&1
```

### 运行时间参考
- 步骤 1（PCAP 解析）：取决于 PCAP 数量，数分钟到十几分钟
- 步骤 7（PCA 降维）：约数秒
- 步骤 8/9（随机森林评估）：数分钟
- 步骤 10（完整模型对比）：
  - Random Forest 单任务约 3~4 分钟
  - XGBoost 单任务约 2 分钟
  - Linear SVM 约 1~2 分钟

---

## 测试策略

本项目为**科研实验性质**的毕业论文代码，**无单元测试框架**（如 pytest、unittest）。

验证方式：
1. **顺序执行验证**：按 01→10 顺序执行，检查各 `output/` 子目录是否生成预期文件。
2. **输出比对**：脚本末尾的执行结果注释记录了历史运行输出，可作为回归参考。
3. **图表目视检查**：`output/` 下各目录的 SVG 图表用于验证分析逻辑正确性。
4. **指标合理性检查**：分类报告中 Macro-F1、AUC 等指标应在合理范围内（如二分类 AUC 约 0.98，10 分类 AUC 约 0.73）。

---

## 安全与注意事项

1. **数据泄露防范**：`03_data_cleaning.py` 明确剔除了 `LEAKAGE_METADATA` 黑名单（IP、MAC、端口、绝对时间戳、DPI 解析结果等），避免元数据泄露导致分类器过拟合。
2. **防数据泄露的标准化**：`08_reduction_evaluation.py` 等脚本严格执行"仅在训练集上 fit scaler，在测试集上仅 transform"。
3. **缺失值与异常值**：无穷大值替换为 NaN 后使用中位数填充；常量特征自动剔除。
4. **Windows 路径与编码**：项目主要在 Windows 上开发，脚本已内置 UTF-8 stdout/stderr 重定向。复制到其他环境时需注意路径分隔符。
5. **GPU 依赖**：`10.py` 中 XGBoost 默认尝试使用 CUDA GPU，若环境无 GPU 会自动降级为 CPU，但会打印警告。

---

## 修改建议

- 若需新增处理步骤，建议在 `data_processing/` 中按顺序编号创建新脚本，并遵循现有 docstring 格式标注输入输出和依赖关系。
- 若需修改可视化风格，统一调整 `matplotlib.rcParams` 中的科研风格参数，并确保输出仍为 SVG 格式。
- 若引入新的 Python 依赖，建议补充 `requirements.txt` 或 `environment.yml`，当前项目缺乏标准化的依赖声明文件。

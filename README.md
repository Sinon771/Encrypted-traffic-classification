# 基于视觉的加密网络流量分类方法研究

> **毕业设计实验报告级复现指南**  
> 本仓库为本科毕业设计《基于视觉的加密网络流量分类方法研究》的完整配套代码，包含传统机器学习（Random Forest / SVM / XGBoost）与深度学习（ResNet1D）两条实验线的全部可运行脚本。

---

## 目录

1. [实验概述](#1-实验概述)
2. [仓库内容说明](#2-仓库内容说明)
3. [环境配置（保姆级）](#3-环境配置保姆级)
4. [数据集准备](#4-数据集准备)
5. [实验一：传统机器学习流水线（Step 01 ~ 10）](#5-实验一传统机器学习流水线step-01--10)
6. [实验二：CNN 深度学习实验](#6-实验二-cnn-深度学习实验)
7. [项目目录结构](#7-项目目录结构)
8. [预期实验结果参考](#8-预期实验结果参考)
9. [常见问题 FAQ](#9-常见问题-faq)

---

## 1. 实验概述

### 1.1 实验目的

本实验旨在研究加密网络流量的自动分类方法。通过对 ISCXVPN2016 数据集进行特征提取、降维与多模型对比，验证传统机器学习方法在 VPN 识别（二分类）和细粒度行为识别（10 分类）任务上的有效性，并与基于 ResNet1D 的深度学习模型进行对比分析。

### 1.2 核心任务

| 任务类型 | 说明 | 标签示例 |
|---|---|---|
| **二分类** | 识别流量是否经过 VPN 加密 | `VPN` / `nonVPN` |
| **10 分类** | 细粒度识别具体网络行为类型 | `NonVPN_Chat`, `VPN_Streaming`, `NonVPN_VoIP` ... |

### 1.3 技术路线

```
PCAP 原始数据
    │
    ▼
01 特征提取（nfstream）→ CSV 流统计特征
    │
    ▼
02 自动标注 → 合并 VPN / NonVPN 数据集
    │
    ▼
03 数据清洗 → 剔除泄漏特征 + 构建 10 分类标签
    │
    ▼
04 特征筛选 → 信息增益排序
    │
    ▼
05 EDA 分析 → 数据分布、相关性热力图
    │
    ▼
06 特征工程 → 重要性评估、KDE / 小提琴图
    │
    ▼
07 级联降维 → Filter（相关性去重）+ PCA（保留 95% 方差）
    │
    ▼
08 降维效果评估 → 随机森林对比
    │
    ▼
09 跨模型验证 → SVM / XGBoost 降维效果验证
    │
    ▼
10 基线模型对比 → RF / SVM / XGBoost（二分类 + 10 分类）
```

---

## 2. 仓库内容说明

### 2.1 本仓库已包含的内容 ✅

- `data_processing/` —— 10 步顺序执行的核心处理脚本（01 ~ 10）
- `cnn/` —— ResNet1D 深度学习实验脚本（数据预处理、训练、验证）
- `plotting_scripts/` —— 独立绘图脚本，用于重绘论文图表
- `AGENTS.md` —— 面向开发者的项目技术文档
- `.trae/rules/code-standards.md` —— 代码规范

### 2.2 本仓库未包含的内容 ⚠️（需自行准备）

以下目录/文件因体积过大或属于中间生成物，已写入 `.gitignore`，**未纳入版本控制**：

| 目录/文件 | 原因 | 大小 |
|---|---|---|
| `dataset/` | 原始 PCAP 流量数据（ISCXVPN2016） | 约 **26 GB** |
| `output/` | 脚本运行后生成的中间 CSV、图表、模型 | 约 **737 MB**（运行后生成） |
| `trash/` | 废弃代码与数据归档 | 约 **163 MB** |
| `__pycache__/` | Python 运行时缓存 | — |
| `.idea/` / `.vscode/` | IDE 个人配置 | — |
| `*.pkl` / `*.npy` / `*.joblib` | 序列化模型/数据文件 | — |

> **结论**：克隆本仓库后，你拿到的是**全部源代码**。只需补充 `dataset/` 中的原始 PCAP 数据，按顺序运行脚本，即可在本地完整复现所有实验结果。

---

## 3. 环境配置

本项目所有实验均在 **Anaconda 虚拟环境 `bysj`** 中完成。以下是从实际运行环境中提取的精确依赖快照。

### 3.1 基础环境

| 项目 | 版本 | 说明 |
|---|---|---|
| **操作系统** | Windows 11 | 本项目在中文 Windows 环境下开发 |
| **Python** | **3.12.12** | Anaconda 发行版（conda-forge 渠道） |
| **Anaconda** | — | 环境路径：`E:\anaconda\envs\bysj\` |

### 3.2 核心依赖版本

以下为本项目代码中**实际 import 并使用**的关键包及其精确版本：

#### 数据处理
| 包名 | 版本 | 用途 |
|---|---|---|
| `pandas` | **3.0.0** | CSV 读写、数据框操作 |
| `numpy` | **2.4.2** | 数值计算、数组操作 |

#### 网络流量处理
| 包名 | 版本 | 用途 |
|---|---|---|
| `nfstream` | **6.5.4** | PCAP 解析、流级统计特征提取（01_pcap_to_csv.py） |
| `scapy` | **2.7.0** | 数据包字节级解析（CNN 预处理：pcap-npy-终.py） |

#### 可视化
| 包名 | 版本 | 用途 |
|---|---|---|
| `matplotlib` | **3.10.8** | 科研图表绘制（SVG 输出） |
| `seaborn` | **0.13.2** | 高级统计可视化（热力图、小提琴图等） |

#### 传统机器学习
| 包名 | 版本 | 用途 |
|---|---|---|
| `scikit-learn` | **1.8.0** | PCA、StandardScaler、特征选择、RandomizedSearchCV、分类器、评估指标 |
| `xgboost` | **3.1.3** | XGBoost 分类器（10.py），支持 GPU 加速参数 `device='cuda'` |
| `imbalanced-learn` | **0.14.1** | 类别不平衡处理（随 sklearn 生态安装） |
| `joblib` | **1.5.3** | 模型与 Scaler 序列化保存（`.pkl`） |
| `scipy` | **1.17.0** | 科学计算底层依赖 |

#### 深度学习
| 包名 | 版本 | 用途 |
|---|---|---|
| `torch` | **2.10.0** | ResNet1D 模型构建与训练（全量抽样平衡训练-终.py） |

#### 工具库
| 包名 | 版本 | 用途 |
|---|---|---|
| `tqdm` | **4.67.3** | 进度条显示（CNN 预处理与训练） |
| `psutil` | **7.2.2** | 系统资源监控 |

### 3.3 环境中存在但本项目未使用的包

以下包安装于 `bysj` 环境中，但**本项目当前代码未调用**，属于环境遗留或其他实验用途：

| 包名 | 版本 | 说明 |
|---|---|---|
| `tensorflow` | 2.20.0 | 本项目深度学习部分使用 **PyTorch**，非 TensorFlow/Keras |
| `keras` | 3.13.2 | 同上 |
| `cicflowmeter` | 0.5.0 | 本项目特征提取使用 **nfstream**，非 CICFlowMeter |
| `optuna` | 4.7.0 | 超参优化框架（当前使用 sklearn 的 RandomizedSearchCV） |
| `pgmpy` | 1.0.0 | 概率图模型库 |

> 若需完全复现本项目，**仅需安装 3.2 节列出的核心依赖即可**。3.3 节的包不影响实验运行。

### 3.4 环境验证命令

在 `bysj` 环境中执行以下命令，可验证核心依赖是否就绪：

```bash
python -c "import pandas, numpy, sklearn, xgboost, matplotlib, seaborn, nfstream, torch, scapy; print('核心依赖验证通过')"
```

### 3.5 VS Code 解释器路径参考

若使用 VS Code，选择以下解释器：

```
E:\anaconda\envs\bysj\python.exe
```

---

## 4. 数据集准备

### 4.1 数据集来源

本项目使用公开数据集 **ISCXVPN2016**：

> 论文来源：*Draper-Gil, G., et al. "Characterization of encrypted and VPN traffic using time-related features." ICISC 2016.*  
> 下载地址（官方）：https://www.unb.ca/cic/datasets/vpn.html

### 4.2 数据集放置

下载后，将 PCAP 文件按以下结构放入本项目：

```
bysj_thesis/
└── dataset/
    ├── nonvpn_pcap/          # 非 VPN 流量 PCAP 文件（约 109 个，约 24 GB）
    │   ├── facebook_chat.pcap
    │   ├── netflix.pcap
    │   └── ...
    └── vpn_pcap/             # VPN 流量 PCAP 文件（约 31 个，约 2.4 GB）
        ├── vpn_facebook_chat.pcap
        ├── vpn_netflix.pcap
        └── ...
```

> **重要**：文件名需包含行为类型关键词（如 `chat`、`email`、`netflix`、`voip` 等），脚本 `02_generate_labels.py` 会基于文件名模式自动标注类别。若文件名与脚本中的规则不匹配，需手动修改 `02_generate_labels.py` 中的 `CLASSIFICATION_RULES` 字典。

### 4.3 验证数据

```bash
cd /e/pyProject/bysj_thesis  # 进入项目根目录
ls dataset/nonvpn_pcap/*.pcap | wc -l   # 应输出约 109
ls dataset/vpn_pcap/*.pcap | wc -l      # 应输出约 31
```

---

## 5. 实验一：传统机器学习流水线（Step 01 ~ 10）

⚠️ **脚本必须严格按编号顺序执行**，后续步骤依赖前序步骤的输出文件。

所有脚本均位于 `data_processing/` 目录。执行方式：

```bash
# 确保在 bysj 环境中
cd data_processing
python 01_pcap_to_csv.py
python 02_generate_labels.py
# ... 依此类推
```

| 步骤 | 脚本 | 输入 | 输出 | 预计耗时 | 说明 |
|---|---|---|---|---|---|
| **01** | `01_pcap_to_csv.py` | `dataset/nonvpn_pcap/`、`dataset/vpn_pcap/` | `output/csv/nonvpn/`、`output/csv/vpn/` | 10~30 分钟 | 使用 nfstream 提取流级统计特征，含自定义 TCP 初始窗口插件 |
| **02** | `02_generate_labels.py` | `output/csv/` | `output/labeled/total_7classes.csv`、`total_5classes.csv` | 1 分钟 | 基于文件名自动标注，过滤Browsing/P2P |
| **03** | `03_data_cleaning.py` | `output/labeled/total_5classes.csv` | `output/cleaned/total_5classes_cleaned.csv` | 1~2 分钟 | 剔除泄露特征（IP/MAC/端口/时间戳），构建 10 分类标签，保留 43 维特征 |
| **04** | `04_feature_selection.py` | `output/cleaned/total_5classes_cleaned.csv` | `output/selected/total_5classes_selected.csv` | 1 分钟 | 基于信息增益筛选特征 |
| **05** | `05_eda_analysis.py` | `output/cleaned/total_5classes_cleaned.csv` | `output/eda_analysis/*.svg`、`high_correlation_pairs.csv` | 2~3 分钟 | 探索性数据分析：分布图、相关性热力图 |
| **06** | `06_feature_analysis.py` | `output/cleaned/total_5classes_cleaned.csv` | `output/feature_analysis/*.svg`、`*.csv` | 2~3 分钟 | 特征重要性、KDE 分布、小提琴图 |
| **07** | `07_feature_reduction.py` | `output/cleaned/total_5classes_cleaned.csv` | `output/feature_reduction/Dataset_Reduced_Cascade.csv`、`*.svg` | 数秒 | **核心**：Filter（\|r\|>0.95 去重）+ PCA（保留 95% 方差），43 维 → ~15 维 |
| **08** | `08_reduction_evaluation.py` | `output/cleaned/...`、`output/feature_reduction/...` | `output/feature_reduction/Reduction_Effect_Comparison_*.csv` | 3~5 分钟 | 随机森林评估降维效果，含防泄露标准化 |
| **09** | `09_cross_model_evaluation.py` | `output/cleaned/...`、`output/feature_reduction/...` | `output/feature_reduction/Cross_Model_Reduction_Evaluation.csv` | 3~5 分钟 | SVM / XGBoost 跨模型验证 |
| **10** | `10.py` | `output/feature_reduction/Dataset_Reduced_Cascade.csv` | `output/ml_models_comparison/*.svg`、`*.csv`、`*.pkl`、`*.log` | 10~15 分钟 | **最终对比**：RF / SVM / XGBoost，含 RandomizedSearchCV 调参、混淆矩阵、ROC 曲线 |

### 5.1 关键脚本详解

#### Step 01：PCAP → CSV 特征提取

- **核心库**：`nfstream` + 自定义 `InitWinPlugin`
- **提取特征**：每条流约 80+ 维原始特征（后续在 Step 03 中筛选为 43 维）
- **输出**：每个 PCAP 对应一个 CSV，位于 `output/csv/{nonvpn,vpn}/`

#### Step 03：数据清洗（关键！）

- **防泄露处理**：明确剔除 `LEAKAGE_METADATA`（IP、MAC、端口、绝对时间戳、DPI 结果）
- **类别过滤**：剔除 `Browsing` 和 `P2P` 两类（样本过少或不够代表性）
- **10 分类标签**：`FineGrained_Label` = `{NonVPN/VPN}_{Chat/Email/File_Transfer/Streaming/VoIP}`
- **特征白名单**：保留论文定义的 43 维有效特征（时序 15 + 空间 18 + 协议 10）

#### Step 07：级联降维（论文核心算法）

1. **Filter 阶段**：计算信息增益（互信息），基于 Pearson 相关系数阈值 `|r| > 0.95` 剔除冗余特征，保留信息增益更高者（约 33 维）
2. **Extraction 阶段**：`StandardScaler` 标准化后，PCA 保留 95% 方差（约 15~16 维主成分）
3. **输出**：`Dataset_Reduced_Cascade.csv` 为 Step 10 的最终输入

#### Step 10：基线模型对比

- **Random Forest**：`class_weight='balanced'`，`RandomizedSearchCV` 调参
- **Linear SVM**：使用 `LinearSVC(dual=False)`，避免大数据量下 O(n³) 卡死
- **XGBoost**：`device='cuda'` 尝试 GPU 加速，无 GPU 自动回退 CPU
- **评估指标**：Accuracy、Precision、Recall、Macro-F1、AUC、训练时间

---

## 6. 实验二：CNN 深度学习实验

> ⚠️ **注意**：CNN 实验与传统机器学习流水线**相互独立**，数据预处理路径不同。

### 6.1 实验路线

```
PCAP 原始数据
    │
    ▼
pcap-npy-终.py          # 将 PCAP 转为 NPY 序列（分块处理，约 1500 字节/包）
    │
    ▼
全量抽样平衡训练-终.py   # ResNet1D 训练（10 分类）
    │
    ▼
全量数据模型检验-终.py   # 在完整数据集上验证最终模型
    │
    ▼
generate_comparison_results.py  # 生成对比图表（与 XGBoost 对比）
```

### 6.2 运行步骤

```bash
cd cnn

# 步骤 1：数据预处理（将 PCAP 转为模型可输入的 NPY 格式）
# 注意：脚本内硬编码路径为 ./datas/nonvpn_pcap 和 ./datas/vpn_pcap
# 建议先创建软链接或修改脚本内的 CONFIG['src_dirs'] 路径
python pcap-npy-终.py

# 步骤 2：训练 ResNet1D
# 输出：best_model.pth、混淆矩阵、训练曲线
python 全量抽样平衡训练-终.py

# 步骤 3：全量验证
python 全量数据模型检验-终.py

# 步骤 4：生成对比图表（与 10.py 中的 XGBoost 结果对比）
python generate_comparison_results.py
```

### 6.3 关键配置

| 参数 | 默认值 | 说明 |
|---|---|---|
| `seq_len` | 1500 | 每个数据包截取的字节数 |
| `batch_size` | 256 | 批大小 |
| `epochs` | 30 | 训练轮数 |
| `lr` | 1e-3 | 学习率 |
| `patience` | 5 | 早停耐心值 |
| `proxy_cap` | 500000 | 每类最大采样数（用于类别平衡） |

### 6.4 环境要求

- PyTorch ≥ 2.0
- CUDA（可选，用于 GPU 加速训练）
- 内存 ≥ 16 GB（预处理时会加载大量数据包）

---

## 7. 项目目录结构

```
bysj_thesis/
│
├── data_processing/              # 【传统机器学习】10 步核心流水线
│   ├── 01_pcap_to_csv.py         # Step 01：PCAP → CSV 特征提取
│   ├── 02_generate_labels.py     # Step 02：自动标注 + 合并
│   ├── 03_data_cleaning.py       # Step 03：数据清洗 + 10 分类标签
│   ├── 04_feature_selection.py   # Step 04：信息增益特征筛选
│   ├── 05_eda_analysis.py        # Step 05：EDA + 可视化
│   ├── 06_feature_analysis.py    # Step 06：特征重要性 + 工程
│   ├── 07_feature_reduction.py   # Step 07：Filter-PCA 级联降维 ⭐
│   ├── 08_reduction_evaluation.py # Step 08：降维效果评估
│   ├── 09_cross_model_evaluation.py # Step 09：跨模型验证
│   └── 10.py                     # Step 10：RF/SVM/XGBoost 对比
│
├── cnn/                          # 【深度学习】ResNet1D 实验
│   ├── pcap-npy-终.py            # PCAP → NPY 预处理
│   ├── 全量抽样平衡训练-终.py     # ResNet1D 训练
│   ├── 全量数据模型检验-终.py     # 最终模型验证
│   ├── generate_comparison_results.py  # 生成对比图表
│   └── output_academic_final/    # 训练输出（模型、图表、报告）
│
├── plotting_scripts/             # 独立绘图脚本（论文插图重绘）
│   ├── redraw_*.py               # 各图表重绘脚本
│   └── *.svg                     # 已生成的矢量图
│
├── dataset/                      # 【需自行准备】原始 PCAP 数据
│   ├── nonvpn_pcap/              # 非 VPN 流量（~109 个，~24 GB）
│   └── vpn_pcap/                 # VPN 流量（~31 个，~2.4 GB）
│
├── output/                       # 【运行后生成】中间输出
│   ├── csv/                      # Step 01 输出
│   ├── labeled/                  # Step 02 输出
│   ├── cleaned/                  # Step 03 输出
│   ├── selected/                 # Step 04 输出
│   ├── eda_analysis/             # Step 05 输出
│   ├── feature_analysis/         # Step 06 输出
│   ├── feature_reduction/        # Step 07~09 输出
│   └── ml_models_comparison/     # Step 10 输出
│
├── AGENTS.md                     # 项目技术文档（面向开发者）
├── README.md                     # 本文件
└── .gitignore                    # Git 忽略规则
```

---

## 8. 预期实验结果参考

### 8.1 二分类（VPN / nonVPN）

| 模型 | Accuracy | Macro-F1 | AUC |
|---|---|---|---|
| Random Forest | ~0.96 | ~0.96 | ~0.98 |
| Linear SVM | ~0.94 | ~0.94 | ~0.97 |
| XGBoost | ~0.96 | ~0.96 | ~0.98 |

### 8.2 10 分类（细粒度行为识别）

| 模型 | Accuracy | Macro-F1 | AUC |
|---|---|---|---|
| Random Forest | ~0.68 | ~0.65 | ~0.73 |
| Linear SVM | ~0.62 | ~0.58 | ~0.70 |
| XGBoost | ~0.70 | ~0.67 | ~0.75 |

### 8.3 降维效果

- 原始特征：43 维
- Filter 后：约 33 维（剔除 \|r\|>0.95 的高相关冗余特征）
- PCA 后：约 15~16 维主成分（保留 95% 方差）

> 以上为历史运行参考值，实际结果可能因随机种子、数据划分略有波动。

---

## 9. 常见问题 FAQ

### Q1：运行 01 时 nfstream 报错 / 安装失败？

**A**：nfstream 依赖底层网络库，Windows 上通常 `pip install nfstream` 即可。若失败：
- 确保已安装 **Microsoft Visual C++ Redistributable**
- 尝试 `conda install -c conda-forge nfstream`

### Q2：为什么 output/ 目录是空的？

**A**：`output/` 已写入 `.gitignore`，未随仓库上传。运行 Step 01 后会自动创建并填充。

### Q3：Step 10 中 XGBoost 报 CUDA 错误？

**A**：若电脑无 NVIDIA GPU 或 CUDA 未配置，XGBoost 会自动回退到 CPU 训练，仅打印警告信息，不影响运行。若希望强制使用 CPU，可修改 `10.py` 中 `args.use_gpu = False`。

### Q4：可以跳过中间步骤直接运行 10.py 吗？

**A**：**不可以**。`10.py` 硬编码读取 `output/feature_reduction/Dataset_Reduced_Cascade.csv`，该文件由 `07_feature_reduction.py` 生成。必须按 01→10 顺序执行。

### Q5：CNN 实验和传统机器学习实验必须都做吗？

**A**：**不是必须**。两者相互独立：
- 若只做传统机器学习：执行 Step 01 ~ 10 即可
- 若只做深度学习：准备数据后执行 `cnn/` 下的三个脚本即可

### Q6：如何在 Linux/macOS 上运行？

**A**：核心代码跨平台兼容，但需注意：
- 路径分隔符：脚本已使用 `os.path.join()`，通常无需修改
- 编码问题：Linux/macOS 默认 UTF-8，可删除脚本头部的 Windows 编码重定向代码
- nfstream 安装：`sudo apt-get install libpcap-dev`（Ubuntu/Debian）后再 `pip install nfstream`

### Q7：复现结果与论文中的数值有差异？

**A**：可能原因：
- RandomizedSearchCV 的随机性（已设置 `random_seed=42`，但 XGBoost 等库仍有不可完全复现的部分）
- 数据集版本差异（ISCXVPN2016 有多个分发版本，PCAP 文件可能略有不同）
- 库版本差异（不同版本的 scikit-learn、XGBoost 默认参数可能变化）

---

## 附录：快速启动检查清单

- [ ] 安装 Anaconda + Python 3.12
- [ ] 创建并激活 `bysj` 虚拟环境
- [ ] 安装全部依赖包（`pandas`, `numpy`, `matplotlib`, `seaborn`, `nfstream`, `scikit-learn`, `xgboost`, `joblib`, `torch`, `scapy`, `tqdm`）
- [ ] 下载 ISCXVPN2016 数据集
- [ ] 将 PCAP 文件放入 `dataset/nonvpn_pcap/` 和 `dataset/vpn_pcap/`
- [ ] 依次运行 `data_processing/01.py` → `10.py`
- [ ] （可选）运行 `cnn/` 下的深度学习实验
- [ ] 检查 `output/` 各子目录是否生成预期文件和 SVG 图表

---

> **作者**：Sinon771  
> **项目类型**：本科毕业设计  
> **研究主题**：基于视觉的加密网络流量分类方法研究

# Encrypted Traffic Classification Based on Visual Representation

> 本科毕业设计：《基于视觉的加密网络流量分类方法研究》配套实验代码

---

## 项目简介

本项目研究基于机器学习的加密网络流量分类方法，从 ISCXVPN2016 数据集提取流级统计特征，通过 Filter-PCA 级联降维，对比 Random Forest、Linear SVM 与 XGBoost 在二分类（VPN 识别）和 10 分类（细粒度行为识别）上的效果。同时包含基于 ResNet1D 的深度学习对比实验。

## 技术栈

- **Python 3.12** (Anaconda 环境 `bysj`)
- **nfstream** —— 网络流量特征提取
- **scikit-learn** —— 传统机器学习（PCA、特征选择、分类器）
- **XGBoost** —— 梯度提升树
- **PyTorch** —— ResNet1D 深度学习模型
- **matplotlib / seaborn** —— 科研图表绘制

## 项目结构

```
bysj_thesis/
├── data_processing/        # 核心处理脚本（10 步顺序流水线）
│   ├── 01_pcap_to_csv.py
│   ├── 02_generate_labels.py
│   ├── 03_data_cleaning.py
│   ├── 04_feature_selection.py
│   ├── 05_eda_analysis.py
│   ├── 06_feature_analysis.py
│   ├── 07_feature_reduction.py
│   ├── 08_reduction_evaluation.py
│   ├── 09_cross_model_evaluation.py
│   └── 10.py               # 基线模型对比
├── cnn/                    # ResNet1D 深度学习实验
├── dataset/                # 原始 PCAP 数据（需自行准备）
├── output/                 # 中间输出（脚本运行后生成）
├── plotting_scripts/       # 图表重绘脚本
└── AGENTS.md               # 项目详细说明（面向开发者）
```

## 运行方式

脚本之间存在严格的数据依赖，**必须按编号顺序执行**：

```bash
# 示例
python data_processing/01_pcap_to_csv.py
python data_processing/02_generate_labels.py
# ... 依此类推至 10.py
```

详见 `AGENTS.md` 中的"执行顺序与流水线"章节。

## 依赖环境

本项目使用 Anaconda 虚拟环境 `bysj` 运行，主要依赖包括：

| 库 | 用途 |
|---|---|
| `nfstream` | 网络流量特征提取 |
| `pandas`, `numpy` | 数据处理 |
| `matplotlib`, `seaborn` | 可视化 |
| `scikit-learn` | 机器学习 |
| `xgboost` | XGBoost 分类器 |
| `joblib` | 模型序列化 |
| `torch`, `torchvision` | 深度学习 |

## 数据集说明

本项目基于 **ISCXVPN2016** 数据集。由于原始 PCAP 文件体积较大（约 26GB），未纳入版本控制。

- 将数据集放入 `dataset/nonvpn_pcap/` 与 `dataset/vpn_pcap/`
- 运行 `01_pcap_to_csv.py` 开始特征提取

## 核心算法

- **特征体系**：43 维流级统计特征（时序 / 空间 / 协议三维度）
- **级联降维**：信息增益过滤（Filter）+ PCA 正交重构（Extraction），43 维 → 约 15 维主成分
- **分类任务**：
  - 二分类：VPN / NonVPN
  - 10 分类：NonVPN/VPN × Chat/Email/File Transfer/Streaming/VoIP

## 许可证

本项目为学术毕业设计代码，仅供学习参考。

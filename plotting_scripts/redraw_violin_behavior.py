#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件：redraw_violin_behavior.py
功能：独立重绘TOP4核心特征在5类流量行为下的小提琴图，拆分为上下两张图（各1×2），放大坐标轴刻度标签
执行顺序：独立脚本，不依赖流水线顺序，可直接运行
输入：output/cleaned/total_5classes_cleaned.csv
输出：
  - plotting_scripts/08a_TOP2_First_Behavior_Distribution_Violin.svg
  - plotting_scripts/08b_TOP2_Second_Behavior_Distribution_Violin.svg
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import rcParams
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_selection import mutual_info_classif
import warnings

warnings.filterwarnings('ignore')

# Windows UTF-8 编码处理
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# 设置 matplotlib 参数为科学出版物风格
rcParams['font.family'] = 'Arial'
rcParams['figure.dpi'] = 300
rcParams['savefig.dpi'] = 300
rcParams['font.size'] = 10
rcParams['axes.titlesize'] = 14
rcParams['axes.labelsize'] = 12
rcParams['xtick.labelsize'] = 10
rcParams['ytick.labelsize'] = 10
rcParams['legend.fontsize'] = 9
rcParams['lines.linewidth'] = 2
rcParams['axes.linewidth'] = 1
rcParams['xtick.major.width'] = 1
rcParams['ytick.major.width'] = 1
rcParams['xtick.minor.width'] = 0.5
rcParams['ytick.minor.width'] = 0.5

# 路径配置
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 项目根目录
INPUT_FILE = os.path.join(BASE_DIR, "output", "cleaned", "total_5classes_cleaned.csv")
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))  # 本脚本所在目录即输出目录

# 确保输出目录存在
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# 读取数据
df = pd.read_csv(INPUT_FILE, low_memory=False)

# 定义数值特征列
numeric_cols = [col for col in df.columns if col not in ['FineGrained_Label', 'traffic_type', 'vpn_status']]
X = df[numeric_cols].copy()

# 计算VPN二分类信息增益，取TOP4核心特征
le_vpn = LabelEncoder()
y_vpn = le_vpn.fit_transform(df['vpn_status'])
mi_vpn = mutual_info_classif(X, y_vpn, random_state=42, discrete_features='auto')
importance_vpn = pd.DataFrame({
    'Feature': X.columns,
    'Information_Gain': mi_vpn
}).sort_values('Information_Gain', ascending=False).reset_index(drop=True)
top4_features = importance_vpn['Feature'].head(4).tolist()
print(f"选取TOP4核心特征用于可视化：{top4_features}")

# 准备行为标签
df['label_behavior'] = df['traffic_type']

# ==========================================
# 上图：前两个特征（上半部分）
# ==========================================
fig, axes = plt.subplots(1, 2, figsize=(18, 8))  # 1行2列，扁平布局
axes = axes.flatten()

for idx, feature in enumerate(top4_features[:2]):
    ax = axes[idx]
    log_feature = np.log1p(df[feature])
    df_plot = df.copy()
    df_plot['log_feature'] = log_feature

    sns.violinplot(data=df_plot, x='label_behavior', y='log_feature',
                   palette='Set2', ax=ax, inner='quartile')

    ax.set_title(f'Distribution of {feature} Across Traffic Behaviors',
                 fontsize=15, fontweight='bold')           # ← 子图标题字号
    ax.set_xlabel('Traffic Behavior Type', fontsize=13)   # ← X轴标签字号
    ax.set_ylabel('Feature Value (log1p transformed)', fontsize=13)  # ← Y轴标签字号
    ax.tick_params(axis='x', rotation=30, labelsize=18)   # ← X轴刻度标签字号
    ax.tick_params(axis='y', labelsize=12)                # ← Y轴刻度标签字号
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', alpha=0.2, linestyle='--')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '08a_TOP2_First_Behavior_Distribution_Violin.svg'),
            format='svg', dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ 已保存：{OUTPUT_DIR}/08a_TOP2_First_Behavior_Distribution_Violin.svg")

# ==========================================
# 下图：后两个特征（下半部分）
# ==========================================
fig, axes = plt.subplots(1, 2, figsize=(18, 8))  # 1行2列，扁平布局
axes = axes.flatten()

for idx, feature in enumerate(top4_features[2:]):
    ax = axes[idx]
    log_feature = np.log1p(df[feature])
    df_plot = df.copy()
    df_plot['log_feature'] = log_feature

    sns.violinplot(data=df_plot, x='label_behavior', y='log_feature',
                   palette='Set2', ax=ax, inner='quartile')

    ax.set_title(f'Distribution of {feature} Across Traffic Behaviors',
                 fontsize=15, fontweight='bold')           # ← 子图标题字号
    ax.set_xlabel('Traffic Behavior Type', fontsize=13)   # ← X轴标签字号
    ax.set_ylabel('Feature Value (log1p transformed)', fontsize=13)  # ← Y轴标签字号
    ax.tick_params(axis='x', rotation=30, labelsize=18)   # ← X轴刻度标签字号
    ax.tick_params(axis='y', labelsize=12)                # ← Y轴刻度标签字号
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', alpha=0.2, linestyle='--')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '08b_TOP2_Second_Behavior_Distribution_Violin.svg'),
            format='svg', dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ 已保存：{OUTPUT_DIR}/08b_TOP2_Second_Behavior_Distribution_Violin.svg")

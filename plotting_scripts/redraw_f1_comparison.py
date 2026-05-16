#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件：redraw_f1_comparison.py
功能：直接读取已有XGBoost指标CSV和ResNet硬编码F1数据，重绘逐类别F1对比柱状图（放大数字及标签）
执行顺序：独立脚本，无需训练，秒级出图
输入：
  - cnn/output_academic_final/comparison/xgboost_10class_metrics.csv
  - cnn/generate_comparison_results.py 中的 RESNET_TEST_F1 硬编码数据
输出：plotting_scripts/f1_comparison_xgb_vs_resnet.svg
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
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
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XGB_CSV = os.path.join(BASE_DIR, "cnn", "output_academic_final", "comparison", "xgboost_10class_metrics.csv")
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# ================= ResNet 固定数据（来自 generate_comparison_results.py）=================
RESNET_CLASSES = [
    'NonVPN_Chat', 'NonVPN_Email', 'NonVPN_File_Transfer',
    'NonVPN_Streaming', 'NonVPN_VoIP',
    'VPN_Chat', 'VPN_Email', 'VPN_File_Transfer',
    'VPN_Streaming', 'VPN_VoIP'
]

RESNET_TO_XGB = {
    'NonVPN_Chat': 'Chat_nonVPN',
    'NonVPN_Email': 'Email_nonVPN',
    'NonVPN_File_Transfer': 'File Transfer_nonVPN',
    'NonVPN_Streaming': 'Streaming_nonVPN',
    'NonVPN_VoIP': 'VoIP_nonVPN',
    'VPN_Chat': 'Chat_VPN',
    'VPN_Email': 'Email_VPN',
    'VPN_File_Transfer': 'File Transfer_VPN',
    'VPN_Streaming': 'Streaming_VPN',
    'VPN_VoIP': 'VoIP_VPN',
}

RESNET_TEST_F1 = {
    'NonVPN_Chat': 0.9879,
    'NonVPN_Email': 0.9739,
    'NonVPN_File_Transfer': 0.9945,
    'NonVPN_Streaming': 0.9996,
    'NonVPN_VoIP': 0.9932,
    'VPN_Chat': 0.9985,
    'VPN_Email': 0.9994,
    'VPN_File_Transfer': 0.9994,
    'VPN_Streaming': 0.9998,
    'VPN_VoIP': 1.0000,
}

# ================= 读取 XGBoost 指标 =================
print(f"读取 XGBoost 指标: {XGB_CSV}")
xgb_df = pd.read_csv(XGB_CSV)
xgb_f1 = {}
for _, row in xgb_df.iterrows():
    xgb_f1[row['Class']] = row['F1-Score']

# ================= 准备数据 =================
resnet_vals = []
xgb_vals = []
labels = []

for cls in RESNET_CLASSES:
    labels.append(cls)
    resnet_vals.append(RESNET_TEST_F1[cls])
    xgb_cls = RESNET_TO_XGB[cls]
    xgb_vals.append(xgb_f1.get(xgb_cls, 0.0))

x = np.arange(len(labels))
width = 0.35

# ================= 绘图（字号放大）=================
plt.figure(figsize=(18, 9))

bars1 = plt.bar(x - width/2, resnet_vals, width, label='1D-ResNet', color='#A9C4EB')
bars2 = plt.bar(x + width/2, xgb_vals, width, label='XGBoost', color='#F4CCCC')

plt.ylabel('F1-Score', fontsize=20)                     # ← Y轴标签字号
plt.title('Per-Class F1-Score Comparison: XGBoost vs 1D-ResNet',
         fontsize=22, fontweight='bold')                # ← 图表标题字号
plt.xticks(x, labels, rotation=45, ha='right',
          fontsize=20)                                  # ← X轴刻度标签字号
plt.yticks(fontsize=15)                                 # ← Y轴刻度字号
plt.ylim(0, 1.05)

plt.legend(fontsize=20, title_fontsize=20, frameon=True) # ← 图例字号
plt.grid(axis='y', linestyle='--', alpha=0.7)

# 柱顶数字放大
for bar in bars1:
    height = bar.get_height()
    plt.annotate(f'{height:.3f}',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3), textcoords="offset points",
                ha='center', va='bottom',
                fontsize=16)           # ← ResNet柱顶数字字号

for bar in bars2:
    height = bar.get_height()
    plt.annotate(f'{height:.3f}',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3), textcoords="offset points",
                ha='center', va='bottom',
                fontsize=16)           # ← XGBoost柱顶数字字号

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'f1_comparison_xgb_vs_resnet.svg'),
            format='svg', dpi=300, bbox_inches='tight')
plt.close()

print(f"✅ 已保存: {OUTPUT_DIR}/f1_comparison_xgb_vs_resnet.svg")

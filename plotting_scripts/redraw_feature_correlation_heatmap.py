#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件：redraw_feature_correlation_heatmap.py
功能：独立重绘43维特征相关性矩阵热力图（放大坐标轴刻度标签）
执行顺序：独立脚本，不依赖流水线顺序，可直接运行
输入：output/cleaned/total_5classes_cleaned.csv
输出：plotting_scripts/04_feature_correlation_heatmap.svg
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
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
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 项目根目录
INPUT_FILE = os.path.join(BASE_DIR, "output", "cleaned", "total_5classes_cleaned.csv")
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))  # 本脚本所在目录即输出目录

# 确保输出目录存在
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# 特征名称映射字典，用于简化显示
FEATURE_NAME_MAP = {
    'bidirectional_duration_ms': 'Bi_Dur',
    'src2dst_duration_ms': 'S2D_Dur',
    'dst2src_duration_ms': 'D2S_Dur',
    'bidirectional_min_piat_ms': 'Bi_MinPIAT',
    'bidirectional_mean_piat_ms': 'Bi_MeanPIAT',
    'bidirectional_max_piat_ms': 'Bi_MaxPIAT',
    'bidirectional_stddev_piat_ms': 'Bi_StdPIAT',
    'src2dst_min_piat_ms': 'S2D_MinPIAT',
    'src2dst_mean_piat_ms': 'S2D_MeanPIAT',
    'src2dst_max_piat_ms': 'S2D_MaxPIAT',
    'src2dst_stddev_piat_ms': 'S2D_StdPIAT',
    'dst2src_min_piat_ms': 'D2S_MinPIAT',
    'dst2src_mean_piat_ms': 'D2S_MeanPIAT',
    'dst2src_max_piat_ms': 'D2S_MaxPIAT',
    'dst2src_stddev_piat_ms': 'D2S_StdPIAT',
    'bidirectional_packets': 'Bi_Pkts',
    'bidirectional_bytes': 'Bi_Bytes',
    'src2dst_packets': 'S2D_Pkts',
    'src2dst_bytes': 'S2D_Bytes',
    'dst2src_packets': 'D2S_Pkts',
    'dst2src_bytes': 'D2S_Bytes',
    'bidirectional_min_ps': 'Bi_MinPS',
    'bidirectional_mean_ps': 'Bi_MeanPS',
    'bidirectional_max_ps': 'Bi_MaxPS',
    'bidirectional_stddev_ps': 'Bi_StdPS',
    'src2dst_min_ps': 'S2D_MinPS',
    'src2dst_mean_ps': 'S2D_MeanPS',
    'src2dst_max_ps': 'S2D_MaxPS',
    'src2dst_stddev_ps': 'S2D_StdPS',
    'dst2src_min_ps': 'D2S_MinPS',
    'dst2src_mean_ps': 'D2S_MeanPS',
    'dst2src_max_ps': 'D2S_MaxPS',
    'dst2src_stddev_ps': 'D2S_StdPS',
    'protocol': 'Protocol',
    'ip_version': 'IP_Ver',
    'bidirectional_syn_packets': 'Bi_SYN',
    'bidirectional_ack_packets': 'Bi_ACK',
    'bidirectional_fin_packets': 'Bi_FIN',
    'bidirectional_rst_packets': 'Bi_RST',
    'src2dst_syn_packets': 'S2D_SYN',
    'src2dst_ack_packets': 'S2D_ACK',
    'dst2src_syn_packets': 'D2S_SYN',
    'dst2src_ack_packets': 'D2S_ACK'
}

# 读取数据
df = pd.read_csv(INPUT_FILE)

# 提取数值型特征并计算相关系数矩阵
numerical_features = df.select_dtypes(include=[np.number]).columns.tolist()
corr_matrix = df[numerical_features].corr()
corr_matrix_renamed = corr_matrix.rename(columns=FEATURE_NAME_MAP, index=FEATURE_NAME_MAP)

print(f"数值型特征数量：{len(numerical_features)}")
print("正在创建相关性热力图...")

# 创建相关性热力图（刻度标签放大）
fig, ax = plt.subplots(figsize=(32, 30))  # 画布进一步加大，容纳43个放大后的标签

sns.heatmap(corr_matrix_renamed,
            annot=False,
            cmap='coolwarm',
            center=0,
            square=True,
            linewidths=0.5,
            cbar_kws={'shrink': 0.8},
            vmin=-1,
            vmax=1,
            ax=ax)


plt.xticks(rotation=90, ha='center', fontsize=24)            # ← X轴刻度标签字号
plt.yticks(rotation=0, fontsize=24)                          # ← Y轴刻度标签字号

# 放大 colorbar 刻度字号
if ax.collections:
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=24)                        # ← colorbar刻度字号
    cbar.set_label('Correlation', fontsize=24)              # ← colorbar标签字号（可选）

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '04_feature_correlation_heatmap.svg'),
            format='svg', bbox_inches='tight')
plt.close()

print(f"\n图表已保存至：{os.path.join(OUTPUT_DIR, '04_feature_correlation_heatmap.svg')}")

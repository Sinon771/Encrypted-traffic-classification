#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件：redraw_cross_tab_heatmap.py
功能：独立重绘 VPN/NonVPN vs 流量类型交叉表热力图（放大图中数字及标签）
执行顺序：独立脚本，不依赖流水线顺序，可直接运行
输入：output/cleaned/total_5classes_cleaned.csv
输出：plotting_scripts/03_cross_tabulation_heatmap.svg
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

# 读取数据
df = pd.read_csv(INPUT_FILE)

# 创建交叉表（VPN/NonVPN vs 流量类型）
df['traffic_type_clean'] = df['FineGrained_Label'].str.replace('NonVPN_', '').str.replace('VPN_', '')
df['vpn_status_clean'] = df['FineGrained_Label'].str.split('_').str[0]
crosstab = pd.crosstab(df['vpn_status_clean'], df['traffic_type_clean'])
print("VPN/NonVPN vs 流量类型交叉表：")
print(crosstab)

# 创建热力图（字号放大）
fig, ax = plt.subplots(figsize=(12, 7))  # 画布适当加大，给放大后的元素留足空间

sns.heatmap(crosstab,
            annot=True,
            fmt='d',
            cmap='YlOrRd',
            ax=ax,
            annot_kws={'size': 20, 'weight': 'bold'},   # ← 热力图格子内数字字号+加粗
            cbar_kws={'label': 'Sample Count'})          # colorbar标签

ax.set_title('VPN/NonVPN vs Traffic Type Cross-tabulation',
             fontsize=16, fontweight='bold')              # ← 图表标题字号
ax.set_xlabel('Traffic Type', fontsize=14)               # ← X轴标签字号
ax.set_ylabel('VPN Status', fontsize=14)                 # ← Y轴标签字号

ax.tick_params(axis='x', labelsize=18)                   # ← X轴刻度标签字号
ax.tick_params(axis='y', labelsize=18)                   # ← Y轴刻度标签字号

# 单独放大 colorbar 刻度字号
if ax.collections:
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=12)                    # ← colorbar刻度字号
    cbar.set_label('Sample Count', fontsize=14)          # ← colorbar标签字号

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '03_cross_tabulation_heatmap.svg'),
            format='svg', bbox_inches='tight')
plt.close()

print(f"\n图表已保存至：{os.path.join(OUTPUT_DIR, '03_cross_tabulation_heatmap.svg')}")

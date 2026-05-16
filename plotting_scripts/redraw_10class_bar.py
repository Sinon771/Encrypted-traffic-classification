#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件：redraw_10class_bar.py
功能：独立重绘10类细粒度流量样本分布柱状图（放大坐标字号和数字）
执行顺序：独立脚本，不依赖流水线顺序，可直接运行
输入：output/cleaned/total_5classes_cleaned.csv
输出：plotting_scripts/02_multi_class_distribution_bar.svg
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
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 项目根目录
INPUT_FILE = os.path.join(BASE_DIR, "output", "cleaned", "total_5classes_cleaned.csv")
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))  # 本脚本所在目录即输出目录

# 确保输出目录存在
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# 读取数据
df = pd.read_csv(INPUT_FILE)

# 计算10类细粒度标签分布
label_dist = df['FineGrained_Label'].value_counts()
print("10类细粒度流量样本分布：")
for label, count in label_dist.items():
    print(f"  {label}: {count:,} ({count / len(df) * 100:.2f}%)")

# 创建10分类条形图（科研风格，字号放大）
fig, ax = plt.subplots(figsize=(14, 7))  # 画布适当加大，防止字放大后拥挤

n_bars = len(label_dist)
cmap = plt.cm.Blues(np.linspace(0.3, 0.9, n_bars))
bars = ax.bar(range(n_bars), label_dist.values, color=cmap, width=0.7,
              edgecolor='white', linewidth=0.5)

ax.set_xlabel('Traffic Class', fontsize=18, fontweight='bold')   # ← X轴标签字号
ax.set_ylabel('Sample Count', fontsize=18, fontweight='bold')  # ← Y轴标签字号
ax.set_title('10-Class Fine-grained Traffic Sample Distribution (Bar Chart)',
             fontsize=16, fontweight='bold', pad=18)             # ← 图表标题字号

ax.set_xticks(range(n_bars))
ax.set_xticklabels(label_dist.index, rotation=45, ha='right',
                   fontsize=18)                                   # ← X轴刻度标签字号

ax.tick_params(axis='y', labelsize=15)                           # ← Y轴刻度字号

ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=0.8)
ax.set_axisbelow(True)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_linewidth(1)
ax.spines['bottom'].set_linewidth(1)

# 在条形图上添加数值标签（字号放大）
for bar in bars:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2., height,
            f'{int(height):,}',
            ha='center', va='bottom',
            fontsize=15, fontweight='bold')                        # ← 柱顶数字字号

ax.ticklabel_format(axis='y', style='scientific', scilimits=(0, 0))

# 放大Y轴科学计数法偏移文本（如 1e5）
ax.yaxis.get_offset_text().set_fontsize(12)                      # ← Y轴科学计数法偏移字号

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '02_multi_class_distribution_bar.svg'),
            format='svg', bbox_inches='tight')
plt.close()

print(f"\n图表已保存至：{os.path.join(OUTPUT_DIR, '02_multi_class_distribution_bar.svg')}")

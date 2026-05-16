#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件：redraw_10class_pie.py
功能：独立重绘10类细粒度流量样本分布饼图（无饼内数字、大图例、缩小饼图）
执行顺序：独立脚本，不依赖流水线顺序，可直接运行
输入：output/cleaned/total_5classes_cleaned.csv
输出：plotting_scripts/02_multi_class_distribution_pie.svg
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

# 创建10分类饼图（科研风格，优化标签显示）
fig, ax = plt.subplots(figsize=(12, 10))  # 创建更大的图形和坐标轴
# 使用科学配色方案
colors = plt.cm.Set3(np.linspace(0, 1, len(label_dist)))  # 使用柔和配色
explode = [0.02] * len(label_dist)  # 每个扇区略微分离
# 饼内不显示任何数字/标签，仅保留色块，避免小扇区文字糊在一起
wedges, texts = ax.pie(label_dist.values,  # 创建饼图
                       explode=explode,  # 添加扇区分离效果
                       labels=None,  # 不显示标签
                       autopct=None,  # 不显示百分比
                       colors=colors,  # 设置颜色
                       startangle=90,  # 设置起始角度
                       radius=0.65,  # 适当缩小饼图，为外部图例腾出空间
                       wedgeprops={'linewidth': 0.5, 'edgecolor': 'white'})  # 设置边框
# 替换掉原来的 ax.set_title(...)
fig.suptitle('10-Class Fine-grained Traffic Sample Distribution (Pie Chart)',
             fontsize=16, fontweight='bold', y=0.98)
# 添加外部图例，包含标签、样本量和百分比，字体放大
legend_labels = [f'{label}: {count:,} ({count / len(df) * 100:.1f}%)'
                 for label, count in zip(label_dist.index, label_dist.values)]
legend = ax.legend(wedges, legend_labels,
                   loc='center left',
                   bbox_to_anchor=(1.05, 0.5),
                   fontsize=18,
                   frameon=False,
                   title='Traffic Classes',
                   title_fontsize=18)
plt.tight_layout()  # 调整布局
plt.savefig(os.path.join(OUTPUT_DIR, '02_multi_class_distribution_pie.svg'),  # 保存图形
            format='svg', bbox_inches='tight')
plt.close()  # 关闭图形

print(f"\n图表已保存至：{os.path.join(OUTPUT_DIR, '02_multi_class_distribution_pie.svg')}")

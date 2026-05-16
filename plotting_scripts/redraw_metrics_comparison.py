#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件：redraw_metrics_comparison.py
功能：直接读取已有实验结果的CSV指标数据，重绘模型对比柱状图（放大图中数字及标签）
执行顺序：独立脚本，无需训练，秒级出图
输入：output/ml_models_comparison/*_Comparison_Summary.csv
输出：plotting_scripts/VPN_Binary_metrics_comparison.svg
       plotting_scripts/10Class_FineGrained_metrics_comparison.svg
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
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT_DIR = os.path.join(BASE_DIR, "output", "ml_models_comparison")
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)


def draw_metrics_comparison(csv_file, task_name, output_dir):
    """读取指标CSV，绘制放大版柱状图"""
    if not os.path.exists(csv_file):
        print(f"⚠️ 文件不存在，跳过: {csv_file}")
        return

    metrics_df = pd.read_csv(csv_file)
    print(f"\n加载 {task_name} 指标数据:")
    print(metrics_df)

    # 转换长格式用于 seaborn
    metrics_melt = metrics_df.melt(id_vars='Model', var_name='Metric', value_name='Value')

    plt.figure(figsize=(14, 8))
    ax = sns.barplot(data=metrics_melt, x='Metric', y='Value', hue='Model', palette='Set2')

    plt.title(f'{task_name} - Core Metrics Comparison',
              fontsize=16, fontweight='bold')               # ← 图表标题字号
    plt.xlabel('Evaluation Metric', fontsize=13)            # ← X轴标签字号
    plt.ylabel('Score', fontsize=13)                        # ← Y轴标签字号
    plt.xticks(fontsize=18)                                 # ← X轴刻度标签字号
    plt.yticks(fontsize=12)                                 # ← Y轴刻度标签字号
    plt.ylim(0, 1.05)

    # 图例放大
    plt.legend(title='Model', fontsize=18, title_fontsize=18, frameon=True)  # ← 图例字号

    plt.grid(axis='y', linestyle='--', alpha=0.7)

    # 柱顶数字放大
    for p in ax.patches:
        height = p.get_height()
        if height > 0:
            ax.annotate(f'{height:.3f}',
                        (p.get_x() + p.get_width() / 2., height),
                        ha='center', va='bottom',
                        fontsize=18, fontweight='bold')     # ← 柱顶数字字号

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{task_name}_metrics_comparison.svg'),
                format='svg', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ 已保存: {task_name}_metrics_comparison.svg")


# ============================================================
# 绘制两张 Metrics 对比图（VPN二分类 + 10分类细粒度）
# ============================================================
draw_metrics_comparison(
    os.path.join(INPUT_DIR, 'VPN_Binary_Comparison_Summary.csv'),
    'VPN_Binary', OUTPUT_DIR
)

draw_metrics_comparison(
    os.path.join(INPUT_DIR, '10Class_FineGrained_Comparison_Summary.csv'),
    '10Class_FineGrained', OUTPUT_DIR
)

print("\n🎉 全部指标对比图重绘完成！")

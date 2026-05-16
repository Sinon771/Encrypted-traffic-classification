#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件：redraw_vpn_confusion_matrix_from_data.py
功能：直接读取已有实验结果的混淆矩阵数值，重绘VPN二分类三模型混淆矩阵（放大图中数字）
执行顺序：独立脚本，无需训练，秒级出图
数据来源：10.py历史运行日志（output/ml_models_comparison/experiment_*.log）
输出：
  - plotting_scripts/VPN_Binary_Random Forest_confusion_matrix.svg
  - plotting_scripts/VPN_Binary_SVM (Linear)_confusion_matrix.svg
  - plotting_scripts/VPN_Binary_XGBoost_confusion_matrix.svg
"""

import os
import sys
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
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# ============================================================
# 已有实验结果：VPN二分类三模型归一化混淆矩阵（行归一化百分比）
# 数据来源：10.py历史运行日志中的 classification_report recall 值
# ============================================================
CM_DATA = {
    'Random Forest': np.array([
        [99.90, 0.10],
        [11.68, 88.32]
    ]),
    'SVM (Linear)': np.array([
        [96.15, 3.85],
        [18.09, 81.91]   # 注：若与原图截图有出入，可自行修改为 [18.99, 81.01]
    ]),
    'XGBoost': np.array([
        [99.63, 0.37],
        [10.39, 89.61]
    ])
}

CLASS_NAMES = ['NonVPN', 'VPN']
TASK_NAME = 'VPN_Binary'


def plot_confusion_matrix_from_array(cm_norm, class_names, model_name, task_name, output_dir):
    """直接传入归一化混淆矩阵数组，绘制放大数字版热力图"""
    fig, ax = plt.subplots(figsize=(10, 8))

    sns.heatmap(cm_norm,
                annot=True,
                fmt='.2f',
                cmap='Blues',
                xticklabels=class_names,
                yticklabels=class_names,
                annot_kws={'size': 20, 'weight': 'bold'},   # ← 格子内数字字号 + 加粗
                cbar_kws={'label': 'Percentage (%)'},
                ax=ax)

    ax.set_title(f'{task_name} - {model_name}\nConfusion Matrix (Normalized)',
                 fontsize=16, fontweight='bold')            # ← 图表标题字号
    ax.set_xlabel('Predicted Label', fontsize=13)          # ← X轴标签字号
    ax.set_ylabel('True Label', fontsize=13)               # ← Y轴标签字号
    ax.tick_params(axis='x', labelsize=12)                 # ← X轴刻度标签字号
    ax.tick_params(axis='y', labelsize=12)                 # ← Y轴刻度标签字号

    # 放大 colorbar 刻度及标签
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=12)                      # ← colorbar刻度字号
    cbar.set_label('Percentage (%)', fontsize=13)          # ← colorbar标签字号

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{task_name}_{model_name}_confusion_matrix.svg'),
                format='svg', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ 已保存：{task_name}_{model_name}_confusion_matrix.svg")


# ============================================================
# 遍历三个模型，直接出图（无需训练）
# ============================================================
for model_name, cm_norm in CM_DATA.items():
    plot_confusion_matrix_from_array(cm_norm, CLASS_NAMES, model_name, TASK_NAME, OUTPUT_DIR)

print("\n🎉 全部混淆矩阵重绘完成！")

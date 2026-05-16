#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件：redraw_feature_importance_bar.py
功能：独立重绘信息增益水平柱状图（VPN二分类 + 10分类细粒度），放大坐标轴刻度标签
执行顺序：独立脚本，不依赖流水线顺序，可直接运行
输入：output/cleaned/total_5classes_cleaned.csv
输出：
  - plotting_scripts/05_VPN_Binary_Feature_Importance.svg
  - plotting_scripts/06_10Class_FineGrained_Feature_Importance.svg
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

# ==========================================
# 1. VPN二分类任务特征重要性
# ==========================================
print("\n--- VPN二分类任务特征重要性 ---")
le_vpn = LabelEncoder()
y_vpn = le_vpn.fit_transform(df['vpn_status'])
mi_vpn = mutual_info_classif(X, y_vpn, random_state=42, discrete_features='auto')

importance_vpn = pd.DataFrame({
    'Feature': X.columns,
    'Information_Gain': mi_vpn
}).sort_values('Information_Gain', ascending=False).reset_index(drop=True)

# 可视化（字号放大）
plt.figure(figsize=(16, 18))                                   # 画布加宽，给放大的Y轴标签留空间
sns.barplot(x='Information_Gain', y='Feature', data=importance_vpn, palette='Blues_d')
plt.title('Information Gain for All Features - VPN Binary Classification',
          fontsize=16, fontweight='bold')                      # ← 图表标题字号
plt.xlabel('Information Gain', fontsize=14)                    # ← X轴标签字号
plt.ylabel('Feature Name', fontsize=14)                        # ← Y轴标签字号
plt.xticks(fontsize=12)                                        # ← X轴刻度数字字号
plt.yticks(fontsize=18)                                        # ← Y轴刻度标签（特征名）字号
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '05_VPN_Binary_Feature_Importance.svg'),
            format='svg', dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ 已保存：{OUTPUT_DIR}/05_VPN_Binary_Feature_Importance.svg")

# ==========================================
# 2. 10分类细粒度任务特征重要性
# ==========================================
print("\n--- 10分类细粒度任务特征重要性 ---")
le_behavior = LabelEncoder()
y_behavior = le_behavior.fit_transform(df['traffic_type'])
mi_behavior = mutual_info_classif(X, y_behavior, random_state=42, discrete_features='auto')

importance_behavior = pd.DataFrame({
    'Feature': X.columns,
    'Information_Gain': mi_behavior
}).sort_values('Information_Gain', ascending=False).reset_index(drop=True)

# 可视化（字号放大）
plt.figure(figsize=(16, 18))                                   # 画布加宽，给放大的Y轴标签留空间
sns.barplot(x='Information_Gain', y='Feature', data=importance_behavior, palette='viridis')
plt.title('Information Gain for All Features - 10-Class Fine-Grained Classification',
          fontsize=16, fontweight='bold')                      # ← 图表标题字号
plt.xlabel('Information Gain', fontsize=14)                    # ← X轴标签字号
plt.ylabel('Feature Name', fontsize=14)                        # ← Y轴标签字号
plt.xticks(fontsize=12)                                        # ← X轴刻度数字字号
plt.yticks(fontsize=18)                                        # ← Y轴刻度标签（特征名）字号
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '06_10Class_FineGrained_Feature_Importance.svg'),
            format='svg', dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ 已保存：{OUTPUT_DIR}/06_10Class_FineGrained_Feature_Importance.svg")

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
 文件：06_feature_analysis.py
 功能：基于信息增益的特征重要性评估、特征工程和高区分度特征可视化
 执行顺序：第6步（共6步），前置步骤：05_eda_analysis.py，后置步骤：无
 输入：output/cleaned/total_5classes_cleaned.csv，输出：output/feature_analysis/（特征重要性报告、特征工程数据、可视化图表）
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_selection import mutual_info_classif
import warnings

warnings.filterwarnings('ignore')

# 设置学术风格的matplotlib参数
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 9
plt.rcParams['lines.linewidth'] = 2
plt.rcParams['axes.linewidth'] = 1

# 数据集路径
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT_FILE = os.path.join(BASE_DIR, "output", "cleaned", "total_5classes_cleaned.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "output", "feature_analysis")

# 创建输出目录
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# 加载数据
df = pd.read_csv(INPUT_FILE, low_memory=False)

# 定义数值特征列
numeric_cols = [col for col in df.columns if col not in ['FineGrained_Label', 'traffic_type', 'vpn_status']]

# 确保标签列存在
df['label_vpn'] = df['vpn_status']
df['label_behavior'] = df['traffic_type']

# ==========================================
# 5. 特征重要性评估（基于信息增益）
# ==========================================
print("\n" + "=" * 80)
print("🏆 步骤4：基于信息增益的特征重要性评估")
print("=" * 80)

# 数据准备
X = df[numeric_cols].copy()

# -------------------------- 5.1 VPN二分类任务特征重要性 --------------------------
print("\n--- VPN二分类任务特征重要性 ---")
# 标签编码
le_vpn = LabelEncoder()
y_vpn = le_vpn.fit_transform(df['label_vpn'])

# 计算信息增益（互信息）
mi_vpn = mutual_info_classif(X, y_vpn, random_state=42, discrete_features='auto')

# 提取特征重要性
importance_vpn = pd.DataFrame({
    'Feature': X.columns,
    'Information_Gain': mi_vpn
}).sort_values('Information_Gain', ascending=False).reset_index(drop=True)
print("所有特征信息增益排序：")
print(importance_vpn)
importance_vpn.to_csv(f'{OUTPUT_DIR}/VPN_Binary_Feature_Importance.csv', index=False, encoding='utf-8-sig')

# 可视化所有特征的信息增益（英文标题）
plt.figure(figsize=(14, 16))
sns.barplot(x='Information_Gain', y='Feature', data=importance_vpn, palette='Blues_d')
plt.title('Information Gain for All Features - VPN Binary Classification', fontsize=14, fontweight='bold')
plt.xlabel('Information Gain', fontsize=12)
plt.ylabel('Feature Name', fontsize=12)
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/05_VPN_Binary_Feature_Importance.svg', format='svg', dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ 已保存：{OUTPUT_DIR}/05_VPN_Binary_Feature_Importance.svg")

# -------------------------- 5.2 10分类细粒度任务特征重要性 --------------------------
print("\n--- 10分类细粒度任务特征重要性 ---")
# 标签编码
le_behavior = LabelEncoder()
y_behavior = le_behavior.fit_transform(df['label_behavior'])

# 计算信息增益（互信息）
mi_behavior = mutual_info_classif(X, y_behavior, random_state=42, discrete_features='auto')

# 提取特征重要性
importance_behavior = pd.DataFrame({
    'Feature': X.columns,
    'Information_Gain': mi_behavior
}).sort_values('Information_Gain', ascending=False).reset_index(drop=True)
print("所有特征信息增益排序：")
print(importance_behavior)
importance_behavior.to_csv(f'{OUTPUT_DIR}/10Class_FineGrained_Feature_Importance.csv', index=False, encoding='utf-8-sig')

# 可视化所有特征的信息增益（英文标题）
plt.figure(figsize=(14, 16))
sns.barplot(x='Information_Gain', y='Feature', data=importance_behavior, palette='viridis')
plt.title('Information Gain for All Features - 10-Class Fine-Grained Classification', fontsize=14, fontweight='bold')
plt.xlabel('Information Gain', fontsize=12)
plt.ylabel('Feature Name', fontsize=12)
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/06_10Class_FineGrained_Feature_Importance.svg', format='svg', dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ 已保存：{OUTPUT_DIR}/06_10Class_FineGrained_Feature_Importance.svg")

# ==========================================
# 6. 特征工程
# ==========================================
print("\n" + "=" * 80)
print("🔧 步骤5：特征工程")
print("=" * 80)

# 特征工程：创建新特征
df_fe = df.copy()

# 1. 流量速率特征
df_fe['bidirectional_rate'] = df_fe['bidirectional_bytes'] / (df_fe['bidirectional_duration_ms'] + 1)
df_fe['src2dst_rate'] = df_fe['src2dst_bytes'] / (df_fe['src2dst_duration_ms'] + 1)
df_fe['dst2src_rate'] = df_fe['dst2src_bytes'] / (df_fe['dst2src_duration_ms'] + 1)

# 2. 包大小统计特征
df_fe['bidirectional_size_ratio'] = df_fe['bidirectional_max_ps'] / (df_fe['bidirectional_min_ps'] + 1)
df_fe['src2dst_size_ratio'] = df_fe['src2dst_max_ps'] / (df_fe['src2dst_min_ps'] + 1)
df_fe['dst2src_size_ratio'] = df_fe['dst2src_max_ps'] / (df_fe['dst2src_min_ps'] + 1)

# 3. 时间间隔统计特征
df_fe['bidirectional_piat_ratio'] = df_fe['bidirectional_max_piat_ms'] / (df_fe['bidirectional_min_piat_ms'] + 1)
df_fe['src2dst_piat_ratio'] = df_fe['src2dst_max_piat_ms'] / (df_fe['src2dst_min_piat_ms'] + 1)
df_fe['dst2src_piat_ratio'] = df_fe['dst2src_max_piat_ms'] / (df_fe['dst2src_min_piat_ms'] + 1)

# 4. 协议特征组合
df_fe['total_control_packets'] = df_fe['bidirectional_syn_packets'] + df_fe['bidirectional_ack_packets'] + df_fe['bidirectional_fin_packets'] + df_fe['bidirectional_rst_packets']
df_fe['control_packet_ratio'] = df_fe['total_control_packets'] / (df_fe['bidirectional_packets'] + 1)

# 5. 流量方向特征
df_fe['bytes_direction_ratio'] = df_fe['src2dst_bytes'] / (df_fe['dst2src_bytes'] + 1)
df_fe['packets_direction_ratio'] = df_fe['src2dst_packets'] / (df_fe['dst2src_packets'] + 1)

print(f"特征工程完成，新增 {len(df_fe.columns) - len(df.columns)} 个特征")

# 保存特征工程后的数据集
feature_engineered_file = f'{OUTPUT_DIR}/feature_engineered_data.csv'
df_fe.to_csv(feature_engineered_file, index=False, encoding='utf-8-sig')
print(f"✅ 已保存特征工程数据：{feature_engineered_file}")

# ==========================================
# 7. 高区分度特征可视化（论文展示用）
# ==========================================
print("\n" + "=" * 80)
print("📈 步骤6：高区分度特征可视化")
print("=" * 80)

# 选取TOP4核心特征（从VPN二分类特征重要性中取前4）
top4_features = importance_vpn['Feature'].head(4).tolist()
print(f"选取TOP4核心特征用于可视化：{top4_features}")

# -------------------------- 7.1 VPN/Non-VPN KDE核密度估计曲线 --------------------------
fig, axes = plt.subplots(2, 2, figsize=(18, 16))
axes = axes.flatten()

for idx, feature in enumerate(top4_features):
    ax = axes[idx]
    # 对数变换（流量特征大多右偏）
    df['log_feature'] = np.log1p(df[feature])

    # 绘制KDE（学术风格）
    sns.kdeplot(data=df, x='log_feature', hue='label_vpn',
                fill=True, common_norm=False, palette=['#1f77b4', '#d62728'],
                alpha=0.5, linewidth=2, ax=ax)

    # 学术风格设置（英文标题）
    ax.set_title(f'VPN/Non-VPN Distribution of {feature}', fontsize=13, fontweight='bold')
    ax.set_xlabel('Feature Value (log1p transformed)', fontsize=11)
    ax.set_ylabel('Kernel Density', fontsize=11)
    ax.legend(title='VPN Status', labels=['NonVPN', 'VPN'], fontsize=10, frameon=False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', alpha=0.2, linestyle='--')

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/07_TOP4_Features_VPN_Distribution_KDE.svg', format='svg', dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ 已保存：{OUTPUT_DIR}/07_TOP4_Features_VPN_Distribution_KDE.svg")

# -------------------------- 7.2 5类流量行为小提琴图（替代箱线图） --------------------------
fig, axes = plt.subplots(2, 2, figsize=(20, 16))
axes = axes.flatten()

for idx, feature in enumerate(top4_features):
    ax = axes[idx]
    # 对数变换
    df['log_feature'] = np.log1p(df[feature])

    # 绘制小提琴图（学术风格）
    sns.violinplot(data=df, x='label_behavior', y='log_feature', palette='Set2', ax=ax, inner='quartile')

    # 学术风格设置（英文标题）
    ax.set_title(f'Distribution of {feature} Across Traffic Behaviors', fontsize=13, fontweight='bold')
    ax.set_xlabel('Traffic Behavior Type', fontsize=11)
    ax.set_ylabel('Feature Value (log1p transformed)', fontsize=11)
    ax.tick_params(axis='x', rotation=30)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', alpha=0.2, linestyle='--')

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/08_TOP4_Features_Behavior_Distribution_Violin.svg', format='svg', dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ 已保存：{OUTPUT_DIR}/08_TOP4_Features_Behavior_Distribution_Violin.svg")

# -------------------------- 7.3 特征重要性对比图 --------------------------
print("\n--- 特征重要性对比 ---")
# 合并两个任务的特征重要性
importance_combined = pd.merge(importance_vpn, importance_behavior, on='Feature', suffixes=('_vpn', '_behavior'))
importance_combined = importance_combined.sort_values('Information_Gain_vpn', ascending=False).head(20)

# 绘制特征重要性对比图
plt.figure(figsize=(16, 10))

# 学术风格设置
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300

# 绘制双Y轴图
top_20_features = importance_combined['Feature'].tolist()
vpn_scores = importance_combined['Information_Gain_vpn'].tolist()
behavior_scores = importance_combined['Information_Gain_behavior'].tolist()

x = np.arange(len(top_20_features))
width = 0.35

fig, ax1 = plt.subplots(figsize=(16, 10))

ax1.barh(x - width/2, vpn_scores, width, label='VPN Classification', color='#1f77b4')
ax1.set_xlabel('Information Gain', fontsize=12, fontweight='bold')
ax1.set_ylabel('Feature', fontsize=12, fontweight='bold')
ax1.set_yticks(x)
ax1.set_yticklabels(top_20_features, fontsize=10)
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)

ax2 = ax1.twiny()
ax2.barh(x + width/2, behavior_scores, width, label='Behavior Classification', color='#d62728')
ax2.set_xlabel('Information Gain', fontsize=12, fontweight='bold')
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)

plt.title('Feature Importance Comparison: VPN vs Behavior Classification', fontsize=14, fontweight='bold', pad=15)
fig.legend(loc='upper right', frameon=False, fontsize=11)
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/09_Feature_Importance_Comparison.svg', format='svg', dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ 已保存：{OUTPUT_DIR}/09_Feature_Importance_Comparison.svg")

# ==========================================
# 8. 分析完成总结
# ==========================================
print("\n" + "=" * 80)
print("🎉 特征分析完成！所有结果已保存")
print("=" * 80)
print(f"📁 图片输出目录：{os.path.abspath(OUTPUT_DIR)}")
print("📊 生成的文件清单：")
for file in sorted(os.listdir(OUTPUT_DIR)):
    print(f"  - {file}")
"""
执行结果：

================================================================================
🏆 步骤4：基于信息增益的特征重要性评估
================================================================================

--- VPN二分类任务特征重要性 ---
所有特征信息增益排序：
                            特征名称      信息增益
0           bidirectional_min_ps  0.187711
1                 src2dst_min_ps  0.176865
2          bidirectional_mean_ps  0.168499
3                 dst2src_min_ps  0.156305
4           bidirectional_max_ps  0.156072
5                src2dst_mean_ps  0.155237
6                 dst2src_max_ps  0.154138
7                 src2dst_max_ps  0.151240
8                dst2src_mean_ps  0.150321
9                  dst2src_bytes  0.150224
10                 src2dst_bytes  0.150047
11           bidirectional_bytes  0.149799
12    bidirectional_mean_piat_ms  0.126785
13     bidirectional_max_piat_ms  0.126728
14       bidirectional_stddev_ps  0.125411
15     bidirectional_duration_ms  0.125316
16     bidirectional_min_piat_ms  0.124726
17           src2dst_max_piat_ms  0.124234
18           src2dst_duration_ms  0.122469
19          src2dst_mean_piat_ms  0.121990
20           src2dst_min_piat_ms  0.118588
21               dst2src_packets  0.116094
22               src2dst_packets  0.111219
23                      protocol  0.075443
24                    ip_version  0.063079
25           dst2src_max_piat_ms  0.010954
26           dst2src_duration_ms  0.010198
27  bidirectional_stddev_piat_ms  0.010045
28             dst2src_stddev_ps  0.009594
29             src2dst_stddev_ps  0.009436
30          dst2src_mean_piat_ms  0.009346
31        dst2src_stddev_piat_ms  0.008532
32        src2dst_stddev_piat_ms  0.007014
33     bidirectional_ack_packets  0.006834
34           dst2src_ack_packets  0.006817
35           src2dst_ack_packets  0.006536
36         bidirectional_packets  0.006049
37     bidirectional_fin_packets  0.004371
38           src2dst_syn_packets  0.004089
39           dst2src_syn_packets  0.004046
40     bidirectional_syn_packets  0.003830
41     bidirectional_rst_packets  0.003539
42           dst2src_min_piat_ms  0.002545
✅ 已保存：e:\pyProject\bysj_thesis\output\feature_analysis/05_VPN二分类_特征重 要性_信息增益.svg

--- 10分类细粒度任务特征重要性 ---
所有特征信息增益排序：
                            特征名称      信息增益
0          bidirectional_mean_ps  0.103961
1           bidirectional_max_ps  0.097902
2            bidirectional_bytes  0.095079
3     bidirectional_mean_piat_ms  0.091740
4      bidirectional_duration_ms  0.091481
5      bidirectional_max_piat_ms  0.091476
6                  dst2src_bytes  0.090316
7                 dst2src_max_ps  0.089560
8                dst2src_mean_ps  0.089352
9           bidirectional_min_ps  0.085967
10                dst2src_min_ps  0.083124
11     bidirectional_min_piat_ms  0.080824
12                src2dst_min_ps  0.080567
13                 src2dst_bytes  0.078705
14       bidirectional_stddev_ps  0.077898
15               src2dst_mean_ps  0.077759
16                src2dst_max_ps  0.076163
17           src2dst_max_piat_ms  0.066589
18           src2dst_duration_ms  0.065011
19                      protocol  0.063134
20          src2dst_mean_piat_ms  0.063080
21           src2dst_min_piat_ms  0.052032
22               dst2src_packets  0.043476
23               src2dst_packets  0.036848
24  bidirectional_stddev_piat_ms  0.035774
25           dst2src_max_piat_ms  0.032494
26                    ip_version  0.032117
27           dst2src_duration_ms  0.030956
28          dst2src_mean_piat_ms  0.029602
29        src2dst_stddev_piat_ms  0.028184
30             dst2src_stddev_ps  0.025068
31         bidirectional_packets  0.023760
32           dst2src_ack_packets  0.022760
33             src2dst_stddev_ps  0.022099
34     bidirectional_ack_packets  0.021834
35           src2dst_ack_packets  0.021799
36        dst2src_stddev_piat_ms  0.021196
37     bidirectional_fin_packets  0.015751
38           dst2src_min_piat_ms  0.012545
39     bidirectional_syn_packets  0.009087
40           src2dst_syn_packets  0.006846
41           dst2src_syn_packets  0.006299
42     bidirectional_rst_packets  0.005376
✅ 已保存：e:\pyProject\bysj_thesis\output\feature_analysis/06_10分类细粒度_特征重要性_信息增益.svg

================================================================================
🔧 步骤5：特征工程
================================================================================
特征工程完成，新增 13 个特征
✅ 已保存特征工程数据：e:\pyProject\bysj_thesis\output\feature_analysis/feature_engineered_data.csv
选取TOP4核心特征用于可视化：['bidirectional_min_ps', 'src2dst_min_ps', 'bidirectional_mean_ps', 'dst2src_min_ps']
✅ 已保存：e:\pyProject\bysj_thesis\output\feature_analysis/07_TOP4特征_VPN分布对比_KDE.svg
选取TOP4核心特征用于可视化：['bidirectional_min_ps', 'src2dst_min_ps', 'bidirectional_mean_ps', 'dst2src_min_ps']
✅ 已保存：e:\pyProject\bysj_thesis\output\feature_analysis/07_TOP4特征_VPN分布对比_KDE.svg
✅ 已保存：e:\pyProject\bysj_thesis\output\feature_analysis/08_TOP4特征_流量行为分布_小提琴图.svg

--- 特征重要性对比 ---
✅ 已保存：e:\pyProject\bysj_thesis\output\feature_analysis/09_特征重要性对比.svg

================================================================================
🎉 特征分析完成！所有结果已保存
================================================================================
📁 图片输出目录：e:\pyProject\bysj_thesis\output\feature_analysis
📊 生成的文件清单：
  - 05_VPN二分类_特征重要性_信息增益.svg
  - 06_10分类细粒度_特征重要性_信息增益.svg
  - 07_TOP4特征_VPN分布对比_KDE.svg
  - 08_TOP4特征_流量行为分布_小提琴图.svg
  - 09_特征重要性对比.svg
  - 10分类细粒度_特征重要性_信息增益.csv
  - VPN二分类_特征重要性_信息增益.csv
  - feature_engineered_data.csv
PS E:\pyProject\bysj_thesis> & E:/anaconda/envs/bysj/python.exe e:/pyProject/bysj_thesis/data_processing/06_feature_analysis.py
e:\pyProject\bysj_thesis\data_processing\06_feature_analysis.py:333: SyntaxWarning: invalid escape sequence '\p'
  ✅ 已保存：e:\pyProject\bysj_thesis\output\feature_analysis/05_VPN_Binary_Feature_Importance.svg

================================================================================
🏆 步骤4：基于信息增益的特征重要性评估
================================================================================

--- VPN二分类任务特征重要性 ---
所有特征信息增益排序：
                         Feature  Information_Gain
0           bidirectional_min_ps          0.187711
1                 src2dst_min_ps          0.176865
2          bidirectional_mean_ps          0.168499
3                 dst2src_min_ps          0.156305
4           bidirectional_max_ps          0.156072
5                src2dst_mean_ps          0.155237
6                 dst2src_max_ps          0.154138
7                 src2dst_max_ps          0.151240
8                dst2src_mean_ps          0.150321
9                  dst2src_bytes          0.150224
10                 src2dst_bytes          0.150047
11           bidirectional_bytes          0.149799
12    bidirectional_mean_piat_ms          0.126785
13     bidirectional_max_piat_ms          0.126728
14       bidirectional_stddev_ps          0.125411
15     bidirectional_duration_ms          0.125316
16     bidirectional_min_piat_ms          0.124726
17           src2dst_max_piat_ms          0.124234
18           src2dst_duration_ms          0.122469
19          src2dst_mean_piat_ms          0.121990
20           src2dst_min_piat_ms          0.118588
21               dst2src_packets          0.116094
22               src2dst_packets          0.111219
23                      protocol          0.075443
24                    ip_version          0.063079
25           dst2src_max_piat_ms          0.010954
26           dst2src_duration_ms          0.010198
27  bidirectional_stddev_piat_ms          0.010045
28             dst2src_stddev_ps          0.009594
29             src2dst_stddev_ps          0.009436
30          dst2src_mean_piat_ms          0.009346
31        dst2src_stddev_piat_ms          0.008532
32        src2dst_stddev_piat_ms          0.007014
33     bidirectional_ack_packets          0.006834
34           dst2src_ack_packets          0.006817
35           src2dst_ack_packets          0.006536
36         bidirectional_packets          0.006049
37     bidirectional_fin_packets          0.004371
38           src2dst_syn_packets          0.004089
39           dst2src_syn_packets          0.004046
40     bidirectional_syn_packets          0.003830
41     bidirectional_rst_packets          0.003539
42           dst2src_min_piat_ms          0.002545
✅ 已保存：e:\pyProject\bysj_thesis\output\feature_analysis/05_VPN_Binary_Feature_Importance.svg

--- 10分类细粒度任务特征重要性 ---
所有特征信息增益排序：
                         Feature  Information_Gain
0          bidirectional_mean_ps          0.103961
1           bidirectional_max_ps          0.097902
2            bidirectional_bytes          0.095079
3     bidirectional_mean_piat_ms          0.091740
4      bidirectional_duration_ms          0.091481
5      bidirectional_max_piat_ms          0.091476
6                  dst2src_bytes          0.090316
7                 dst2src_max_ps          0.089560
8                dst2src_mean_ps          0.089352
9           bidirectional_min_ps          0.085967
10                dst2src_min_ps          0.083124
11     bidirectional_min_piat_ms          0.080824
12                src2dst_min_ps          0.080567
13                 src2dst_bytes          0.078705
14       bidirectional_stddev_ps          0.077898
15               src2dst_mean_ps          0.077759
16                src2dst_max_ps          0.076163
17           src2dst_max_piat_ms          0.066589
18           src2dst_duration_ms          0.065011
19                      protocol          0.063134
20          src2dst_mean_piat_ms          0.063080
21           src2dst_min_piat_ms          0.052032
22               dst2src_packets          0.043476
23               src2dst_packets          0.036848
24  bidirectional_stddev_piat_ms          0.035774
25           dst2src_max_piat_ms          0.032494
26                    ip_version          0.032117
27           dst2src_duration_ms          0.030956
28          dst2src_mean_piat_ms          0.029602
29        src2dst_stddev_piat_ms          0.028184
30             dst2src_stddev_ps          0.025068
31         bidirectional_packets          0.023760
32           dst2src_ack_packets          0.022760
33             src2dst_stddev_ps          0.022099
34     bidirectional_ack_packets          0.021834
35           src2dst_ack_packets          0.021799
36        dst2src_stddev_piat_ms          0.021196
37     bidirectional_fin_packets          0.015751
38           dst2src_min_piat_ms          0.012545
39     bidirectional_syn_packets          0.009087
40           src2dst_syn_packets          0.006846
41           dst2src_syn_packets          0.006299
42     bidirectional_rst_packets          0.005376
✅ 已保存：e:\pyProject\bysj_thesis\output\feature_analysis/06_10Class_FineGrained_Feature_Importance.svg

================================================================================
🔧 步骤5：特征工程
================================================================================
特征工程完成，新增 13 个特征
✅ 已保存特征工程数据：e:\pyProject\bysj_thesis\output\feature_analysis/feature_engineered_data.csv

================================================================================
📈 步骤6：高区分度特征可视化
================================================================================
选取TOP4核心特征用于可视化：['bidirectional_min_ps', 'src2dst_min_ps', 'bidirectional_mean_ps', 'dst2src_min_ps']
✅ 已保存：e:\pyProject\bysj_thesis\output\feature_analysis/07_TOP4_Features_VPN_Distribution_KDE.svg
✅ 已保存：e:\pyProject\bysj_thesis\output\feature_analysis/08_TOP4_Features_Behavior_Distribution_Violin.svg

--- 特征重要性对比 ---
✅ 已保存：e:\pyProject\bysj_thesis\output\feature_analysis/09_Feature_Importance_Comparison.svg

================================================================================
🎉 特征分析完成！所有结果已保存
================================================================================
📁 图片输出目录：e:\pyProject\bysj_thesis\output\feature_analysis
📊 生成的文件清单：
  - 05_VPN_Binary_Feature_Importance.svg
  - 06_10Class_FineGrained_Feature_Importance.svg
  - 07_TOP4_Features_VPN_Distribution_KDE.svg
  - 08_TOP4_Features_Behavior_Distribution_Violin.svg
  - 09_Feature_Importance_Comparison.svg
  - 10Class_FineGrained_Feature_Importance.csv
  - VPN_Binary_Feature_Importance.csv
  - feature_engineered_data.csv
"""
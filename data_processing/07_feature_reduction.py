#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
 文件：07_feature_reduction.py
 功能：基于Filter-Extraction级联算法的特征降维，结合信息增益、相关系数筛选和PCA重构
 执行顺序：第7步（共7步），前置步骤：06_feature_analysis.py，后置步骤：无
 输入：output/cleaned/total_5classes_cleaned.csv，输出：output/feature_reduction/（降维数据集、可视化图表）
"""

import os  # 导入os模块，用于处理文件路径和目录操作
import pandas as pd  # 导入pandas模块，用于数据处理和分析
import numpy as np  # 导入numpy模块，用于数值计算
import matplotlib.pyplot as plt  # 导入matplotlib模块，用于绘图
import seaborn as sns  # 导入seaborn模块，用于高级可视化
from sklearn.feature_selection import mutual_info_classif  # 导入互信息特征选择模块
from sklearn.decomposition import PCA  # 导入PCA降维模块
from sklearn.preprocessing import StandardScaler, LabelEncoder  # 导入标准化器和标签编码器
import warnings  # 导入warnings模块，用于过滤警告信息

warnings.filterwarnings('ignore')  # 过滤所有警告信息

# 设置学术风格的matplotlib参数
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 9

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 获取项目根目录
INPUT_FILE = os.path.join(BASE_DIR, "output", "cleaned", "total_5classes_cleaned.csv")  # 构建输入文件路径
OUTPUT_DIR = os.path.join(BASE_DIR, "output", "feature_reduction")  # 构建输出目录路径

# 创建输出目录
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)


class FilterExtractionCascade:
    """Filter-Extraction级联特征降维模型"""

    def __init__(self, corr_threshold=0.95, pca_variance_ratio=0.95):
        # 初始化参数：相关系数阈值和PCA方差保留比例
        self.corr_threshold = corr_threshold
        self.pca_variance_ratio = pca_variance_ratio
        self.mi_scores_dict_ = {}  # 信息增益得分字典
        self.dropped_features_ = []  # 被剔除的特征列表
        self.retained_features_ = []  # 保留的特征列表
        self.pca_model_ = None  # PCA模型
        self.scaler_ = StandardScaler()  # 标准化器

    def fit_transform(self, X, y):
        # 执行三阶段级联降维流程
        print("\n" + "=" * 60)
        print("开始执行：Filter-Extraction 级联特征降维")
        print(f"初始特征维度: {X.shape[1]} 维")
        print("=" * 60)

        # 阶段1：信息增益评估
        print(f"\n[1/3] 正在计算 {X.shape[1]} 维特征的信息增益...")
        mi_scores = mutual_info_classif(X, y, random_state=42)  # 计算互信息
        self.mi_scores_dict_ = dict(zip(X.columns, mi_scores))

        # 阶段2：基于相关系数+信息增益的智能去冗余
        print(f"\n[2/3] 正在进行智能去冗余 (Pearson相关系数阈值: |r| > {self.corr_threshold})...")
        corr_matrix = X.corr().abs()  # 计算相关系数矩阵
        upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))  # 提取上三角部分

        to_drop = set()  # 创建待剔除特征集合
        for col in upper_tri.columns:
            high_corr_features = upper_tri.index[upper_tri[col] > self.corr_threshold].tolist()  # 找到高度相关特征
            for row in high_corr_features:
                # 比较信息增益，保留得分高的，剔除得分低的
                if self.mi_scores_dict_[row] > self.mi_scores_dict_[col]:
                    to_drop.add(col)
                else:
                    to_drop.add(row)

        self.dropped_features_ = list(to_drop)  # 记录被剔除的特征
        self.retained_features_ = [col for col in X.columns if col not in self.dropped_features_]  # 记录保留的特征

        X_filtered = X[self.retained_features_]  # 筛选后的特征矩阵
        print(f"成功剔除冗余特征：{len(self.dropped_features_)} 维")
        print(f"Filter阶段后剩余特征：{X_filtered.shape[1]} 维")

        # 阶段3：PCA正交重构
        print(f"\n[3/3] 正在执行PCA特征重构 (保留方差比例: {self.pca_variance_ratio*100}%)...")
        X_scaled = self.scaler_.fit_transform(X_filtered)  # 标准化

        self.pca_model_ = PCA(n_components=self.pca_variance_ratio, random_state=42)  # 实例化PCA
        X_pca = self.pca_model_.fit_transform(X_scaled)  # 执行PCA降维

        print(f"PCA降维完成！特征维度从 {X_filtered.shape[1]} 维压缩至 -> {X_pca.shape[1]} 维")
        print(f"各主成分方差解释率: {[round(r, 4) for r in self.pca_model_.explained_variance_ratio_]}")
        print("=" * 60)

        pca_cols = [f'PC{i+1}' for i in range(X_pca.shape[1])]  # 主成分列名
        X_pca_df = pd.DataFrame(X_pca, columns=pca_cols, index=X.index)

        return X_pca_df


def main():
    # 主函数
    print("=" * 80)
    print("Filter-Extraction 级联特征降维")
    print("=" * 80)
    print(f"输入文件：{INPUT_FILE}")
    print(f"输出目录：{OUTPUT_DIR}")

    # 加载数据
    print("\n加载数据中...")
    df = pd.read_csv(INPUT_FILE, low_memory=False)  # 读取清洗后的数据
    print(f"数据加载完成：{df.shape[0]} 条样本，{df.shape[1]} 列")

    # 标签列重命名
    df.rename(columns={'traffic_type': 'label_behavior', 'vpn_status': 'label_vpn'}, inplace=True)

    # 提取数值特征
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in ['label_vpn', 'label_behavior']:
        if col in numeric_cols:
            numeric_cols.remove(col)

    X = df[numeric_cols].copy()
    X.replace([np.inf, -np.inf], np.nan, inplace=True)  # 处理无穷大值
    X.fillna(0, inplace=True)  # 填充缺失值为0

    # 标签编码
    print("\n对VPN标签进行编码...")
    le = LabelEncoder()
    y_vpn = le.fit_transform(df['label_vpn'])

    # 执行混合降维
    cascade_reducer = FilterExtractionCascade(corr_threshold=0.95, pca_variance_ratio=0.95)
    X_final_reduced = cascade_reducer.fit_transform(X, y_vpn)

    # 保存降维后的数据集
    df_final = pd.concat([X_final_reduced, df[['label_vpn', 'label_behavior']]], axis=1)  # 拼接标签列
    output_csv_path = f"{OUTPUT_DIR}/Dataset_Reduced_Cascade.csv"
    df_final.to_csv(output_csv_path, index=False)
    print(f"\n降维后数据集已保存至: {output_csv_path}")

    # 生成可视化图表
    print("\n正在生成可视化图表...")

    # 图1：Filter阶段保留特征信息增益Top15
    retained_mi = {k: cascade_reducer.mi_scores_dict_[k] for k in cascade_reducer.retained_features_}
    retained_df = pd.DataFrame(list(retained_mi.items()), columns=['Feature', 'Mutual Information Score']).sort_values('Mutual Information Score', ascending=False)

    plt.figure(figsize=(10, 8))
    sns.barplot(x='Mutual Information Score', y='Feature', data=retained_df.head(15), palette='viridis')
    plt.title('Filter Stage: Top 15 Retained Features by Information Gain', fontsize=14, fontweight='bold')
    plt.xlabel('Mutual Information Score', fontsize=12)
    plt.ylabel('Feature Name', fontsize=12)
    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/01_Filter_Retained_Features_IG.svg', format='svg', dpi=300, bbox_inches='tight')
    plt.close()

    # 图2：PCA碎石图
    explained_variance = cascade_reducer.pca_model_.explained_variance_ratio_
    cumulative_variance = np.cumsum(explained_variance)

    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(explained_variance) + 1), cumulative_variance, marker='o', linestyle='-', color='#2c7bb6', linewidth=2)
    plt.axhline(y=0.95, color='#d62728', linestyle='--', linewidth=1.5, label='95% Variance Threshold')
    plt.title('Extraction Stage: PCA Cumulative Explained Variance (Scree Plot)', fontsize=14, fontweight='bold')
    plt.xlabel('Number of Principal Components', fontsize=12)
    plt.ylabel('Cumulative Explained Variance', fontsize=12)
    plt.xticks(range(1, len(explained_variance) + 1))
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.legend(frameon=False)
    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/02_PCA_Scree_Plot.svg', format='svg', dpi=300, bbox_inches='tight')
    plt.close()

    # 图3：PC1 vs PC2样本分布图
    plt.figure(figsize=(12, 8))
    sample_idx = np.random.choice(X_final_reduced.index, size=min(10000, len(X_final_reduced)), replace=False)
    X_plot = X_final_reduced.loc[sample_idx]
    y_plot = df.loc[sample_idx, 'label_vpn']

    sns.scatterplot(x='PC1', y='PC2', hue=y_plot, data=X_plot, palette=['#1f77b4', '#d62728'], alpha=0.6, s=30, edgecolor=None)
    plt.title('Sample Distribution in PCA Space (PC1 vs PC2)', fontsize=14, fontweight='bold')
    plt.xlabel(f'PC1 (Variance: {explained_variance[0]:.2%})', fontsize=12)
    plt.ylabel(f'PC2 (Variance: {explained_variance[1]:.2%})', fontsize=12)
    plt.legend(title='VPN Status', frameon=False)
    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/03_PCA_Sample_Distribution.svg', format='svg', dpi=300, bbox_inches='tight')
    plt.close()

    # 总结
    print("\n" + "=" * 80)
    print("特征降维完成！所有结果已保存")
    print("=" * 80)
    print(f"降维后数据集样本数：{df_final.shape[0]}")
    print(f"降维后特征数（主成分）：{X_final_reduced.shape[1]}")
    print(f"生成的图表已保存至：{OUTPUT_DIR}")
    print("=" * 80)


if __name__ == "__main__":
    main()

"""
执行结果：
================================================================================
Filter-Extraction 级联特征降维
================================================================================
输入文件：E:\\pyProject\\bysj_thesis\\output\\cleaned\\total_5classes_cleaned.csv
输出目录：E:\\pyProject\\bysj_thesis\\output\\feature_reduction

加载数据中...
数据加载完成：337089 条样本，46 列

对VPN标签进行编码...

============================================================
开始执行：Filter-Extraction 级联特征降维
初始特征维度: 43 维
============================================================

[1/3] 正在计算 43 维特征的信息增益...

[2/3] 正在进行智能去冗余 (Pearson相关系数阈值: |r| > 0.95)...
成功剔除冗余特征：10 维
Filter阶段后剩余特征：33 维

[3/3] 正在执行PCA特征重构 (保留方差比例: 95.0%)...
PCA降维完成！特征维度从 33 维压缩至 -> 16 维
各主成分方差解释率: [0.7465, 0.1186, 0.0373, 0.0242, 0.0166, 0.0138, 0.0084, 0.0065, 0.0055, 0.0048, 0.0037, 0.0033, 0.0028, 0.0023, 0.0019, 0.0019]
============================================================

降维后数据集已保存至: E:\\pyProject\\bysj_thesis\\output\\feature_reduction\\Dataset_Reduced_Cascade.csv

正在生成可视化图表...

================================================================================
特征降维完成！所有结果已保存
================================================================================
降维后数据集样本数：337089
降维后特征数（主成分）：16
生成的图表已保存至：E:\\pyProject\\bysj_thesis\\output\\feature_reduction
================================================================================
"""
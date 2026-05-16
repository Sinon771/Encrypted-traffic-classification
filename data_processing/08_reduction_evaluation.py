#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
 文件：08_reduction_evaluation.py
 功能：评估级联降维前后在二分类和10分类任务上的分类效果对比
 执行顺序：第8步（共8步），前置步骤：07_feature_reduction.py，后置步骤：无
 输入：output/cleaned/total_5classes_cleaned.csv, output/feature_reduction/Dataset_Reduced_Cascade.csv
 输出：output/feature_reduction/（二分类和10分类效果对比表CSV）
"""

import os  # 导入os模块，用于处理文件路径
import time  # 导入time模块，用于统计推理耗时
import pandas as pd  # 导入pandas模块，用于数据处理
import numpy as np  # 导入numpy模块，用于数值计算
from sklearn.model_selection import train_test_split  # 导入数据集划分模块
from sklearn.ensemble import RandomForestClassifier  # 导入随机森林分类器
from sklearn.metrics import f1_score, roc_auc_score  # 导入评估指标
from sklearn.preprocessing import StandardScaler, LabelEncoder  # 导入标准化器和标签编码器
from sklearn.feature_selection import mutual_info_classif  # 导入互信息特征选择模块
import warnings  # 导入warnings模块，用于过滤警告信息

warnings.filterwarnings('ignore')  # 过滤所有警告信息

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 获取项目根目录
INPUT_FILE = os.path.join(BASE_DIR, "output", "cleaned", "total_5classes_cleaned.csv")  # 原始清洗数据路径
REDUCED_FILE = os.path.join(BASE_DIR, "output", "feature_reduction", "Dataset_Reduced_Cascade.csv")  # 降维数据路径
OUTPUT_DIR = os.path.join(BASE_DIR, "output", "feature_reduction")  # 输出目录路径

# 创建输出目录
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)


def load_original_data():
    # 加载原始清洗数据并提取特征和双标签
    print("\n加载原始清洗数据...")
    df = pd.read_csv(INPUT_FILE, low_memory=False)  # 读取清洗后的数据
    df.rename(columns={'traffic_type': 'label_behavior', 'vpn_status': 'label_vpn'}, inplace=True)  # 重命名列

    # 提取数值特征
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()  # 获取数值列
    for col in ['label_vpn', 'label_behavior']:  # 排除标签列
        if col in numeric_cols:
            numeric_cols.remove(col)

    X = df[numeric_cols].copy()  # 特征矩阵
    X.replace([np.inf, -np.inf], np.nan, inplace=True)  # 处理无穷大值
    X.fillna(0, inplace=True)  # 填充缺失值为0

    # 标签编码
    le_vpn = LabelEncoder()  # 实例化VPN标签编码器
    y_vpn = le_vpn.fit_transform(df['label_vpn'])  # 对VPN标签进行编码

    le_behavior = LabelEncoder()  # 实例化行为标签编码器
    y_behavior = le_behavior.fit_transform(df['label_behavior'])  # 对10分类标签进行编码

    return X, y_vpn, y_behavior, df.index  # 返回特征、双标签和索引


def apply_filter_stage(X, y, corr_threshold=0.95, task_name=""):
    # 复现Filter阶段：信息增益+去冗余筛选
    print(f"\n正在复现Filter阶段特征筛选{task_name}...")

    # 计算信息增益
    mi_scores = mutual_info_classif(X, y, random_state=42)  # 计算互信息
    mi_dict = dict(zip(X.columns, mi_scores))  # 构建信息增益字典

    # 计算相关系数矩阵并去冗余
    corr_matrix = X.corr().abs()  # 计算绝对相关系数矩阵
    upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))  # 提取上三角部分

    to_drop = set()  # 待剔除特征集合
    for col in upper_tri.columns:  # 遍历列
        high_corr_features = upper_tri.index[upper_tri[col] > corr_threshold].tolist()  # 找到高度相关特征
        for row in high_corr_features:  # 遍历高度相关特征
            # 保留信息增益高的，剔除信息增益低的
            if mi_dict[row] > mi_dict[col]:
                to_drop.add(col)
            else:
                to_drop.add(row)

    retained_features = [col for col in X.columns if col not in to_drop]  # 保留的特征列表
    X_filtered = X[retained_features]  # 筛选后的特征矩阵

    print(f"Filter阶段：从 {X.shape[1]} 维筛选至 {X_filtered.shape[1]} 维（剔除 {len(to_drop)} 个冗余特征）")

    return X_filtered, retained_features  # 返回筛选后的特征和保留的特征列表


def load_reduced_data(df_index):
    # 加载07生成的PCA降维数据
    print("\n加载PCA降维数据...")
    df_reduced = pd.read_csv(REDUCED_FILE)  # 读取降维后的数据

    # 提取PCA主成分列（PC1, PC2, ...）
    pca_cols = [col for col in df_reduced.columns if col.startswith('PC')]  # 找到所有PC列
    X_pca = df_reduced[pca_cols].copy()  # PCA特征矩阵
    X_pca.index = df_index  # 设置索引与原始数据一致

    print(f"PCA降维数据：{X_pca.shape[1]} 个主成分")

    return X_pca  # 返回PCA特征矩阵


def evaluate_feature_sets(X_original, X_filtered, X_pca, y, task_name, is_binary=True):
    # 评估三个特征集的分类效果
    print("\n" + "=" * 100)
    print(f"开始评估三个特征集的分类效果 - {task_name}")
    print("=" * 100)

    # 统一划分训练集和测试集（7:3，分层采样）
    train_idx, test_idx, y_train, y_test = train_test_split(
        X_original.index, y, test_size=0.3, random_state=42, stratify=y  # 分层采样保持类别比例
    )
    print(f"数据集划分完成：训练集 {len(train_idx)} 条，测试集 {len(test_idx)} 条")

    # 定义三个特征集
    feature_sets = {
        'Original_43_Dim': X_original,  # 原始43维特征集
        'Filter_33_Dim': X_filtered,  # Filter筛选33维特征集
        'PCA_16_Dim': X_pca  # PCA降维16维特征集
    }

    # 核心评估循环
    results = []  # 存储评估结果
    original_dim = X_original.shape[1]  # 原始维度

    for name, X_subset in feature_sets.items():  # 遍历每个特征集
        print(f"\n正在评估: {name} (维度: {X_subset.shape[1]})...")

        # 按统一索引提取训练集和测试集
        X_tr = X_subset.loc[train_idx].copy()  # 训练集特征
        X_te = X_subset.loc[test_idx].copy()  # 测试集特征

        # 标准化（仅在训练集上拟合，防止数据泄露）
        scaler = StandardScaler()  # 实例化标准化器
        X_tr_scaled = scaler.fit_transform(X_tr)  # 拟合并转换训练集
        X_te_scaled = scaler.transform(X_te)  # 仅转换测试集

        # 训练随机森林模型
        clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)  # 实例化分类器
        clf.fit(X_tr_scaled, y_train)  # 训练模型

        # 推理并统计耗时
        start_time = time.time()  # 记录开始时间
        y_pred = clf.predict(X_te_scaled)  # 预测标签
        end_time = time.time()  # 记录结束时间

        # 计算评估指标
        macro_f1 = f1_score(y_test, y_pred, average='macro')  # 宏平均F1分数

        # AUC计算（二分类和多分类不同）
        if is_binary:
            y_pred_proba = clf.predict_proba(X_te_scaled)[:, 1]  # 二分类：提取正类概率
            auc = roc_auc_score(y_test, y_pred_proba)  # 计算AUC
        else:
            y_pred_proba = clf.predict_proba(X_te_scaled)  # 多分类：提取所有类别概率
            auc = roc_auc_score(y_test, y_pred_proba, multi_class='ovr', average='macro')  # 多分类AUC

        # 计算单条样本推理耗时（毫秒）
        total_infer_time_ms = (end_time - start_time) * 1000  # 总推理耗时
        time_per_sample = total_infer_time_ms / len(y_test)  # 单条样本耗时

        # 计算维度压缩比
        current_dim = X_subset.shape[1]  # 当前维度
        if name == 'Original_43_Dim':  # 原始特征集无压缩比
            comp_ratio = "-"
        else:
            comp_ratio = f"{(1 - current_dim / original_dim) * 100:.1f}%"

        # 记录结果
        results.append({
            'Feature_Set': name,
            'Dimension': current_dim,
            'Macro_F1': round(macro_f1, 4),
            'AUC': round(auc, 4),
            'Compression_Ratio': comp_ratio,
            'Inference_Time_Per_Sample_ms': round(time_per_sample, 4)
        })

    # 汇总为DataFrame
    df_results = pd.DataFrame(results)  # 创建结果DataFrame

    return df_results  # 返回结果


def main():
    # 主函数
    print("=" * 100)
    print("级联降维前后分类效果对比评估（二分类 + 10分类）")
    print("=" * 100)

    # 加载原始数据
    X_original, y_vpn, y_behavior, df_index = load_original_data()  # 加载原始特征和双标签
    print(f"原始数据加载完成：{X_original.shape[0]} 条样本，{X_original.shape[1]} 维特征")

    # 复现Filter阶段（使用二分类标签进行特征筛选）
    X_filtered, retained_features = apply_filter_stage(X_original, y_vpn, task_name="（基于VPN二分类）")

    # 加载PCA降维数据
    X_pca = load_reduced_data(df_index)  # 加载PCA降维结果

    # 评估二分类任务（VPN/NonVPN）
    df_results_binary = evaluate_feature_sets(
        X_original, X_filtered, X_pca, y_vpn, 
        task_name="VPN Binary Classification", 
        is_binary=True
    )

    # 打印二分类结果表格
    print("\n" + "=" * 100)
    print("VPN Binary Classification - Cascade Dimensionality Reduction Effect Comparison".center(96))
    print("=" * 100)
    print(df_results_binary.to_string(index=False, justify='center'))  # 打印对齐表格
    print("=" * 100)

    # 保存二分类结果到CSV
    output_csv_binary = f"{OUTPUT_DIR}/Reduction_Effect_Comparison_Binary.csv"  # 输出文件路径
    df_results_binary.to_csv(output_csv_binary, index=False, encoding='utf-8-sig')  # 保存CSV
    print(f"\n二分类效果对比表已保存至: {output_csv_binary}")

    # 评估10分类任务（细粒度流量分类）
    df_results_multiclass = evaluate_feature_sets(
        X_original, X_filtered, X_pca, y_behavior,
        task_name="10-Class Fine-Grained Classification",
        is_binary=False
    )

    # 打印10分类结果表格
    print("\n" + "=" * 100)
    print("10-Class Fine-Grained Classification - Cascade Dimensionality Reduction Effect Comparison".center(96))
    print("=" * 100)
    print(df_results_multiclass.to_string(index=False, justify='center'))  # 打印对齐表格
    print("=" * 100)

    # 保存10分类结果到CSV
    output_csv_multiclass = f"{OUTPUT_DIR}/Reduction_Effect_Comparison_Multiclass.csv"  # 输出文件路径
    df_results_multiclass.to_csv(output_csv_multiclass, index=False, encoding='utf-8-sig')  # 保存CSV
    print(f"\n10分类效果对比表已保存至: {output_csv_multiclass}")


if __name__ == "__main__":
    main()

"""
执行结果：
====================================================================================================
级联降维前后分类效果对比评估
====================================================================================================     

加载原始清洗数据...
原始数据加载完成：337089 条样本，43 维特征

正在复现Filter阶段特征筛选...
Filter阶段：从 43 维筛选至 35 维（剔除 8 个冗余特征）

加载PCA降维数据...
PCA降维数据：15 个主成分

====================================================================================================     
开始评估三个特征集的分类效果
====================================================================================================     
数据集划分完成：训练集 235962 条，测试集 101127 条

正在评估: Original_43_Dim (维度: 43)...

正在评估: Filter_33_Dim (维度: 35)...

正在评估: PCA_16_Dim (维度: 15)...

====================================================================================================     
               Cascade Dimensionality Reduction Classification Effect Comparison
====================================================================================================     
  Feature_Set    Dimension  Macro_F1   AUC  Compression_Ratio  Inference_Time_Per_Sample_ms
Original_43_Dim     43       0.9726  0.9822           -                   0.0040
  Filter_33_Dim     35       0.9720  0.9821       18.6%                   0.0035
     PCA_16_Dim     15       0.9641  0.9812       65.1%                   0.0029
====================================================================================================     

级联降维分类效果对比表已保存至: e:\pyProject\bysj_thesis\output\feature_reduction/Reduction_Effect_Comparison.csv
PS E:\pyProject\bysj_thesis> & E:/anaconda/envs/bysj/python.exe e:/pyProject/bysj_thesis/data_processing/08_reduction_evaluation.py
====================================================================================================
级联降维前后分类效果对比评估（二分类 + 10分类）
====================================================================================================     

加载原始清洗数据...
原始数据加载完成：337089 条样本，43 维特征

正在复现Filter阶段特征筛选（基于VPN二分类）...
Filter阶段：从 43 维筛选至 35 维（剔除 8 个冗余特征）

加载PCA降维数据...
PCA降维数据：15 个主成分

====================================================================================================     
开始评估三个特征集的分类效果 - VPN Binary Classification
====================================================================================================     
数据集划分完成：训练集 235962 条，测试集 101127 条

正在评估: Original_43_Dim (维度: 43)...

正在评估: Filter_33_Dim (维度: 35)...

正在评估: PCA_16_Dim (维度: 15)...

====================================================================================================     
         VPN Binary Classification - Cascade Dimensionality Reduction Effect Comparison
====================================================================================================     
  Feature_Set    Dimension  Macro_F1   AUC  Compression_Ratio  Inference_Time_Per_Sample_ms
Original_43_Dim     43       0.9726  0.9822           -                   0.0019    
  Filter_33_Dim     35       0.9720  0.9821       18.6%                   0.0018    
     PCA_16_Dim     15       0.9641  0.9812       65.1%                   0.0016    
====================================================================================================

二分类效果对比表已保存至: e:\pyProject\bysj_thesis\output\feature_reduction/Reduction_Effect_Comparison_Binary.csv

====================================================================================================
开始评估三个特征集的分类效果 - 10-Class Fine-Grained Classification
====================================================================================================
数据集划分完成：训练集 235962 条，测试集 101127 条

正在评估: Original_43_Dim (维度: 43)...

正在评估: Filter_33_Dim (维度: 35)...

正在评估: PCA_16_Dim (维度: 15)...

====================================================================================================
   10-Class Fine-Grained Classification - Cascade Dimensionality Reduction Effect Comparison
====================================================================================================
  Feature_Set    Dimension  Macro_F1   AUC  Compression_Ratio  Inference_Time_Per_Sample_ms
Original_43_Dim     43       0.5329  0.7345           -                   0.0033    
  Filter_33_Dim     35       0.5310  0.7337       18.6%                   0.0032    
     PCA_16_Dim     15       0.5227  0.7326       65.1%                   0.0027    
====================================================================================================

10分类效果对比表已保存至: e:\pyProject\bysj_thesis\output\feature_reduction/Reduction_Effect_Comparison_Multiclass.csv
"""
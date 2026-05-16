#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import time
import pandas as pd
import numpy as np
import warnings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.feature_selection import mutual_info_classif

# 导入三种完全不同原理的模型
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression

"""
 文件：09_cross_model_evaluation.py
 功能：评估级联降维在三种不同原理模型（随机森林、逻辑回归、神经网络）上的效果
 执行顺序：第9步（共9步），前置步骤：08_reduction_evaluation.py，后置步骤：无
 输入：output/cleaned/total_5classes_cleaned.csv, output/feature_reduction/Dataset_Reduced_Cascade.csv
 输出：output/feature_reduction/Cross_Model_Reduction_Evaluation.csv
"""
warnings.filterwarnings('ignore')

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT_FILE = os.path.join(BASE_DIR, "output", "cleaned", "total_5classes_cleaned.csv")
REDUCED_FILE = os.path.join(BASE_DIR, "output", "feature_reduction", "Dataset_Reduced_Cascade.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "output", "feature_reduction")

# 为了快速验证，这里我们只测最核心的 VPN二分类任务
def load_data_and_prepare():
    print("加载原始数据与降维数据...")
    # 加载原始数据
    df = pd.read_csv(INPUT_FILE, low_memory=False)
    df.rename(columns={'traffic_type': 'label_behavior', 'vpn_status': 'label_vpn'}, inplace=True)
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in ['label_vpn', 'label_behavior']:
        if col in numeric_cols: numeric_cols.remove(col)
            
    X_orig = df[numeric_cols].copy()
    X_orig.replace([np.inf, -np.inf], np.nan, inplace=True)
    X_orig.fillna(0, inplace=True)
    
    le = LabelEncoder()
    y = le.fit_transform(df['label_vpn'])
    
    # 模拟第一阶段：Filter (取之前跑出来的结论，通常是35或33维)
    # 为了节省时间，这里做简单的相关系数去重
    corr_matrix = X_orig.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [column for column in upper.columns if any(upper[column] > 0.95)]
    X_filter = X_orig.drop(columns=to_drop)
    
    # 加载第二阶段：PCA数据
    df_pca = pd.read_csv(REDUCED_FILE)
    pca_cols = [c for c in df_pca.columns if c.startswith('PC')]
    X_pca = df_pca[pca_cols].copy()
    X_pca.index = df.index
    
    return X_orig, X_filter, X_pca, y

def evaluate_models():
    X_orig, X_filter, X_pca, y = load_data_and_prepare()
    
    # 定义要测试的模型
    # 1. 随机森林 (树模型，代表非线性、轴平行分割)
    # 2. 逻辑回归 (线性模型，对共线性极度敏感)
    # 3. 神经网络MLP (深度学习模型，喜欢稠密正交特征)
    models = {
        'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        'LogisticRegression': LogisticRegression(max_iter=500, random_state=42, n_jobs=-1),
        'NeuralNetwork(MLP)': MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=100, random_state=42)
    }
    
    feature_sets = {
        'Original_43_Dim': X_orig,
        'Filter_Dim': X_filter,
        'PCA_15_Dim': X_pca
    }
    
    # 划分数据集
    train_idx, test_idx, y_train, y_test = train_test_split(
        X_orig.index, y, test_size=0.3, random_state=42, stratify=y
    )
    
    results = []
    
    print("\n" + "="*100)
    print("开始执行跨模型降维效果评估 (这需要几分钟时间，请耐心等待...)")
    print("="*100)
    
    for fs_name, X_data in feature_sets.items():
        X_tr, X_te = X_data.loc[train_idx].copy(), X_data.loc[test_idx].copy()
        
        # 标准化
        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_tr)
        X_te_scaled = scaler.transform(X_te)
        
        for model_name, model in models.items():
            print(f"🔄 正在训练: 特征集 [{fs_name}] x 模型 [{model_name}] ...")
            
            start_time = time.time()
            model.fit(X_tr_scaled, y_train)
            
            infer_start = time.time()
            y_pred = model.predict(X_te_scaled)
            y_proba = model.predict_proba(X_te_scaled)[:, 1]
            infer_end = time.time()
            
            macro_f1 = f1_score(y_test, y_pred, average='macro')
            auc = roc_auc_score(y_test, y_proba)
            infer_time_ms = ((infer_end - infer_start) * 1000) / len(y_test)
            
            results.append({
                '模型算法': model_name,
                '特征集': fs_name,
                '特征维度': X_data.shape[1],
                '宏平均F1': round(macro_f1, 4),
                'AUC值': round(auc, 4),
                '推理耗时(ms)': round(infer_time_ms, 4)
            })

    # 格式化输出
    df_res = pd.DataFrame(results)
    
    # 按照模型分组排序显示
    df_res = df_res.sort_values(by=['模型算法', '特征维度'], ascending=[True, False])
    
    print("\n" + "="*100)
    print("跨模型降维效果对比表".center(96))
    print("="*100)
    print(df_res.to_string(index=False, justify='center'))
    print("="*100)
    
    output_path = os.path.join(OUTPUT_DIR, "Cross_Model_Reduction_Evaluation.csv")
    df_res.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"\n💾 跨模型对比表已保存至: {output_path}")

if __name__ == "__main__":
    evaluate_models()

"""
加载原始数据与降维数据...

====================================================================================================     
开始执行跨模型降维效果评估 (这需要几分钟时间，请耐心等待...)
====================================================================================================     
🔄 正在训练: 特征集 [Original_43_Dim] x 模型 [RandomForest] ...
🔄 正在训练: 特征集 [Original_43_Dim] x 模型 [LogisticRegression] ...
🔄 正在训练: 特征集 [Original_43_Dim] x 模型 [NeuralNetwork(MLP)] ...
🔄 正在训练: 特征集 [Filter_Dim] x 模型 [RandomForest] ...
🔄 正在训练: 特征集 [Filter_Dim] x 模型 [LogisticRegression] ...
🔄 正在训练: 特征集 [Filter_Dim] x 模型 [NeuralNetwork(MLP)] ...
🔄 正在训练: 特征集 [PCA_15_Dim] x 模型 [RandomForest] ...
🔄 正在训练: 特征集 [PCA_15_Dim] x 模型 [LogisticRegression] ...
🔄 正在训练: 特征集 [PCA_15_Dim] x 模型 [NeuralNetwork(MLP)] ...

====================================================================================================     
                                           跨模型降维效果对比表                                          

====================================================================================================     
       模型算法              特征集        特征维度  宏平均F1  AUC值   推理耗时(ms)
LogisticRegression Original_43_Dim   43  0.8782 0.9287   0.0002
LogisticRegression      Filter_Dim   34  0.8815 0.9268   0.0001
LogisticRegression      PCA_15_Dim   15  0.8202 0.9294   0.0001
NeuralNetwork(MLP) Original_43_Dim   43  0.9633 0.9538   0.0009
NeuralNetwork(MLP)      Filter_Dim   34  0.9634 0.9534   0.0009
NeuralNetwork(MLP)      PCA_15_Dim   15  0.9568 0.9534   0.0008
      RandomForest Original_43_Dim   43  0.9724 0.9821   0.0020
      RandomForest      Filter_Dim   34  0.9722 0.9821   0.0020
      RandomForest      PCA_15_Dim   15  0.9638 0.9813   0.0017
====================================================================================================     

💾 跨模型对比表已保存至: e:\pyProject\bysj_thesis\output\feature_reduction\Cross_Model_Reduction_Evaluation.csv
"""
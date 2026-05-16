# -*- coding: utf-8 -*-
"""
 文件：10.py
 功能：基于07特征降维后数据集的传统机器学习基线模型对比（二分类 + 10分类）
 执行顺序：第10步，前置步骤：07_feature_reduction.py，后置步骤：无
 输入：output/feature_reduction/Dataset_Reduced_Cascade.csv（Filter-PCA级联降维后的15维主成分数据集）
 输出：output/ml_models_comparison/（模型对比结果、混淆矩阵、ROC曲线、指标对比图）
 特性：
 1. 数据集已由07脚本完成Filter-PCA级联降维，无需再做防泄露/相关性去重
 2. 使用 LinearSVC 替代 SVC，解决几十万数据量下的 O(n^3) 训练卡死问题
 3. 适配 XGBoost 最新版 GPU 加速参数 (device='cuda')
 4. 开启 verbose=2，实时显示训练进度
 5. 修复 len(int) 导致 classification_report 报错的 Bug
"""

import os
import sys
import time
import logging
import warnings
from datetime import datetime

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    classification_report, accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, roc_curve, auc
)

warnings.filterwarnings('ignore')

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ====================== 硬编码配置 ======================
class Args:
    pass

args = Args()

args.data_path = os.path.join(BASE_DIR, 'output', 'feature_reduction', 'Dataset_Reduced_Cascade.csv')
args.output_dir = os.path.join(BASE_DIR, 'output', 'ml_models_comparison')

args.random_seed = 42
args.n_iter = 10
args.cv_fold = 3
args.test_size = 0.2
args.enable_binary = True
args.enable_multi = True
args.use_gpu = True
args.top_n_features = 10
args.log_level = 'INFO'

np.random.seed(args.random_seed)

os.makedirs(args.output_dir, exist_ok=True)

log_filename = os.path.join(args.output_dir, f'experiment_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')
logging.basicConfig(
    level=getattr(logging, args.log_level.upper()),
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_filename, encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

logger.info('='*60)
logger.info('实验配置已加载，开始执行基线模型对比评估')
logger.info(f'数据集: 07_feature_reduction 输出的级联降维数据集')
logger.info('='*60)

# ====================== 特征工程函数 ======================
def feature_engineering_pipeline(df, label_col):
    """
    适配07降维后数据集的特征工程流水线
    数据已由07脚本完成：防泄露过滤 -> 相关性去重 -> PCA正交重构
    此处仅需提取PC主成分特征，无需再做黑名单过滤或相关性去重
    """
    logger.info("开始执行特征工程（降维数据集适配模式）...")

    pc_cols = [col for col in df.columns if col.startswith('PC')]
    X = df[pc_cols].copy()
    y = df[label_col]
    logger.info(f"提取PCA主成分特征维度: {X.shape[1]}")

    X.replace([np.inf, -np.inf], np.nan, inplace=True)
    if X.isnull().all().any():
        all_na_cols = X.columns[X.isnull().all()].tolist()
        X.drop(columns=all_na_cols, inplace=True)
        logger.info(f"剔除全缺失列: {all_na_cols}")

    nan_count = X.isnull().sum().sum()
    if nan_count > 0:
        X.fillna(X.median(), inplace=True)
        logger.info(f"缺失值填充: {nan_count} 个")
    else:
        logger.info("数据集无缺失值，无需填充")

    logger.info(f"最终输入模型的特征维度: {X.shape[1]}")

    if pd.api.types.is_numeric_dtype(y):
        y_encoded = y.values
        class_names = sorted(y.unique().tolist())
    else:
        le = LabelEncoder()
        y_encoded = le.fit_transform(y)
        class_names = le.classes_.tolist()

    class_names = [str(name) for name in class_names]
    logger.info(f"标签处理完成，类别: {class_names}")

    return X, y_encoded, class_names, X.columns.tolist()

# ====================== 可视化函数 (全英文防乱码) ======================
def plot_confusion_matrix(y_true, y_pred, class_names, model_name, task_name, output_dir):
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100

    plt.figure(figsize=(12, 10))
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Percentage (%)'})
    plt.title(f'{task_name} - {model_name}\nConfusion Matrix (Normalized)', fontsize=14, fontweight='bold')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{task_name}_{model_name}_confusion_matrix.svg'), format='svg', dpi=300, bbox_inches='tight')
    plt.close()

def plot_metrics_comparison(metrics_df, task_name, output_dir):
    metrics_melt = metrics_df.melt(id_vars='Model', var_name='Metric', value_name='Value')

    plt.figure(figsize=(14, 8))
    ax = sns.barplot(data=metrics_melt, x='Metric', y='Value', hue='Model', palette='Set2')
    plt.title(f'{task_name} - Core Metrics Comparison', fontsize=16, fontweight='bold')
    plt.xlabel('Evaluation Metric')
    plt.ylabel('Score')
    plt.ylim(0, 1.05)
    plt.legend(title='Model')
    plt.grid(axis='y', linestyle='--', alpha=0.7)

    for p in ax.patches:
        height = p.get_height()
        if height > 0:
            ax.annotate(f'{height:.3f}', (p.get_x() + p.get_width()/2., height),
                        ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{task_name}_metrics_comparison.svg'), format='svg', dpi=300, bbox_inches='tight')
    plt.close()

def plot_roc_comparison(models_dict, X_test_tree, X_test_svm, y_test, task_name, output_dir):
    plt.figure(figsize=(12, 10))

    for model_name, model in models_dict.items():
        X_test = X_test_svm if model_name == 'SVM (Linear)' else X_test_tree

        if hasattr(model, 'predict_proba'):
            y_score = model.predict_proba(X_test)[:, 1]
        elif hasattr(model, 'decision_function'):
            y_score = model.decision_function(X_test)
        else:
            continue

        fpr, tpr, _ = roc_curve(y_test, y_score)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f'{model_name} (AUC = {roc_auc:.4f})')

    plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Guess')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'{task_name} - ROC Curve Comparison', fontsize=16, fontweight='bold')
    plt.legend(loc='lower right')
    plt.grid(linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{task_name}_roc_curve.svg'), format='svg', dpi=300, bbox_inches='tight')
    plt.close()

# ====================== 模型训练与评估核心函数 ======================
def train_and_evaluate_models(X_train, X_test, y_train, y_test, class_names, task_name, is_binary, args):

    logger.info('='*80)
    logger.info(f"开始 [{task_name}] 模型对比实验")
    logger.info('='*80)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    X_train_tree = X_train
    X_test_tree = X_test
    X_train_svm = X_train_scaled
    X_test_svm = X_test_scaled

    joblib.dump(scaler, os.path.join(args.output_dir, f'{task_name}_scaler.pkl'))

    rf_param_dist = {
        'n_estimators': [100, 200],
        'max_depth': [10, 20, 30],
        'min_samples_split': [2, 5],
        'class_weight': ['balanced'],
        'random_state': [args.random_seed]
    }
    rf_base = RandomForestClassifier(n_jobs=-1)

    svm_param_dist = {
        'C': [0.1, 1, 10],
        'class_weight': ['balanced'],
        'random_state': [args.random_seed]
    }
    svm_base = LinearSVC(dual=False)

    if is_binary:
        xgb_objective = 'binary:logistic'
        xgb_eval_metric = 'auc'
        scale_pos_weight = float(np.sum(y_train == 0)) / np.sum(y_train == 1)
        num_class = None
    else:
        xgb_objective = 'multi:softmax'
        xgb_eval_metric = 'mlogloss'
        scale_pos_weight = 1
        num_class = len(class_names)

    if args.use_gpu:
        try:
            import xgboost as xgb
            tree_method = 'hist'
            device = 'cuda'
            logger.info("XGBoost 将使用 GPU 加速 (device='cuda')")
        except Exception as e:
            tree_method = 'hist'
            device = 'cpu'
            logger.warning(f"GPU 不可用，降级使用 CPU")
    else:
        tree_method = 'hist'
        device = 'cpu'

    xgb_param_dist = {
        'n_estimators': [100, 200],
        'max_depth': [3, 6],
        'learning_rate': [0.1, 0.3],
        'scale_pos_weight': [scale_pos_weight] if is_binary else [1],
        'random_state': [args.random_seed],
        'tree_method': [tree_method],
        'device': [device]
    }
    xgb_base = XGBClassifier(
        objective=xgb_objective,
        eval_metric=xgb_eval_metric,
        num_class=num_class,
        n_jobs=-1
    )

    scoring = 'f1_macro' if not is_binary else 'f1'
    models_config = [
        ('Random Forest', rf_base, rf_param_dist, X_train_tree, X_test_tree),
        ('SVM (Linear)', svm_base, svm_param_dist, X_train_svm, X_test_svm),
        ('XGBoost', xgb_base, xgb_param_dist, X_train_tree, X_test_tree)
    ]

    trained_models = {}
    metrics_list = []

    for model_name, base_model, param_dist, X_tr, X_te in models_config:
        logger.info(f"\n--- 正在训练 {model_name} ---")

        search = RandomizedSearchCV(
            base_model, param_dist, n_iter=args.n_iter, cv=args.cv_fold,
            scoring=scoring, n_jobs=-1, random_state=args.random_seed,
            verbose=2, return_train_score=False
        )

        start_time = time.time()
        search.fit(X_tr, y_train)
        train_time = time.time() - start_time

        best_model = search.best_estimator_
        trained_models[model_name] = best_model

        y_pred = best_model.predict(X_te)

        accuracy = accuracy_score(y_test, y_pred)
        if is_binary:
            mac_f1 = f1_score(y_test, y_pred, average='binary')
            mac_prec = precision_score(y_test, y_pred, average='binary')
            mac_rec = recall_score(y_test, y_pred, average='binary')
        else:
            mac_f1 = f1_score(y_test, y_pred, average='macro')
            mac_prec = precision_score(y_test, y_pred, average='macro')
            mac_rec = recall_score(y_test, y_pred, average='macro')

        metrics_list.append({
            'Model': model_name,
            'Accuracy': round(accuracy, 4),
            'Precision': round(mac_prec, 4),
            'Recall': round(mac_rec, 4),
            'Macro-F1': round(mac_f1, 4),
            'Training Time (s)': round(train_time, 2)
        })

        logger.info(f"{model_name} 训练完成，总耗时 {train_time:.2f} 秒")
        logger.info(f"最佳参数: {search.best_params_}")
        logger.info(f"分类报告:\n{classification_report(y_test, y_pred, target_names=class_names, digits=4)}")

        plot_confusion_matrix(y_test, y_pred, class_names, model_name, task_name, args.output_dir)

    metrics_df = pd.DataFrame(metrics_list)
    metrics_df.to_csv(os.path.join(args.output_dir, f'{task_name}_Comparison_Summary.csv'), index=False)
    logger.info(f"\n{task_name} 模型对比最终结果:")
    logger.info("\n" + metrics_df.to_string())

    plot_metrics_comparison(metrics_df, task_name, args.output_dir)

    if is_binary:
        plot_roc_comparison(trained_models, X_test_tree, X_test_svm, y_test, task_name, args.output_dir)

    return metrics_df, trained_models

# ====================== 主程序 ======================
def main():
    if not os.path.exists(args.data_path):
        logger.error(f"数据文件不存在: {args.data_path}")
        sys.exit(1)

    logger.info(f"加载数据: {args.data_path}")
    df = pd.read_csv(args.data_path, low_memory=False)
    logger.info(f"数据集规模: {df.shape[0]} 条样本, {df.shape[1]} 列")
    logger.info(f"列名: {list(df.columns)}")

    if args.enable_binary:
        logger.info("\n" + "="*60)
        logger.info("任务 1：二分类 (VPN vs 非VPN)")
        logger.info("="*60)

        df['vpn_label'] = df['label_vpn'].map({'nonVPN': 0, 'VPN': 1})
        X_bin, y_bin, class_names_bin, _ = feature_engineering_pipeline(df, 'vpn_label')

        X_train_bin, X_test_bin, y_train_bin, y_test_bin = train_test_split(
            X_bin, y_bin, test_size=args.test_size, random_state=args.random_seed, stratify=y_bin
        )

        train_and_evaluate_models(X_train_bin, X_test_bin, y_train_bin, y_test_bin,
                                  class_names_bin, 'VPN_Binary', True, args)

    if args.enable_multi:
        logger.info("\n" + "="*60)
        logger.info("任务 2：多分类 (10类细粒度行为)")
        logger.info("="*60)

        df['FineGrained_Label'] = df['label_behavior'] + '_' + df['label_vpn']
        X_multi, y_multi, class_names_multi, _ = feature_engineering_pipeline(df, 'FineGrained_Label')

        X_train_multi, X_test_multi, y_train_multi, y_test_multi = train_test_split(
            X_multi, y_multi, test_size=args.test_size, random_state=args.random_seed, stratify=y_multi
        )

        train_and_evaluate_models(X_train_multi, X_test_multi, y_train_multi, y_test_multi,
                                  class_names_multi, '10Class_FineGrained', False, args)

    logger.info("="*80)
    logger.info("所有实验圆满完成！")
    logger.info("="*80)

if __name__ == '__main__':
    main()
"""
(TraeAI-8) E:\pyProject\bysj_thesis [0:1] > trae-sandbox 'E:\anaconda\envs\bysj\python.exe e:\pyProject\bysj_thesis\data_processing\10.py'
2026-04-26 04:23:59,830 - INFO - ============================================================
2026-04-26 04:23:59,830 - INFO - 实验配置已加载，开始执行基线模型对比评估
2026-04-26 04:23:59,830 - INFO - 数据集: 07_feature_reduction 输出的级联降维数据集
2026-04-26 04:23:59,831 - INFO - ============================================================
2026-04-26 04:23:59,831 - INFO - 加载数据: e:\pyProject\bysj_thesis\output\feature_reduction\Dataset_Reduced_Cascade.csv
2026-04-26 04:24:01,008 - INFO - 数据集规模: 337089 条样本, 17 列
2026-04-26 04:24:01,008 - INFO - 列名: ['PC1', 'PC2', 'PC3', 'PC4', 'PC5', 'PC6', 'PC7', 'PC8', 'PC9', 'PC10', 'PC11', 'PC12', 'PC13', 'PC14', 'PC15', 'label_vpn', 'label_behavior']
2026-04-26 04:24:01,009 - INFO - 
============================================================
2026-04-26 04:24:01,009 - INFO - 任务 1：二分类 (VPN vs 非VPN)
2026-04-26 04:24:01,009 - INFO - ============================================================
2026-04-26 04:24:01,022 - INFO - 开始执行特征工程（降维数据集适配模式）...
2026-04-26 04:24:01,045 - INFO - 提取PCA主成分特征维度: 15
2026-04-26 04:24:01,063 - INFO - 数据集无缺失值，无需填充
2026-04-26 04:24:01,063 - INFO - 最终输入模型的特征维度: 15
2026-04-26 04:24:01,065 - INFO - 标签处理完成，类别: ['0', '1']
2026-04-26 04:24:01,194 - INFO - ================================================================================
2026-04-26 04:24:01,194 - INFO - 开始 [VPN_Binary] 模型对比实验
2026-04-26 04:24:01,195 - INFO - ================================================================================
2026-04-26 04:24:01,264 - INFO - XGBoost 将使用 GPU 加速 (device='cuda')
2026-04-26 04:24:01,264 - INFO - 
--- 正在训练 Random Forest ---
Fitting 3 folds for each of 10 candidates, totalling 30 fits
2026-04-26 04:27:17,147 - INFO - Random Forest 训练完成，总耗时 195.81 秒
2026-04-26 04:27:17,147 - INFO - 最佳参数: {'random_state': 42, 'n_estimators': 100, 'min_samples_split': 5, 'max_depth': 30, 'class_weight': 'balanced'}
2026-04-26 04:27:17,159 - INFO - 分类报告:
              precision    recall  f1-score   support

           0     0.9939    0.9990    0.9965     64079
           1     0.9781    0.8832    0.9282      3339

    accuracy                         0.9932     67418
   macro avg     0.9860    0.9411    0.9623     67418
weighted avg     0.9932    0.9932    0.9931     67418

2026-04-26 04:27:17,529 - INFO - 
--- 正在训练 SVM (Linear) ---
Fitting 3 folds for each of 3 candidates, totalling 9 fits
2026-04-26 04:27:19,451 - INFO - SVM (Linear) 训练完成，总耗时 1.91 秒
2026-04-26 04:27:19,451 - INFO - 最佳参数: {'random_state': 42, 'class_weight': 'balanced', 'C': 0.1}
2026-04-26 04:27:19,463 - INFO - 分类报告:
              precision    recall  f1-score   support

           0     0.9903    0.9615    0.9757     64079
           1     0.5257    0.8191    0.6404      3339

    accuracy                         0.9544     67418
   macro avg     0.7580    0.8903    0.8080     67418
weighted avg     0.9673    0.9544    0.9591     67418

2026-04-26 04:27:19,749 - INFO - 
--- 正在训练 XGBoost ---
Fitting 3 folds for each of 8 candidates, totalling 24 fits
2026-04-26 04:27:33,928 - INFO - XGBoost 训练完成，总耗时 14.13 秒
2026-04-26 04:27:33,928 - INFO - 最佳参数: {'tree_method': 'hist', 'scale_pos_weight': np.float64(19.192512167727443), 'random_state': 42, 'n_estimators': 200, 'max_depth': 6, 'learning_rate': 0.3, 'device': 'cuda'}
2026-04-26 04:27:33,945 - INFO - 分类报告:
              precision    recall  f1-score   support

           0     0.9946    0.9963    0.9954     64079
           1     0.9263    0.8961    0.9109      3339

    accuracy                         0.9913     67418
   macro avg     0.9605    0.9462    0.9532     67418
weighted avg     0.9912    0.9913    0.9913     67418

2026-04-26 04:27:34,251 - INFO - 
VPN_Binary 模型对比最终结果:
2026-04-26 04:27:34,253 - INFO -
           Model  Accuracy  Precision  Recall  Macro-F1  Training Time (s)
0  Random Forest    0.9932     0.9781  0.8832    0.9282             195.81
1   SVM (Linear)    0.9544     0.5257  0.8191    0.6404               1.91
2        XGBoost    0.9913     0.9263  0.8961    0.9109              14.13
2026-04-26 04:27:34,978 - INFO - 
============================================================
2026-04-26 04:27:34,979 - INFO - 任务 2：多分类 (10类细粒度行为)
2026-04-26 04:27:34,979 - INFO - ============================================================
2026-04-26 04:27:35,047 - INFO - 开始执行特征工程（降维数据集适配模式）...
2026-04-26 04:27:35,067 - INFO - 提取PCA主成分特征维度: 15
2026-04-26 04:27:35,085 - INFO - 数据集无缺失值，无需填充
2026-04-26 04:27:35,085 - INFO - 最终输入模型的特征维度: 15
2026-04-26 04:27:35,129 - INFO - 标签处理完成，类别: ['Chat_VPN', 'Chat_nonVPN', 'Email_VPN', 'Email_nonVPN', 'File Transfer_VPN', 'File Transfer_nonVPN', 'Streaming_VPN', 'Streaming_nonVPN', 'VoIP_VPN', 'VoIP_nonVPN']
2026-04-26 04:27:35,245 - INFO - ================================================================================
2026-04-26 04:27:35,245 - INFO - 开始 [10Class_FineGrained] 模型对比实验
2026-04-26 04:27:35,245 - INFO - ================================================================================
2026-04-26 04:27:35,308 - INFO - XGBoost 将使用 GPU 加速 (device='cuda')
2026-04-26 04:27:35,308 - INFO -
--- 正在训练 Random Forest ---
Fitting 3 folds for each of 10 candidates, totalling 30 fits
2026-04-26 04:31:18,919 - INFO - Random Forest 训练完成，总耗时 223.29 秒
2026-04-26 04:31:18,919 - INFO - 最佳参数: {'random_state': 42, 'n_estimators': 200, 'min_samples_split': 2, 'max_depth': 30, 'class_weight': 'balanced'}
2026-04-26 04:31:18,936 - INFO - 分类报告:
                      precision    recall  f1-score   support

            Chat_VPN     0.9616    0.9510    0.9563       816
         Chat_nonVPN     0.0594    0.4064    0.1036      1858
           Email_VPN     0.9000    0.8852    0.8926        61
        Email_nonVPN     0.0448    0.3464    0.0794      1276
   File Transfer_VPN     0.8848    0.8571    0.8707       224
File Transfer_nonVPN     0.2913    0.2354    0.2604     15296
       Streaming_VPN     0.9402    0.8730    0.9053       126
    Streaming_nonVPN     0.7270    0.7752    0.7503       347
            VoIP_VPN     0.9590    0.8532    0.9030      2111
         VoIP_nonVPN     0.7309    0.4683    0.5708     45303

            accuracy                         0.4333     67418
           macro avg     0.6499    0.6651    0.6292     67418
        weighted avg     0.6106    0.4333    0.4961     67418

2026-04-26 04:31:19,455 - INFO - 
--- 正在训练 SVM (Linear) ---
Fitting 3 folds for each of 3 candidates, totalling 9 fits
2026-04-26 04:32:50,760 - INFO - SVM (Linear) 训练完成，总耗时 91.28 秒
2026-04-26 04:32:50,760 - INFO - 最佳参数: {'random_state': 42, 'class_weight': 'balanced', 'C': 10}
2026-04-26 04:32:50,776 - INFO - 分类报告:
                      precision    recall  f1-score   support

            Chat_VPN     0.2689    0.7635    0.3977       816
         Chat_nonVPN     0.0690    0.0011    0.0021      1858
           Email_VPN     0.0377    0.2951    0.0669        61
        Email_nonVPN     0.0000    0.0000    0.0000      1276
   File Transfer_VPN     0.0720    0.1518    0.0977       224
File Transfer_nonVPN     1.0000    0.0006    0.0012     15296
       Streaming_VPN     0.0984    0.3889    0.1571       126
    Streaming_nonVPN     0.1848    0.4640    0.2644       347
            VoIP_VPN     0.0961    0.0635    0.0765      2111
         VoIP_nonVPN     0.7146    0.9676    0.8221     45303

            accuracy                         0.6655     67418
           macro avg     0.2542    0.3096    0.1886     67418
        weighted avg     0.7167    0.6655    0.5620     67418

2026-04-26 04:32:51,287 - INFO - 
--- 正在训练 XGBoost ---
Fitting 3 folds for each of 8 candidates, totalling 24 fits
2026-04-26 04:34:51,865 - INFO - XGBoost 训练完成，总耗时 120.47 秒
2026-04-26 04:34:51,866 - INFO - 最佳参数: {'tree_method': 'hist', 'scale_pos_weight': 1, 'random_state': 42, 'n_estimators': 200, 'max_depth': 6, 'learning_rate': 0.3, 'device': 'cuda'}
2026-04-26 04:34:51,881 - INFO - 分类报告:
                      precision    recall  f1-score   support

            Chat_VPN     0.9453    0.9314    0.9383       816
         Chat_nonVPN     0.6902    0.1211    0.2060      1858
           Email_VPN     0.8548    0.8689    0.8618        61
        Email_nonVPN     0.7716    0.1191    0.2064      1276
   File Transfer_VPN     0.8505    0.8125    0.8311       224
File Transfer_nonVPN     0.7446    0.0362    0.0691     15296
       Streaming_VPN     0.9091    0.8730    0.8907       126
    Streaming_nonVPN     0.8050    0.7493    0.7761       347
            VoIP_VPN     0.9538    0.8418    0.8943      2111
         VoIP_nonVPN     0.7183    0.9952    0.8344     45303

            accuracy                         0.7292     67418
           macro avg     0.8243    0.6348    0.6508     67418
        weighted avg     0.7360    0.7292    0.6345     67418

2026-04-26 04:34:52,378 - INFO - 
10Class_FineGrained 模型对比最终结果:
2026-04-26 04:34:52,380 - INFO -
           Model  Accuracy  Precision  Recall  Macro-F1  Training Time (s)
0  Random Forest    0.4333     0.6499  0.6651    0.6292             223.29
1   SVM (Linear)    0.6655     0.2542  0.3096    0.1886              91.28
2        XGBoost    0.7292     0.8243  0.6348    0.6508             120.47
2026-04-26 04:34:52,808 - INFO - ================================================================================
2026-04-26 04:34:52,808 - INFO - 所有实验圆满完成！
2026-04-26 04:34:52,809 - INFO - ================================================================================
[CV] END class_weight=balanced, max_depth=10, min_samples_split=2, n_estimators=100, random_state=42; total time=  52.3s
[CV] END class_weight=balanced, max_depth=10, min_samples_split=5, n_estimators=100, random_state=42; total time=  47.5s
[CV] END class_weight=balanced, max_depth=20, min_samples_split=2, n_estimators=100, random_state=42; total time=  50.0s
[CV] END ........C=1, class_weight=balanced, random_state=42; total time=   1.0s
[CV] END device=cuda, learning_rate=0.1, max_depth=6, n_estimators=100, random_state=42, scale_pos_weight=19.192512167727443, tree_method=hist; total time=   5.5s
[CV] END device=cuda, learning_rate=0.3, max_depth=3, n_estimators=200, random_state=42, scale_pos_weight=19.192512167727443, tree_method=hist; total time=   5.0s
[CV] END class_weight=balanced, max_depth=10, min_samples_split=2, n_estimators=100, random_state=42; total time=  52.9s
[CV] END class_weight=balanced, max_depth=20, min_samples_split=2, n_estimators=200, random_state=42; total time= 1.8min
[CV] END ......C=0.1, class_weight=balanced, random_state=42; total time=  44.7s
[CV] END device=cuda, learning_rate=0.1, max_depth=6, n_estimators=200, random_state=42, scale_pos_weight=1, tree_method=hist; total time= 1.5min      
[CV] END class_weight=balanced, max_depth=30, min_samples_split=2, n_estimators=100, random_state=42; total time=  52.6s
[CV] END class_weight=balanced, max_depth=10, min_samples_split=5, n_estimators=100, random_state=42; total time=  48.7s
[CV] END class_weight=balanced, max_depth=20, min_samples_split=2, n_estimators=100, random_state=42; total time=  49.3s
[CV] END ........C=1, class_weight=balanced, random_state=42; total time=   1.0s
[CV] END device=cuda, learning_rate=0.1, max_depth=6, n_estimators=200, random_state=42, scale_pos_weight=19.192512167727443, tree_method=hist; total time=   9.3s
[CV] END class_weight=balanced, max_depth=30, min_samples_split=5, n_estimators=100, random_state=42; total time=  58.5s
[CV] END class_weight=balanced, max_depth=10, min_samples_split=5, n_estimators=100, random_state=42; total time=  53.0s
[CV] END class_weight=balanced, max_depth=30, min_samples_split=5, n_estimators=200, random_state=42; total time= 1.4min
[CV] END .......C=10, class_weight=balanced, random_state=42; total time=  48.3s
[CV] END device=cuda, learning_rate=0.1, max_depth=6, n_estimators=200, random_state=42, scale_pos_weight=1, tree_method=hist; total time= 1.5min      
[CV] END class_weight=balanced, max_depth=30, min_samples_split=2, n_estimators=200, random_state=42; total time= 1.6min
[CV] END class_weight=balanced, max_depth=30, min_samples_split=5, n_estimators=200, random_state=42; total time= 1.2min
[CV] END .......C=10, class_weight=balanced, random_state=42; total time=   1.0s
[CV] END device=cuda, learning_rate=0.1, max_depth=6, n_estimators=200, random_state=42, scale_pos_weight=19.192512167727443, tree_method=hist; total time=   9.5s
[CV] END class_weight=balanced, max_depth=30, min_samples_split=5, n_estimators=100, random_state=42; total time=  57.7s
[CV] END class_weight=balanced, max_depth=10, min_samples_split=5, n_estimators=100, random_state=42; total time=  53.9s
[CV] END class_weight=balanced, max_depth=30, min_samples_split=5, n_estimators=200, random_state=42; total time= 1.4min
[CV] END .......C=10, class_weight=balanced, random_state=42; total time=  56.8s
[CV] END device=cuda, learning_rate=0.1, max_depth=6, n_estimators=200, random_state=42, scale_pos_weight=1, tree_method=hist; total time= 1.5min      
[CV] END class_weight=balanced, max_depth=30, min_samples_split=5, n_estimators=100, random_state=42; total time=  53.0s
[CV] END class_weight=balanced, max_depth=10, min_samples_split=5, n_estimators=100, random_state=42; total time=  47.9s
[CV] END class_weight=balanced, max_depth=20, min_samples_split=2, n_estimators=100, random_state=42; total time=  49.9s
[CV] END ........C=1, class_weight=balanced, random_state=42; total time=   0.9s
[CV] END device=cuda, learning_rate=0.1, max_depth=3, n_estimators=200, random_state=42, scale_pos_weight=19.192512167727443, tree_method=hist; total time=   6.4s
[CV] END device=cuda, learning_rate=0.3, max_depth=6, n_estimators=100, random_state=42, scale_pos_weight=19.192512167727443, tree_method=hist; total time=   4.2s
[CV] END class_weight=balanced, max_depth=10, min_samples_split=2, n_estimators=100, random_state=42; total time=  54.1s
[CV] END class_weight=balanced, max_depth=20, min_samples_split=2, n_estimators=200, random_state=42; total time= 1.8min
[CV] END ......C=0.1, class_weight=balanced, random_state=42; total time=  38.5s
[CV] END device=cuda, learning_rate=0.1, max_depth=6, n_estimators=100, random_state=42, scale_pos_weight=1, tree_method=hist; total time=  44.6s      
[CV] END device=cuda, learning_rate=0.3, max_depth=3, n_estimators=200, random_state=42, scale_pos_weight=1, tree_method=hist; total time=  53.9s      
[CV] END class_weight=balanced, max_depth=30, min_samples_split=5, n_estimators=100, random_state=42; total time=  50.7s
[CV] END class_weight=balanced, max_depth=20, min_samples_split=2, n_estimators=200, random_state=42; total time= 1.6min
[CV] END class_weight=balanced, max_depth=20, min_samples_split=5, n_estimators=200, random_state=42; total time=  37.9s
[CV] END device=cuda, learning_rate=0.1, max_depth=3, n_estimators=100, random_state=42, scale_pos_weight=19.192512167727443, tree_method=hist; total time=   3.6s
[CV] END device=cuda, learning_rate=0.3, max_depth=3, n_estimators=100, random_state=42, scale_pos_weight=19.192512167727443, tree_method=hist; total time=   2.9s
[CV] END device=cuda, learning_rate=0.3, max_depth=6, n_estimators=200, random_state=42, scale_pos_weight=19.192512167727443, tree_method=hist; total time=   5.1s
[CV] END class_weight=balanced, max_depth=30, min_samples_split=2, n_estimators=100, random_state=42; total time=  59.1s
[CV] END class_weight=balanced, max_depth=10, min_samples_split=2, n_estimators=200, random_state=42; total time= 1.6min
[CV] END class_weight=balanced, max_depth=20, min_samples_split=5, n_estimators=200, random_state=42; total time=  49.4s
[CV] END device=cuda, learning_rate=0.1, max_depth=3, n_estimators=100, random_state=42, scale_pos_weight=1, tree_method=hist; total time=  29.5s      
[CV] END device=cuda, learning_rate=0.3, max_depth=3, n_estimators=100, random_state=42, scale_pos_weight=1, tree_method=hist; total time=  28.1s      
[CV] END device=cuda, learning_rate=0.3, max_depth=6, n_estimators=100, random_state=42, scale_pos_weight=1, tree_method=hist; total time=  40.8s      
[CV] END class_weight=balanced, max_depth=10, min_samples_split=2, n_estimators=100, random_state=42; total time=  50.6s
[CV] END class_weight=balanced, max_depth=20, min_samples_split=2, n_estimators=200, random_state=42; total time= 1.6min
[CV] END ......C=0.1, class_weight=balanced, random_state=42; total time=   0.9s
[CV] END device=cuda, learning_rate=0.1, max_depth=3, n_estimators=200, random_state=42, scale_pos_weight=19.192512167727443, tree_method=hist; total time=   6.2s
[CV] END device=cuda, learning_rate=0.3, max_depth=6, n_estimators=100, random_state=42, scale_pos_weight=19.192512167727443, tree_method=hist; total time=   4.3s
[CV] END class_weight=balanced, max_depth=30, min_samples_split=2, n_estimators=200, random_state=42; total time= 1.9min
[CV] END class_weight=balanced, max_depth=20, min_samples_split=2, n_estimators=100, random_state=42; total time=  55.9s
[CV] END ........C=1, class_weight=balanced, random_state=42; total time=  41.4s
[CV] END device=cuda, learning_rate=0.1, max_depth=6, n_estimators=100, random_state=42, scale_pos_weight=1, tree_method=hist; total time=  44.8s      
[CV] END device=cuda, learning_rate=0.3, max_depth=3, n_estimators=200, random_state=42, scale_pos_weight=1, tree_method=hist; total time=  53.9s      
[CV] END class_weight=balanced, max_depth=30, min_samples_split=2, n_estimators=200, random_state=42; total time= 1.5min
[CV] END class_weight=balanced, max_depth=30, min_samples_split=5, n_estimators=200, random_state=42; total time= 1.3min
[CV] END .......C=10, class_weight=balanced, random_state=42; total time=   1.0s
[CV] END device=cuda, learning_rate=0.1, max_depth=6, n_estimators=200, random_state=42, scale_pos_weight=19.192512167727443, tree_method=hist; total time=   9.4s
[CV] END class_weight=balanced, max_depth=30, min_samples_split=5, n_estimators=100, random_state=42; total time=  58.7s
[CV] END class_weight=balanced, max_depth=10, min_samples_split=5, n_estimators=100, random_state=42; total time=  53.1s
[CV] END class_weight=balanced, max_depth=20, min_samples_split=2, n_estimators=100, random_state=42; total time=  55.4s
[CV] END ........C=1, class_weight=balanced, random_state=42; total time=  43.6s
[CV] END device=cuda, learning_rate=0.1, max_depth=6, n_estimators=100, random_state=42, scale_pos_weight=1, tree_method=hist; total time=  44.9s
[CV] END device=cuda, learning_rate=0.3, max_depth=3, n_estimators=200, random_state=42, scale_pos_weight=1, tree_method=hist; total time=  53.9s      
[CV] END class_weight=balanced, max_depth=30, min_samples_split=2, n_estimators=100, random_state=42; total time=  53.5s
[CV] END class_weight=balanced, max_depth=10, min_samples_split=2, n_estimators=200, random_state=42; total time= 1.5min
[CV] END ......C=0.1, class_weight=balanced, random_state=42; total time=   0.9s
[CV] END device=cuda, learning_rate=0.1, max_depth=3, n_estimators=200, random_state=42, scale_pos_weight=19.192512167727443, tree_method=hist; total time=   6.0s
[CV] END device=cuda, learning_rate=0.3, max_depth=6, n_estimators=100, random_state=42, scale_pos_weight=19.192512167727443, tree_method=hist; total time=   4.2s
[CV] END class_weight=balanced, max_depth=30, min_samples_split=2, n_estimators=200, random_state=42; total time= 1.9min
[CV] END class_weight=balanced, max_depth=30, min_samples_split=5, n_estimators=200, random_state=42; total time= 1.4min
[CV] END .......C=10, class_weight=balanced, random_state=42; total time=  31.9s
[CV] END device=cuda, learning_rate=0.1, max_depth=3, n_estimators=200, random_state=42, scale_pos_weight=1, tree_method=hist; total time=  57.9s      
[CV] END device=cuda, learning_rate=0.3, max_depth=6, n_estimators=100, random_state=42, scale_pos_weight=1, tree_method=hist; total time=  40.9s      
[CV] END class_weight=balanced, max_depth=30, min_samples_split=2, n_estimators=200, random_state=42; total time= 1.6min
[CV] END class_weight=balanced, max_depth=30, min_samples_split=5, n_estimators=200, random_state=42; total time= 1.2min
[CV] END .......C=10, class_weight=balanced, random_state=42; total time=   1.0s
[CV] END device=cuda, learning_rate=0.1, max_depth=6, n_estimators=100, random_state=42, scale_pos_weight=19.192512167727443, tree_method=hist; total time=   5.6s
[CV] END device=cuda, learning_rate=0.3, max_depth=3, n_estimators=200, random_state=42, scale_pos_weight=19.192512167727443, tree_method=hist; total time=   4.9s
[CV] END class_weight=balanced, max_depth=10, min_samples_split=2, n_estimators=100, random_state=42; total time=  54.2s
[CV] END class_weight=balanced, max_depth=20, min_samples_split=2, n_estimators=200, random_state=42; total time= 1.8min
[CV] END ......C=0.1, class_weight=balanced, random_state=42; total time=  31.5s
[CV] END device=cuda, learning_rate=0.1, max_depth=3, n_estimators=200, random_state=42, scale_pos_weight=1, tree_method=hist; total time=  58.1s      
[CV] END device=cuda, learning_rate=0.3, max_depth=6, n_estimators=100, random_state=42, scale_pos_weight=1, tree_method=hist; total time=  40.8s      
[CV] END class_weight=balanced, max_depth=10, min_samples_split=2, n_estimators=100, random_state=42; total time=  51.8s
[CV] END class_weight=balanced, max_depth=10, min_samples_split=2, n_estimators=200, random_state=42; total time= 1.5min
[CV] END class_weight=balanced, max_depth=20, min_samples_split=5, n_estimators=200, random_state=42; total time=  36.5s
[CV] END device=cuda, learning_rate=0.1, max_depth=3, n_estimators=100, random_state=42, scale_pos_weight=19.192512167727443, tree_method=hist; total time=   3.4s
[CV] END device=cuda, learning_rate=0.3, max_depth=3, n_estimators=100, random_state=42, scale_pos_weight=19.192512167727443, tree_method=hist; total time=   2.9s
[CV] END device=cuda, learning_rate=0.3, max_depth=6, n_estimators=200, random_state=42, scale_pos_weight=19.192512167727443, tree_method=hist; total time=   5.2s
[CV] END class_weight=balanced, max_depth=30, min_samples_split=2, n_estimators=100, random_state=42; total time=  60.0s
[CV] END class_weight=balanced, max_depth=10, min_samples_split=2, n_estimators=200, random_state=42; total time= 1.6min
[CV] END class_weight=balanced, max_depth=20, min_samples_split=5, n_estimators=200, random_state=42; total time=  49.3s
[CV] END device=cuda, learning_rate=0.1, max_depth=3, n_estimators=100, random_state=42, scale_pos_weight=1, tree_method=hist; total time=  29.6s      
[CV] END device=cuda, learning_rate=0.3, max_depth=3, n_estimators=100, random_state=42, scale_pos_weight=1, tree_method=hist; total time=  28.8s      
[CV] END device=cuda, learning_rate=0.3, max_depth=6, n_estimators=200, random_state=42, scale_pos_weight=1, tree_method=hist; total time=  51.6s      
[CV] END class_weight=balanced, max_depth=30, min_samples_split=5, n_estimators=100, random_state=42; total time=  50.6s
[CV] END class_weight=balanced, max_depth=20, min_samples_split=2, n_estimators=200, random_state=42; total time= 1.6min
[CV] END class_weight=balanced, max_depth=20, min_samples_split=5, n_estimators=200, random_state=42; total time=  36.8s
[CV] END device=cuda, learning_rate=0.1, max_depth=3, n_estimators=100, random_state=42, scale_pos_weight=19.192512167727443, tree_method=hist; total time=   3.4s
[CV] END device=cuda, learning_rate=0.3, max_depth=3, n_estimators=100, random_state=42, scale_pos_weight=19.192512167727443, tree_method=hist; total time=   3.0s
[CV] END device=cuda, learning_rate=0.3, max_depth=6, n_estimators=200, random_state=42, scale_pos_weight=19.192512167727443, tree_method=hist; total time=   5.3s
[CV] END class_weight=balanced, max_depth=30, min_samples_split=2, n_estimators=100, random_state=42; total time=  59.8s
[CV] END class_weight=balanced, max_depth=10, min_samples_split=2, n_estimators=200, random_state=42; total time= 1.6min
[CV] END class_weight=balanced, max_depth=20, min_samples_split=5, n_estimators=200, random_state=42; total time=  49.5s
[CV] END device=cuda, learning_rate=0.1, max_depth=3, n_estimators=100, random_state=42, scale_pos_weight=1, tree_method=hist; total time=  29.9s      
[CV] END device=cuda, learning_rate=0.3, max_depth=3, n_estimators=100, random_state=42, scale_pos_weight=1, tree_method=hist; total time=  29.0s      
[CV] END device=cuda, learning_rate=0.3, max_depth=6, n_estimators=200, random_state=42, scale_pos_weight=1, tree_method=hist; total time=  51.4s      
[CV] END class_weight=balanced, max_depth=30, min_samples_split=2, n_estimators=100, random_state=42; total time=  53.6s
[CV] END class_weight=balanced, max_depth=10, min_samples_split=2, n_estimators=200, random_state=42; total time= 1.5min
[CV] END ......C=0.1, class_weight=balanced, random_state=42; total time=   1.0s
[CV] END device=cuda, learning_rate=0.1, max_depth=6, n_estimators=100, random_state=42, scale_pos_weight=19.192512167727443, tree_method=hist; total time=   5.6s
[CV] END device=cuda, learning_rate=0.3, max_depth=3, n_estimators=200, random_state=42, scale_pos_weight=19.192512167727443, tree_method=hist; total time=   4.9s
[CV] END class_weight=balanced, max_depth=30, min_samples_split=2, n_estimators=200, random_state=42; total time= 1.9min
[CV] END class_weight=balanced, max_depth=20, min_samples_split=2, n_estimators=100, random_state=42; total time=  56.7s
[CV] END ........C=1, class_weight=balanced, random_state=42; total time=  32.4s
[CV] END device=cuda, learning_rate=0.1, max_depth=3, n_estimators=200, random_state=42, scale_pos_weight=1, tree_method=hist; total time=  58.5s      
[CV] END device=cuda, learning_rate=0.3, max_depth=6, n_estimators=200, random_state=42, scale_pos_weight=1, tree_method=hist; total time=  51.9s  
"""
# -*- coding: utf-8 -*-
"""
文件：generate_comparison_results.py
功能：生成 CNN vs XGBoost 10分类对比图表与CSV数据
执行顺序：独立脚本，依赖 best_model.pth、confusion_matrix.npy、Dataset_Reduced_Cascade.csv
输出：cnn/output_academic_final/comparison/
"""

import os
import sys
import io
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from xgboost import XGBClassifier

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# ================= 配置 =================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, 'output_academic_final', 'comparison')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 类别名称（ResNet顺序，字母序）
RESNET_CLASSES = [
    'NonVPN_Chat', 'NonVPN_Email', 'NonVPN_File_Transfer',
    'NonVPN_Streaming', 'NonVPN_VoIP',
    'VPN_Chat', 'VPN_Email', 'VPN_File_Transfer',
    'VPN_Streaming', 'VPN_VoIP'
]

# 类别名称（XGBoost顺序，字母序，来自10.py日志）
XGB_CLASSES = [
    'Chat_VPN', 'Chat_nonVPN', 'Email_VPN', 'Email_nonVPN',
    'File Transfer_VPN', 'File Transfer_nonVPN',
    'Streaming_VPN', 'Streaming_nonVPN',
    'VoIP_VPN', 'VoIP_nonVPN'
]

# ResNet <-> XGBoost 映射
RESNET_TO_XGB = {
    'NonVPN_Chat': 'Chat_nonVPN',
    'NonVPN_Email': 'Email_nonVPN',
    'NonVPN_File_Transfer': 'File Transfer_nonVPN',
    'NonVPN_Streaming': 'Streaming_nonVPN',
    'NonVPN_VoIP': 'VoIP_nonVPN',
    'VPN_Chat': 'Chat_VPN',
    'VPN_Email': 'Email_VPN',
    'VPN_File_Transfer': 'File Transfer_VPN',
    'VPN_Streaming': 'Streaming_VPN',
    'VPN_VoIP': 'VoIP_VPN',
}
XGB_TO_RESNET = {v: k for k, v in RESNET_TO_XGB.items()}

# ResNet 测试集 F1（从 全量抽样平衡训练-终.py 日志注释提取）
RESNET_TEST_F1 = {
    'NonVPN_Chat': 0.9879,
    'NonVPN_Email': 0.9739,
    'NonVPN_File_Transfer': 0.9945,
    'NonVPN_Streaming': 0.9996,
    'NonVPN_VoIP': 0.9932,
    'VPN_Chat': 0.9985,
    'VPN_Email': 0.9994,
    'VPN_File_Transfer': 0.9994,
    'VPN_Streaming': 0.9998,
    'VPN_VoIP': 1.0000,
}

# ================= ResNet-1D 模型定义 =================
class BasicBlock1D(nn.Module):
    expansion = 1
    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock1D, self).__init__()
        self.conv1 = nn.Conv1d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(planes)
        self.conv2 = nn.Conv1d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_planes, self.expansion*planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(self.expansion*planes)
            )
    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = torch.relu(out)
        return out

class ResNet1D(nn.Module):
    def __init__(self, num_classes=10):
        super(ResNet1D, self).__init__()
        self.in_planes = 64
        self.conv1 = nn.Conv1d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(64)
        self.layer1 = self._make_layer(BasicBlock1D, 64, 2, stride=1)
        self.layer2 = self._make_layer(BasicBlock1D, 128, 2, stride=2)
        self.layer3 = self._make_layer(BasicBlock1D, 256, 2, stride=2)
        self.layer4 = self._make_layer(BasicBlock1D, 512, 2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.linear = nn.Linear(512, num_classes)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        out = out.view(out.size(0), -1)
        out = self.linear(out)
        return out

# ================= 可视化函数 =================
def plot_norm_cm(cm, class_names, title, save_path, norm_axis=1):
    """绘制归一化混淆矩阵热图"""
    cm_norm = cm.astype('float')
    if norm_axis == 1:
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm_norm, row_sums, out=np.zeros_like(cm_norm), where=row_sums!=0)
        cbar_label = 'Recall (%)'
        fmt = '.2%'
    else:
        col_sums = cm.sum(axis=0, keepdims=True)
        cm_norm = np.divide(cm_norm, col_sums, out=np.zeros_like(cm_norm), where=col_sums!=0)
        cbar_label = 'Precision (%)'
        fmt = '.2%'

    plt.figure(figsize=(12, 10))
    sns.heatmap(cm_norm, annot=True, fmt=fmt, cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': cbar_label})
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.tight_layout()
    plt.savefig(save_path, format='svg', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ 已保存: {save_path}")

# ================= 1. ResNet 全量数据混淆矩阵 =================
def process_resnet_full():
    print("\n" + "="*60)
    print("处理 ResNet 全量数据混淆矩阵")
    print("="*60)

    cm_path = os.path.join(BASE_DIR, 'output_academic_final', 'eval_on_full', 'confusion_matrix.npy')
    if not os.path.exists(cm_path):
        print(f"❌ 未找到: {cm_path}")
        return None

    cm = np.load(cm_path)  # (10, 10)
    print(f"加载全量混淆矩阵: {cm.shape}")

    # 1. 行归一化热图（Recall）
    plot_norm_cm(cm, RESNET_CLASSES,
                 '1D-ResNet Full Data Normalized Confusion Matrix (Recall)',
                 os.path.join(OUTPUT_DIR, 'resnet_full_norm_cm.svg'),
                 norm_axis=1)

    # 2. 列归一化 CSV（Precision）
    cm_col_norm = cm.astype('float')
    col_sums = cm.sum(axis=0, keepdims=True)
    cm_col_norm = np.divide(cm_col_norm, col_sums, out=np.zeros_like(cm_col_norm), where=col_sums!=0)

    df_col = pd.DataFrame(cm_col_norm, index=RESNET_CLASSES, columns=RESNET_CLASSES)
    csv_path = os.path.join(OUTPUT_DIR, 'resnet_full_col_norm.csv')
    df_col.to_csv(csv_path)
    print(f"✅ 已保存列归一化CSV: {csv_path}")

    return cm

# ================= 2. XGBoost 重新训练与评估 =================
def process_xgboost():
    print("\n" + "="*60)
    print("重新训练 XGBoost 并评估")
    print("="*60)

    data_path = os.path.join(os.path.dirname(BASE_DIR), 'output', 'feature_reduction', 'Dataset_Reduced_Cascade.csv')
    if not os.path.exists(data_path):
        print(f"❌ 未找到数据: {data_path}")
        return None, None

    df = pd.read_csv(data_path, low_memory=False)
    print(f"加载数据: {df.shape}")

    # 特征工程（复现 10.py 逻辑）
    pc_cols = [c for c in df.columns if c.startswith('PC')]
    X = df[pc_cols].values
    df['FineGrained_Label'] = df['label_behavior'] + '_' + df['label_vpn']
    y = df['FineGrained_Label'].values

    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    class_names = [str(c) for c in le.classes_]
    print(f"类别: {class_names}")

    # 划分（与 10.py 一致）
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, random_state=SEED, stratify=y_enc
    )
    print(f"训练集: {len(y_train)}, 测试集: {len(y_test)}")

    # 训练 XGBoost（使用日志中的最佳参数，跳过 RandomizedSearchCV 节省时间）
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"尝试使用设备: {device}")

    xgb = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.3,
        tree_method='hist',
        device=device,
        objective='multi:softmax',
        eval_metric='mlogloss',
        num_class=len(class_names),
        random_state=SEED,
        n_jobs=-1
    )

    try:
        print("开始训练 XGBoost...")
        xgb.fit(X_train, y_train)
        print("训练完成")
    except Exception as e:
        print(f"⚠️ {device} 训练失败: {e}")
        print("降级到 CPU 重试...")
        xgb.set_params(device='cpu')
        xgb.fit(X_train, y_train)
        print("CPU 训练完成")

    y_pred = xgb.predict(X_test)

    # 混淆矩阵
    cm = confusion_matrix(y_test, y_pred, labels=range(len(class_names)))
    df_cm = pd.DataFrame(cm, index=class_names, columns=class_names)
    cm_path = os.path.join(OUTPUT_DIR, 'xgboost_10class_cm.csv')
    df_cm.to_csv(cm_path)
    print(f"✅ 已保存 XGBoost 混淆矩阵: {cm_path}")

    # 逐类别指标
    report = classification_report(y_test, y_pred, target_names=class_names, output_dict=True, digits=4)
    rows = []
    for cls in class_names:
        rows.append({
            'Class': cls,
            'Precision': report[cls]['precision'],
            'Recall': report[cls]['recall'],
            'F1-Score': report[cls]['f1-score'],
            'Support': int(report[cls]['support'])
        })
    df_report = pd.DataFrame(rows)
    report_path = os.path.join(OUTPUT_DIR, 'xgboost_10class_metrics.csv')
    df_report.to_csv(report_path, index=False)
    print(f"✅ 已保存 XGBoost 逐类别指标: {report_path}")

    # 打印总体指标
    print(f"\nXGBoost 10分类总体指标:")
    print(f"  Accuracy: {report['accuracy']:.4f}")
    print(f"  Macro Precision: {report['macro avg']['precision']:.4f}")
    print(f"  Macro Recall: {report['macro avg']['recall']:.4f}")
    print(f"  Macro F1: {report['macro avg']['f1-score']:.4f}")

    return cm, df_report

# ================= 3. F1 对比柱状图 =================
def plot_f1_comparison(xgb_metrics_df):
    print("\n" + "="*60)
    print("生成 F1 对比柱状图")
    print("="*60)

    # 提取 XGBoost F1
    xgb_f1 = {}
    for _, row in xgb_metrics_df.iterrows():
        xgb_f1[row['Class']] = row['F1-Score']

    # 按 ResNet 顺序准备数据
    resnet_vals = []
    xgb_vals = []
    labels = []

    for cls in RESNET_CLASSES:
        labels.append(cls)
        resnet_vals.append(RESNET_TEST_F1[cls])
        xgb_cls = RESNET_TO_XGB[cls]
        xgb_vals.append(xgb_f1.get(xgb_cls, 0.0))

    x = np.arange(len(labels))
    width = 0.35

    plt.figure(figsize=(16, 8))
    bars1 = plt.bar(x - width/2, resnet_vals, width, label='1D-ResNet', color='#A9C4EB')
    bars2 = plt.bar(x + width/2, xgb_vals, width, label='XGBoost', color='#F4CCCC')

    plt.ylabel('F1-Score')
    plt.title('Per-Class F1-Score Comparison: XGBoost vs 1D-ResNet')
    plt.xticks(x, labels, rotation=45, ha='right')
    plt.ylim(0, 1.05)
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()

    # 在柱子上标注数值
    for bar in bars1:
        height = bar.get_height()
        plt.annotate(f'{height:.3f}', xy=(bar.get_x() + bar.get_width()/2, height),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=7)
    for bar in bars2:
        height = bar.get_height()
        plt.annotate(f'{height:.3f}', xy=(bar.get_x() + bar.get_width()/2, height),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=7)

    save_path = os.path.join(OUTPUT_DIR, 'f1_comparison_xgb_vs_resnet.svg')
    plt.savefig(save_path, format='svg', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ 已保存 F1 对比图: {save_path}")

# ================= 4. ResNet 测试集（尝试复现） =================
def process_resnet_test():
    print("\n" + "="*60)
    print("尝试复现 ResNet 独立测试集混淆矩阵")
    print("="*60)

    data_dir = os.path.join(BASE_DIR, 'processed_data_chunked')
    if not os.path.exists(data_dir):
        print(f"❌ 未找到 ResNet 原始数据分块: {data_dir}")
        print("   跳过此项。如需生成，请恢复 processed_data_chunked 目录（含 X_chunk_*.npy / y_chunk_*.npy）。")
        return

    # 若数据存在，可在此扩展复现逻辑
    # 当前数据缺失，直接返回
    pass

# ================= 主函数 =================
def main():
    print("="*60)
    print("生成 CNN vs XGBoost 10分类对比结果")
    print("="*60)

    # 1. ResNet 全量数据
    process_resnet_full()

    # 2. XGBoost 训练与评估
    cm_xgb, xgb_metrics = process_xgboost()

    # 3. F1 对比图
    if xgb_metrics is not None:
        plot_f1_comparison(xgb_metrics)

    # 4. ResNet 测试集（尝试）
    process_resnet_test()

    print("\n" + "="*60)
    print("全部完成！输出目录:")
    print(f"  {OUTPUT_DIR}")
    print("="*60)

if __name__ == '__main__':
    main()

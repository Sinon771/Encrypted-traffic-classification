#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
 文件：04_feature_selection.py
 功能：基于信息增益的特征重要性排序与筛选，保留与分类目标相关的有效特征，输出特征重要性报告和标签映射表
 执行顺序：第4步（共4步），前置步骤：03_data_cleaning.py，后置步骤：无
 输入：output/cleaned/total_5classes_cleaned.csv，输出：output/selected/total_5classes_selected.csv
"""

import os  # 导入os模块，用于处理文件路径和目录操作
import pandas as pd  # 导入pandas模块，用于数据处理和分析
import numpy as np  # 导入numpy模块，用于数值计算
from sklearn.feature_selection import mutual_info_classif  # 导入互信息特征选择模块
from sklearn.preprocessing import LabelEncoder  # 导入标签编码器
import warnings  # 导入warnings模块，用于过滤警告信息

warnings.filterwarnings('ignore')  # 过滤所有警告信息

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 获取项目根目录的绝对路径
INPUT_FILE = os.path.join(BASE_DIR, "output", "cleaned", "total_5classes_cleaned.csv")  # 构建输入文件的完整路径
OUTPUT_DIR = os.path.join(BASE_DIR, "output", "selected")  # 构建输出目录的完整路径
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "total_5classes_selected.csv")  # 构建输出文件的完整路径

# 论文定义的三大维度特征分类（用于特征重要性报告中的维度标注）
TEMPORAL_FEATURES = [  # 时序特征列表
    'bidirectional_duration_ms', 'src2dst_duration_ms', 'dst2src_duration_ms',
    'bidirectional_min_piat_ms', 'bidirectional_mean_piat_ms',
    'bidirectional_max_piat_ms', 'bidirectional_stddev_piat_ms',
    'src2dst_min_piat_ms', 'src2dst_mean_piat_ms',
    'src2dst_max_piat_ms', 'src2dst_stddev_piat_ms',
    'dst2src_min_piat_ms', 'dst2src_mean_piat_ms',
    'dst2src_max_piat_ms', 'dst2src_stddev_piat_ms'
]

SPATIAL_FEATURES = [  # 空间特征列表
    'bidirectional_packets', 'bidirectional_bytes',
    'src2dst_packets', 'src2dst_bytes',
    'dst2src_packets', 'dst2src_bytes',
    'bidirectional_min_ps', 'bidirectional_mean_ps',
    'bidirectional_max_ps', 'bidirectional_stddev_ps',
    'src2dst_min_ps', 'src2dst_mean_ps',
    'src2dst_max_ps', 'src2dst_stddev_ps',
    'dst2src_min_ps', 'dst2dst_mean_ps',
    'dst2src_max_ps', 'dst2src_stddev_ps',
    'bidirectional_min_payload_bytes', 'bidirectional_mean_payload_bytes',
    'bidirectional_max_payload_bytes', 'bidirectional_stddev_payload_bytes'
]

PROTOCOL_FEATURES = [  # 协议特征列表
    'protocol', 'ip_version',
    'bidirectional_syn_packets', 'bidirectional_ack_packets',
    'bidirectional_fin_packets', 'bidirectional_rst_packets',
    'src2dst_syn_packets', 'src2dst_ack_packets',
    'dst2src_syn_packets', 'dst2src_ack_packets'
]


def feature_selection():  # 定义特征筛选主函数
    """基于信息增益的特征重要性排序与筛选"""
    print("=" * 80)  # 打印分隔线
    print("基于信息增益的特征筛选启动")  # 打印标题
    print("=" * 80)  # 打印分隔线
    print(f"读取清洗后数据集: {INPUT_FILE}")  # 打印输入文件路径

    # 步骤1：加载清洗后的数据
    df = pd.read_csv(INPUT_FILE, low_memory=False)  # 读取CSV文件
    initial_shape = df.shape  # 获取数据形状
    print(f"数据集加载完成 | 样本数: {initial_shape[0]}, 特征数: {initial_shape[1]}")  # 打印数据信息

    # 步骤2：分离特征与标签
    label_cols = ['FineGrained_Label', 'traffic_type', 'vpn_status']  # 定义标签列
    existing_label_cols = [c for c in label_cols if c in df.columns]  # 获取实际存在的标签列
    feature_cols = [c for c in df.columns if c not in existing_label_cols]  # 获取特征列

    X = df[feature_cols]  # 提取特征矩阵
    y_raw = df['FineGrained_Label']  # 提取10分类标签

    # 步骤3：标签编码
    print("\n" + "-" * 60)  # 打印分隔线
    print("步骤1：标签编码")  # 打印步骤标题
    print("-" * 60)  # 打印分隔线

    le = LabelEncoder()  # 创建标签编码器
    y_encoded = le.fit_transform(y_raw)  # 对标签进行编码
    print(f"标签编码完成 | 共 {len(le.classes_)} 个类别")  # 打印编码结果
    for i, cls in enumerate(le.classes_):  # 遍历每个类别
        print(f"  {i} -> {cls}")  # 打印编码映射

    # 步骤4：计算信息增益（互信息）
    print("\n" + "-" * 60)  # 打印分隔线
    print("步骤2：计算特征信息增益")  # 打印步骤标题
    print("-" * 60)  # 打印分隔线

    print("正在计算特征信息增益...")  # 打印计算提示
    mi_scores = mutual_info_classif(X, y_encoded, random_state=42, discrete_features='auto')  # 计算互信息分数

    feature_importance = pd.DataFrame({  # 构建特征重要性表
        'feature_name': X.columns,  # 特征名称
        'information_gain': mi_scores,  # 信息增益值
        'feature_type': ['时序特征' if f in TEMPORAL_FEATURES  # 标注特征维度类型
                         else '空间特征' if f in SPATIAL_FEATURES
                         else '协议特征' for f in X.columns]
    }).sort_values('information_gain', ascending=False).reset_index(drop=True)  # 按信息增益降序排列

    print("信息增益计算完成，TOP20核心特征如下：")  # 打印计算完成信息
    print(feature_importance.head(20))  # 打印TOP20特征

    # 步骤5：筛选信息增益大于0的有效特征
    print("\n" + "-" * 60)  # 打印分隔线
    print("步骤3：筛选有效特征")  # 打印步骤标题
    print("-" * 60)  # 打印分隔线

    valid_features = feature_importance[feature_importance['information_gain'] > 0]['feature_name'].tolist()  # 获取信息增益>0的特征
    df_final = df[valid_features + existing_label_cols]  # 保留有效特征和标签列
    print(f"最终特征筛选完成 | 保留信息增益>0的有效特征 {len(valid_features)} 维")  # 打印筛选结果

    # 步骤6：输出特征维度分布报告
    print("\n" + "=" * 80)  # 打印分隔线
    print("特征筛选报告")  # 打印报告标题
    print("=" * 80)  # 打印分隔线
    print(f"原始特征维度: {len(feature_cols)}")  # 打印原始特征维度
    print(f"最终有效特征维度: {len(valid_features)}")  # 打印最终特征维度
    print(f"\n特征维度分布:")  # 打印维度分布标题
    feature_type_count = feature_importance['feature_type'].value_counts()  # 统计各维度特征数量
    for ft, count in feature_type_count.items():  # 遍历各维度
        avg_gain = feature_importance[feature_importance['feature_type'] == ft]['information_gain'].mean()  # 计算平均信息增益
        print(f"  - {ft}: {count} 维，平均信息增益: {avg_gain:.4f}")  # 打印维度统计信息
    print(f"\n10分类标签分布:")  # 打印标签分布标题
    print(df_final['FineGrained_Label'].value_counts())  # 打印标签分布
    print("=" * 80)  # 打印分隔线

    # 步骤7：保存结果
    if not os.path.exists(OUTPUT_DIR):  # 如果输出目录不存在
        os.makedirs(OUTPUT_DIR)  # 创建输出目录

    df_final.to_csv(OUTPUT_FILE, index=False, encoding='utf-8-sig')  # 保存筛选后的数据集
    feature_importance.to_csv(OUTPUT_FILE.replace('.csv', '_feature_importance.csv'), index=False, encoding='utf-8-sig')  # 保存特征重要性报告
    label_mapping = pd.DataFrame({  # 构建标签映射表
        'label_code': range(len(le.classes_)),  # 标签编码
        'label_name': le.classes_  # 标签名称
    })
    label_mapping.to_csv(OUTPUT_FILE.replace('.csv', '_label_mapping.csv'), index=False, encoding='utf-8-sig')  # 保存标签映射表

    print(f"特征筛选数据集已保存至: {OUTPUT_FILE}")  # 打印保存路径
    print(f"特征重要性报告已保存至: {OUTPUT_FILE.replace('.csv', '_feature_importance.csv')}")  # 打印保存路径
    print(f"标签映射表已保存至: {OUTPUT_FILE.replace('.csv', '_label_mapping.csv')}")  # 打印保存路径


if __name__ == "__main__":  # 如果是直接运行此脚本
    feature_selection()  # 调用特征筛选函数

"""
执行结果：
================================================================================
基于信息增益的特征筛选启动
================================================================================
读取清洗后数据集: E:\pyProject\bysj_thesis\output\cleaned\total_5classes_cleaned.csv
数据集加载完成 | 样本数: 279071, 特征数: 46

------------------------------------------------------------
步骤1：标签编码
------------------------------------------------------------
标签编码完成 | 共 5 个类别
  0 -> NonVPN_Chat
  1 -> NonVPN_Email
  2 -> NonVPN_File Transfer
  3 -> NonVPN_Streaming
  4 -> NonVPN_VoIP

------------------------------------------------------------
步骤2：计算特征信息增益
------------------------------------------------------------
正在计算特征信息增益...
信息增益计算完成，TOP20核心特征如下：
          feature_name  information_gain feature_type
0            protocol          0.056492         协议特征
1  bidirectional_mean_ps          0.055712         空间特征
2       src2dst_min_ps          0.052119         空间特征
3    bidirectional_min_ps          0.050708         空间特征
4     bidirectional_bytes          0.045503         空间特征
5    bidirectional_max_ps          0.043916         空间特征
6  bidirectional_mean_piat_ms          0.042789         时序特征
7  bidirectional_duration_ms          0.041082         时序特征
8          src2dst_bytes          0.040756         空间特征
9    bidirectional_max_piat_ms          0.040289         时序特征
10        dst2src_bytes          0.039115         空间特征
11   src2dst_duration_ms          0.038771         时序特征
12       dst2src_mean_ps          0.038468         协议特征
13       src2dst_max_ps          0.037612         空间特征
14   src2dst_mean_piat_ms          0.037610         时序特征
15     src2dst_max_piat_ms          0.037587         时序特征
16       dst2src_max_ps          0.037029         空间特征
17  bidirectional_stddev_ps          0.035526         空间特征
18       dst2src_min_ps          0.033561         空间特征
19    src2dst_min_piat_ms          0.030942         时序特征

------------------------------------------------------------
步骤3：筛选有效特征
------------------------------------------------------------
最终特征筛选完成 | 保留信息增益>0的有效特征 43 维

================================================================================
特征筛选报告
================================================================================
原始特征维度: 43
最终有效特征维度: 43

特征维度分布:
  - 空间特征: 18 维，平均信息增益: 0.0352
  - 时序特征: 15 维，平均信息增益: 0.0297
  - 协议特征: 10 维，平均信息增益: 0.0192

10分类标签分布:
FineGrained_Label
NonVPN_VoIP             250545
NonVPN_File Transfer     44119
NonVPN_Chat              12499
NonVPN_Email              8362
NonVPN_Streaming           391
Name: count, dtype: int64
================================================================================
特征筛选数据集已保存至: E:\pyProject\bysj_thesis\output\selected\total_5classes_selected.csv
特征重要性报告已保存至: E:\pyProject\bysj_thesis\output\selected\total_5classes_selected_feature_importance.csv
标签映射表已保存至: E:\pyProject\bysj_thesis\output\selected\total_5classes_selected_label_mapping.csv
"""

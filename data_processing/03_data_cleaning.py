#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
 文件：03_data_cleaning.py
 功能：基于论文三大维度特征白名单进行数据清洗，构建10分类细粒度标签，过滤无效流，处理异常值与缺失值
 执行顺序：第3步（共4步），前置步骤：02_generate_labels.py，后置步骤：04_feature_selection.py
 输入：output/labeled/total_5classes.csv，输出：output/cleaned/total_5classes_cleaned.csv
"""

import os  # 导入os模块，用于处理文件路径和目录操作
import pandas as pd  # 导入pandas模块，用于数据处理和分析
import numpy as np  # 导入numpy模块，用于数值计算
import warnings  # 导入warnings模块，用于过滤警告信息

warnings.filterwarnings('ignore')  # 过滤所有警告信息

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 获取项目根目录的绝对路径
INPUT_FILE = os.path.join(BASE_DIR, "output", "labeled", "total_5classes.csv")  # 构建输入文件的完整路径
OUTPUT_DIR = os.path.join(BASE_DIR, "output", "cleaned")  # 构建输出目录的完整路径
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "total_5classes_cleaned.csv")  # 构建输出文件的完整路径

# 论文定义的三大维度特征白名单
# 严格对齐论文3.2.1节：时序特征、空间特征、协议特征三大维度

TEMPORAL_FEATURES = [  # 时序特征（论文时间维度）：相对时序统计，无绝对时间戳
    'bidirectional_duration_ms', 'src2dst_duration_ms', 'dst2src_duration_ms',  # 流时长特征
    'bidirectional_min_piat_ms', 'bidirectional_mean_piat_ms',  # 双向包到达间隔统计
    'bidirectional_max_piat_ms', 'bidirectional_stddev_piat_ms',
    'src2dst_min_piat_ms', 'src2dst_mean_piat_ms',  # 正向包到达间隔统计
    'src2dst_max_piat_ms', 'src2dst_stddev_piat_ms',
    'dst2src_min_piat_ms', 'dst2src_mean_piat_ms',  # 反向包到达间隔统计
    'dst2src_max_piat_ms', 'dst2src_stddev_piat_ms'
]

SPATIAL_FEATURES = [  # 空间特征（论文包大小维度）：数据包字节/载荷大小统计特征
    'bidirectional_packets', 'bidirectional_bytes',  # 双向包数/字节数总量
    'src2dst_packets', 'src2dst_bytes',  # 正向包数/字节数
    'dst2src_packets', 'dst2src_bytes',  # 反向包数/字节数
    'bidirectional_min_ps', 'bidirectional_mean_ps',  # 双向包长统计
    'bidirectional_max_ps', 'bidirectional_stddev_ps',
    'src2dst_min_ps', 'src2dst_mean_ps',  # 正向包长统计
    'src2dst_max_ps', 'src2dst_stddev_ps',
    'dst2src_min_ps', 'dst2src_mean_ps',  # 反向包长统计
    'dst2src_max_ps', 'dst2src_stddev_ps',
    'bidirectional_min_payload_bytes', 'bidirectional_mean_payload_bytes',  # 双向有效载荷统计
    'bidirectional_max_payload_bytes', 'bidirectional_stddev_payload_bytes'
]

PROTOCOL_FEATURES = [  # 协议特征（论文协议维度）：网络/传输层协议、TCP标志位等
    'protocol', 'ip_version',  # 基础协议类型
    'bidirectional_syn_packets', 'bidirectional_ack_packets',  # 双向TCP标志位统计
    'bidirectional_fin_packets', 'bidirectional_rst_packets',
    'src2dst_syn_packets', 'src2dst_ack_packets',  # 正向TCP标志位统计
    'dst2src_syn_packets', 'dst2src_ack_packets'  # 反向TCP标志位统计
]

LEAKAGE_METADATA = [  # 必须剔除的泄露特征黑名单（采集元数据，会导致数据泄露）
    'bidirectional_first_seen_ms', 'bidirectional_last_seen_ms',  # 绝对采集时间戳
    'src2dst_first_seen_ms', 'src2dst_last_seen_ms',
    'dst2src_first_seen_ms', 'dst2src_last_seen_ms',
    'id', 'expiration_id', 'src_ip', 'dst_ip', 'src_mac', 'dst_mac',  # 身份标识类元数据
    'src_oui', 'dst_oui', 'src_port', 'dst_port', 'vlan_id', 'tunnel_id', 'flow_id',
    'Label', 'Label_Category', 'FineGrained_Label',  # 冗余标签列
    'application_name', 'application_category_name', 'application_is_guessed',  # DPI解析类特征
    'application_confidence', 'requested_server_name', 'client_fingerprint',
    'server_fingerprint', 'user_agent', 'content_type'
]

ALL_VALID_FEATURES = TEMPORAL_FEATURES + SPATIAL_FEATURES + PROTOCOL_FEATURES  # 合并有效特征白名单


def clean_data():  # 定义数据清洗主函数
    """基于论文三大维度特征白名单进行数据清洗"""
    print("=" * 80)  # 打印分隔线
    print("基于《基于视觉的加密网络流量分类方法研究》的数据清洗启动")  # 打印标题
    print("=" * 80)  # 打印分隔线
    print(f"读取原始数据集: {INPUT_FILE}")  # 打印输入文件路径

    # 步骤1：数据集加载与初始校验
    df = pd.read_csv(INPUT_FILE, low_memory=False)  # 读取CSV文件
    initial_shape = df.shape  # 获取原始数据的形状
    print(f"原始数据集加载完成 | 样本数: {initial_shape[0]}, 总特征数: {initial_shape[1]}")  # 打印初始数据信息

    # 步骤2：基于论文三大维度特征白名单筛选特征
    print("\n" + "-" * 60)  # 打印分隔线
    print("步骤1：加载论文定义的三大维度有效特征白名单")  # 打印步骤标题
    print("-" * 60)  # 打印分隔线

    existing_valid_features = [f for f in ALL_VALID_FEATURES if f in df.columns]  # 仅保留数据集中实际存在的特征
    existing_leakage = [f for f in LEAKAGE_METADATA if f in df.columns]  # 获取实际存在的泄露特征

    label_cols = ['traffic_type', 'vpn_status']  # 定义标签列
    existing_label_cols = [c for c in label_cols if c in df.columns]  # 获取实际存在的标签列
    final_cols = existing_valid_features + existing_label_cols  # 最终保留的特征列

    df_clean = df[final_cols].copy()  # 仅保留有效特征和标签列
    print(f"特征筛选完成")  # 打印筛选完成信息
    print(f"   时序特征保留: {len([f for f in TEMPORAL_FEATURES if f in df.columns])} 维")  # 打印时序特征维度
    print(f"   空间特征保留: {len([f for f in SPATIAL_FEATURES if f in df.columns])} 维")  # 打印空间特征维度
    print(f"   协议特征保留: {len([f for f in PROTOCOL_FEATURES if f in df.columns])} 维")  # 打印协议特征维度
    print(f"   泄露元数据剔除: {len(existing_leakage)} 列")  # 打印泄露特征剔除数量
    print(f"   最终有效特征维度: {len(existing_valid_features)}")  # 打印最终特征维度

    # 步骤3：构建10分类细粒度标签
    print("\n" + "-" * 60)  # 打印分隔线
    print("步骤2：构建论文对齐的10分类细粒度标签")  # 打印步骤标题
    print("-" * 60)  # 打印分隔线

    if len(existing_label_cols) == 2:  # 如果两个标签列都存在
        df_clean['FineGrained_Label'] = df_clean['vpn_status'].replace('nonVPN', 'NonVPN') + '_' + df_clean['traffic_type']  # 构建10分类标签
        print("10分类标签构建完成，标签分布如下：")  # 打印标签构建完成信息
        label_dist = df_clean['FineGrained_Label'].value_counts()  # 计算标签分布
        print(label_dist)  # 打印标签分布
    else:  # 如果标签列缺失
        raise ValueError("数据集缺失 traffic_type 或 vpn_status 标签列，无法构建细粒度分类标签")  # 抛出异常

    # 步骤4：无效流与噪声数据过滤
    print("\n" + "-" * 60)  # 打印分隔线
    print("步骤3：无效流与噪声数据过滤")  # 打印步骤标题
    print("-" * 60)  # 打印分隔线

    valid_filter = (df_clean['bidirectional_duration_ms'] > 0) & (df_clean['bidirectional_packets'] > 0)  # 过滤时长为0或包数为0的无效流
    valid_filter = valid_filter & (df_clean['bidirectional_packets'] >= 2)  # 过滤单包流
    invalid_count = df_clean.shape[0] - valid_filter.sum()  # 计算无效流数量
    df_clean = df_clean[valid_filter].reset_index(drop=True)  # 执行过滤并重置索引
    print(f"无效流过滤完成 | 剔除 {invalid_count} 条无效流，剩余有效样本: {df_clean.shape[0]}")  # 打印过滤结果

    # 步骤5：异常值与缺失值处理
    print("\n" + "-" * 60)  # 打印分隔线
    print("步骤4：异常值与缺失值处理")  # 打印步骤标题
    print("-" * 60)  # 打印分隔线

    df_clean.replace([np.inf, -np.inf], np.nan, inplace=True)  # 将无穷大值替换为NaN
    nan_total = df_clean.isnull().sum().sum()  # 统计缺失值总数
    nan_cols = df_clean.columns[df_clean.isnull().any()].tolist()  # 获取含缺失值的列
    if nan_total > 0:  # 如果存在缺失值
        numeric_cols = df_clean[existing_valid_features].select_dtypes(include=[np.number]).columns  # 获取数值型特征列
        df_clean[numeric_cols] = df_clean[numeric_cols].fillna(df_clean[numeric_cols].median())  # 用中位数填充缺失值
        print(f"缺失值处理完成 | 修正 {nan_total} 个缺失值，涉及 {len(nan_cols)} 列特征")  # 打印处理结果
    else:  # 如果无缺失值
        print(f"数据集无缺失值，无需填充")  # 打印无需填充信息

    constant_cols = [col for col in existing_valid_features if df_clean[col].nunique() <= 1]  # 查找常量特征
    if len(constant_cols) > 0:  # 如果存在常量特征
        df_clean.drop(columns=constant_cols, inplace=True)  # 删除常量特征列
        existing_valid_features = [f for f in existing_valid_features if f not in constant_cols]  # 更新有效特征列表
        print(f"常量特征剔除 | 删除 {len(constant_cols)} 个无区分度常量特征")  # 打印剔除结果
    else:  # 如果无常量特征
        print(f"无常量特征，无需剔除")  # 打印无需剔除信息

    # 步骤6：保存清洗后的数据
    if not os.path.exists(OUTPUT_DIR):  # 如果输出目录不存在
        os.makedirs(OUTPUT_DIR)  # 创建输出目录
    df_clean.to_csv(OUTPUT_FILE, index=False, encoding='utf-8-sig')  # 保存清洗后的数据

    print("\n" + "=" * 80)  # 打印分隔线
    print("数据清洗报告")  # 打印报告标题
    print("=" * 80)  # 打印分隔线
    print(f"原始数据规模: {initial_shape[0]} 条样本，{initial_shape[1]} 维特征")  # 打印原始数据规模
    print(f"清洗后数据规模: {df_clean.shape[0]} 条样本，{df_clean.shape[1]} 列")  # 打印清洗后数据规模
    print(f"有效样本保留率: {(df_clean.shape[0] / initial_shape[0]) * 100:.2f}%")  # 打印样本保留率
    print(f"清洗后数据已保存至: {OUTPUT_FILE}")  # 打印保存路径
    print("=" * 80)  # 打印分隔线


if __name__ == "__main__":  # 如果是直接运行此脚本
    clean_data()  # 调用数据清洗函数

"""
执行结果：
E:\pyProject\bysj_thesis\data_processing\03_data_cleaning.py:174: SyntaxWarning: invalid escape sequence '\p'
  读取原始数据集: E:\pyProject\bysj_thesis\output\labeled\total_5classes.csv
================================================================================
基于《基于视觉的加密网络流量分类方法研究》的数据清洗启动
================================================================================
读取原始数据集: E:\pyProject\bysj_thesis\output\labeled\total_5classes.csv
原始数据集加载完成 | 样本数: 380685, 总特征数: 90

------------------------------------------------------------
步骤1：加载论文定义的三大维度有效特征白名单
------------------------------------------------------------
特征筛选完成
   时序特征保留: 15 维
   空间特征保留: 18 维
   协议特征保留: 10 维
   泄露元数据剔除: 27 列
   最终有效特征维度: 43

------------------------------------------------------------
步骤2：构建论文对齐的10分类细粒度标签
------------------------------------------------------------
10分类标签构建完成，标签分布如下：
FineGrained_Label
NonVPN_VoIP             253665
NonVPN_File Transfer     84628
VPN_VoIP                 12973
NonVPN_Chat              12499
NonVPN_Email              8362
VPN_Chat                  4124
NonVPN_Streaming          2170
VPN_File Transfer         1228
VPN_Streaming              728
VPN_Email                  308
Name: count, dtype: int64

------------------------------------------------------------
步骤3：无效流与噪声数据过滤
------------------------------------------------------------
无效流过滤完成 | 剔除 43596 条无效流，剩余有效样本: 337089

------------------------------------------------------------
步骤4：异常值与缺失值处理
------------------------------------------------------------
数据集无缺失值，无需填充
无常量特征，无需剔除

================================================================================
数据清洗报告
================================================================================
原始数据规模: 380685 条样本，90 维特征
清洗后数据规模: 337089 条样本，46 列
有效样本保留率: 88.55%
清洗后数据已保存至: E:\pyProject\bysj_thesis\output\cleaned\total_5classes_cleaned.csv
================================================================================
"""

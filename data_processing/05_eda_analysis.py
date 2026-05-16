#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
 文件：05_eda_analysis.py
 功能：对清洗后的流量数据进行探索性数据分析，包括标签分布分析和特征相关性分析
 执行顺序：第5步（共5步），前置步骤：03_data_cleaning.py，后置步骤：无
 输入：output/cleaned/total_5classes_cleaned.csv，输出：output/eda_analysis/（各类分析图表）
"""

import os  # 导入os模块，用于处理文件路径和目录操作
import pandas as pd  # 导入pandas模块，用于数据处理和分析
import numpy as np  # 导入numpy模块，用于数值计算
import matplotlib.pyplot as plt  # 导入matplotlib模块，用于绘图
import seaborn as sns  # 导入seaborn模块，用于高级可视化
from matplotlib import rcParams  # 导入matplotlib配置模块
import warnings  # 导入warnings模块，用于过滤警告信息

warnings.filterwarnings('ignore')  # 过滤所有警告信息

# 设置matplotlib参数为科学出版物风格
rcParams['font.family'] = 'Arial'  # 设置字体族为Arial（符合科学出版标准）
rcParams['figure.dpi'] = 300  # 设置图形DPI
rcParams['savefig.dpi'] = 300  # 设置保存图形的DPI
rcParams['font.size'] = 10  # 设置字体大小
rcParams['axes.titlesize'] = 14  # 设置标题字体大小
rcParams['axes.labelsize'] = 12  # 设置坐标轴标签字体大小
rcParams['xtick.labelsize'] = 10  # 设置x轴刻度字体大小
rcParams['ytick.labelsize'] = 10  # 设置y轴刻度字体大小
rcParams['legend.fontsize'] = 9  # 设置图例字体大小
rcParams['lines.linewidth'] = 2  # 设置线宽
rcParams['axes.linewidth'] = 1  # 设置坐标轴宽度
rcParams['xtick.major.width'] = 1  # 设置x轴主刻度宽度
rcParams['ytick.major.width'] = 1  # 设置y轴主刻度宽度
rcParams['xtick.minor.width'] = 0.5  # 设置x轴次刻度宽度
rcParams['ytick.minor.width'] = 0.5  # 设置y轴次刻度宽度

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 获取项目根目录的绝对路径
INPUT_FILE = os.path.join(BASE_DIR, "output", "cleaned", "total_5classes_cleaned.csv")  # 构建输入文件的完整路径
OUTPUT_DIR = os.path.join(BASE_DIR, "output", "eda_analysis")  # 构建输出目录的完整路径

# 如果输出目录不存在则创建
if not os.path.exists(OUTPUT_DIR):  # 检查输出目录是否存在
    os.makedirs(OUTPUT_DIR)  # 创建输出目录

# 特征名称映射字典，用于简化显示
FEATURE_NAME_MAP = {  # 定义特征名称映射字典
    'bidirectional_duration_ms': 'Bi_Dur',  # 双向流持续时间
    'src2dst_duration_ms': 'S2D_Dur',  # 源到目的方向持续时间
    'dst2src_duration_ms': 'D2S_Dur',  # 目的到源方向持续时间
    'bidirectional_min_piat_ms': 'Bi_MinPIAT',  # 双向最小包到达间隔
    'bidirectional_mean_piat_ms': 'Bi_MeanPIAT',  # 双向平均包到达间隔
    'bidirectional_max_piat_ms': 'Bi_MaxPIAT',  # 双向最大包到达间隔
    'bidirectional_stddev_piat_ms': 'Bi_StdPIAT',  # 双向包到达间隔标准差
    'src2dst_min_piat_ms': 'S2D_MinPIAT',  # 源到目的方向最小包到达间隔
    'src2dst_mean_piat_ms': 'S2D_MeanPIAT',  # 源到目的方向平均包到达间隔
    'src2dst_max_piat_ms': 'S2D_MaxPIAT',  # 源到目的方向最大包到达间隔
    'src2dst_stddev_piat_ms': 'S2D_StdPIAT',  # 源到目的方向包到达间隔标准差
    'dst2src_min_piat_ms': 'D2S_MinPIAT',  # 目的到源方向最小包到达间隔
    'dst2src_mean_piat_ms': 'D2S_MeanPIAT',  # 目的到源方向平均包到达间隔
    'dst2src_max_piat_ms': 'D2S_MaxPIAT',  # 目的到源方向最大包到达间隔
    'dst2src_stddev_piat_ms': 'D2S_StdPIAT',  # 目的到源方向包到达间隔标准差
    'bidirectional_packets': 'Bi_Pkts',  # 双向包数
    'bidirectional_bytes': 'Bi_Bytes',  # 双向字节数
    'src2dst_packets': 'S2D_Pkts',  # 源到目的方向包数
    'src2dst_bytes': 'S2D_Bytes',  # 源到目的方向字节数
    'dst2src_packets': 'D2S_Pkts',  # 目的到源方向包数
    'dst2src_bytes': 'D2S_Bytes',  # 目的到源方向字节数
    'bidirectional_min_ps': 'Bi_MinPS',  # 双向最小包长
    'bidirectional_mean_ps': 'Bi_MeanPS',  # 双向平均包长
    'bidirectional_max_ps': 'Bi_MaxPS',  # 双向最大包长
    'bidirectional_stddev_ps': 'Bi_StdPS',  # 双向包长标准差
    'src2dst_min_ps': 'S2D_MinPS',  # 源到目的方向最小包长
    'src2dst_mean_ps': 'S2D_MeanPS',  # 源到目的方向平均包长
    'src2dst_max_ps': 'S2D_MaxPS',  # 源到目的方向最大包长
    'src2dst_stddev_ps': 'S2D_StdPS',  # 源到目的方向包长标准差
    'dst2src_min_ps': 'D2S_MinPS',  # 目的到源方向最小包长
    'dst2src_mean_ps': 'D2S_MeanPS',  # 目的到源方向平均包长
    'dst2src_max_ps': 'D2S_MaxPS',  # 目的到源方向最大包长
    'dst2src_stddev_ps': 'D2S_StdPS',  # 目的到源方向包长标准差
    'protocol': 'Protocol',  # 协议类型
    'ip_version': 'IP_Ver',  # IP版本
    'bidirectional_syn_packets': 'Bi_SYN',  # 双向SYN包数
    'bidirectional_ack_packets': 'Bi_ACK',  # 双向ACK包数
    'bidirectional_fin_packets': 'Bi_FIN',  # 双向FIN包数
    'bidirectional_rst_packets': 'Bi_RST',  # 双向RST包数
    'src2dst_syn_packets': 'S2D_SYN',  # 源到目的方向SYN包数
    'src2dst_ack_packets': 'S2D_ACK',  # 源到目的方向ACK包数
    'dst2src_syn_packets': 'D2S_SYN',  # 目的到源方向SYN包数
    'dst2src_ack_packets': 'D2S_ACK'  # 目的到源方向ACK包数
}


def analyze_label_distribution(df):  # 定义标签分布分析函数
    """分析二分类和多分类标签的分布情况"""
    print("=" * 80)  # 打印分隔线
    print("标签分布分析")  # 打印标题
    print("=" * 80)  # 打印分隔线

    # 二分类分析（VPN vs NonVPN）
    print("\n1. 二分类分析（VPN vs NonVPN）")  # 打印节标题
    vpn_dist = df['vpn_status'].value_counts()  # 计算VPN状态分布
    print(f"总样本数：{len(df)}")  # 打印总样本数
    print(f"NonVPN：{vpn_dist['nonVPN']} ({vpn_dist['nonVPN']/len(df)*100:.2f}%)")  # 打印NonVPN数量和占比
    print(f"VPN：{vpn_dist['VPN']} ({vpn_dist['VPN']/len(df)*100:.2f}%)")  # 打印VPN数量和占比
    print(f"不平衡比（IR）：{vpn_dist['nonVPN']/vpn_dist['VPN']:.2f}")  # 计算并打印不平衡比

    # 创建二分类饼图（科研风格）
    fig, ax = plt.subplots(figsize=(8, 6))  # 创建图形和坐标轴
    colors = ['#3498db', '#e74c3c']  # 科学配色
    explode = (0.02, 0.02)  # 设置扇区分离程度
    wedges, texts, autotexts = ax.pie(vpn_dist.values,  # 创建饼图
                                       explode=explode,  # 添加扇区分离效果
                                       labels=['NonVPN', 'VPN'],  # 设置标签
                                       autopct='%1.1f%%',  # 设置百分比格式
                                       colors=colors,  # 设置颜色
                                       startangle=90,  # 设置起始角度
                                       textprops={'fontsize': 12},  # 设置文本字体大小
                                       wedgeprops={'linewidth': 1, 'edgecolor': 'white'})  # 设置边框
    for autotext in autotexts:  # 遍历百分比文本
        autotext.set_fontweight('bold')  # 设置加粗
    ax.set_title('VPN vs NonVPN Sample Distribution (Pie Chart)', fontsize=14, fontweight='bold', pad=15)  # 设置标题（英文）
    ax.legend(wedges, ['NonVPN', 'VPN'], loc='upper right', bbox_to_anchor=(1.15, 1.0), frameon=False)  # 添加图例（无边框）
    plt.tight_layout()  # 调整布局
    plt.savefig(os.path.join(OUTPUT_DIR, '01_binary_classification_distribution_pie.svg'),  # 保存图形
                format='svg', bbox_inches='tight')
    plt.close()  # 关闭图形

    # 创建二分类条形图（科研风格）
    fig, ax = plt.subplots(figsize=(8, 6))  # 创建图形和坐标轴
    colors = ['#3498db', '#e74c3c']  # 科学配色
    bars = ax.bar(['NonVPN', 'VPN'], vpn_dist.values, color=colors, width=0.6, edgecolor='white', linewidth=0.5)  # 创建条形图
    ax.set_xlabel('VPN Status', fontsize=12, fontweight='bold')  # 设置x轴标签（英文）
    ax.set_ylabel('Sample Count', fontsize=12, fontweight='bold')  # 设置y轴标签（英文）
    ax.set_title('VPN vs NonVPN Sample Distribution (Bar Chart)', fontsize=14, fontweight='bold', pad=15)  # 设置标题（英文）
    ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=0.8)  # 添加虚线网格
    ax.set_axisbelow(True)  # 将网格线置于数据之后
    ax.spines['top'].set_visible(False)  # 移除顶部边框
    ax.spines['right'].set_visible(False)  # 移除右侧边框
    ax.spines['left'].set_linewidth(1)  # 设置左边框宽度
    ax.spines['bottom'].set_linewidth(1)  # 设置底边框宽度
    # 在条形图上添加数值标签
    for bar in bars:  # 遍历条形
        height = bar.get_height()  # 获取条形高度
        ax.text(bar.get_x() + bar.get_width()/2., height,  # 添加文本标签
                f'{int(height):,}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    ax.ticklabel_format(axis='y', style='scientific', scilimits=(0, 0))  # 设置Y轴科学计数法
    plt.tight_layout()  # 调整布局
    plt.savefig(os.path.join(OUTPUT_DIR, '01_binary_classification_distribution_bar.svg'),  # 保存图形
                format='svg', bbox_inches='tight')
    plt.close()  # 关闭图形

    # 多分类分析（10个细粒度类别）
    print("\n2. 多分类分析（10个细粒度类别）")  # 打印节标题
    label_dist = df['FineGrained_Label'].value_counts()  # 计算标签分布
    print("类别分布：")  # 打印表头
    for label, count in label_dist.items():  # 遍历标签
        print(f"  {label}：{count} ({count/len(df)*100:.2f}%)")  # 打印标签数量和占比

    # 计算多分类不平衡的基尼系数
    n = len(label_dist)  # 获取类别数
    gini = 1 - sum((count/len(df))**2 for count in label_dist.values)  # 计算基尼系数
    print(f"\n基尼系数：{gini:.4f}")  # 打印基尼系数

    # 创建10分类饼图（科研风格，优化标签显示）
    fig, ax = plt.subplots(figsize=(12, 10))  # 创建更大的图形和坐标轴
    # 使用科学配色方案
    colors = plt.cm.Set3(np.linspace(0, 1, len(label_dist)))  # 使用柔和配色
    explode = [0.02] * len(label_dist)  # 每个扇区略微分离
    # 只在饼图上显示百分比，不显示标签
    wedges, texts, autotexts = ax.pie(label_dist.values,  # 创建饼图
                                       explode=explode,  # 添加扇区分离效果
                                       labels=None,  # 不显示标签
                                       autopct='%1.1f%%',  # 只显示百分比
                                       colors=colors,  # 设置颜色
                                       startangle=90,  # 设置起始角度
                                       textprops={'fontsize': 9, 'fontweight': 'bold'},  # 设置文本字体大小和加粗
                                       pctdistance=0.8,  # 百分比文本位置
                                       wedgeprops={'linewidth': 0.5, 'edgecolor': 'white'})  # 设置边框
    ax.set_title('10-Class Fine-grained Traffic Sample Distribution (Pie Chart)', fontsize=14, fontweight='bold', pad=15)  # 设置标题（英文）
    # 添加外部图例，包含标签和百分比
    legend_labels = [f'{label}: {count:,} ({count/len(df)*100:.1f}%)' for label, count in zip(label_dist.index, label_dist.values)]
    ax.legend(wedges, legend_labels, loc='center left', bbox_to_anchor=(1.0, 0.5), fontsize=9, frameon=False, title='Traffic Classes')
    plt.tight_layout()  # 调整布局
    plt.savefig(os.path.join(OUTPUT_DIR, '02_multi_class_distribution_pie.svg'),  # 保存图形
                format='svg', bbox_inches='tight')
    plt.close()  # 关闭图形

    # 创建10分类条形图（科研风格）
    fig, ax = plt.subplots(figsize=(12, 6))  # 创建图形和坐标轴
    # 使用渐变蓝色配色方案
    n_bars = len(label_dist)  # 获取柱状图数量
    cmap = plt.cm.Blues(np.linspace(0.3, 0.9, n_bars))  # 使用蓝色渐变色
    bars = ax.bar(range(n_bars), label_dist.values, color=cmap, width=0.7, edgecolor='white', linewidth=0.5)  # 创建条形图
    ax.set_xlabel('Traffic Class', fontsize=12, fontweight='bold')  # 设置x轴标签（英文）
    ax.set_ylabel('Sample Count', fontsize=12, fontweight='bold')  # 设置y轴标签（英文）
    ax.set_title('10-Class Fine-grained Traffic Sample Distribution (Bar Chart)', fontsize=14, fontweight='bold', pad=15)  # 设置标题（英文）
    ax.set_xticks(range(n_bars))  # 设置x轴刻度
    ax.set_xticklabels(label_dist.index, rotation=45, ha='right', fontsize=10)  # 设置x轴刻度标签
    # 设置科研风格网格
    ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=0.8)  # 添加虚线网格
    ax.set_axisbelow(True)  # 将网格线置于数据之后
    ax.spines['top'].set_visible(False)  # 移除顶部边框
    ax.spines['right'].set_visible(False)  # 移除右侧边框
    ax.spines['left'].set_linewidth(1)  # 设置左边框宽度
    ax.spines['bottom'].set_linewidth(1)  # 设置底边框宽度

    # 在条形图上添加数值标签
    for bar in bars:  # 遍历条形
        height = bar.get_height()  # 获取条形高度
        ax.text(bar.get_x() + bar.get_width()/2., height,  # 添加文本标签
                f'{int(height):,}', ha='center', va='bottom', fontsize=8, fontweight='bold')

    # 添加Y轴科学计数法表示
    ax.ticklabel_format(axis='y', style='scientific', scilimits=(0, 0))  # 设置Y轴科学计数法
    plt.tight_layout()  # 调整布局
    plt.savefig(os.path.join(OUTPUT_DIR, '02_multi_class_distribution_bar.svg'),  # 保存图形
                format='svg', bbox_inches='tight')
    plt.close()  # 关闭图形

    # 创建交叉表热力图（VPN/NonVPN vs 流量类型）
    print("\n3. 交叉分析（VPN/NonVPN vs 流量类型）")  # 打印节标题
    df['traffic_type_clean'] = df['FineGrained_Label'].str.replace('NonVPN_', '').str.replace('VPN_', '')  # 提取流量类型
    df['vpn_status_clean'] = df['FineGrained_Label'].str.split('_').str[0]  # 提取VPN状态
    crosstab = pd.crosstab(df['vpn_status_clean'], df['traffic_type_clean'])  # 创建交叉表
    print("交叉表：")  # 打印表头
    print(crosstab)  # 打印交叉表

    # 创建热力图
    fig, ax = plt.subplots(figsize=(10, 6))  # 创建图形和坐标轴
    sns.heatmap(crosstab, annot=True, fmt='d', cmap='YlOrRd', ax=ax,  # 创建热力图
                cbar_kws={'label': 'Sample Count'})
    ax.set_title('VPN/NonVPN vs Traffic Type Cross-tabulation', fontsize=14, fontweight='bold')  # 设置标题（英文）
    ax.set_xlabel('Traffic Type', fontsize=12)  # 设置x轴标签（英文）
    ax.set_ylabel('VPN Status', fontsize=12)  # 设置y轴标签（英文）
    plt.tight_layout()  # 调整布局
    plt.savefig(os.path.join(OUTPUT_DIR, '03_cross_tabulation_heatmap.svg'),  # 保存图形
                format='svg', bbox_inches='tight')
    plt.close()  # 关闭图形

    print("\n[完成] 标签分布分析完成")  # 打印完成信息


def analyze_feature_correlation(df):  # 定义特征相关性分析函数
    """分析全部43个特征之间的相关性"""
    print("\n" + "=" * 80)  # 打印分隔线
    print("特征相关性分析")  # 打印标题
    print("=" * 80)  # 打印分隔线

    # 提取数值型特征
    numerical_features = df.select_dtypes(include=[np.number]).columns.tolist()  # 获取数值型特征列
    print(f"\n数值型特征数量：{len(numerical_features)}")  # 打印数值型特征数量

    # 计算相关系数矩阵
    print("正在计算相关系数矩阵...")  # 打印进度信息
    corr_matrix = df[numerical_features].corr()  # 计算皮尔逊相关系数矩阵

    # 重命名特征以便简化显示
    corr_matrix_renamed = corr_matrix.rename(columns=FEATURE_NAME_MAP, index=FEATURE_NAME_MAP)  # 重命名行列索引

    # 创建相关性热力图
    print("正在创建相关性热力图...")  # 打印进度信息
    fig, ax = plt.subplots(figsize=(20, 18))  # 为43x43矩阵创建大尺寸图形

    # 创建带注释的热力图
    sns.heatmap(corr_matrix_renamed, annot=False, cmap='coolwarm', center=0,  # 创建热力图
                square=True, linewidths=0.5, cbar_kws={'shrink': 0.8},
                vmin=-1, vmax=1, ax=ax)

    ax.set_title('Feature Correlation Matrix (43 Features)', fontsize=16, fontweight='bold', pad=20)  # 设置标题（英文）
    ax.set_xlabel('Features', fontsize=12)  # 设置x轴标签（英文）
    ax.set_ylabel('Features', fontsize=12)  # 设置y轴标签（英文）
    plt.xticks(rotation=90, ha='center', fontsize=8)  # 旋转x轴标签
    plt.yticks(rotation=0, fontsize=8)  # 设置y轴标签
    plt.tight_layout()  # 调整布局

    # 保存图形
    plt.savefig(os.path.join(OUTPUT_DIR, '04_feature_correlation_heatmap.svg'),  # 保存图形
                format='svg', bbox_inches='tight')
    plt.close()  # 关闭图形

    # 识别高度相关的特征对
    print("\n正在识别高度相关的特征对...")  # 打印进度信息
    high_corr_pairs = []  # 初始化高度相关特征对列表
    threshold = 0.85  # 设置相关系数阈值

    for i in range(len(corr_matrix.columns)):  # 遍历列
        for j in range(i+1, len(corr_matrix.columns)):  # 遍历行（上三角部分）
            corr_value = corr_matrix.iloc[i, j]  # 获取相关系数值
            if abs(corr_value) >= threshold:  # 检查是否超过阈值
                feature1 = corr_matrix.columns[i]  # 获取第一个特征名
                feature2 = corr_matrix.columns[j]  # 获取第二个特征名
                high_corr_pairs.append({  # 添加到列表
                    'feature1': feature1,
                    'feature2': feature2,
                    'correlation': corr_value
                })

    # 按相关系数绝对值降序排序
    high_corr_pairs.sort(key=lambda x: abs(x['correlation']), reverse=True)  # 排序特征对

    print(f"\n发现 {len(high_corr_pairs)} 对高度相关的特征（|r| >= {threshold}）：")  # 打印数量
    for pair in high_corr_pairs[:20]:  # 打印前20对
        print(f"  {pair['feature1']} <-> {pair['feature2']}：{pair['correlation']:.4f}")  # 打印特征对和相关系数

    # 将高度相关特征对保存到CSV文件
    high_corr_df = pd.DataFrame(high_corr_pairs)  # 创建DataFrame
    high_corr_df.to_csv(os.path.join(OUTPUT_DIR, 'high_correlation_pairs.csv'),  # 保存为CSV
                        index=False, encoding='utf-8-sig')

    # 按特征维度计算平均相关性
    print("\n正在按特征维度计算平均相关性...")  # 打印进度信息

    # 定义特征维度
    temporal_features = [  # 时序特征
        'bidirectional_duration_ms', 'src2dst_duration_ms', 'dst2src_duration_ms',
        'bidirectional_min_piat_ms', 'bidirectional_mean_piat_ms', 'bidirectional_max_piat_ms',
        'bidirectional_stddev_piat_ms', 'src2dst_min_piat_ms', 'src2dst_mean_piat_ms',
        'src2dst_max_piat_ms', 'src2dst_stddev_piat_ms', 'dst2src_min_piat_ms',
        'dst2src_mean_piat_ms', 'dst2src_max_piat_ms', 'dst2src_stddev_piat_ms'
    ]

    spatial_features = [  # 空间特征
        'bidirectional_packets', 'bidirectional_bytes', 'src2dst_packets', 'src2dst_bytes',
        'dst2src_packets', 'dst2src_bytes', 'bidirectional_min_ps', 'bidirectional_mean_ps',
        'bidirectional_max_ps', 'bidirectional_stddev_ps', 'src2dst_min_ps', 'src2dst_mean_ps',
        'src2dst_max_ps', 'src2dst_stddev_ps', 'dst2src_min_ps', 'dst2src_mean_ps',
        'dst2src_max_ps', 'dst2src_stddev_ps'
    ]

    protocol_features = [  # 协议特征
        'protocol', 'ip_version', 'bidirectional_syn_packets', 'bidirectional_ack_packets',
        'bidirectional_fin_packets', 'bidirectional_rst_packets', 'src2dst_syn_packets',
        'src2dst_ack_packets', 'dst2src_syn_packets', 'dst2src_ack_packets'
    ]

    # 计算每个维度的平均相关性
    def calculate_avg_correlation(features):  # 定义计算平均相关性的函数
        if len(features) < 2:  # 检查特征数量是否足够
            return 0.0  # 如果特征数量不足，返回0
        corr_subset = corr_matrix.loc[features, features]  # 获取相关性子集
        # 获取上三角部分的值（排除对角线）
        upper_triangle = corr_subset.values[np.triu_indices_from(corr_subset.values, k=1)]  # 提取上三角值
        return np.mean(np.abs(upper_triangle))  # 返回绝对值的均值

    temporal_avg_corr = calculate_avg_correlation(temporal_features)  # 计算时序特征平均相关性
    spatial_avg_corr = calculate_avg_correlation(spatial_features)  # 计算空间特征平均相关性
    protocol_avg_corr = calculate_avg_correlation(protocol_features)  # 计算协议特征平均相关性

    print(f"\n各维度平均相关性：")  # 打印表头
    print(f"  时序特征：{temporal_avg_corr:.4f}")  # 打印时序特征平均值
    print(f"  空间特征：{spatial_avg_corr:.4f}")  # 打印空间特征平均值
    print(f"  协议特征：{protocol_avg_corr:.4f}")  # 打印协议特征平均值

    # 创建维度相关性对比图（科研风格）
    fig, ax = plt.subplots(figsize=(10, 6))  # 创建图形和坐标轴
    dimensions = ['Temporal', 'Spatial', 'Protocol']  # 定义维度名称（英文）
    avg_correlations = [temporal_avg_corr, spatial_avg_corr, protocol_avg_corr]  # 定义平均相关性
    # 使用科学配色方案：蓝色、绿色、红色
    colors = ['#2c7bb6', '#1a9641', '#d7191c']  # 科学配色（蓝到红）
    bars = ax.bar(dimensions, avg_correlations, color=colors, width=0.6, edgecolor='white', linewidth=0.5)  # 创建条形图
    ax.set_ylabel('Average Absolute Correlation', fontsize=12, fontweight='bold')  # 设置y轴标签（英文）
    ax.set_title('Average Correlation by Feature Dimension', fontsize=14, fontweight='bold', pad=15)  # 设置标题（英文）
    ax.set_ylim(0, max(avg_correlations) * 1.15)  # 设置y轴范围（留出标签空间）
    # 设置科研风格网格
    ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=0.8)  # 添加虚线网格
    ax.set_axisbelow(True)  # 将网格线置于数据之后
    ax.spines['top'].set_visible(False)  # 移除顶部边框
    ax.spines['right'].set_visible(False)  # 移除右侧边框
    ax.spines['left'].set_linewidth(1)  # 设置左边框宽度
    ax.spines['bottom'].set_linewidth(1)  # 设置底边框宽度

    # 在条形图上添加数值标签
    for bar, value in zip(bars, avg_correlations):  # 遍历条形和数值
        height = bar.get_height()  # 获取条形高度
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,  # 添加文本标签
                f'{value:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')

    # 添加误差范围参考线（0.85阈值线）
    ax.axhline(y=0.85, color='red', linestyle='--', alpha=0.5, linewidth=1, label='High correlation threshold (0.85)')
    ax.legend(loc='upper right', frameon=False, fontsize=9)  # 添加图例
    plt.tight_layout()  # 调整布局
    plt.savefig(os.path.join(OUTPUT_DIR, '05_dimension_correlation_comparison.svg'),  # 保存图形
                format='svg', bbox_inches='tight')
    plt.close()  # 关闭图形

    print("\n[完成] 特征相关性分析完成")  # 打印完成信息


def main():  # 定义主函数
    """执行EDA分析的主函数"""
    print("=" * 80)  # 打印分隔线
    print("流量分类探索性数据分析（EDA）")  # 打印标题
    print("=" * 80)  # 打印分隔线
    print(f"输入文件：{INPUT_FILE}")  # 打印输入文件路径
    print(f"输出目录：{OUTPUT_DIR}")  # 打印输出目录路径

    # 加载数据
    print("\n正在加载数据...")  # 打印进度信息
    df = pd.read_csv(INPUT_FILE, low_memory=False)  # 读取CSV文件
    print(f"数据加载完成：{df.shape[0]} 条样本，{df.shape[1]} 列")  # 打印数据形状

    # 执行分析
    analyze_label_distribution(df)  # 分析标签分布
    analyze_feature_correlation(df)  # 分析特征相关性

    # 总结
    print("\n" + "=" * 80)  # 打印分隔线
    print("EDA分析总结")  # 打印标题
    print("=" * 80)  # 打印分隔线
    print(f"分析样本总数：{len(df)}")  # 打印总样本数
    print(f"分析特征总数：{len(df.select_dtypes(include=[np.number]).columns)}")  # 打印总特征数
    print(f"生成图表数量：7")  # 打印生成图表数
    print(f"分析结果保存至：{OUTPUT_DIR}")  # 打印输出目录
    print("=" * 80)  # 打印分隔线


if __name__ == "__main__":  # 如果脚本作为主程序运行
    main()  # 执行主函数
"""
================================================================================
流量分类探索性数据分析（EDA）
================================================================================
输入文件：e:\pyProject\bysj_thesis\output\cleaned\total_5classes_cleaned.csv
输出目录：e:\pyProject\bysj_thesis\output\eda_analysis

正在加载数据...
数据加载完成：337089 条样本，46 列
================================================================================
标签分布分析
================================================================================

1. 二分类分析（VPN vs NonVPN）
总样本数：337089
NonVPN：320395 (95.05%)
VPN：16694 (4.95%)
不平衡比（IR）：19.19

2. 多分类分析（10个细粒度类别）
类别分布：
  NonVPN_VoIP：226515 (67.20%)
  NonVPN_File Transfer：76478 (22.69%)
  VPN_VoIP：10553 (3.13%)
  NonVPN_Chat：9288 (2.76%)
  NonVPN_Email：6378 (1.89%)
  VPN_Chat：4082 (1.21%)
  NonVPN_Streaming：1736 (0.51%)
  VPN_File Transfer：1120 (0.33%)
  VPN_Streaming：632 (0.19%)
  VPN_Email：307 (0.09%)

基尼系数：0.4947

3. 交叉分析（VPN/NonVPN vs 流量类型）
交叉表：
traffic_type_clean  Chat  Email  File Transfer  Streaming    VoIP
vpn_status_clean
NonVPN              9288   6378          76478       1736  226515
VPN                 4082    307           1120        632   10553

[完成] 标签分布分析完成

================================================================================
特征相关性分析
================================================================================

数值型特征数量：43
正在计算相关系数矩阵...
正在创建相关性热力图...

正在识别高度相关的特征对...

发现 42 对高度相关的特征（|r| >= 0.85）：
  bidirectional_duration_ms <-> src2dst_duration_ms：0.9999
  bidirectional_max_piat_ms <-> src2dst_max_piat_ms：0.9982
  bidirectional_ack_packets <-> dst2src_ack_packets：0.9849
  bidirectional_syn_packets <-> src2dst_syn_packets：0.9813
  bidirectional_packets <-> dst2src_packets：0.9809
  bidirectional_syn_packets <-> dst2src_syn_packets：0.9782
  bidirectional_mean_piat_ms <-> src2dst_mean_piat_ms：0.9662
  bidirectional_mean_ps <-> bidirectional_stddev_ps：0.9645
  dst2src_packets <-> dst2src_ack_packets：0.9582
  bidirectional_min_ps <-> src2dst_min_ps：0.9506
  dst2src_packets <-> bidirectional_ack_packets：0.9438
  src2dst_max_ps <-> src2dst_stddev_ps：0.9412
  src2dst_mean_ps <-> src2dst_stddev_ps：0.9387
  src2dst_mean_ps <-> src2dst_max_ps：0.9373
  bidirectional_packets <-> src2dst_packets：0.9338
  bidirectional_ack_packets <-> src2dst_ack_packets：0.9330
  src2dst_min_piat_ms <-> src2dst_mean_piat_ms：0.9328
  dst2src_bytes <-> bidirectional_ack_packets：0.9320
  dst2src_bytes <-> src2dst_ack_packets：0.9291
  dst2src_min_piat_ms <-> dst2src_mean_piat_ms：0.9281

正在按特征维度计算平均相关性...

各维度平均相关性：
  时序特征：0.3700
  空间特征：0.2647
  协议特征：0.2734

[完成] 特征相关性分析完成

================================================================================
EDA分析总结
================================================================================
分析样本总数：337089
分析特征总数：43
生成图表数量：7
分析结果保存至：e:\pyProject\bysj_thesis\output\eda_analysis
================================================================================
"""
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
 文件：02_generate_labels.py
 功能：根据文件名模式生成流量类型标签并创建合并数据集，根据ISCXVPN2016分类规则对流量进行分类
 执行顺序：第2步（共3步），前置步骤：01_pcap_to_csv.py，后置步骤：03_clean_features.py
 输入：output/csv/nonvpn/ 和 output/csv/vpn/ 目录下的CSV文件
 输出：output/labeled/ 目录下的total_7classes.csv和total_5classes.csv
"""

import os  # 导入os模块，用于处理文件路径和目录操作
import pandas as pd  # 导入pandas模块，用于数据处理和分析


def get_traffic_type(filename):  # 定义根据文件名判断流量类型的函数
    """根据文件名判断流量类别（遵循ISCXVPN2016分类规则）"""
    basename = os.path.splitext(filename)[0].lower()  # 获取文件名（不含扩展名）并转换为小写

    if 'email' in basename:  # 如果文件名包含email关键词
        return 'Email'  # 返回Email类别
    elif any(keyword in basename for keyword in ['chat', 'aim', 'icq', 'facebookchat', 'gmailchat']):  # 如果包含聊天关键词
        return 'Chat'  # 返回Chat类别
    elif any(keyword in basename for keyword in ['youtube', 'vimeo', 'netflix', 'spotify']):  # 如果包含流媒体关键词
        return 'Streaming'  # 返回Streaming类别
    elif any(keyword in basename for keyword in ['ftps', 'sftp', 'scp', 'skype_files', 'skype_file']):  # 如果包含文件传输关键词
        return 'File Transfer'  # 返回File Transfer类别
    elif any(keyword in basename for keyword in ['audio', 'voipbuster']):  # 如果包含音频或VoIP关键词
        return 'VoIP'  # 返回VoIP类别
    elif 'bittorrent' in basename:  # 如果文件名包含bittorrent关键词
        return 'P2P'  # 返回P2P类别
    elif 'video' in basename:  # 如果文件名包含video关键词
        return 'Browsing'  # 返回Browsing类别
    else:  # 如果都不匹配
        return 'Unknown'  # 返回Unknown类别


def generate_total_tables():  # 定义生成带标签合并数据集的函数
    """生成带标签的合并数据集"""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 获取项目根目录的绝对路径
    nonvpn_csv_dir = os.path.join(base_dir, "output", "csv", "nonvpn")  # 构建非VPN CSV文件的目录路径
    vpn_csv_dir = os.path.join(base_dir, "output", "csv", "vpn")  # 构建VPN CSV文件的目录路径
    output_dir = os.path.join(base_dir, "output", "labeled")  # 构建输出目录的路径

    if not os.path.exists(output_dir):  # 如果输出目录不存在
        os.makedirs(output_dir)  # 创建输出目录
        print(f"[INFO] Created output directory: {output_dir}")  # 打印创建目录的提示信息

    all_records = []  # 初始化空列表，用于存储所有读取的DataFrame

    for folder in [nonvpn_csv_dir, vpn_csv_dir]:  # 遍历非VPN和VPN两个目录
        if not os.path.isdir(folder):  # 如果目录不存在
            print(f"[WARNING] Folder does not exist -> {folder}, skipping")  # 打印警告信息并跳过
            continue  # 继续下一次循环

        if os.path.basename(folder).lower() == "vpn":  # 如果目录名是vpn（不区分大小写）
            vpn_status = "VPN"  # 设置VPN状态为VPN
        elif os.path.basename(folder).lower() == "nonvpn":  # 如果目录名是nonvpn（不区分大小写）
            vpn_status = "nonVPN"  # 设置VPN状态为nonVPN
        else:  # 其他情况
            vpn_status = "Unknown"  # 设置VPN状态为Unknown

        for csv_file in os.listdir(folder):  # 遍历目录中的每个CSV文件
            if not csv_file.endswith(".csv"):  # 如果文件不是CSV格式
                continue  # 跳过该文件

            csv_path = os.path.join(folder, csv_file)  # 构建CSV文件的完整路径
            try:  # 尝试执行以下操作
                df = pd.read_csv(  # 读取CSV文件
                    csv_path,  # CSV文件路径
                    low_memory=False,  # 不使用低内存模式
                    encoding="utf-8",  # 使用UTF-8编码
                    on_bad_lines="skip"  # 跳过有问题的行
                )
                traffic_type = get_traffic_type(csv_file)  # 根据文件名获取流量类型
                df["traffic_type"] = traffic_type  # 将流量类型添加到DataFrame中
                df["vpn_status"] = vpn_status  # 将VPN状态添加到DataFrame中
                all_records.append(df)  # 将处理后的DataFrame添加到列表中
                print(f"[OK] Processed: {csv_file} -> {traffic_type} ({vpn_status})")  # 打印处理成功信息
            except Exception as e:  # 如果发生异常
                print(f"[ERROR] Failed to process: {csv_file}, error: {str(e)}")  # 打印错误信息

    if not all_records:  # 如果没有读取到任何数据
        print("[ERROR] No data to merge!")  # 打印错误信息
        return  # 退出函数

    total_df = pd.concat(all_records, ignore_index=True)  # 将所有DataFrame合并为一个

    total_output_path = os.path.join(output_dir, "total_7classes.csv")  # 构建7类流量输出文件路径
    total_df.to_csv(total_output_path, index=False, encoding="utf-8-sig")  # 保存7类流量数据到CSV文件
    print(f"\n[OK] 7-class total table generated: {total_output_path}")  # 打印生成成功信息

    filtered_df = total_df[~total_df["traffic_type"].isin(["Browsing", "P2P"])]  # 过滤掉Browsing和P2P类别
    filtered_output_path = os.path.join(output_dir, "total_5classes.csv")  # 构建5类流量输出文件路径
    filtered_df.to_csv(filtered_output_path, index=False, encoding="utf-8-sig")  # 保存5类流量数据到CSV文件
    print(f"[OK] 5-class total table (excluding Browsing/P2P) generated: {filtered_output_path}")  # 打印生成成功信息

    print("\n[STATS] 7-class distribution:")  # 打印7类分布统计信息
    print(total_df["traffic_type"].value_counts())  # 打印各类别的数量统计
    print("\n[STATS] VPN/nonVPN distribution:")  # 打印VPN状态分布统计信息
    print(total_df["vpn_status"].value_counts())  # 打印各VPN状态的数量统计
    print("\n[STATS] Distribution after filtering:")  # 打印过滤后的分布统计信息
    print(filtered_df["traffic_type"].value_counts())  # 打印过滤后各类别的数量统计


if __name__ == "__main__":  # 如果是直接运行此脚本
    generate_total_tables()  # 调用函数生成带标签的合并数据集

"""
执行结果：
E:\pyProject\bysj_thesis\data_processing\02_generate_labels.py:251: SyntaxWarning: invalid escape sequence '\p'
  [OK] 7-class total table generated: E:\pyProject\bysj_thesis\output\labeled\total_7classes.csv
[OK] Processed: AIMchat1.csv -> Chat (nonVPN)
[OK] Processed: AIMchat2.csv -> Chat (nonVPN)
[OK] Processed: aim_chat_3a.csv -> Chat (nonVPN)
[OK] Processed: aim_chat_3b.csv -> Chat (nonVPN)
[OK] Processed: email1a.csv -> Email (nonVPN)
[OK] Processed: email1b.csv -> Email (nonVPN)
[OK] Processed: email2a.csv -> Email (nonVPN)
[OK] Processed: email2b.csv -> Email (nonVPN)
[OK] Processed: facebookchat1.csv -> Chat (nonVPN)
[OK] Processed: facebookchat2.csv -> Chat (nonVPN)
[OK] Processed: facebookchat3.csv -> Chat (nonVPN)
[OK] Processed: facebook_audio1a.csv -> VoIP (nonVPN)
[OK] Processed: facebook_audio1b.csv -> VoIP (nonVPN)
[OK] Processed: facebook_audio2a.csv -> VoIP (nonVPN)
[OK] Processed: facebook_audio2b.csv -> VoIP (nonVPN)
[OK] Processed: facebook_audio3.csv -> VoIP (nonVPN)
[OK] Processed: facebook_audio4.csv -> VoIP (nonVPN)
[OK] Processed: facebook_chat_4a.csv -> Chat (nonVPN)
[OK] Processed: facebook_chat_4b.csv -> Chat (nonVPN)
[OK] Processed: facebook_video1a.csv -> Browsing (nonVPN)
[OK] Processed: facebook_video1b.csv -> Browsing (nonVPN)
[OK] Processed: facebook_video2a.csv -> Browsing (nonVPN)
[OK] Processed: facebook_video2b.csv -> Browsing (nonVPN)
[OK] Processed: ftps_down_1a.csv -> File Transfer (nonVPN)
[OK] Processed: ftps_down_1b.csv -> File Transfer (nonVPN)
[OK] Processed: ftps_up_2a.csv -> File Transfer (nonVPN)
[OK] Processed: ftps_up_2b.csv -> File Transfer (nonVPN)
[OK] Processed: gmailchat1.csv -> Chat (nonVPN)
[OK] Processed: gmailchat2.csv -> Chat (nonVPN)
[OK] Processed: gmailchat3.csv -> Chat (nonVPN)
[OK] Processed: hangouts_audio1a.csv -> VoIP (nonVPN)
[OK] Processed: hangouts_audio1b.csv -> VoIP (nonVPN)
[OK] Processed: hangouts_audio2a.csv -> VoIP (nonVPN)
[OK] Processed: hangouts_audio2b.csv -> VoIP (nonVPN)
[OK] Processed: hangouts_audio3.csv -> VoIP (nonVPN)
[OK] Processed: hangouts_audio4.csv -> VoIP (nonVPN)
[OK] Processed: hangouts_chat_4a.csv -> Chat (nonVPN)
[OK] Processed: hangouts_video1b.csv -> Browsing (nonVPN)
[OK] Processed: hangouts_video2a.csv -> Browsing (nonVPN)
[OK] Processed: hangouts_video2b.csv -> Browsing (nonVPN)
[OK] Processed: hangout_chat_4b.csv -> Chat (nonVPN)
[OK] Processed: ICQchat1.csv -> Chat (nonVPN)
[OK] Processed: ICQchat2.csv -> Chat (nonVPN)
[OK] Processed: icq_chat_3a.csv -> Chat (nonVPN)
[OK] Processed: icq_chat_3b.csv -> Chat (nonVPN)
[OK] Processed: netflix1.csv -> Streaming (nonVPN)
[OK] Processed: netflix2.csv -> Streaming (nonVPN)
[OK] Processed: netflix3.csv -> Streaming (nonVPN)
[OK] Processed: netflix4.csv -> Streaming (nonVPN)
[OK] Processed: scp1.csv -> File Transfer (nonVPN)
[OK] Processed: scpDown1.csv -> File Transfer (nonVPN)
[OK] Processed: scpDown2.csv -> File Transfer (nonVPN)
[OK] Processed: scpDown3.csv -> File Transfer (nonVPN)
[OK] Processed: scpDown4.csv -> File Transfer (nonVPN)
[OK] Processed: scpDown5.csv -> File Transfer (nonVPN)
[OK] Processed: scpDown6.csv -> File Transfer (nonVPN)
[OK] Processed: scpUp1.csv -> File Transfer (nonVPN)
[OK] Processed: scpUp2.csv -> File Transfer (nonVPN)
[OK] Processed: scpUp3.csv -> File Transfer (nonVPN)
[OK] Processed: scpUp5.csv -> File Transfer (nonVPN)
[OK] Processed: scpUp6.csv -> File Transfer (nonVPN)
[OK] Processed: sftp1.csv -> File Transfer (nonVPN)
[OK] Processed: sftpDown1.csv -> File Transfer (nonVPN)
[OK] Processed: sftpDown2.csv -> File Transfer (nonVPN)
[OK] Processed: sftpUp1.csv -> File Transfer (nonVPN)
[OK] Processed: sftp_down_3a.csv -> File Transfer (nonVPN)
[OK] Processed: sftp_down_3b.csv -> File Transfer (nonVPN)
[OK] Processed: sftp_up_2a.csv -> File Transfer (nonVPN)
[OK] Processed: sftp_up_2b.csv -> File Transfer (nonVPN)
[OK] Processed: skype_audio1a.csv -> VoIP (nonVPN)
[OK] Processed: skype_audio1b.csv -> VoIP (nonVPN)
[OK] Processed: skype_audio2a.csv -> VoIP (nonVPN)
[OK] Processed: skype_audio2b.csv -> VoIP (nonVPN)
[OK] Processed: skype_audio3.csv -> VoIP (nonVPN)
[OK] Processed: skype_audio4.csv -> VoIP (nonVPN)
[OK] Processed: skype_chat1a.csv -> Chat (nonVPN)
[OK] Processed: skype_chat1b.csv -> Chat (nonVPN)
[OK] Processed: skype_file1.csv -> File Transfer (nonVPN)
[OK] Processed: skype_file2.csv -> File Transfer (nonVPN)
[OK] Processed: skype_file3.csv -> File Transfer (nonVPN)
[OK] Processed: skype_file4.csv -> File Transfer (nonVPN)
[OK] Processed: skype_file5.csv -> File Transfer (nonVPN)
[OK] Processed: skype_file6.csv -> File Transfer (nonVPN)
[OK] Processed: skype_file7.csv -> File Transfer (nonVPN)
[OK] Processed: skype_file8.csv -> File Transfer (nonVPN)
[OK] Processed: skype_video1a.csv -> Browsing (nonVPN)
[OK] Processed: skype_video1b.csv -> Browsing (nonVPN)
[OK] Processed: skype_video2a.csv -> Browsing (nonVPN)
[OK] Processed: skype_video2b.csv -> Browsing (nonVPN)
[OK] Processed: spotify1.csv -> Streaming (nonVPN)
[OK] Processed: spotify2.csv -> Streaming (nonVPN)
[OK] Processed: spotify3.csv -> Streaming (nonVPN)
[OK] Processed: spotify4.csv -> Streaming (nonVPN)
[OK] Processed: vimeo1.csv -> Streaming (nonVPN)
[OK] Processed: vimeo2.csv -> Streaming (nonVPN)
[OK] Processed: vimeo3.csv -> Streaming (nonVPN)
[OK] Processed: vimeo4.csv -> Streaming (nonVPN)
[OK] Processed: voipbuster1b.csv -> VoIP (nonVPN)
[OK] Processed: voipbuster2b.csv -> VoIP (nonVPN)
[OK] Processed: voipbuster3b.csv -> VoIP (nonVPN)
[OK] Processed: voipbuster_4a.csv -> VoIP (nonVPN)
[OK] Processed: voipbuster_4b.csv -> VoIP (nonVPN)
[OK] Processed: youtube1.csv -> Streaming (nonVPN)
[OK] Processed: youtube2.csv -> Streaming (nonVPN)
[OK] Processed: youtube3.csv -> Streaming (nonVPN)
[OK] Processed: youtube4.csv -> Streaming (nonVPN)
[OK] Processed: youtube5.csv -> Streaming (nonVPN)
[OK] Processed: youtube6.csv -> Streaming (nonVPN)
[OK] Processed: youtubeHTML5_1.csv -> Streaming (nonVPN)
[OK] Processed: vpn_aim_chat1a.csv -> Chat (VPN)
[OK] Processed: vpn_aim_chat1b.csv -> Chat (VPN)
[OK] Processed: vpn_bittorrent.csv -> P2P (VPN)
[OK] Processed: vpn_email2a.csv -> Email (VPN)
[OK] Processed: vpn_email2b.csv -> Email (VPN)
[OK] Processed: vpn_facebook_audio2.csv -> VoIP (VPN)
[OK] Processed: vpn_facebook_chat1a.csv -> Chat (VPN)
[OK] Processed: vpn_facebook_chat1b.csv -> Chat (VPN)
[OK] Processed: vpn_ftps_A.csv -> File Transfer (VPN)
[OK] Processed: vpn_ftps_B.csv -> File Transfer (VPN)
[OK] Processed: vpn_hangouts_audio1.csv -> VoIP (VPN)
[OK] Processed: vpn_hangouts_audio2.csv -> VoIP (VPN)
[OK] Processed: vpn_hangouts_chat1a.csv -> Chat (VPN)
[OK] Processed: vpn_hangouts_chat1b.csv -> Chat (VPN)
[OK] Processed: vpn_icq_chat1a.csv -> Chat (VPN)
[OK] Processed: vpn_icq_chat1b.csv -> Chat (VPN)
[OK] Processed: vpn_netflix_A.csv -> Streaming (VPN)
[OK] Processed: vpn_sftp_A.csv -> File Transfer (VPN)
[OK] Processed: vpn_sftp_B.csv -> File Transfer (VPN)
[OK] Processed: vpn_skype_audio1.csv -> VoIP (VPN)
[OK] Processed: vpn_skype_audio2.csv -> VoIP (VPN)
[OK] Processed: vpn_skype_chat1a.csv -> Chat (VPN)
[OK] Processed: vpn_skype_chat1b.csv -> Chat (VPN)
[OK] Processed: vpn_skype_files1a.csv -> File Transfer (VPN)
[OK] Processed: vpn_skype_files1b.csv -> File Transfer (VPN)
[OK] Processed: vpn_spotify_A.csv -> Streaming (VPN)
[OK] Processed: vpn_vimeo_A.csv -> Streaming (VPN)
[OK] Processed: vpn_vimeo_B.csv -> Streaming (VPN)
[OK] Processed: vpn_voipbuster1a.csv -> VoIP (VPN)
[OK] Processed: vpn_voipbuster1b.csv -> VoIP (VPN)
[OK] Processed: vpn_youtube_A.csv -> Streaming (VPN)

[OK] 7-class total table generated: E:\pyProject\bysj_thesis\output\labeled\total_7classes.csv
[OK] 5-class total table (excluding Browsing/P2P) generated: E:\pyProject\bysj_thesis\output\labeled\total_5classes.csv

[STATS] 7-class distribution:
traffic_type
VoIP             266638
File Transfer     85856
Chat              16623
Email              8670
Streaming          2898
Browsing           1643
P2P                1264
Name: count, dtype: int64

[STATS] VPN/nonVPN distribution:
vpn_status
nonVPN    361324
VPN        19361
Name: count, dtype: int64

[STATS] Distribution after filtering:
traffic_type
VoIP             266638
File Transfer     85856
Chat              16623
Email              8670
Streaming          2898
Name: count, dtype: int64
"""
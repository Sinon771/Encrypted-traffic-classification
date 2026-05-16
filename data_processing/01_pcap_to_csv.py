#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
 文件：01_pcap_to_csv.py
 功能：将PCAP文件转换为CSV格式，提取网络流量特征，包括通过插件手动解析TCP头部提取初始窗口大小
 执行顺序：第1步（共3步），前置步骤：无，后置步骤：02_generate_labels.py
 输入：dataset/nonvpn_pcap/ 和 dataset/vpn_pcap/ 目录下的PCAP文件
 输出：output/csv/nonvpn/ 和 output/csv/vpn/ 目录下的CSV文件
"""

import os  # 导入os模块，用于处理文件路径和目录操作
import sys  # 导入sys模块，用于访问系统相关的参数和功能
import pandas as pd  # 导入pandas模块，用于数据处理和分析
import struct  # 导入struct模块，用于解析二进制数据（TCP头部）
from nfstream import NFStreamer, NFPlugin  # 导入nfstream库，用于网络流量处理

# 设置标准输出编码为UTF-8，避免Windows GBK编码问题
if sys.platform == 'win32':  # 如果系统是Windows
    import io  # 导入io模块，用于处理流
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')  # 设置标准输出编码为UTF-8
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')  # 设置标准错误输出编码为UTF-8


class InitWinPlugin(NFPlugin):  # 定义自定义插件类，用于提取TCP初始窗口大小
    def on_init(self, packet, flow):  # 初始化流时调用
        flow.udps.init_win_bytes_src2dst = 0  # 初始化正向初始窗口大小为0
        flow.udps.init_win_bytes_dst2src = 0  # 初始化反向初始窗口大小为0
        self._process_packet(packet, flow)  # 处理数据包

    def on_update(self, packet, flow):  # 更新流时调用
        self._process_packet(packet, flow)  # 处理数据包

    def _process_packet(self, packet, flow):  # 处理数据包的内部方法
        if packet.protocol == 6 and packet.syn:  # 如果是TCP协议且SYN标志位为真
            win_size = 0  # 初始化窗口大小为0
            try:  # 尝试执行以下操作
                raw_bytes = packet.ip_packet  # 获取IP数据包的原始字节
                if len(raw_bytes) > 0:  # 如果原始字节长度大于0
                    version_ihl = raw_bytes[0]  # 获取IP头部第一个字节
                    ihl = (version_ihl & 0x0f) * 4  # 计算IP头部长度（单位：字节）
                    if len(raw_bytes) >= ihl + 16:  # 如果数据长度足够
                        tcp_header = raw_bytes[ihl:]  # 提取TCP头部
                        win_size = struct.unpack('!H', tcp_header[14:16])[0]  # 解析窗口大小字段
            except Exception:  # 如果发生异常
                win_size = 0  # 设置窗口大小为0

            if win_size > 0:  # 如果窗口大小大于0
                if packet.direction == 0:  # 如果数据包方向为正向（客户端到服务器）
                    if flow.udps.init_win_bytes_src2dst == 0:  # 如果正向初始窗口大小尚未设置
                        flow.udps.init_win_bytes_src2dst = win_size  # 设置正向初始窗口大小
                else:  # 如果数据包方向为反向（服务器到客户端）
                    if flow.udps.init_win_bytes_dst2src == 0:  # 如果反向初始窗口大小尚未设置
                        flow.udps.init_win_bytes_dst2src = win_size  # 设置反向初始窗口大小


def extract_features(pcap_folder, csv_folder):  # 定义特征提取函数
    if not os.path.exists(csv_folder):  # 如果输出目录不存在
        os.makedirs(csv_folder)  # 创建输出目录
        print(f"[INFO] Created output directory: {csv_folder}")  # 打印创建目录的提示信息

    pcap_folder_decoded = pcap_folder  # 将输入文件夹路径赋值给变量
    print(f"[INFO] Processing folder: {pcap_folder_decoded}")  # 打印正在处理的文件夹路径

    for file_name in os.listdir(pcap_folder_decoded):  # 遍历输入文件夹中的每个文件
        if file_name.endswith((".pcap", ".pcapng")):  # 如果文件是PCAP或PCAPNG格式
            input_path = os.path.join(pcap_folder_decoded, file_name)  # 构建输入文件的完整路径
            output_name = file_name.replace(".pcapng", "").replace(".pcap", "") + ".csv"  # 生成输出文件名
            output_path = os.path.join(csv_folder, output_name)  # 构建输出文件的完整路径

            print(f"[START] Processing: {file_name} ...")  # 打印开始处理的文件名

            try:  # 尝试执行以下操作
                streamer = NFStreamer(  # 创建NFStreamer对象
                    source=input_path,  # 设置数据源为输入文件
                    statistical_analysis=True,  # 启用统计分析
                    udps=InitWinPlugin()  # 使用自定义插件提取TCP初始窗口大小
                )

                df = streamer.to_pandas()  # 将流数据转换为DataFrame

                rename_dict = {  # 定义列名重命名字典
                    'udps.init_win_bytes_src2dst': 'Init_Win_bytes_Fwd',  # 正向初始窗口大小
                    'udps.init_win_bytes_dst2src': 'Init_Win_bytes_Bwd'  # 反向初始窗口大小
                }
                df.rename(columns=rename_dict, inplace=True)  # 重命名DataFrame的列

                df.to_csv(output_path, index=False, encoding='utf-8')  # 将DataFrame保存为CSV文件
                print(f"[OK] Extraction successful, saved to: {output_path}")  # 打印保存成功信息

            except Exception as e:  # 如果发生异常
                print(f"[ERROR] Failed to process {file_name}: {str(e)}")  # 打印错误信息


if __name__ == "__main__":  # 如果是直接运行此脚本
    script_dir = os.path.dirname(os.path.abspath(__file__))  # 获取脚本所在目录的绝对路径
    project_dir = os.path.dirname(script_dir)  # 获取项目根目录的绝对路径

    input_dir_nonvpn = os.path.join(project_dir, "dataset", "nonvpn_pcap")  # 构建非VPN输入目录的路径
    output_dir_nonvpn = os.path.join(project_dir, "output", "csv", "nonvpn")  # 构建非VPN输出目录的路径
    extract_features(input_dir_nonvpn, output_dir_nonvpn)  # 调用函数处理非VPN数据

    input_dir_vpn = os.path.join(project_dir, "dataset", "vpn_pcap")  # 构建VPN输入目录的路径
    output_dir_vpn = os.path.join(project_dir, "output", "csv", "vpn")  # 构建VPN输出目录的路径
    extract_features(input_dir_vpn, output_dir_vpn)  # 调用函数处理VPN数据

"""
执行结果：
- 生成output/csv/nonvpn/目录下98个CSV文件（对应nonvpn_pcap目录下的PCAP文件）
- 生成output/csv/vpn/目录下30个CSV文件（对应vpn_pcap目录下的PCAP文件）
- 每个CSV文件包含网络流量的各种统计特征，如持续时间、包数量、字节数、TCP初始窗口大小等
"""
import os
import numpy as np
from scapy.utils import PcapReader
from scapy.layers.inet import IP
from tqdm import tqdm

# ================= 配置 =================
CONFIG = {
    'src_dirs': {'nonvpn': './datas/nonvpn_pcap', 'vpn': './datas/vpn_pcap'},
    'output_dir': './processed_data_chunked',
    'seq_len': 1500,
    'chunk_size': 50000, # 每 50000 个包保存一次
}

os.makedirs(CONFIG['output_dir'], exist_ok=True)

# ================= 标签定义 (保持不变) =================
CLASSIFICATION_RULES = {
    'aim_chat': 'Chat', 'aimchat': 'Chat', 'facebook_chat': 'Chat', 'facebookchat': 'Chat',
    'gmailchat': 'Chat', 'hangout_chat': 'Chat', 'hangouts_chat': 'Chat', 'icq_chat': 'Chat', 
    'icqchat': 'Chat', 'skype_chat': 'Chat', 'email': 'Email', 'ftps': 'File_Transfer', 
    'scp': 'File_Transfer', 'sftp': 'File_Transfer', 'skype_file': 'File_Transfer', 
    'skype_files': 'File_Transfer', 'netflix': 'Streaming', 'spotify': 'Streaming', 
    'vimeo': 'Streaming', 'youtube': 'Streaming', 'voipbuster': 'VoIP', 'facebook_audio': 'VoIP', 
    'facebook_video': 'VoIP', 'hangouts_audio': 'VoIP', 'hangouts_video': 'VoIP', 
    'skype_audio': 'VoIP', 'skype_video': 'VoIP'
}

def get_label(filename, vpn_status):
    name = filename.lower()
    if 'bittorrent' in name or 'p2p' in name or 'browsing' in name: return None
    behavior = None
    for k, v in CLASSIFICATION_RULES.items():
        if k in name: behavior = v; break
    if not behavior: return None
    prefix = 'VPN' if vpn_status == 'vpn' else 'NonVPN'
    return f"{prefix}_{behavior}"

# ================= 核心处理逻辑 (分块版) =================
def process_all_pcaps_chunked():
    print(f"🚀 开始全量预处理 (分块模式，低内存占用)...")
    
    # 临时存储
    X_buffer = []
    y_buffer = []
    chunk_idx = 0
    total_packets = 0
    stats = {}

    # 获取所有文件
    all_files = []
    for vpn_status, src_dir in CONFIG['src_dirs'].items():
        if not os.path.exists(src_dir): continue
        files = [f for f in os.listdir(src_dir) if f.endswith(('.pcap', '.pcapng'))]
        for f in files:
            all_files.append((vpn_status, src_dir, f))
            
    # 进度条
    pbar = tqdm(all_files, desc="Processing Files")
    
    for vpn_status, src_dir, f in pbar:
        label = get_label(f, vpn_status)
        if not label: continue
        
        pcap_path = os.path.join(src_dir, f)
        try:
            with PcapReader(pcap_path) as packets:
                for pkt in packets:
                    if not pkt.haslayer(IP): continue
                    
                    # 1. 提取原始字节
                    raw = bytes(pkt)
                    
                    # 2. 截断/填充
                    if len(raw) < CONFIG['seq_len']:
                        processed = raw + b'\x00' * (CONFIG['seq_len'] - len(raw))
                    else:
                        processed = raw[:CONFIG['seq_len']]
                    
                    # 3. 转 uint8
                    arr = np.frombuffer(processed, dtype=np.uint8)
                    
                    X_buffer.append(arr)
                    y_buffer.append(label)
                    
                    total_packets += 1
                    stats[label] = stats.get(label, 0) + 1
                    
                    # === 关键点：缓冲区满了就写入硬盘 ===
                    if len(X_buffer) >= CONFIG['chunk_size']:
                        save_chunk(X_buffer, y_buffer, chunk_idx)
                        X_buffer = [] # 清空
                        y_buffer = [] # 清空
                        chunk_idx += 1
                        
        except Exception: pass
        
        # 更新进度条描述
        pbar.set_description(f"Processing (Total: {total_packets})")

    # 处理剩余的数据
    if len(X_buffer) > 0:
        save_chunk(X_buffer, y_buffer, chunk_idx)
        chunk_idx += 1

    print(f"\n📊 处理完成！共生成 {chunk_idx} 个分块文件。")
    print(f"   总样本数: {total_packets}")
    
    # 合并所有分块 (可选，如果内存够大可以直接合并成一个大文件)
    merge_chunks(chunk_idx)

def save_chunk(X, y, idx):
    """保存分块数据"""
    X_np = np.array(X, dtype=np.uint8)
    y_np = np.array(y)
    
    np.save(os.path.join(CONFIG['output_dir'], f'X_chunk_{idx}.npy'), X_np)
    np.save(os.path.join(CONFIG['output_dir'], f'y_chunk_{idx}.npy'), y_np)

def merge_chunks(num_chunks):
    """合并所有分块为一个大文件 (可选)"""
    print("\n🔗 正在合并分块文件...")
    
    try:
        # 1. 合并 X
        X_parts = []
        for i in range(num_chunks):
            X_parts.append(np.load(os.path.join(CONFIG['output_dir'], f'X_chunk_{i}.npy')))
        X_all = np.concatenate(X_parts, axis=0)
        np.save(os.path.join(CONFIG['output_dir'], 'X_full.npy'), X_all)
        print(f"   X_full.npy 保存成功 (Shape: {X_all.shape})")
        
        # 释放内存
        del X_parts
        del X_all
        
        # 2. 合并 y
        y_parts = []
        for i in range(num_chunks):
            y_parts.append(np.load(os.path.join(CONFIG['output_dir'], f'y_chunk_{i}.npy')))
        y_all = np.concatenate(y_parts, axis=0)
        np.save(os.path.join(CONFIG['output_dir'], 'y_full.npy'), y_all)
        print(f"   y_full.npy 保存成功 (Shape: {y_all.shape})")
        
        # 3. 清理临时分块
        print("🧹 清理临时文件...")
        for i in range(num_chunks):
            os.remove(os.path.join(CONFIG['output_dir'], f'X_chunk_{i}.npy'))
            os.remove(os.path.join(CONFIG['output_dir'], f'y_chunk_{i}.npy'))
            
    except MemoryError:
        print("⚠️ 内存不足，无法合并大文件。请直接使用分块文件进行训练。")
        # 如果合并失败，保留分块文件即可，训练脚本改一下就能读

if __name__ == '__main__':
    process_all_pcaps_chunked()
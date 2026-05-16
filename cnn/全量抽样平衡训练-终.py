import os

# ================= 0. 修复 AutoDL 环境变量 Bug =================
# 必须在导入 numpy 和 torch 之前设置！
os.environ['OMP_NUM_THREADS'] = '8'
os.environ['OPENBLAS_NUM_THREADS'] = '8'
os.environ['MKL_NUM_THREADS'] = '8'

import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from collections import defaultdict
from torch.amp import autocast, GradScaler # 修复了新版 PyTorch 的警告

# ================= 1. 实验配置 =================
CONFIG = {
    'data_dir': './processed_data_chunked',
    'output_dir': './output_academic_final',
    
    # 💰 内存充足：上限提高到 50万！
    'proxy_cap': 500000,    
    
    'seq_len': 1500,
    'batch_size': 256,      
    'epochs': 30,
    'lr': 1e-3,
    'patience': 5,          
    'seed': 42
}

os.makedirs(CONFIG['output_dir'], exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
set_seed(CONFIG['seed'])

# ================= 2. 构建“代理宇宙” (Proxy Universe) =================
def build_proxy_universe():
    print("🚀 阶段 1：构建非对称代理宇宙 (Asymmetric Proxy Universe)...")
    
    chunk_ids = []
    i = 0
    while os.path.exists(os.path.join(CONFIG['data_dir'], f'y_chunk_{i}.npy')):
        chunk_ids.append(i)
        i += 1
    if not chunk_ids:
        raise FileNotFoundError("❌ 未找到分块数据，请检查 data_dir 路径。")
    print(f"📦 发现 {len(chunk_ids)} 个数据分块。")

    global_indices = defaultdict(list)
    print("🔍 扫描标签索引...")
    for cid in tqdm(chunk_ids, desc="Indexing Labels"):
        y_chunk = np.load(os.path.join(CONFIG['data_dir'], f'y_chunk_{cid}.npy'), allow_pickle=True)
        for local_idx, label in enumerate(y_chunk):
            global_indices[label].append((cid, local_idx))

    selected_requests = defaultdict(list) 
    print(f"\n⚖️ 代理宇宙采样分布 (上限: {CONFIG['proxy_cap']}):")
    for label, idxs in sorted(global_indices.items(), key=lambda x: len(x[1]), reverse=True):
        count = len(idxs)
        if count > CONFIG['proxy_cap']:
            sampled = random.sample(idxs, CONFIG['proxy_cap'])
            print(f"   - {label:<20}: {count:>8} -> 截断至 {CONFIG['proxy_cap']}")
        else:
            sampled = idxs
            print(f"   - {label:<20}: {count:>8} -> 全量保留")
            
        for cid, local_idx in sampled:
            selected_requests[cid].append((local_idx, label))

    print("\n📥 物理加载代理宇宙数据...")
    X_proxy_list = []
    y_proxy_list = []
    
    for cid in tqdm(sorted(selected_requests.keys()), desc="Loading X_chunks"):
        reqs = selected_requests[cid]
        local_idxs = [r[0] for r in reqs]
        labels = [r[1] for r in reqs]
        
        X_chunk = np.load(os.path.join(CONFIG['data_dir'], f'X_chunk_{cid}.npy'))
        X_proxy_list.append(X_chunk[local_idxs]) 
        y_proxy_list.extend(labels)

    X_proxy = np.concatenate(X_proxy_list, axis=0) # 此时依然是 uint8
    y_proxy = np.array(y_proxy_list)
    return X_proxy, y_proxy

# ================= 3. ResNet-1D 模型 =================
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

# ================= 4. 核心训练引擎 =================
def run_training():
    # 1. 准备数据
    X_proxy, y_proxy_str = build_proxy_universe()
    
    le = LabelEncoder()
    y_proxy = le.fit_transform(y_proxy_str)
    num_classes = len(le.classes_)
    
    # 2. 严格三集切分
    print("\n✂️ 阶段 2：划分无菌隔离测试集...")
    X_temp, X_test, y_temp, y_test = train_test_split(X_proxy, y_proxy, test_size=0.2, random_state=CONFIG['seed'], stratify=y_proxy)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.125, random_state=CONFIG['seed'], stratify=y_temp)
    
    print(f"   - 训练集 (Train): {len(y_train)} 样本")
    print(f"   - 验证集 (Val)  : {len(y_val)} 样本")
    print(f"   - 测试集 (Test) : {len(y_test)} 样本")

    # 💰 内存充足特权：一次性全部转为 Float32 Tensor，驻留内存！
    print("\n🚀 阶段 3：[内存充足模式] 数据预编译至 Float32 张量 (消除 CPU 计算瓶颈)...")
    
    # div_(255.0) 是一种节省内存的 In-place 操作，直接在原内存上运算
    X_train_t = torch.from_numpy(X_train).float().div_(255.0).unsqueeze(1)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    
    X_val_t = torch.from_numpy(X_val).float().div_(255.0).unsqueeze(1)
    y_val_t = torch.tensor(y_val, dtype=torch.long)
    
    X_test_t = torch.from_numpy(X_test).float().div_(255.0).unsqueeze(1)
    y_test_t = torch.tensor(y_test, dtype=torch.long)

    # 清理不再需要的 numpy 数组释放内存
    del X_proxy, X_temp, X_train, X_val, X_test

    # 4. 训练集动态平衡 (WeightedRandomSampler)
    print("⚖️ 装载动态平衡采样器...")
    class_counts = np.bincount(y_train)
    class_weights = 1.0 / class_counts
    sample_weights = class_weights[y_train]
    sampler = WeightedRandomSampler(weights=torch.from_numpy(sample_weights).double(), 
                                    num_samples=len(sample_weights), 
                                    replacement=True)

    # 5. 初始化 DataLoader (使用 TensorDataset 速度极快)
    train_dataset = TensorDataset(X_train_t, y_train_t)
    val_dataset = TensorDataset(X_val_t, y_val_t)
    test_dataset = TensorDataset(X_test_t, y_test_t)

    # num_workers=4 足够了，因为数据已经在内存里，主要是给 GPU 搬砖
    train_loader = DataLoader(train_dataset, batch_size=CONFIG['batch_size'], sampler=sampler, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=CONFIG['batch_size'], shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=CONFIG['batch_size'], shuffle=False, num_workers=4, pin_memory=True)

    # 6. 初始化模型
    print("\n🔥 阶段 4：开始模型极速训练 (混合精度加速)...")
    model = ResNet1D(num_classes).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=CONFIG['lr'], weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    scaler = GradScaler('cuda') # 新版写法
    
    best_val_f1 = 0.0
    patience_counter = 0

    for epoch in range(CONFIG['epochs']):
        # --- 训练阶段 ---
        model.train()
        train_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{CONFIG['epochs']}")
        
        for imgs, labels in pbar:
            imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad()
            
            with autocast('cuda'):
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            train_loss += loss.item()
            pbar.set_postfix({'Loss': f"{loss.item():.4f}"})

        # --- 验证阶段 ---
        model.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs = imgs.to(device, non_blocking=True)
                outputs = model(imgs)
                _, preds = torch.max(outputs, 1)
                y_true.extend(labels.numpy())
                y_pred.extend(preds.cpu().numpy())
        
        val_f1 = f1_score(y_true, y_pred, average='macro')
        print(f"   👉 Val Macro-F1: {val_f1:.4f} | Avg Train Loss: {train_loss/len(train_loader):.4f}")

        # 早停机制
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(CONFIG['output_dir'], 'best_model.pth'))
            print("      🌟 模型已更新并保存！")
        else:
            patience_counter += 1
            if patience_counter >= CONFIG['patience']:
                print(f"\n🛑 早停触发！模型在 {CONFIG['patience']} 轮内未提升。")
                break

    # ================= 7. 最终绝密测试 (Hold-out Test) =================
    print("\n" + "="*60)
    print("🔮 阶段 5：在独立测试集上进行最终评估 (还原真实长尾分布)")
    print("="*60)
    
    # 修复 weights_only 警告
    model.load_state_dict(torch.load(os.path.join(CONFIG['output_dir'], 'best_model.pth'), weights_only=True))
    model.eval()
    y_true, y_pred = [], []
    
    with torch.no_grad():
        for imgs, labels in tqdm(test_loader, desc="Testing"):
            imgs = imgs.to(device)
            outputs = model(imgs)
            _, preds = torch.max(outputs, 1)
            y_true.extend(labels.numpy())
            y_pred.extend(preds.cpu().numpy())

    # 打印最终报告
    target_names = [str(c) for c in le.classes_]
    report = classification_report(y_true, y_pred, target_names=target_names, digits=4)
    print("\n" + report)
    
    # 绘制完美混淆矩阵
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=target_names, yticklabels=target_names)
    plt.title('Final Test Confusion Matrix (Imbalanced True Distribution)')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(os.path.join(CONFIG['output_dir'], 'final_confusion_matrix.png'), dpi=300)
    
    print(f"\n✅ 毕设核心实验圆满完成！混淆矩阵已保存在 {CONFIG['output_dir']}")

if __name__ == '__main__':
    run_training()

"""
🚀 阶段 1：构建非对称代理宇宙 (Asymmetric Proxy Universe)...
📦 发现 52 个数据分块。
🔍 扫描标签索引...
Indexing Labels: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 52/52 [00:09<00:00,  5.44it/s]

⚖️ 代理宇宙采样分布 (上限: 500000):
   - NonVPN_File_Transfer: 10858675 -> 截断至 500000
   - NonVPN_VoIP         :  9454587 -> 截断至 500000
   - VPN_VoIP            :  2411236 -> 截断至 500000
   - VPN_Streaming       :  1514288 -> 截断至 500000
   - NonVPN_Streaming    :   738889 -> 截断至 500000
   - VPN_File_Transfer   :   378089 -> 全量保留
   - NonVPN_Chat         :   104852 -> 全量保留
   - VPN_Chat            :    86226 -> 全量保留
   - NonVPN_Email        :    38876 -> 全量保留
   - VPN_Email           :    21581 -> 全量保留

📥 物理加载代理宇宙数据...
Loading X_chunks: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 52/52 [00:19<00:00,  2.69it/s]

✂️ 阶段 2：划分无菌隔离测试集...
   - 训练集 (Train): 2190736 样本
   - 验证集 (Val)  : 312963 样本
   - 测试集 (Test) : 625925 样本

🚀 阶段 3：[内存充足模式] 数据预编译至 Float32 张量 (消除 CPU 计算瓶颈)...
⚖️ 装载动态平衡采样器...

🔥 阶段 4：开始模型极速训练 (混合精度加速)...
Epoch 1/30: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 8558/8558 [05:52<00:00, 24.26it/s, Loss=0.0419]
   👉 Val Macro-F1: 0.9668 | Avg Train Loss: 0.0801
      🌟 模型已更新并保存！
Epoch 2/30: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 8558/8558 [05:51<00:00, 24.33it/s, Loss=0.0136]
   👉 Val Macro-F1: 0.9768 | Avg Train Loss: 0.0395
      🌟 模型已更新并保存！
Epoch 3/30: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 8558/8558 [05:51<00:00, 24.34it/s, Loss=0.0082]
   👉 Val Macro-F1: 0.9844 | Avg Train Loss: 0.0262
      🌟 模型已更新并保存！
Epoch 4/30: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 8558/8558 [05:50<00:00, 24.40it/s, Loss=0.0199]
   👉 Val Macro-F1: 0.9869 | Avg Train Loss: 0.0197
      🌟 模型已更新并保存！
Epoch 5/30: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 8558/8558 [05:49<00:00, 24.46it/s, Loss=0.0101]
   👉 Val Macro-F1: 0.9904 | Avg Train Loss: 0.0159
      🌟 模型已更新并保存！
Epoch 6/30: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 8558/8558 [05:49<00:00, 24.49it/s, Loss=0.0204]
   👉 Val Macro-F1: 0.9906 | Avg Train Loss: 0.0134
      🌟 模型已更新并保存！
Epoch 7/30: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 8558/8558 [05:51<00:00, 24.37it/s, Loss=0.0080]
   👉 Val Macro-F1: 0.9916 | Avg Train Loss: 0.0118
      🌟 模型已更新并保存！
Epoch 8/30: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 8558/8558 [05:51<00:00, 24.37it/s, Loss=0.0237]
   👉 Val Macro-F1: 0.9907 | Avg Train Loss: 0.0104
Epoch 9/30: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 8558/8558 [05:50<00:00, 24.42it/s, Loss=0.0010]
   👉 Val Macro-F1: 0.9922 | Avg Train Loss: 0.0096
      🌟 模型已更新并保存！
Epoch 10/30: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 8558/8558 [05:49<00:00, 24.48it/s, Loss=0.0234]
   👉 Val Macro-F1: 0.9915 | Avg Train Loss: 0.0090
Epoch 11/30: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 8558/8558 [05:49<00:00, 24.48it/s, Loss=0.0060]
   👉 Val Macro-F1: 0.9931 | Avg Train Loss: 0.0085
      🌟 模型已更新并保存！
Epoch 12/30: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 8558/8558 [05:50<00:00, 24.44it/s, Loss=0.0211]
   👉 Val Macro-F1: 0.9928 | Avg Train Loss: 0.0080
Epoch 13/30: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 8558/8558 [05:49<00:00, 24.47it/s, Loss=0.0010]
   👉 Val Macro-F1: 0.9927 | Avg Train Loss: 0.0077
Epoch 14/30: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 8558/8558 [05:49<00:00, 24.46it/s, Loss=0.0007]
   👉 Val Macro-F1: 0.9929 | Avg Train Loss: 0.0073
Epoch 15/30: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 8558/8558 [05:49<00:00, 24.46it/s, Loss=0.0002]
   👉 Val Macro-F1: 0.9937 | Avg Train Loss: 0.0070
      🌟 模型已更新并保存！
Epoch 16/30: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 8558/8558 [05:51<00:00, 24.32it/s, Loss=0.0037]
   👉 Val Macro-F1: 0.9935 | Avg Train Loss: 0.0067
Epoch 17/30: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 8558/8558 [05:50<00:00, 24.39it/s, Loss=0.0124]
   👉 Val Macro-F1: 0.9935 | Avg Train Loss: 0.0064
Epoch 18/30: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 8558/8558 [05:50<00:00, 24.40it/s, Loss=0.0007]
   👉 Val Macro-F1: 0.9937 | Avg Train Loss: 0.0061
      🌟 模型已更新并保存！
Epoch 19/30: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 8558/8558 [05:50<00:00, 24.43it/s, Loss=0.0049]
   👉 Val Macro-F1: 0.9933 | Avg Train Loss: 0.0059
Epoch 20/30: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 8558/8558 [05:50<00:00, 24.42it/s, Loss=0.0031]
   👉 Val Macro-F1: 0.9941 | Avg Train Loss: 0.0060
      🌟 模型已更新并保存！
Epoch 21/30: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 8558/8558 [05:50<00:00, 24.44it/s, Loss=0.0011]
   👉 Val Macro-F1: 0.9937 | Avg Train Loss: 0.0057
Epoch 22/30: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 8558/8558 [05:50<00:00, 24.45it/s, Loss=0.0030]
   👉 Val Macro-F1: 0.9941 | Avg Train Loss: 0.0055
Epoch 23/30: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 8558/8558 [05:49<00:00, 24.48it/s, Loss=0.0057]
   👉 Val Macro-F1: 0.9944 | Avg Train Loss: 0.0055
      🌟 模型已更新并保存！
Epoch 24/30: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 8558/8558 [05:50<00:00, 24.42it/s, Loss=0.0071]
   👉 Val Macro-F1: 0.9939 | Avg Train Loss: 0.0052
Epoch 25/30: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 8558/8558 [05:49<00:00, 24.49it/s, Loss=0.0033]
   👉 Val Macro-F1: 0.9942 | Avg Train Loss: 0.0052
Epoch 26/30: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 8558/8558 [05:49<00:00, 24.48it/s, Loss=0.0001]
   👉 Val Macro-F1: 0.9943 | Avg Train Loss: 0.0049
Epoch 27/30: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 8558/8558 [05:48<00:00, 24.53it/s, Loss=0.0001]
   👉 Val Macro-F1: 0.9942 | Avg Train Loss: 0.0048
Epoch 28/30: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 8558/8558 [05:49<00:00, 24.48it/s, Loss=0.0001]
   👉 Val Macro-F1: 0.9942 | Avg Train Loss: 0.0048

🛑 早停触发！模型在 5 轮内未提升。

============================================================
🔮 阶段 5：在独立测试集上进行最终评估 (还原真实长尾分布)
============================================================
Testing: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 2446/2446 [00:44<00:00, 55.48it/s]

                      precision    recall  f1-score   support

         NonVPN_Chat     0.9889    0.9869    0.9879     20971
        NonVPN_Email     0.9568    0.9915    0.9739      7775
NonVPN_File_Transfer     0.9965    0.9924    0.9945    100000
    NonVPN_Streaming     0.9993    0.9999    0.9996    100000
         NonVPN_VoIP     0.9926    0.9938    0.9932    100000
            VPN_Chat     0.9990    0.9981    0.9985     17245
           VPN_Email     0.9995    0.9993    0.9994      4316
   VPN_File_Transfer     0.9995    0.9993    0.9994     75618
       VPN_Streaming     0.9996    0.9999    0.9998    100000
            VPN_VoIP     1.0000    1.0000    1.0000    100000

            accuracy                         0.9971    625925
           macro avg     0.9932    0.9961    0.9946    625925
        weighted avg     0.9971    0.9971    0.9971    625925


✅ 毕设核心实验圆满完成！混淆矩阵已保存在 ./output_academic_final
"""
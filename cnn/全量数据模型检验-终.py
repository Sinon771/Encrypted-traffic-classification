import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import joblib  # 用于保存/加载 LabelEncoder

# ================= 配置 =================
CONFIG = {
    'data_dir': './processed_data_chunked',          # 原始全量数据分块目录
    'model_path': './output_academic_final/best_model.pth',  # 训练好的模型权重
    'label_encoder_path': './output_academic_final/label_encoder.pkl',  # 标签编码器保存路径（训练时需保存）
    'output_dir': './output_academic_final/eval_on_full',  # 评估结果输出目录
    'batch_size': 512,          # 推理批大小（可根据显存调整）
    'num_workers': 4,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu'
}

os.makedirs(CONFIG['output_dir'], exist_ok=True)

# ================= 加载模型和标签编码器 =================
def load_model_and_encoder():
    # 尝试加载标签编码器（如果训练时已保存）
    if os.path.exists(CONFIG['label_encoder_path']):
        le = joblib.load(CONFIG['label_encoder_path'])
        print(f"✅ 加载已保存的标签编码器，共 {len(le.classes_)} 个类别")
    else:
        # 若未保存，则从数据分块中重新拟合（需确保类别顺序与训练一致）
        print("⚠️ 未找到标签编码器文件，将从数据分块中重新拟合（请确保类别顺序与训练时一致）")
        le = LabelEncoder()
        # 扫描所有分块收集标签
        all_labels = []
        i = 0
        while os.path.exists(os.path.join(CONFIG['data_dir'], f'y_chunk_{i}.npy')):
            y_chunk = np.load(os.path.join(CONFIG['data_dir'], f'y_chunk_{i}.npy'), allow_pickle=True)
            all_labels.extend(y_chunk)
            i += 1
        le.fit(all_labels)
        print(f"拟合完成，类别: {le.classes_}")

    num_classes = len(le.classes_)

    # 定义模型结构（需与训练时完全一致）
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

    model = ResNet1D(num_classes=num_classes)
    state_dict = torch.load(CONFIG['model_path'], map_location='cpu', weights_only=True)
    model.load_state_dict(state_dict)
    model.to(CONFIG['device'])
    model.eval()
    print(f"✅ 模型加载成功，类别数: {num_classes}")

    return model, le

# ================= 逐块推理并累积混淆矩阵 =================
def evaluate_on_full_data(model, le):
    # 获取所有类别列表
    classes = le.classes_
    num_classes = len(classes)
    
    # 初始化总混淆矩阵
    total_cm = np.zeros((num_classes, num_classes), dtype=np.int64)

    # 获取所有分块ID
    chunk_ids = []
    i = 0
    while os.path.exists(os.path.join(CONFIG['data_dir'], f'y_chunk_{i}.npy')):
        chunk_ids.append(i)
        i += 1
    print(f"📦 发现 {len(chunk_ids)} 个数据分块，开始推理...")

    for cid in tqdm(chunk_ids, desc="Processing chunks"):
        # 加载当前分块
        X_chunk = np.load(os.path.join(CONFIG['data_dir'], f'X_chunk_{cid}.npy'))  # shape: (N, 1500), uint8
        y_chunk = np.load(os.path.join(CONFIG['data_dir'], f'y_chunk_{cid}.npy'), allow_pickle=True)

        # 将标签转为整数编码
        y_chunk_enc = le.transform(y_chunk)

        # 转换为 Tensor 并归一化
        X_tensor = torch.from_numpy(X_chunk).float().div_(255.0).unsqueeze(1)  # (N, 1, 1500)
        y_tensor = torch.tensor(y_chunk_enc, dtype=torch.long)

        # 创建 DataLoader 进行批量推理
        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=CONFIG['batch_size'], shuffle=False, num_workers=CONFIG['num_workers'], pin_memory=True)

        all_preds = []
        all_labels = []
        with torch.no_grad():
            for imgs, labels in loader:
                imgs = imgs.to(CONFIG['device'], non_blocking=True)
                outputs = model(imgs)
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.numpy())

        # 计算当前分块的混淆矩阵并累加
        cm_chunk = confusion_matrix(all_labels, all_preds, labels=range(num_classes))
        total_cm += cm_chunk

    return total_cm, classes

# ================= 从混淆矩阵计算指标 =================
def metrics_from_confusion_matrix(cm, classes):
    """
    根据混淆矩阵计算各类别 precision, recall, f1, 以及宏平均和加权平均。
    返回一个字典和分类报告字符串。
    """
    num_classes = len(classes)
    # 计算 TP, FP, FN
    tp = np.diag(cm)
    fp = np.sum(cm, axis=0) - tp
    fn = np.sum(cm, axis=1) - tp
    support = np.sum(cm, axis=1)

    # 防止除零
    precision = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
    recall = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
    f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)

    # 总体准确率
    accuracy = np.trace(cm) / np.sum(cm)

    # 宏平均
    macro_precision = np.mean(precision)
    macro_recall = np.mean(recall)
    macro_f1 = np.mean(f1)

    # 加权平均
    weighted_precision = np.average(precision, weights=support)
    weighted_recall = np.average(recall, weights=support)
    weighted_f1 = np.average(f1, weights=support)

    # 生成类似 classification_report 的字符串
    report = "              precision    recall  f1-score   support\n\n"
    for i, cls in enumerate(classes):
        report += f"{cls:>20}  {precision[i]:.4f}    {recall[i]:.4f}    {f1[i]:.4f}    {support[i]:d}\n"
    report += "\n"
    report += f"    accuracy                           {accuracy:.4f}    {np.sum(support):d}\n"
    report += f"   macro avg      {macro_precision:.4f}    {macro_recall:.4f}    {macro_f1:.4f}    {np.sum(support):d}\n"
    report += f"weighted avg      {weighted_precision:.4f}    {weighted_recall:.4f}    {weighted_f1:.4f}    {np.sum(support):d}\n"

    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'support': support,
        'accuracy': accuracy,
        'macro_avg': (macro_precision, macro_recall, macro_f1),
        'weighted_avg': (weighted_precision, weighted_recall, weighted_f1),
        'report_str': report
    }

# ================= 保存混淆矩阵图像 =================
def plot_confusion_matrix(cm, classes, save_path):
    plt.figure(figsize=(14, 12))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes)
    plt.title('Confusion Matrix on Full Data')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"📊 混淆矩阵已保存至: {save_path}")

# ================= 主函数 =================
def main():
    print("🔍 开始在全量原始数据上评估模型...")
    model, le = load_model_and_encoder()
    cm, classes = evaluate_on_full_data(model, le)

    print("\n📈 计算分类指标...")
    metrics = metrics_from_confusion_matrix(cm, classes)
    print("\n" + metrics['report_str'])

    # 保存分类报告
    report_path = os.path.join(CONFIG['output_dir'], 'classification_report.txt')
    with open(report_path, 'w') as f:
        f.write(metrics['report_str'])
    print(f"📄 分类报告已保存至: {report_path}")

    # 保存混淆矩阵
    cm_path = os.path.join(CONFIG['output_dir'], 'confusion_matrix_full.png')
    plot_confusion_matrix(cm, classes, cm_path)

    # 可选：保存混淆矩阵的 numpy 数组
    np.save(os.path.join(CONFIG['output_dir'], 'confusion_matrix.npy'), cm)

    print("✅ 评估完成！")

if __name__ == '__main__':
    main()

"""
(torch) root@autodl-container-c62840940c-0b4f28be:~/autodl-tmp# python 全量数据模型检验-终.py 
🔍 开始在全量原始数据上评估模型...
⚠️ 未找到标签编码器文件，将从数据分块中重新拟合（请确保类别顺序与训练时一致）
拟合完成，类别: ['NonVPN_Chat' 'NonVPN_Email' 'NonVPN_File_Transfer' 'NonVPN_Streaming'
 'NonVPN_VoIP' 'VPN_Chat' 'VPN_Email' 'VPN_File_Transfer' 'VPN_Streaming'
 'VPN_VoIP']
✅ 模型加载成功，类别数: 10
📦 发现 52 个数据分块，开始推理...
Processing chunks: 100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 52/52 [29:35<00:00, 34.14s/it]

📈 计算分类指标...

              precision    recall  f1-score   support

         NonVPN_Chat  0.8574    0.9895    0.9187    104852
        NonVPN_Email  0.7982    0.9958    0.8861    38876
NonVPN_File_Transfer  0.9969    0.9929    0.9949    10858675
    NonVPN_Streaming  0.9919    0.9999    0.9959    738889
         NonVPN_VoIP  0.9924    0.9936    0.9930    9454587
            VPN_Chat  0.9992    0.9995    0.9994    86226
           VPN_Email  0.9996    0.9999    0.9997    21581
   VPN_File_Transfer  0.9997    0.9997    0.9997    378089
       VPN_Streaming  0.9999    0.9999    0.9999    1514288
            VPN_VoIP  1.0000    1.0000    1.0000    2411236

    accuracy                           0.9946    25607299
   macro avg      0.9635    0.9971    0.9787    25607299
weighted avg      0.9947    0.9946    0.9946    25607299

📄 分类报告已保存至: ./output_academic_final/eval_on_full/classification_report.txt
📊 混淆矩阵已保存至: ./output_academic_final/eval_on_full/confusion_matrix_full.png
✅ 评估完成！
"""
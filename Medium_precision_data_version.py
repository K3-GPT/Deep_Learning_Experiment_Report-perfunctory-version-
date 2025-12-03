# Medium_precision_data_version
# 中精度 5-epoch 预计 30 min 完成

import os
import sys
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, recall_score, f1_score, confusion_matrix
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# ========== 1. 控制台重定向（追加写） ==========
os.makedirs("runs", exist_ok=True)
log_path = "runs/console_output.log"
file_stream = open(log_path, "a", encoding="utf-8")

class DualOutput:
    def __init__(self, terminal, file):
        self.terminal = terminal
        self.file = file
    def write(self, message):
        self.terminal.write(message)
        self.file.write(message)
        self.file.flush()
    def flush(self):
        self.terminal.flush()
        self.file.flush()

sys.stdout = DualOutput(sys.stdout, file_stream)
sys.stderr = DualOutput(sys.stderr, file_stream)

print("\n" + "="*80)
print(f"运行开始：{time.strftime('%Y-%m-%d %H:%M:%S')}")
print("="*80)

# ============================= 2. 设备 =============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'})")

# ============================= 3. 数据集路径 =============================
train_dir = "./train"
val_dir   = "./val"

# ============================= 4. 数据增强 =============================
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ============================= 5. 安全加载数据集 =============================
class SafeImageFolder(datasets.ImageFolder):
    def __getitem__(self, index):
        path, target = self.samples[index]
        try:
            sample = self.loader(path)
            if sample.mode != 'RGB':
                sample = sample.convert('RGB')
            if self.transform is not None:
                sample = self.transform(sample)
            if self.target_transform is not None:
                target = self.target_transform(target)
            return sample, target
        except (IOError, UnidentifiedImageError, ValueError) as e:
            print(f"Warning: skipping corrupted image {path}: {e}")
            return self.__getitem__((index + 1) % len(self.samples))

print("Loading dataset safely...")
train_dataset = SafeImageFolder(train_dir, transform=train_transform)
val_dataset   = SafeImageFolder(val_dir,   transform=val_transform)

sorted_classes = sorted(train_dataset.classes, key=lambda x: int(x))
class_to_idx   = {cls: int(cls) for cls in sorted_classes}

train_dataset.classes = sorted_classes
train_dataset.class_to_idx = class_to_idx
val_dataset.classes = sorted_classes
val_dataset.class_to_idx = class_to_idx  # 修复 ValueError

num_classes = len(sorted_classes)
print("Total classes:", num_classes)
print("Min train label:", min(label for _, label in train_dataset.samples))
print("Max train label:", max(label for _, label in train_dataset.samples))

# ============================= 6. DataLoader =============================
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=0)
val_loader   = DataLoader(val_dataset,   batch_size=64, shuffle=False, num_workers=0)

# ============================= 7. 模型（冻结 backbone） =============================
print("Loading MobileNetV3-Small...")
model = models.mobilenet_v3_small(pretrained=True)
for param in model.features.parameters():
    param.requires_grad = False
model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
model = model.to(device)

# ============================= 8. 损失 / 优化器 / 调度器 =============================
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3, weight_decay=1e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=5)

# ============================= 9. 验证函数 =============================
def evaluate(model, loader):
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            _, predicted = torch.max(outputs, 1)
            preds.extend(predicted.cpu().numpy())
            targets.extend(labels.cpu().numpy())
    acc = accuracy_score(targets, preds)
    rec = recall_score(targets, preds, average="macro", zero_division=0)
    f1  = f1_score(targets, preds, average="macro", zero_division=0)
    return acc, rec, f1, targets, preds

# ============================= 10. 指标容器 =============================
train_losses, val_accs, val_recalls, val_f1s = [], [], [], []

# ============================= 11. 正式训练（5 epoch） =============================
print("Start Training...")
start_time = time.time()
for epoch in range(1, 6):
    epoch_start = time.time()
    model.train()
    running_loss = 0.0

    loop = tqdm(enumerate(train_loader), total=len(train_loader), ncols=100)
    for i, (imgs, labels) in loop:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        loop.set_description(f"Epoch {epoch}/5")
        loop.set_postfix(loss=loss.item())

    scheduler.step()
    avg_loss = running_loss / len(train_loader)
    train_losses.append(avg_loss)

    acc, rec, f1, _, _ = evaluate(model, val_loader)
    val_accs.append(acc); val_recalls.append(rec); val_f1s.append(f1)

    epoch_time = time.time() - epoch_start
    print(f"Epoch {epoch} | Loss: {avg_loss:.4f} "
          f"| Val Acc: {acc*100:.2f}% | Val Recall: {rec*100:.2f}% | Val F1: {f1*100:.2f}%")

print("="*50)
print("Training finished!")

# ============================= 12. 保存权重 =============================
torch.save(model.state_dict(), "runs/mobilenetv3_garbage265_second.pth")
print("Model saved to runs/mobilenetv3_garbage265_second.pth")

# ============================= 13. 四合一折线图 =============================
epochs = np.arange(1, 6)
plt.figure(figsize=(10, 5))
plt.plot(epochs, train_losses, marker='o', label='Train Loss',   color='blue')
plt.plot(epochs, val_accs,    marker='s', label='Val Accuracy', color='green')
plt.plot(epochs, val_recalls, marker='^', label='Val Recall',   color='orange')
plt.plot(epochs, val_f1s,     marker='x', label='Val F1',       color='red')
plt.xlabel("Epoch"); plt.ylabel("Score / Loss")
plt.title("Training & Validation Metrics")
plt.legend(); plt.grid(True)
plt.tight_layout()
plt.savefig("runs/training_curves_second.png", dpi=300)
print("Curves saved to runs/training_curves_second.png")

# ============================= 14. Seaborn 混淆矩阵 =============================
_, _, _, all_targets, all_preds = evaluate(model, val_loader)
cm = confusion_matrix(all_targets, all_preds)
plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=sorted_classes, yticklabels=sorted_classes)
plt.title("Confusion Matrix")
plt.xlabel("Predicted"); plt.ylabel("True")
plt.tight_layout()
plt.savefig("runs/confusion_matrix_second.png", dpi=300)
print("Confusion matrix saved to runs/confusion_matrix_second.png")

# 关闭日志文件
file_stream.close()
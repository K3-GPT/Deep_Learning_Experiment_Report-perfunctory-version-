# Quick_Data_Version
# 快速 2-epoch 预计 12 min 完成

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

# ============================= 5. 安全加载函数 =============================
def safe_loader(path):
    try:
        with Image.open(path) as img:
            return img.convert("RGB")
    except (OSError, UnidentifiedImageError):
        print(f"[Warn] 跳过破损图像: {path}")
        return Image.new("RGB", (224, 224), (0, 0, 0))

# ============================= 6. 加载数据集（修复类别排序） =============================
print("Loading dataset...")
train_dataset = datasets.ImageFolder(train_dir, transform=train_transform, loader=safe_loader)
val_dataset   = datasets.ImageFolder(val_dir,   transform=val_transform,   loader=safe_loader)

sorted_classes = sorted(train_dataset.classes, key=lambda x: int(x))
class_to_idx   = {cls: int(cls) for cls in sorted_classes}

train_dataset.classes = sorted_classes
train_dataset.class_to_idx = class_to_idx
val_dataset.classes = sorted_classes
val_dataset.class_to_idx = class_to_idx

num_classes = len(sorted_classes)
print("Total classes:", num_classes)
print("Min train label:", min(label for _, label in train_dataset.samples))
print("Max train label:", max(label for _, label in train_dataset.samples))

# ============================= 7. DataLoader =============================
train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=0)
val_loader   = DataLoader(val_dataset,   batch_size=128, shuffle=False, num_workers=0)

# ============================= 8. 模型 =============================
print("Loading MobileNetV3-Small...")
model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
model = model.to(device)

# ============================= 9. 损失 / 优化器 / 调度器 =============================
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2)  # 2 epoch

# ============================= 10. 验证函数 =============================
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

# ============================= 11. 指标容器 =============================
train_losses, val_accs, val_recalls, val_f1s = [], [], [], []

# ============================= 12. 正式训练（2 epoch） =============================
print("Start Training...")
start_time = time.time()
for epoch in range(1, 3):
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
        loop.set_description(f"Epoch {epoch}/2")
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

# ============================= 13. 保存权重 =============================
torch.save(model.state_dict(), "runs/mobilenetv3_garbage265_fast.pth")
print("Model saved to runs/mobilenetv3_garbage265_fast.pth")

# ============================= 14. 四合一折线图 =============================
epochs = np.arange(1, 3)
plt.figure(figsize=(10, 5))
plt.plot(epochs, train_losses, marker='o', label='Train Loss',   color='blue')
plt.plot(epochs, val_accs,    marker='s', label='Val Accuracy', color='green')
plt.plot(epochs, val_recalls, marker='^', label='Val Recall',   color='orange')
plt.plot(epochs, val_f1s,     marker='x', label='Val F1',       color='red')
plt.xlabel("Epoch"); plt.ylabel("Score / Loss")
plt.title("Training & Validation Metrics")
plt.legend(); plt.grid(True)
plt.tight_layout()
plt.savefig("runs/training_curves_fast.png", dpi=300)
print("Curves saved to runs/training_curves_fast.png")

# ============================= 15. Seaborn 混淆矩阵 =============================
_, _, _, all_targets, all_preds = evaluate(model, val_loader)
cm = confusion_matrix(all_targets, all_preds)
plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=sorted_classes, yticklabels=sorted_classes)
plt.title("Confusion Matrix")
plt.xlabel("Predicted"); plt.ylabel("True")
plt.tight_layout()
plt.savefig("runs/confusion_matrix_fast.png", dpi=300)
print("Confusion matrix saved to runs/confusion_matrix_fast.png")

# 关闭日志文件
file_stream.close()
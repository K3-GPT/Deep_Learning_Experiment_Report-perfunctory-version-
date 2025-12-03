# Model_Validation
import torch, torchvision.transforms as T
from PIL import Image
from pathlib import Path
import os

device = 'cuda' if torch.cuda.is_available() else 'cpu'

train_dir = "./train"
class_names = sorted([d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))])
num_classes = len(class_names)  # 应该是 266
print(f"Total classes: {num_classes}")

img_path = ("./test/06d974aaaf44_1434.jpg")

transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225])
])

# 加载模型
from torchvision.models import mobilenet_v3_small
model = mobilenet_v3_small(weights=None)
model.classifier[3] = torch.nn.Linear(model.classifier[3].in_features, num_classes)  # 266
model.load_state_dict(torch.load('runs/mobilenetv3_garbage265_second.pth', map_location=device))
model.to(device).eval()

# 推理
img = Image.open(img_path).convert('RGB')
x = transform(img).unsqueeze(0).to(device)
with torch.no_grad():
    logits = model(x)
    probs = torch.softmax(logits, dim=1)
    conf, idx = torch.topk(probs[0], k=3)

#  结果
for rank, (c, i) in enumerate(zip(conf, idx), 1):
    class_id = i.item()
    class_name = class_names[class_id] if class_id < len(class_names) else f"Unknown_{class_id}"
    print(f'Top{rank}: class={class_id:3d} (name: {class_name})  confidence={c.item():.3%}')
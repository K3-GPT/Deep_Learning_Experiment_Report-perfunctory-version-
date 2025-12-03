#Loss_curve_generation
import matplotlib
matplotlib.use('Agg')  # 设置后端
import matplotlib.pyplot as plt
import numpy as np

# 训练日志中的损失数据
epoch_losses = [2.1496, 1.6523, 1.4392, 1.2518, 1.1285]
epochs = [1, 2, 3, 4, 5]

# 创建图表
plt.figure(figsize=(10, 6))
plt.plot(epochs, epoch_losses, marker='o', linewidth=2, markersize=8, color='#2E86AB')
plt.title('Training Loss vs Epochs - Garbage Classification Model', fontsize=14, fontweight='bold')
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Training Loss', fontsize=12)
plt.grid(True, alpha=0.3)
plt.xticks(epochs)

# 在每个点上显示数值
for i, (epoch, loss) in enumerate(zip(epochs, epoch_losses)):
    plt.annotate(f'{loss:.4f}', (epoch, loss), textcoords="offset points",
                xytext=(0,10), ha='center', fontsize=10)

plt.tight_layout()
plt.savefig('training_loss_curve.png', dpi=300, bbox_inches='tight')
print("Training loss curve saved as 'training_loss_curve.png'")
plt.close()  # 关闭图表释放内存

# 打印训练统计信息
print(f"初始损失: {epoch_losses[0]:.4f}")
print(f"最终损失: {epoch_losses[-1]:.4f}")
print(f"损失下降幅度: {epoch_losses[0] - epoch_losses[-1]:.4f}")
print(f"损失下降率: {(1 - epoch_losses[-1]/epoch_losses[0]) * 100:.2f}%")
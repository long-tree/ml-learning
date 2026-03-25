import torch
import torch.nn as nn
import torch.optim as optim
from datetime import datetime
import time
from torch.utils.data import DataLoader,random_split
from torch.utils.tensorboard import SummaryWriter
from torchmetrics.classification import MulticlassAccuracy, MulticlassF1Score, MulticlassPrecision, MulticlassRecall
from torchvision import datasets, transforms

def get_mean_and_std(loader):
    mean = 0.
    std = 0.
    total_images_count = 0
    
    for images, _ in loader:
        # images 形状: [batch_size, 1, 28, 28]
        batch_samples = images.size(0) # 本批次图片数量
        images = images.view(batch_samples, images.size(1), -1) # 展平像素: [batch_size, 1, 784]
        
        mean += images.mean(2).sum(0) # 累加每个通道的均值
        std += images.std(2).sum(0)   # 累加每个通道的标准差
        total_images_count += batch_samples

    mean /= total_images_count
    std /= total_images_count
    
    return mean, std

class MLPModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(start_dim=1),  
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.2),  # 防止过拟合的常用语法
            nn.Linear(hidden_size,num_classes),

        )

    def forward(self, x):
        return self.network(x)
    

# 1. 设备配置 (GPU/CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
device=torch.device('cpu')
use_cuda = device.type == "cuda"
if use_cuda:
    torch.backends.cudnn.benchmark = True

print(device)
# 2. 准备数据 (假设你已经定义了 Dataset)
train_transform = transforms.Compose([
    transforms.ToTensor(),
])
full_train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=train_transform)
train_size = int(0.8 * len(full_train_dataset))
val_size = len(full_train_dataset) - train_size
batch_size = 512
train_dataset, val_dataset = random_split(full_train_dataset, [train_size, val_size])
train_mean, train_std = get_mean_and_std(DataLoader(train_dataset, batch_size=batch_size, shuffle=False))
train_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((float(train_mean),), (float(train_std),))
])
full_train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=train_transform)
train_dataset, val_dataset = random_split(full_train_dataset, [train_size, val_size])
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=train_transform)

num_workers = 4
train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True,
    num_workers=num_workers,
    pin_memory=use_cuda,
    persistent_workers=num_workers > 0,
)
val_loader = DataLoader(
    val_dataset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=num_workers,
    pin_memory=use_cuda,
    persistent_workers=num_workers > 0,
)
test_loader = DataLoader(
    test_dataset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=num_workers,
    pin_memory=use_cuda,
    persistent_workers=num_workers > 0,
)
# 3. 定义模型、损失函数和优化器
model = MLPModel(input_size=28 * 28, hidden_size=128, num_classes=10).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
run_name = datetime.now().strftime("minist_mlp_%Y%m%d_%H%M%S")
writer = SummaryWriter(log_dir=f"runs/{run_name}")
print(f"tensorboard log_dir: runs/{run_name}")
val_accuracy_metric = MulticlassAccuracy(num_classes=10).to(device)
val_precision_metric = MulticlassPrecision(num_classes=10, average="macro").to(device)
val_recall_metric = MulticlassRecall(num_classes=10, average="macro").to(device)
val_f1_metric = MulticlassF1Score(num_classes=10, average="macro").to(device)
test_accuracy_metric = MulticlassAccuracy(num_classes=10).to(device)
test_precision_metric = MulticlassPrecision(num_classes=10, average="macro").to(device)
test_recall_metric = MulticlassRecall(num_classes=10, average="macro").to(device)
test_f1_metric = MulticlassF1Score(num_classes=10, average="macro").to(device)

num_epochs = 1000
for epoch in range(1, num_epochs + 1):
    epoch_start_time = time.time()
    model.train()
    train_loss_sum = 0.0
    train_sample_count = 0
    for images, labels in train_loader:
        images = images.to(device, non_blocking=use_cuda)
        labels = labels.to(device, non_blocking=use_cuda)

        optimizer.zero_grad()
        with torch.amp.autocast("cuda", enabled=use_cuda):
            logits = model(images)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        current_batch_size = labels.size(0)
        train_loss_sum += loss.item() * current_batch_size
        train_sample_count += current_batch_size
    model.eval()
    val_accuracy_metric.reset()
    val_precision_metric.reset()
    val_recall_metric.reset()
    val_f1_metric.reset()
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device, non_blocking=use_cuda)
            labels = labels.to(device, non_blocking=use_cuda)
            with torch.amp.autocast("cuda", enabled=use_cuda):
                logits = model(images)
            result = logits.argmax(dim=1)
            val_accuracy_metric.update(result, labels)
            val_precision_metric.update(result, labels)
            val_recall_metric.update(result, labels)
            val_f1_metric.update(result, labels)

    accuracy = val_accuracy_metric.compute()
    precision = val_precision_metric.compute()
    recall = val_recall_metric.compute()
    f1 = val_f1_metric.compute()
    train_loss = train_loss_sum / train_sample_count
    epoch_time = time.time() - epoch_start_time

    writer.add_scalar("Loss/train", train_loss, epoch)
    writer.add_scalar("Accuracy/val", accuracy.item(), epoch)
    writer.add_scalar("Precision_macro/val", precision.item(), epoch)
    writer.add_scalar("Recall_macro/val", recall.item(), epoch)
    writer.add_scalar("F1_macro/val", f1.item(), epoch)
    writer.add_scalar("Time/epoch", epoch_time, epoch)

    print(f"epoch: {epoch}")
    print(f"epoch time: {epoch_time:.4f}s")
    print(f"train loss: {train_loss:.4f}")
    print(f"val accuracy: {accuracy:.4f}")
    print(f"val macro precision: {precision:.4f}")
    print(f"val macro recall: {recall:.4f}")
    print(f"val macro f1: {f1:.4f}")

model.eval()
test_accuracy_metric.reset()
test_precision_metric.reset()
test_recall_metric.reset()
test_f1_metric.reset()
with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device, non_blocking=use_cuda)
        labels = labels.to(device, non_blocking=use_cuda)
        with torch.amp.autocast("cuda", enabled=use_cuda):
            logits = model(images)
        result = logits.argmax(dim=1)
        test_accuracy_metric.update(result, labels)
        test_precision_metric.update(result, labels)
        test_recall_metric.update(result, labels)
        test_f1_metric.update(result, labels)

test_accuracy = test_accuracy_metric.compute()
test_precision = test_precision_metric.compute()
test_recall = test_recall_metric.compute()
test_f1 = test_f1_metric.compute()

writer.add_scalar("Accuracy/test", test_accuracy.item(), num_epochs)
writer.add_scalar("Precision_macro/test", test_precision.item(), num_epochs)
writer.add_scalar("Recall_macro/test", test_recall.item(), num_epochs)
writer.add_scalar("F1_macro/test", test_f1.item(), num_epochs)

print("test result:")
print(f"test accuracy: {test_accuracy:.4f}")
print(f"test macro precision: {test_precision:.4f}")
print(f"test macro recall: {test_recall:.4f}")
print(f"test macro f1: {test_f1:.4f}")

writer.close()

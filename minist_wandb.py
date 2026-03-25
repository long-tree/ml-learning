import time
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
import wandb
from torch.utils.data import DataLoader, random_split
from torchmetrics.classification import (
    MulticlassAccuracy,
    MulticlassF1Score,
    MulticlassPrecision,
    MulticlassRecall,
)
from torchvision import datasets, transforms


torch.manual_seed(42)
#便于实验复现


def get_mean_and_std(loader):
    mean = 0.0
    std = 0.0
    total_images_count = 0

    for images, _ in loader:
        batch_samples = images.size(0)
        images = images.view(batch_samples, images.size(1), -1)
        mean += images.mean(2).sum(0)
        std += images.std(2).sum(0)
        total_images_count += batch_samples

    mean /= total_images_count
    std /= total_images_count
    return mean, std
#用于计算train的mean和std


class MLPModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes, dropout):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, x):
        return self.network(x)


CONFIG = {
    "config_name": "config",
    "device_mode": "cuda",
    "batch_size": 512,
    "hidden_size": 128,
    "num_classes": 10,
    "learning_rate": 1e-3,
    "num_epochs": 20,
    "dropout": 0.2,
    "num_workers": 1,
    "prefetch_factor": 1,
    "use_pin_memory": True,
    "use_non_blocking": True,
    "use_cudnn_benchmark": True,
}


class MNISTExperiment:
    def __init__(self, config):
        self.config = config.copy()
        self.device = self._build_device()   #禁止自动选择

        #FLAGS
        self.use_cuda = self.device.type == "cuda"
        self.pin_memory_enabled = self.use_cuda and self.config["use_pin_memory"]
        self.non_blocking_enabled = self.use_cuda and self.config["use_non_blocking"]
        self.cudnn_benchmark_enabled = self.use_cuda and self.config["use_cudnn_benchmark"]
        if self.cudnn_benchmark_enabled:
            torch.backends.cudnn.benchmark = True
        self.run_name = f"{self.config['config_name']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        #实例
        self.train_loader = None
        self.val_loader = None
        self.test_loader = None
        self.model = None
        self.criterion = None
        self.optimizer = None
        self.val_metrics = {}
        self.test_metrics = {}

    def _build_device(self):
        if "device_mode" not in self.config:
            raise KeyError("missing required config: 'device_mode'")
        if self.config["device_mode"] == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("config requires CUDA, but torch.cuda.is_available() is False")
            return torch.device("cuda")
        if self.config["device_mode"] == "cpu":
            return torch.device("cpu")
        raise ValueError("config 'device_mode' must be either 'cuda' or 'cpu'")

    
    def _build_loader(self, dataset, shuffle): #包装dataloader避免传入太多参数
        return DataLoader(
            dataset,
            batch_size=self.config["batch_size"],
            shuffle=shuffle,
            num_workers=self.config["num_workers"],
            pin_memory=self.pin_memory_enabled,
            persistent_workers=self.config["num_workers"] > 0,
            prefetch_factor=self.config["prefetch_factor"] if self.config["num_workers"] > 0 else None,
        )

    def prepare_data(self):
        # 先用 ToTensor 数据集切分并统计 train 的 mean/std，再用同一随机种子重建带 Normalize 的切分。
        base_dataset = datasets.MNIST(
            root="./data",
            train=True,
            download=True,
            transform=transforms.ToTensor(),
        )
        train_size = int(0.8 * len(base_dataset))
        val_size = len(base_dataset) - train_size
        split_generator = torch.Generator().manual_seed(42)
        train_subset, val_subset = random_split(
            base_dataset,
            [train_size, val_size],
            generator=split_generator,
        )

        train_mean, train_std = get_mean_and_std(
            DataLoader(train_subset, batch_size=self.config["batch_size"], shuffle=False)
        )

        normalized_dataset = datasets.MNIST(
            root="./data",
            train=True,
            download=True,
            transform=transforms.Compose(
                [
                    transforms.ToTensor(),
                    transforms.Normalize((train_mean.item(),), (train_std.item(),)),
                ]
            ),
        )
        split_generator = torch.Generator().manual_seed(42)
        train_dataset, val_dataset = random_split(
            normalized_dataset,
            [train_size, val_size],
            generator=split_generator,
        )
        #因为切分后是subset，不能transform，而datalaoder可以接受subset，所以切分两次，为了保持切分相同，手动设定generatro
        test_dataset = datasets.MNIST(
            root="./data",
            train=False,
            download=True,
            transform=transforms.Compose(
                [
                    transforms.ToTensor(),
                    transforms.Normalize((train_mean.item(),), (train_std.item(),)),
                ]
            ),
        )

        self.train_loader = self._build_loader(train_dataset, shuffle=True)
        self.val_loader = self._build_loader(val_dataset, shuffle=False)
        self.test_loader = self._build_loader(test_dataset, shuffle=False)

    def build_model(self):  #实例化模型的各种参数,就是init中一串none的那些
        self.model = MLPModel(
            input_size=28 * 28,
            hidden_size=self.config["hidden_size"],
            num_classes=self.config["num_classes"],
            dropout=self.config["dropout"],
        ).to(self.device)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.config["learning_rate"])
        self.val_metrics = self._build_metrics()
        self.test_metrics = self._build_metrics()

    def _build_metrics(self):
        num_classes = self.config["num_classes"]
        return {
            "accuracy": MulticlassAccuracy(num_classes=num_classes).to(self.device),
            "precision": MulticlassPrecision(num_classes=num_classes, average="macro").to(self.device),
            "recall": MulticlassRecall(num_classes=num_classes, average="macro").to(self.device),
            "f1": MulticlassF1Score(num_classes=num_classes, average="macro").to(self.device),
        }
        #torchc metrics的统计量，注意to device 因为运算都在gpu上

    def train_one_epoch(self):
        self.model.train()
        train_loss_sum = 0.0
        train_sample_count = 0

        for images, labels in self.train_loader:
            images = images.to(self.device, non_blocking=self.non_blocking_enabled)
            labels = labels.to(self.device, non_blocking=self.non_blocking_enabled)

            self.optimizer.zero_grad()
            logits = self.model(images)
            loss = self.criterion(logits, labels)
            loss.backward()
            self.optimizer.step()

            current_batch_size = labels.size(0)
            train_loss_sum += loss.item() * current_batch_size  #loss是一个平均数
            train_sample_count += current_batch_size     #为了防止不整的批次

        return train_loss_sum / train_sample_count  #返回loss

    def evaluate(self, loader, metrics): #可传参数对应val和test
        self.model.eval()
        for metric in metrics.values():
            metric.reset()

        with torch.no_grad():
            for images, labels in loader:
                images = images.to(self.device, non_blocking=self.non_blocking_enabled)
                labels = labels.to(self.device, non_blocking=self.non_blocking_enabled)
                logits = self.model(images)
                preds = logits.argmax(dim=1)
                metrics["accuracy"].update(preds, labels)
                metrics["precision"].update(preds, labels)
                metrics["recall"].update(preds, labels)
                metrics["f1"].update(preds, labels)

        return {
            "accuracy": metrics["accuracy"].compute(),
            "precision": metrics["precision"].compute(),
            "recall": metrics["recall"].compute(),
            "f1": metrics["f1"].compute(),
        }  #返回分类指标

    def log_epoch(self, epoch, train_loss, val_result, epoch_time):
        wandb.log(
            {
                "epoch": epoch,
                "train/loss": train_loss,
                "val/accuracy": val_result["accuracy"].item(),
                "val/precision_macro": val_result["precision"].item(),
                "val/recall_macro": val_result["recall"].item(),
                "val/f1_macro": val_result["f1"].item(),
                "time/epoch_seconds": epoch_time,
            },
            step=epoch,
        )

        print(f"epoch: {epoch}")
        print(f"epoch time: {epoch_time:.4f}s")
        print(f"train loss: {train_loss:.4f}")
        print(f"val accuracy: {val_result['accuracy']:.4f}")
        print(f"val macro precision: {val_result['precision']:.4f}")
        print(f"val macro recall: {val_result['recall']:.4f}")
        print(f"val macro f1: {val_result['f1']:.4f}")

    def log_test_summary(self, test_result):
        wandb.summary["test_accuracy"] = test_result["accuracy"].item()
        wandb.summary["test_precision_macro"] = test_result["precision"].item()
        wandb.summary["test_recall_macro"] = test_result["recall"].item()
        wandb.summary["test_f1_macro"] = test_result["f1"].item()

        print("test result:")
        print(f"test accuracy: {test_result['accuracy']:.4f}")
        print(f"test macro precision: {test_result['precision']:.4f}")
        print(f"test macro recall: {test_result['recall']:.4f}")
        print(f"test macro f1: {test_result['f1']:.4f}")

        #日志，分为训练中val和loss和最后的指标test

    def run(self):
        print(f"device: {self.device}")
        print(f"wandb run: {self.run_name}")
        print(f"wandb config: {dict(self.config)}")
        self.prepare_data()
        self.build_model()

        for epoch in range(1, self.config["num_epochs"] + 1):
            epoch_start_time = time.time()
            train_loss = self.train_one_epoch()
            val_result = self.evaluate(self.val_loader, self.val_metrics)
            epoch_time = time.time() - epoch_start_time
            self.log_epoch(epoch, train_loss, val_result, epoch_time)

        test_result = self.evaluate(self.test_loader, self.test_metrics)
        self.log_test_summary(test_result)
        wandb.finish()


def main():
    run_name = f"{CONFIG['config_name']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    wandb.init(project="test1", name=run_name, config=CONFIG)  #config是本地默认参数
    config = dict(wandb.config)  #便于wandb sweep接管参数
    experiment = MNISTExperiment(config=config)
    experiment.run_name = run_name
    experiment.run()


if __name__ == "__main__":
    main()

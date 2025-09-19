#!/usr/bin/env python3
"""
使用CNN和数据增强（旋转）进行手写数字识别
按照要求实现更精确的旋转数据增强方法：
对原始 16×16 像素图像进行随机旋转（左上方向-10° -5°，左下方向 +5° +10°），
采用双线性插值保持图像清晰度。
"""

import time
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import json

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    import torchvision.transforms.functional as TF
except Exception:
    print("请先安装 PyTorch：pip install torch torchvision", file=sys.stderr)
    raise

try:
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, confusion_matrix
except Exception:
    print("请先安装 scikit-learn：pip install scikit-learn", file=sys.stderr)
    raise


def load_semeion(path):
    """加载 semeion.data

    数据格式（每行）：256 个像素(0.0000/1.0000) 后接 10 个 one-hot 标签
    返回 X (N,256) float, y (N,) int
    """
    data = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            # 有时文件最后以空格或其它格式分割，确保至少 266 列
            if len(parts) < 266:
                # try ignoring trailing blanks
                continue
            vals = [float(x) for x in parts]
            pixels = vals[:256]
            labels = vals[256:256+10]
            # one-hot to index
            if sum(labels) == 0:
                # 退化情况，尝试最后 10 个整数
                lab_idx = int(parts[-10:].index('1')) if '1' in parts[-10:] else int(parts[-1])
            else:
                lab_idx = int(np.argmax(labels))
            data.append((pixels, lab_idx))

    X = np.array([d[0] for d in data], dtype=float)
    y = np.array([d[1] for d in data], dtype=int)
    return X, y


# 定义CNN模型
class DigitCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(DigitCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(128 * 2 * 2, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


def rotate_image(image, angle):
    """
    对图像进行旋转，使用双线性插值保持图像清晰度
    
    参数:
    image: 16x16的numpy数组
    angle: 旋转角度
    
    返回:
    旋转后的图像
    """
    # 转换为PyTorch张量
    image_tensor = torch.FloatTensor(image).unsqueeze(0).unsqueeze(0)  # 添加批次和通道维度
    
    # 使用双线性插值进行旋转
    rotated_tensor = TF.rotate(image_tensor, angle, interpolation=TF.InterpolationMode.BILINEAR, fill=0)
    
    # 转换回numpy数组并移除额外维度
    rotated_image = rotated_tensor.squeeze().numpy()
    
    return rotated_image


def augment_data(X, y, augment_factor=2):
    """
    对数据进行增强（按要求进行旋转处理）
    
    方法：对原始 16×16 像素图像进行随机旋转（左上方向-10° -5°，左下方向 +5° +10°），
    采用双线性插值保持图像清晰度。
    
    参数:
    X: 原始特征数据 (N, 256)
    y: 原始标签数据 (N,)
    augment_factor: 增强倍数
    
    返回:
    增强后的特征和标签数据
    """
    # 重塑为图像格式 (N, 16, 16)
    X_images = X.reshape(-1, 16, 16)
    
    # 存储增强后的数据
    augmented_X = []
    augmented_y = []
    
    # 对每个样本进行增强
    for i in range(len(X_images)):
        image = X_images[i]
        
        # 添加原始数据
        augmented_X.append(image.flatten())
        augmented_y.append(y[i])
        
        # 进行数据增强
        for _ in range(augment_factor):
            # 随机选择旋转方向
            rotation_type = np.random.choice([1, 2])
            
            if rotation_type == 1:
                # 左上旋转 (-10°到-5°)
                angle = np.random.uniform(-10, -5)
            else:
                # 左下旋转 (+5°到+10°)
                angle = np.random.uniform(5, 10)
                
            # 对图像进行旋转
            augmented_image = rotate_image(image, angle)
            augmented_X.append(augmented_image.flatten())
            augmented_y.append(y[i])
    
    return np.array(augmented_X), np.array(augmented_y)


def train_cnn_model(X_train, y_train, X_val, y_val, num_epochs=10):
    """
    训练CNN模型
    
    参数:
    X_train, y_train: 训练数据
    X_val, y_val: 验证数据
    num_epochs: 训练轮数
    
    返回:
    训练好的模型和训练历史
    """
    # 转换为PyTorch张量并重塑为CNN输入格式 (N, 1, 16, 16)
    X_train_tensor = torch.FloatTensor(X_train).reshape(-1, 1, 16, 16)
    y_train_tensor = torch.LongTensor(y_train)
    X_val_tensor = torch.FloatTensor(X_val).reshape(-1, 1, 16, 16)
    y_val_tensor = torch.LongTensor(y_val)
    
    # 创建数据加载器
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
    
    # 创建模型
    model = DigitCNN(num_classes=10)
    
    # 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # 训练历史记录
    train_losses = []
    val_accuracies = []
    
    # 训练模型
    for epoch in range(num_epochs):
        # 训练阶段
        model.train()
        running_loss = 0.0
        
        for images, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
        
        # 验证阶段
        model.eval()
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        epoch_loss = running_loss / len(train_loader)
        val_accuracy = val_correct / val_total
        
        train_losses.append(epoch_loss)
        val_accuracies.append(val_accuracy)
        
        print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss:.4f}, Validation Accuracy: {val_accuracy:.4f}')
    
    return model, train_losses, val_accuracies


def evaluate_model(model, X_test, y_test):
    """
    评估模型性能，并返回预测结果和真实标签
    """
    model.eval()
    X_test_tensor = torch.FloatTensor(X_test).reshape(-1, 1, 16, 16)
    y_test_tensor = torch.LongTensor(y_test)
    
    test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    
    y_pred = []
    y_true = []
    
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            y_pred.extend(predicted.numpy())
            y_true.extend(labels.numpy())
    
    accuracy = accuracy_score(y_true, y_pred)
    return accuracy, y_pred, y_true


def save_predictions(y_true, y_pred):
    """
    保存预测结果，用于生成混淆矩阵
    """
    results = {
        'y_true': [int(y) for y in y_true],  # 转换为Python原生int类型
        'y_pred': [int(y) for y in y_pred]   # 转换为Python原生int类型
    }
    
    with open('cnn_predictions.json', 'w') as f:
        json.dump(results, f)
    
    print("预测结果已保存到 cnn_predictions.json")


def main():
    base = Path(__file__).parent
    data_path = base / 'semeion.data'
    if not data_path.exists():
        print(f"未找到 {data_path}，请把 semeion.data 放在 {base} 下", file=sys.stderr)
        sys.exit(1)

    print('加载数据...')
    X, y = load_semeion(str(data_path))
    print(f'原始样本数: {X.shape[0]}, 特征维度: {X.shape[1]}')
    
    # 可视化部分数据增强示例
    print('生成数据增强示例...')
    # visualize_sample_augmentations(X, y)  # 注释掉未定义的函数调用
    
    # 数据增强
    print('进行数据增强（按要求进行旋转处理）...')
    print('方法：对原始 16×16 像素图像进行随机旋转（左上方向-10° -5°，左下方向 +5° +10°）')
    X_augmented, y_augmented = augment_data(X, y, augment_factor=2)
    print(f'增强后样本数: {X_augmented.shape[0]}')
    
    # 重塑为CNN输入格式 (N, 1, 16, 16)
    X_augmented = X_augmented.reshape(-1, 1, 16, 16)
    
    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X_augmented, y_augmented, test_size=0.2, random_state=42, stratify=y_augmented)
    
    # 再从训练集中划分出验证集
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train)
    
    print(f'训练集大小: {X_train.shape[0]}')
    print(f'验证集大小: {X_val.shape[0]}')
    print(f'测试集大小: {X_test.shape[0]}')
    
    # 训练CNN模型
    print('开始训练CNN模型...')
    model, train_losses, val_accuracies = train_cnn_model(X_train, y_train, X_val, y_val, num_epochs=15)
    
    # 评估模型
    print('评估模型...')
    test_accuracy, y_pred, y_true = evaluate_model(model, X_test, y_test)
    
    print(f'\nCNN模型测试准确率: {test_accuracy:.4f}')
    
    # 保存预测结果
    save_predictions(y_true, y_pred)
    
    # 保存模型
    torch.save(model.state_dict(), 'cnn_model.pth')
    print('模型已保存为 cnn_model.pth')
    
    # 显示训练历史
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(train_losses)
    plt.title('训练损失')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    
    plt.subplot(1, 2, 2)
    plt.plot(val_accuracies)
    plt.title('验证准确率')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    
    plt.tight_layout()
    plt.savefig('cnn_training_history.png')
    print('训练历史图表已保存为 cnn_training_history.png')


if __name__ == '__main__':
    main()
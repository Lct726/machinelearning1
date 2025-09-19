#!/usr/bin/env python3
"""
与scikit-learn中的kNN分类器进行比较
包括精度(ACC)、归一化互信息(NMI)和混淆熵(CEN)指标
"""

import time
import sys
from pathlib import Path
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import accuracy_score, normalized_mutual_info_score
import math

try:
    import numpy as np
except Exception:
    print("请先安装 numpy：pip install numpy", file=sys.stderr)
    raise

try:
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.model_selection import LeaveOneOut
    from sklearn.metrics import accuracy_score, normalized_mutual_info_score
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


def confusion_entropy(y_true, y_pred, num_classes):
    """
    计算混淆熵(Confusion Entropy, CEN)
    
    参数:
    y_true: 真实标签
    y_pred: 预测标签
    num_classes: 类别数量
    
    返回:
    CEN值
    """
    # 创建混淆矩阵
    cm = np.zeros((num_classes, num_classes))
    for true_label, pred_label in zip(y_true, y_pred):
        cm[true_label, pred_label] += 1
    
    # 归一化混淆矩阵
    cm_normalized = np.zeros((num_classes, num_classes))
    for i in range(num_classes):
        row_sum = np.sum(cm[i, :])
        if row_sum > 0:
            cm_normalized[i, :] = cm[i, :] / row_sum
    
    # 计算混淆熵
    cen = 0.0
    for i in range(num_classes):
        for j in range(num_classes):
            pij = cm_normalized[i, j]
            if pij > 0:  # 避免log(0)
                cen += pij * math.log(pij, 2 * num_classes)
    
    return -cen


def loo_knn_sklearn(X, y, k):
    """
    使用scikit-learn和留一法验证kNN
    
    参数:
    X: 特征矩阵
    y: 标签向量
    k: k近邻参数
    
    返回:
    (预测标签, 运行时间)
    """
    knn = KNeighborsClassifier(n_neighbors=k)
    loo = LeaveOneOut()
    
    y_pred = []
    t0 = time.time()
    
    for train_index, test_index in loo.split(X):
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y[train_index], y[test_index]
        
        knn.fit(X_train, y_train)
        pred = knn.predict(X_test)
        y_pred.append(pred[0])
    
    t1 = time.time()
    return np.array(y_pred), t1 - t0


def main():
    base = Path(__file__).parent
    data_path = base / 'semeion.data'
    if not data_path.exists():
        print(f"未找到 {data_path}，请把 semeion.data 放在 {base} 下", file=sys.stderr)
        sys.exit(1)

    print('加载数据...')
    X, y = load_semeion(str(data_path))
    print(f'样本数: {X.shape[0]}, 特征维度: {X.shape[1]}')
    
    num_classes = len(np.unique(y))
    print(f'类别数: {num_classes}')

    ks = [5, 9, 13]
    results = {}
    
    for k in ks:
        print(f'\n运行 scikit-learn LOO kNN (k={k}) ...')
        y_pred, elapsed_time = loo_knn_sklearn(X, y, k)
        
        # 计算评估指标
        acc = accuracy_score(y, y_pred)
        nmi = normalized_mutual_info_score(y, y_pred)
        cen = confusion_entropy(y, y_pred, num_classes)
        
        results[k] = (acc, nmi, cen, elapsed_time)
        print(f'k={k}:')
        print(f'  精度(ACC) = {acc:.4%}')
        print(f'  归一化互信息(NMI) = {nmi:.4f}')
        print(f'  混淆熵(CEN) = {cen:.4f}')
        print(f'  耗时 = {elapsed_time:.2f}s')

    print('\n总结:')
    print('  k\tACC\t\tNMI\t\tCEN\t\t耗时(s)')
    print('  --------------------------------------------------------')
    for k in ks:
        acc, nmi, cen, dt = results[k]
        print(f'  {k}\t{acc:.4%}\t\t{nmi:.4f}\t\t{cen:.4f}\t\t{dt:.2f}')


if __name__ == '__main__':
    main()
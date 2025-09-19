#!/usr/bin/env python3
import time#记录程序的运行时间
import sys# 模块处理错误输出和程序退出
from pathlib import Path#文件路径路径处理

try:
    import numpy as np
except Exception:
    print("请先安装 numpy：pip install numpy", file=sys.stderr)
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


def loo_knn_accuracy(X, y, k):
    """使用留一交叉验证计算 kNN 精度

    直接向量化：对每个样本 i，计算它与其他样本的欧氏距离并选取 k 最近邻。
    """
    n = X.shape[0]    #数据集的个数
    correct = 0

    # 预先计算平方和以加速欧氏距离
    X2 = np.sum(X * X, axis=1)

    for i in range(n):
        xi = X[i]
        yi = y[i]
        # distances^2 = x^2 + X2 - 2*x@X.T
        d2 = X2 + np.sum(xi*xi) - 2 * (X @ xi)
        d2[i] = np.inf  # 忽略自身

        nn_idx = np.argpartition(d2, k)[:k]
        nn_labels = y[nn_idx]
        # 投票
        vals, counts = np.unique(nn_labels, return_counts=True)
        max_count = counts.max()
        candidates = vals[counts == max_count]
        if len(candidates) == 1:
            pred = candidates[0]
        else:
            # 平票：选择这些候选中距离最近的
            # 找候选中最小距离的索引
            cand_set = set(candidates.tolist())
            cand_idxs = [idx for idx in nn_idx if y[idx] in cand_set]
            if len(cand_idxs) == 0:
                pred = candidates[0]
            else:
                pred = y[min(cand_idxs, key=lambda j: d2[j])]

        if pred == yi:
            correct += 1

    return correct / n


def main():
    base = Path(__file__).parent
    data_path = base / 'semeion.data'
    if not data_path.exists():
        print(f"未找到 {data_path}，请把 semeion.data 放在 {base} 下", file=sys.stderr)
        sys.exit(1)

    print('加载数据...')
    X, y = load_semeion(str(data_path))
    print(f'样本数: {X.shape[0]}, 特征维度: {X.shape[1]}')

    ks = [5, 9, 13]
    results = {}
    for k in ks:
        print(f'运行 LOO kNN (k={k}) ...')
        t0 = time.time()
        acc = loo_knn_accuracy(X, y, k)
        t1 = time.time()
        results[k] = (acc, t1 - t0)
        print(f'k={k}: 精度={acc:.4%}, 耗时={t1-t0:.2f}s')

    print('\n总结:')
    for k in ks:
        acc, dt = results[k]
        print(f'  k={k} -> 精度 {acc:.4%}, 耗时 {dt:.2f}s')


if __name__ == '__main__':
    main()

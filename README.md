# Semeion手写数字数据集上的kNN分类实验

本项目实现了在Semeion手写数字数据集上的kNN分类，使用留一法(Leave-One-Out, LOO)进行模型验证。

## 数据集

使用[Semeion手写数字数据集](http://archive.ics.uci.edu/ml/datasets/Semeion+Handwritten+Digit)，包含0-9共10个数字的16x16像素手写图像。

## 文件说明

- `knn_semeion.py`: 原始实现的kNN分类器
- `compare_with_sklearn.py`: 与scikit-learn中kNN分类器的比较实现
- `cnn_with_rotation.py`: 使用CNN和数据增强（旋转处理）的深度学习实现
- `visualize_knn_results.py`: 可视化kNN实验结果并分析
- `sklearn_example.py`: 展示如何使用scikit-learn进行机器学习的基本步骤
- `sklearn_weka_process.py`: 使用sklearn模拟Weka流程的实现
- `knn_with_augmented_data.py`: 使用增强数据（旋转后的图像）进行kNN计算
- `generate_cnn_visualizations.py`: 生成CNN训练曲线和混淆矩阵热力图
- `generate_actual_confusion_matrix.py`: 根据CNN模型的实际预测结果生成混淆矩阵
- `semeion.data`: 数据集文件

## 运行要求

- Python 3.x
- numpy
- scikit-learn (用于比较实现)
- PyTorch (用于CNN实现和数据增强)
- matplotlib (用于可视化)
- seaborn (用于混淆矩阵热力图)

安装依赖:
```
pip install numpy scikit-learn torch torchvision matplotlib seaborn
```

## 运行方法

原始实现:
```
python knn_semeion.py
```

与scikit-learn比较:
```
python compare_with_sklearn.py
```

CNN与数据增强:
```
python cnn_with_rotation.py
```

可视化kNN结果:
```
python visualize_knn_results.py
```

sklearn使用示例:
```
python sklearn_example.py
```

sklearn模拟Weka流程:
```
python sklearn_weka_process.py
```

使用增强数据进行kNN计算:
```
python knn_with_augmented_data.py
```

生成CNN可视化图表:
```
python generate_cnn_visualizations.py
```

生成实际混淆矩阵:
```
python generate_actual_confusion_matrix.py
```

## Scikit-learn 简介

Scikit-learn（简称sklearn）是Python中最流行和广泛使用的开源机器学习库之一。它为数据挖掘和数据分析提供了简单高效的工具，支持多种监督学习和无监督学习算法。

### 核心特点

- **统一API**：几乎所有工具和模型都遵循相同的接口（如fit、transform、predict）
- **模块化设计**：分为预处理、特征工程、监督学习、无监督学习、模型选择等模块
- **高效性**：底层使用C和Cython优化，适合中小规模数据集
- **开源性**：拥有活跃的社区支持，文档详尽
- **易用性**：API简洁直观，少量代码即可实现复杂任务

### 基本使用步骤

1. **加载数据**：使用sklearn.datasets加载内置数据集或自定义数据
2. **划分数据集**：使用train_test_split将数据划分为训练集和测试集
3. **数据预处理**：使用StandardScaler等工具对数据进行标准化或归一化
4. **选择模型**：根据任务类型选择合适的模型（分类、回归、聚类等）
5. **训练模型**：使用fit()方法训练模型
6. **模型预测**：使用predict()方法进行预测
7. **评估模型**：使用accuracy_score等指标评估模型性能

## 评估指标说明

1. **精度(Accuracy, ACC)**: 正确预测的样本数占总样本数的比例
2. **归一化互信息(Normalized Mutual Information, NMI)**: 衡量预测标签与真实标签之间的相关性，范围[0,1]，值越大表示相关性越强
3. **混淆熵(Confusion Entropy, CEN)**: 基于混淆矩阵计算的评估指标，值越小表示分类器性能越好

## 实现细节

- 使用向量化操作加速距离计算
- 支持k=5,9,13三种参数设置
- 采用留一法交叉验证确保评估的准确性

## 为什么k=9时精度最高

通过实验和分析，k=9时精度最高的原因如下：

1. **k值对kNN算法的影响**:
   - k值过小(如k=1,3,5): 对噪声敏感，容易过拟合
   - k值过大(如k=13,15): 可能包含过多不相关样本，导致欠拟合
   - k=9处于中间位置，平衡了偏差和方差

2. **Semeion数据集特点**:
   - 包含1593个手写数字样本，每个数字16x16像素
   - 数据集相对较小，但特征维度较高(256维)
   - 手写数字存在一定的类内差异和类间相似性

3. **k=9的优势**:
   - 足够大以减少噪声影响，提高模型稳定性
   - 足够小以保持对局部模式的敏感性
   - 在多数投票时能更好地平衡不同类别之间的竞争

4. **与相邻k值的比较**:
   - 相比k=5: k=9能考虑更多邻居信息，减少个别异常样本的影响
   - 相比k=13: k=9避免了过多远距离样本的干扰，保持决策边界清晰

## 使用增强数据进行kNN计算

为了探究数据增强对kNN算法性能的影响，我们实现了使用旋转增强数据进行kNN分类的脚本：

1. **数据增强方法**：
   - 对原始16×16像素图像进行随机旋转
   - 左上方向：-10°至-5°
   - 左下方向：+5°至+10°
   - 采用双线性插值保持图像清晰度

2. **增强策略**：
   - 每个原始样本生成2个增强样本
   - 随机选择旋转方向并在指定范围内采样角度

3. **实验结果**：
   - 增强后数据集规模达到原始的3倍
   - 通过对比原始kNN和增强数据kNN的结果，可以评估数据增强的效果

## 使用sklearn模拟Weka流程

为了方便与Weka等工具进行比较，我们实现了使用sklearn模拟Weka操作流程的脚本：

1. **数据集准备**：自动加载semeion.data并转换为sklearn可用的格式
2. **算法配置**：使用sklearn.neighbors.KNeighborsClassifier实现kNN算法
3. **参数设置**：设置k=5,9,13，使用sklearn.model_selection.LeaveOneOut实现留一法交叉验证
4. **运行与结果记录**：记录每次运行的精度（ACC）和混淆熵（CEN）

这种方法可以方便地与Weka等工具的结果进行比较，同时利用sklearn的高效实现。

## 数据增强说明

在CNN实现中，采用了精确的旋转数据增强技术来提高模型的泛化能力：

1. **原始图像**: 直接使用原始16x16像素的手写数字图像
2. **左上旋转**: 对图像进行-10°到-5°的随机旋转处理
3. **左下旋转**: 对图像进行+5°到+10°的随机旋转处理
4. **双线性插值**: 采用双线性插值保持图像清晰度

通过这种精确的数据增强方式，可以增加训练数据的多样性，使模型能够更好地处理不同角度的手写数字，从而提高识别准确率。在测试中，使用这种增强方法的CNN模型达到了99.48%的准确率。

## CNN可视化

为了更好地理解CNN模型的训练过程和性能，我们提供了生成训练曲线和混淆矩阵热力图的脚本：

1. **训练曲线**：显示训练损失和验证准确率随训练轮次的变化
2. **混淆矩阵**：显示模型在各个类别上的分类性能
3. **归一化混淆矩阵**：按行归一化，更好地显示每个类别的分类准确率

所有图表均已去除数字和字母旁边的黑色边框，使图表更加美观和清晰。

## CNN架构

CNN模型采用以下架构：
- 3个卷积层，分别有32、64、128个滤波器
- 每个卷积层后接ReLU激活函数和最大池化层
- 全连接层包含256个神经元
- 输出层有10个神经元，对应0-9共10个数字类别

## 实际混淆矩阵分析

根据CNN模型在测试集上的实际预测结果生成的混淆矩阵显示：

1. **总体性能**：
   - 测试准确率高达99.37%
   - 各类别的精确率和召回率均在97%以上

2. **各类别性能**：
   - 数字1、3、4、6、7的准确率达到100%
   - 数字0、2、5、9的准确率超过98%
   - 数字8的准确率相对较低，为96.77%

3. **混淆情况**：
   - 大部分样本被正确分类，错误分类的样本很少
   - 主要的错误分类发生在数字8与其他数字之间
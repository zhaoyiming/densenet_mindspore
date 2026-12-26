# DenseNet · MindSpore

[English](readme.md) · **简体中文**

使用 MindSpore 实现两种面向 CIFAR-10 的 DenseNet 结构，增长率均为 **k = 12**。

| 模型 | 深度 | 源码 |
| --- | --- | --- |
| DenseNet | 40 | [model.py](model.py) |
| DenseNet-BC | 100 | [model_bc.py](model_bc.py) |

## 训练与评估

1. 在 [dataset.py](dataset.py) 中核对 CIFAR-10 二进制数据目录，在 [paramter.py](paramter.py) 中设置超参数。
2. [train.py](train.py) 默认载入 40 层模型，通过 MoXing 复制数据与训练产物。请在相应环境中指定输入和输出路径。
3. [eval.py](eval.py) 默认读取 `cifar10/best_model.ckpt`。评估前请确认模型结构与权重一致。

```bash
python train.py --data_url "$DATA_URL" --train_url "$TRAIN_URL"
```

在 Linux x86-64 和 Python 3.11 环境下运行 `python -m pip install mindspore==2.7.0`，再执行 `python smoke.py`。40 层模型应为一张模拟图片输出 10 个有限值，无需 MoXing、数据集或权重。

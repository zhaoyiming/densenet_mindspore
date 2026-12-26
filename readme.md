# DenseNet · MindSpore

**English** · [简体中文](README_zh.md)

Two DenseNet architectures for CIFAR-10 in MindSpore. Both use growth rate **k = 12**.

| Model | Depth | Source |
| --- | --- | --- |
| DenseNet | 40 | [model.py](model.py) |
| DenseNet-BC | 100 | [model_bc.py](model_bc.py) |

## Training and evaluation

1. Check [dataset.py](dataset.py) for the binary CIFAR-10 directory layout and [paramter.py](paramter.py) for hyperparameters.
2. [train.py](train.py) imports the 40-layer model and uses MoXing to copy data and outputs. In a matching environment, supply both storage locations.
3. [eval.py](eval.py) looks for `cifar10/best_model.ckpt`. Match the architecture and checkpoint before evaluation.

```bash
python train.py --data_url "$DATA_URL" --train_url "$TRAIN_URL"
```

For a CPU check on Linux x86-64 with Python 3.11, run `python -m pip install mindspore==2.7.0` and `python smoke.py`. The 40-layer model should produce ten finite logits for one synthetic image. This check needs no MoXing service, data or checkpoint.

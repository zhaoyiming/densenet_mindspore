"""One forward pass on synthetic CIFAR-shaped input."""
import numpy as np
import mindspore as ms
from model import DenseNet

ms.set_context(mode=ms.PYNATIVE_MODE, device_target='CPU')
np.random.seed(42)
model = DenseNet()
model.set_train(False)
output = model(ms.Tensor(np.ones((1, 3, 32, 32), dtype=np.float32))).asnumpy()
assert output.shape == (1, 10) and np.isfinite(output).all()
print(output.shape)

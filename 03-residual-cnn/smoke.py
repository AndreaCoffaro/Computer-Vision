import numpy as np
from src.model import build_residual_cnn
from src.config import CLASS_NAMES

model = build_residual_cnn(len(CLASS_NAMES))
x = np.zeros((1, *model.input_shape[1:]), dtype=np.float32)
y = model(x, training=False).numpy()
assert y.shape == (1, 21)
assert np.isfinite(y).all() and (y >= 0).all() and np.isclose(y.sum(), 1)
print("OK: distribuzione su 21 classi")

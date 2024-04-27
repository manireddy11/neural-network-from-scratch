import numpy as np

from nn.layers import Dense
from nn.losses import MSELoss


def test_dense_input_gradient_numerical():
    rng = np.random.default_rng(0)
    np.random.seed(0)
    layer = Dense(3, 4)
    x = rng.normal(size=(5, 3))
    target = rng.normal(size=(5, 4))
    loss_fn = MSELoss()
    out = layer.forward(x)
    loss_fn.forward(out, target)
    grad_x = layer.backward(loss_fn.backward())
    eps = 1e-5
    dx = np.zeros_like(x)
    for i in range(x.shape[0]):
        for j in range(x.shape[1]):
            xp = x.copy()
            xp[i, j] += eps
            xm = x.copy()
            xm[i, j] -= eps
            dp = loss_fn.forward(layer.forward(xp), target)
            dm = loss_fn.forward(layer.forward(xm), target)
            dx[i, j] = (dp - dm) / (2 * eps)
    assert np.allclose(grad_x, dx, atol=1e-5)

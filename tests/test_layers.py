import numpy as np

from nn.layers import Dense


def test_dense_forward_shape():
    np.random.seed(0)
    layer = Dense(4, 3)
    x = np.random.randn(8, 4)
    out = layer.forward(x)
    assert out.shape == (8, 3)


def test_dense_backward_grad_shapes():
    np.random.seed(0)
    layer = Dense(4, 3)
    x = np.random.randn(8, 4)
    layer.forward(x)
    grad_in = layer.backward(np.ones((8, 3)))
    assert grad_in.shape == x.shape
    assert layer.dW is not None and layer.dW.shape == (4, 3)
    assert layer.db is not None and layer.db.shape == (3,)


def test_dense_bias_has_no_input_effect_after_init():
    np.random.seed(0)
    layer = Dense(2, 2)
    x = np.zeros((1, 2))
    out = layer.forward(x)
    assert np.allclose(out, layer.b)

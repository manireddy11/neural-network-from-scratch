import numpy as np

from nn.activations import ReLU, Sigmoid, Softmax, Tanh, get_activation


def test_relu_forward_backward():
    act = ReLU()
    x = np.array([[-1.0, 2.0], [0.5, -0.5]])
    out = act.forward(x)
    assert np.allclose(out, [[0.0, 2.0], [0.5, 0.0]])
    assert np.allclose(act.backward(np.ones_like(x)), [[0.0, 1.0], [1.0, 0.0]])


def test_sigmoid_range():
    out = Sigmoid().forward(np.array([-10.0, 0.0, 10.0]))
    assert np.allclose(out, [0.0, 0.5, 1.0], atol=1e-4)


def test_tanh_matches_numpy():
    x = np.linspace(-2, 2, 9)
    assert np.allclose(Tanh().forward(x), np.tanh(x))


def test_softmax_sums_to_one():
    out = Softmax().forward(np.array([[1.0, 2.0, 3.0], [-1.0, 0.0, 1.0]]))
    assert np.allclose(out.sum(axis=1), [1.0, 1.0])


def test_get_activation_unknown():
    try:
        get_activation("nope")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")

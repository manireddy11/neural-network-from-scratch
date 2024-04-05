import numpy as np


class ReLU:
    """Rectified Linear Unit activation."""

    def __init__(self):
        self.mask = None

    def forward(self, x):
        self.mask = x > 0
        return x * self.mask

    def backward(self, grad):
        return grad * self.mask


class Sigmoid:
    """Logistic sigmoid activation."""

    def __init__(self):
        self.out = None

    def forward(self, x):
        self.out = 1.0 / (1.0 + np.exp(-x))
        return self.out

    def backward(self, grad):
        return grad * self.out * (1.0 - self.out)

class Tanh:
    """Hyperbolic tangent activation."""

    def __init__(self):
        self.out = None

    def forward(self, x):
        self.out = np.tanh(x)
        return self.out

    def backward(self, grad):
        return grad * (1.0 - self.out ** 2)


class Softmax:
    """Row-wise softmax with numerical stability."""

    def __init__(self):
        self.out = None

    def forward(self, x):
        shifted = x - x.max(axis=1, keepdims=True)
        exp = np.exp(shifted)
        self.out = exp / exp.sum(axis=1, keepdims=True)
        return self.out

    def backward(self, grad):
        dot = np.sum(grad * self.out, axis=1, keepdims=True)
        return self.out * (grad - dot)

_REGISTRY = {"relu": ReLU, "sigmoid": Sigmoid, "tanh": Tanh, "softmax": Softmax}


def get_activation(name):
    """Return a new activation instance by name."""
    key = name.lower()
    if key not in _REGISTRY:
        raise ValueError(f"unknown activation: {name!r}")
    return _REGISTRY[key]()

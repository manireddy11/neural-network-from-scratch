import numpy as np


class Sequential:
    """Simple feed-forward container that chains layers."""

    def __init__(self, layers=None):
        self.layers = list(layers) if layers else []

    def add(self, layer):
        self.layers.append(layer)
        return self

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def predict(self, x):
        return np.argmax(self.forward(x), axis=1)

    def backward(self, grad):
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

import numpy as np


class SGD:
    """Stochastic gradient descent with optional momentum and weight decay."""

    def __init__(self, lr=0.01, momentum=0.9, weight_decay=0.0):
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.velocities = {}

    def step(self, layers):
        for i, layer in enumerate(layers):
            if not hasattr(layer, "params"):
                continue
            for j, (p, g) in enumerate(zip(layer.params(), layer.grads())):
                if self.weight_decay:
                    g = g + self.weight_decay * p
                key = (i, j)
                prev = self.velocities.get(key)
                if self.momentum and prev is not None:
                    v = self.momentum * prev + g
                else:
                    v = g
                self.velocities[key] = v
                p -= self.lr * v

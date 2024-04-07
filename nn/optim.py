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

class Adam:
    """Adam optimizer with bias correction."""

    def __init__(self, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.m = {}
        self.v = {}
        self.t = 0

    def step(self, layers):
        self.t += 1
        for i, layer in enumerate(layers):
            if not hasattr(layer, "params"):
                continue
            for j, (p, g) in enumerate(zip(layer.params(), layer.grads())):
                if self.weight_decay:
                    g = g + self.weight_decay * p
                key = (i, j)
                m = self.m.get(key, np.zeros_like(p))
                v = self.v.get(key, np.zeros_like(p))
                m = self.beta1 * m + (1 - self.beta1) * g
                v = self.beta2 * v + (1 - self.beta2) * (g ** 2)
                self.m[key] = m
                self.v[key] = v
                m_hat = m / (1 - self.beta1 ** self.t)
                v_hat = v / (1 - self.beta2 ** self.t)
                p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

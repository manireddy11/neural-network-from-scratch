import numpy as np


class MSELoss:
    """Mean squared error loss."""

    def __init__(self):
        self.diff = None
        self.n = None

    def forward(self, y_pred, y_true):
        self.diff = y_pred - y_true
        self.n = y_pred.shape[0]
        return float(np.mean(self.diff ** 2))

    def backward(self):
        return 2.0 * self.diff / self.n

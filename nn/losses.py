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

class CrossEntropyLoss:
    """Softmax cross-entropy loss operating on raw logits."""

    def __init__(self):
        self.probs = None
        self.y_true = None

    def forward(self, logits, y_true):
        shifted = logits - logits.max(axis=1, keepdims=True)
        log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        self.probs = np.exp(log_probs)
        self.y_true = y_true
        n = logits.shape[0]
        self.n = n
        return float(-log_probs[np.arange(n), y_true].mean())

    def backward(self):
        grad = self.probs.copy()
        grad[np.arange(self.n), self.y_true] -= 1.0
        return grad / self.n

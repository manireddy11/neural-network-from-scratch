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

    def fit(self, x_train, y_train, loss_fn, optimizer, epochs=100,
            batch_size=32, x_val=None, y_val=None, verbose=False):
        history = {"train_loss": [], "val_loss": [], "val_acc": []}
        n = x_train.shape[0]
        rng = np.random.default_rng(0)
        for epoch in range(1, epochs + 1):
            order = rng.permutation(n)
            epoch_loss = 0.0
            for start in range(0, n, batch_size):
                idx = order[start:start + batch_size]
                logits = self.forward(x_train[idx])
                epoch_loss += loss_fn.forward(logits, y_train[idx]) * len(idx)
                self.backward(loss_fn.backward())
                optimizer.step(self.layers)
            history["train_loss"].append(epoch_loss / n)
            if x_val is not None:
                val_logits = self.forward(x_val)
                history["val_loss"].append(loss_fn.forward(val_logits, y_val))
                history["val_acc"].append(float(np.mean(np.argmax(val_logits, axis=1) == y_val)))
            if verbose and (epoch == 1 or epoch % 10 == 0 or epoch == epochs):
                print(f"epoch {epoch:3d} | train_loss {history['train_loss'][-1]:.4f}")
        return history

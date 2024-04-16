import numpy as np

from data.synthetic import make_moons
from nn.activations import ReLU
from nn.layers import Dense
from nn.losses import CrossEntropyLoss
from nn.model import Sequential
from nn.optim import SGD


def build_model(hidden=16, seed=0):
    np.random.seed(seed)
    return Sequential([
        Dense(2, hidden),
        ReLU(),
        Dense(hidden, 2),
    ])


if __name__ == "__main__":
    X, y = make_moons(n_samples=400, noise=0.1, seed=42)
    model = build_model()
    model.fit(X, y, CrossEntropyLoss(), SGD(lr=0.1, momentum=0.9), epochs=200, verbose=True)

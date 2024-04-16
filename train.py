import argparse
import numpy as np

from data.synthetic import make_blobs, make_moons, split_train_val
from nn.activations import ReLU
from nn.layers import Dense
from nn.losses import CrossEntropyLoss
from nn.model import Sequential
from nn.optim import Adam


def parse_args():
    parser = argparse.ArgumentParser(description="Train a NumPy MLP on synthetic data")
    parser.add_argument("--dataset", choices=["moons", "blobs"], default="moons")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--hidden", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_dataset(name, seed=42):
    if name == "moons":
        return make_moons(n_samples=400, noise=0.1, seed=seed)
    return make_blobs(n_samples=300, centers=3, seed=seed)


def build_model(hidden=16, seed=0):
    np.random.seed(seed)
    return Sequential([
        Dense(2, hidden),
        ReLU(),
        Dense(hidden, 2),
    ])


def train_model(args, verbose=False):
    X, y = load_dataset(args.dataset, seed=args.seed)
    X_train, y_train, X_val, y_val = split_train_val(X, y, val_ratio=0.2, seed=args.seed)
    model = build_model(hidden=args.hidden, seed=args.seed)
    optimizer = Adam(lr=args.lr)
    history = model.fit(
        X_train, y_train, CrossEntropyLoss(), optimizer,
        epochs=args.epochs, batch_size=args.batch_size,
        x_val=X_val, y_val=y_val, verbose=verbose,
    )
    return model, history, (X_train, y_train, X_val, y_val)


def main():
    args = parse_args()
    model, history, data = train_model(args, verbose=True)
    print(f"final validation accuracy: {history['val_acc'][-1]:.3f}")


if __name__ == "__main__":
    main()

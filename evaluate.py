import numpy as np

from nn.losses import CrossEntropyLoss
from train import parse_args, train_model


def evaluate(model, X, y, loss_fn):
    logits = model.forward(X)
    loss = loss_fn.forward(logits, y)
    acc = float(np.mean(np.argmax(logits, axis=1) == y))
    return loss, acc


def main():
    args = parse_args()
    model, _, (_, _, X_val, y_val) = train_model(args)
    loss, acc = evaluate(model, X_val, y_val, CrossEntropyLoss())
    print(f"validation loss: {loss:.4f}")
    print(f"validation accuracy: {acc:.3f}")


if __name__ == "__main__":
    main()

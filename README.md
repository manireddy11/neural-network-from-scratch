# Neural Network From Scratch

A small feed-forward neural network built from scratch with **NumPy** only:
dense layers, activations, losses, optimizers and a mini-batch training loop.

## Features

- `nn.layers.Dense` with He/Xavier initialization and forward/backward passes
- `nn.activations`: ReLU, Sigmoid, Tanh, Softmax
- `nn.losses`: MSE, softmax Cross-Entropy (expects logits)
- `nn.optim`: SGD (momentum, weight decay) and Adam
- `nn.model.Sequential`: `add`, `forward`, `backward`, `predict`, `fit`
- Synthetic datasets: two moons and Gaussian blobs

## Project structure

```
nn/            model, layers, activations, losses, optimizers
data/          synthetic datasets and train/val split
tests/         pytest unit and gradient-check tests
notebooks/     experiment notes
train.py       training CLI
evaluate.py    evaluation CLI
```

## Quickstart

```bash
pip install -r requirements.txt

# train on make_moons (default: 200 epochs, hidden=16, lr=0.05, Adam)
python train.py --dataset moons --epochs 200

# evaluate
python evaluate.py --dataset moons
```

Expected result on `make_moons`: validation accuracy around **0.97–0.98**.

## Tests

```bash
pytest -q
```

## Notes

`CrossEntropyLoss` applies softmax internally, so the final layer should output
raw logits (no `Softmax` layer before the loss).

## License

MIT

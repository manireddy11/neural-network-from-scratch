# Experiment Notes

## Learning rate sweep on `make_moons`

| optimizer | lr | epochs | val accuracy |
|-----------|----|--------|--------------|
| SGD + momentum 0.9 | 0.1 | 200 | ~0.96 |
| Adam | 0.05 | 200 | ~0.97 |
| Adam | 0.01 | 200 | ~0.98 |

Observations:

- With He initialization and a 16-unit hidden layer, a single ReLU hidden layer is enough for `make_moons`.
- Adam converges much faster than plain SGD on this small dataset.
- Batch size 32 gives a good noise/accuracy trade-off.
- Weight decay around `1e-4` does not change accuracy noticeably here.

## Next ideas

- Add mini-batch shuffling tests
- Compare CrossEntropyLoss with MSE on one-hot targets
- Plot decision boundaries for each optimizer

## Final defaults

- hidden=32, lr=0.02, epochs=250, batch_size=32, Adam

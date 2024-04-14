import numpy as np


def make_moons(n_samples=400, noise=0.1, seed=42):
    """Two interleaving half-circles."""
    rng = np.random.default_rng(seed)
    n_out = n_samples // 2
    n_in = n_samples - n_out
    t_out = np.linspace(0, np.pi, n_out)
    t_in = np.linspace(0, np.pi, n_in)
    outer = np.column_stack([np.cos(t_out), np.sin(t_out)])
    inner = np.column_stack([1 - np.cos(t_in), 0.5 - np.sin(t_in)])
    X = np.vstack([outer, inner])
    y = np.hstack([np.zeros(n_out, dtype=int), np.ones(n_in, dtype=int)])
    X = X + rng.normal(scale=noise, size=X.shape)
    perm = rng.permutation(n_samples)
    return X[perm], y[perm]


def make_blobs(n_samples=300, n_features=2, centers=3, cluster_std=0.6, seed=42):
    """Gaussian blobs for quick classification experiments."""
    rng = np.random.default_rng(seed)
    centers_arr = rng.uniform(-3, 3, size=(centers, n_features))
    per_center = n_samples // centers
    X, y = [], []
    for i in range(centers):
        count = per_center + (1 if i < n_samples % centers else 0)
        X.append(centers_arr[i] + rng.normal(scale=cluster_std, size=(count, n_features)))
        y.append(np.full(count, i, dtype=int))
    X = np.vstack(X)
    y = np.hstack(y)
    perm = rng.permutation(n_samples)
    return X[perm], y[perm]


def one_hot(y, n_classes):
    out = np.zeros((len(y), n_classes))
    out[np.arange(len(y)), y] = 1.0
    return out

def split_train_val(X, y, val_ratio=0.2, seed=42):
    """Shuffle and split arrays into train and validation parts."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X))
    n_val = int(len(X) * val_ratio)
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    return X[train_idx], y[train_idx], X[val_idx], y[val_idx]

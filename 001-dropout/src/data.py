"""
Data pipeline for the Dropout reproduction.

We use sklearn's bundled `digits` dataset (8x8 grayscale handwritten digits,
1797 samples, no download required) rather than full MNIST, to keep this
self-contained and fast. To reproduce the paper's central claim -- that
dropout reduces overfitting -- we need a setting where the baseline network
actually overfits. A 1797-sample dataset with a small MLP mostly doesn't
overfit badly, so we:

  1. Deliberately restrict the training set to a small subset (default 300
     samples) relative to network capacity, and
  2. Use a network wide enough (default 256 hidden units per layer) that it
     can memorize that subset.

This mirrors the paper's own framing: dropout matters most when a network
has enough capacity to memorize its training data.
"""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


def load_data(train_size=300, seed=0):
    digits = load_digits()
    X, y = digits.data, digits.target  # X: (1797, 64), y: (1797,)

    # Normalize to [0, 1]
    X = X / 16.0

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, train_size=train_size, random_state=seed, stratify=y
    )

    n_classes = 10
    y_train_onehot = np.eye(n_classes)[y_train]

    return {
        "X_train": X_train,
        "y_train": y_train,
        "y_train_onehot": y_train_onehot,
        "X_test": X_test,
        "y_test": y_test,
        "input_dim": X.shape[1],
        "n_classes": n_classes,
    }


def iterate_minibatches(X, y_onehot, batch_size, rng):
    n = X.shape[0]
    idx = rng.permutation(n)
    for start in range(0, n, batch_size):
        batch_idx = idx[start:start + batch_size]
        yield X[batch_idx], y_onehot[batch_idx]

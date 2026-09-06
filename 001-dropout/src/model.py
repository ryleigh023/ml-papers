"""
A minimal MLP implemented from scratch in NumPy, with dropout implemented
directly from the mechanism described in the paper (Srivastava et al., 2014):

  Training:  for each hidden unit, sample a Bernoulli mask with keep
             probability (1-p), zero out the unit, and (inverted-dropout
             convention) scale the surviving activations by 1/(1-p) so that
             expected activation magnitude is unchanged.
  Inference: use the full network, no masking, no scaling (because we already
             scaled during training). This is the "inverted dropout" variant;
             the original paper instead does no scaling at train time and
             multiplies weights by (1-p) at test time. Both are mathematically
             equivalent — see notes.md for the derivation and why we chose
             the inverted convention.

Architecture: Input -> Dense -> ReLU -> [Dropout] -> Dense -> ReLU ->
              [Dropout] -> Dense -> Softmax
"""
import numpy as np


def relu(x):
    return np.maximum(0, x)


def relu_grad(x):
    return (x > 0).astype(x.dtype)


def softmax(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class MLP:
    def __init__(self, layer_sizes, dropout_p=0.0, seed=0):
        """
        layer_sizes: e.g. [64, 256, 256, 10] -> input, hidden, hidden, output
        dropout_p: drop probability applied after each hidden ReLU. 0.0 = baseline.
        """
        rng = np.random.RandomState(seed)
        self.dropout_p = dropout_p
        self.layer_sizes = layer_sizes
        self.W, self.b = [], []
        for fan_in, fan_out in zip(layer_sizes[:-1], layer_sizes[1:]):
            # He initialization, appropriate for ReLU hidden units
            self.W.append(rng.randn(fan_in, fan_out) * np.sqrt(2.0 / fan_in))
            self.b.append(np.zeros((1, fan_out)))
        self.n_layers = len(self.W)
        self.rng = rng

    def forward(self, X, training):
        """Returns probs and a cache of intermediate values needed for backprop."""
        cache = {"a": [X], "z": [], "mask": []}
        a = X
        for i in range(self.n_layers):
            z = a @ self.W[i] + self.b[i]
            cache["z"].append(z)
            is_hidden = i < self.n_layers - 1
            if is_hidden:
                a = relu(z)
                if training and self.dropout_p > 0:
                    keep_prob = 1.0 - self.dropout_p
                    mask = (self.rng.rand(*a.shape) < keep_prob) / keep_prob
                    a = a * mask
                    cache["mask"].append(mask)
                else:
                    cache["mask"].append(None)
            else:
                a = softmax(z)  # output layer
            cache["a"].append(a)
        return a, cache

    def backward(self, y_onehot, cache):
        """Cross-entropy + softmax backprop through all layers, respecting
        the dropout masks used on the forward pass."""
        m = y_onehot.shape[0]
        grads_W = [None] * self.n_layers
        grads_b = [None] * self.n_layers

        # output layer: dL/dz = probs - y  (softmax + cross-entropy combined grad)
        dz = cache["a"][-1] - y_onehot
        for i in reversed(range(self.n_layers)):
            a_prev = cache["a"][i]
            grads_W[i] = a_prev.T @ dz / m
            grads_b[i] = dz.sum(axis=0, keepdims=True) / m
            if i > 0:
                da_prev = dz @ self.W[i].T
                if cache["mask"][i - 1] is not None:
                    da_prev = da_prev * cache["mask"][i - 1]
                dz = da_prev * relu_grad(cache["z"][i - 1])
        return grads_W, grads_b

    def step(self, grads_W, grads_b, lr):
        for i in range(self.n_layers):
            self.W[i] -= lr * grads_W[i]
            self.b[i] -= lr * grads_b[i]

    def predict_proba(self, X):
        probs, _ = self.forward(X, training=False)
        return probs

    def loss_and_acc(self, X, y_idx):
        probs = self.predict_proba(X)
        n = X.shape[0]
        logp = -np.log(np.clip(probs[np.arange(n), y_idx], 1e-12, 1.0))
        loss = logp.mean()
        acc = (probs.argmax(axis=1) == y_idx).mean()
        return loss, acc

"""
Reproduces the central claim of Srivastava et al. (2014), "Dropout: A Simple
Way to Prevent Neural Networks from Overfitting":

    CLAIM: Training a neural network with dropout on its hidden units
    (randomly zeroing units during training) reduces overfitting relative to
    an identical network trained without dropout, yielding better
    generalization (lower test error) at little or no cost to training
    dynamics, especially when the network has more capacity than the
    training set needs.

Experiment: train an identical MLP with dropout_p=0 (baseline) and
dropout_p=0.5 (dropout) on a deliberately small, overfitting-prone split of
the digits dataset. Compare train/test loss and accuracy curves across
multiple seeds. Then run a small ablation sweeping dropout_p.
"""
import argparse
import os
import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from data import load_data, iterate_minibatches
from model import MLP


def train_one_run(dropout_p, cfg, seed):
    data = load_data(train_size=cfg["train_size"], seed=seed)
    model = MLP(
        layer_sizes=[data["input_dim"], cfg["hidden_size"], cfg["hidden_size"], data["n_classes"]],
        dropout_p=dropout_p,
        seed=seed,
    )
    rng = np.random.RandomState(seed)
    history = []
    for epoch in range(cfg["epochs"]):
        for xb, yb in iterate_minibatches(data["X_train"], data["y_train_onehot"], cfg["batch_size"], rng):
            probs, cache = model.forward(xb, training=True)
            gW, gb = model.backward(yb, cache)
            model.step(gW, gb, cfg["lr"])

        train_loss, train_acc = model.loss_and_acc(data["X_train"], data["y_train"])
        test_loss, test_acc = model.loss_and_acc(data["X_test"], data["y_test"])
        history.append({
            "epoch": epoch, "dropout_p": dropout_p, "seed": seed,
            "train_loss": train_loss, "train_acc": train_acc,
            "test_loss": test_loss, "test_acc": test_acc,
        })
    return history


def main(config_path):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
    os.makedirs(results_dir, exist_ok=True)
    os.chdir(results_dir)

    # --- Main comparison: baseline (p=0) vs dropout (p=cfg.dropout_p) ---
    all_history = []
    for seed in cfg["seeds"]:
        for p in [0.0, cfg["dropout_p"]]:
            print(f"Training seed={seed} dropout_p={p} ...")
            all_history.extend(train_one_run(p, cfg, seed))

    df = pd.DataFrame(all_history)
    df.to_csv("metrics.csv", index=False)

    summary = (
        df[df.epoch == cfg["epochs"] - 1]
        .groupby("dropout_p")[["train_loss", "train_acc", "test_loss", "test_acc"]]
        .agg(["mean", "std"])
    )
    print("\nFinal-epoch summary (mean +/- std over seeds):")
    print(summary)
    summary.to_csv("final_summary.csv")

    # --- Plot: averaged learning curves, baseline vs dropout ---
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for p, label, color in [(0.0, "Baseline (p=0)", "tab:red"), (cfg["dropout_p"], f"Dropout (p={cfg['dropout_p']})", "tab:blue")]:
        sub = df[df.dropout_p == p]
        grp = sub.groupby("epoch")
        mean_train = grp["train_loss"].mean()
        mean_test = grp["test_loss"].mean()
        axes[0].plot(mean_train.index, mean_train.values, color=color, linestyle="--", alpha=0.6)
        axes[0].plot(mean_test.index, mean_test.values, color=color, linestyle="-", label=label)

        mean_train_acc = grp["train_acc"].mean()
        mean_test_acc = grp["test_acc"].mean()
        axes[1].plot(mean_train_acc.index, mean_train_acc.values, color=color, linestyle="--", alpha=0.6)
        axes[1].plot(mean_test_acc.index, mean_test_acc.values, color=color, linestyle="-", label=label)

    axes[0].set_title("Loss (dashed=train, solid=test)")
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("cross-entropy loss")
    axes[0].legend()
    axes[1].set_title("Accuracy (dashed=train, solid=test)")
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("accuracy")
    axes[1].legend()
    fig.suptitle(f"Dropout vs Baseline — train_size={cfg['train_size']}, hidden={cfg['hidden_size']}, avg over seeds {cfg['seeds']}")
    fig.tight_layout()
    fig.savefig("main_comparison.png", dpi=150)
    print("Saved results/main_comparison.png")

    # --- Ablation: sweep dropout_p ---
    print("\nRunning dropout_p ablation ...")
    ablation_rows = []
    for p in cfg["ablation_ps"]:
        for seed in cfg["seeds"]:
            hist = train_one_run(p, cfg, seed)
            final = hist[-1]
            ablation_rows.append(final)
    adf = pd.DataFrame(ablation_rows)
    adf.to_csv("ablation.csv", index=False)

    agg = adf.groupby("dropout_p")[["test_acc", "train_acc", "test_loss"]].mean().reset_index()
    print(agg)

    fig2, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot(agg["dropout_p"], agg["train_acc"], marker="o", label="train acc")
    ax.plot(agg["dropout_p"], agg["test_acc"], marker="o", label="test acc")
    ax.set_xlabel("dropout_p"); ax.set_ylabel("accuracy")
    ax.set_title("Ablation: dropout rate vs accuracy (final epoch, avg over seeds)")
    ax.legend()
    fig2.tight_layout()
    fig2.savefig("ablation.png", dpi=150)
    print("Saved results/ablation.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()
    main(args.config)

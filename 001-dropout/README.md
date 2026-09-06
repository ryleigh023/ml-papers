# 001 — Dropout

**Paper:** Srivastava, Hinton, Krizhevsky, Sutskever, Salakhutdinov (2014), *Dropout: A Simple Way to Prevent Neural Networks from Overfitting*, JMLR.

Status: ✅ Reproduced (direction and shape of the paper's central effect confirmed at small scale)

---

## Target sentence

By Friday I will show **dropout (p=0.5) improves test accuracy and test loss relative to an identical baseline network with no dropout**, on a deliberately overfitting-prone split of sklearn's `digits` dataset, at a scale that trains in under two minutes on CPU.

## The central claim

Randomly dropping hidden units (each with independent probability *p*) during training, and using the full network at test time, prevents units from co-adapting to fix each other's mistakes. This acts as a strong, cheap regularizer and reduces the gap between training and test performance, especially when the network has more capacity than the training set strictly needs.

## Setup

- **Data:** sklearn's built-in `digits` dataset (1797 samples, 8x8 grayscale, 10 classes). No download required — chosen deliberately over full MNIST to keep this self-contained.
- **Overfitting regime:** trained on a subset of only **300** samples with a **256-unit** hidden layer (two hidden layers), so the network has enough capacity to memorize the training set. Without this, a network this size mostly doesn't overfit badly on this dataset, and dropout would have nothing to fix.
- **Model:** implemented from scratch in NumPy (`src/model.py`), not a framework's built-in dropout layer — 64 → 256 → 256 → 10, ReLU hidden units, softmax output, inverted dropout applied after each hidden ReLU.
- **Training:** vanilla mini-batch SGD, lr=0.05, batch size 32, 300 epochs, 3 seeds.
- **Hardware/runtime:** CPU only. Main comparison + 4-point ablation (both x3 seeds) run in ~110 seconds total.

Reproduce with:
```bash
./run.sh
```

## Results

Final-epoch metrics, mean ± std over 3 seeds:

| Setting | Train Acc | Test Acc | Train Loss | Test Loss |
|---|---|---|---|---|
| Baseline (p=0) | 1.000 ± 0.000 | 0.9528 ± 0.0091 | 0.0035 | 0.1766 ± 0.049 |
| Dropout (p=0.5) | 1.000 ± 0.000 | **0.9601 ± 0.0109** | 0.0014 | **0.1506 ± 0.049** |

Both networks fully memorize the training set (100% train accuracy either way — this is expected and by design, it's what creates the overfitting regime the paper is about). The difference shows up in generalization: dropout gives **+0.73pp test accuracy** and a **~15% lower test loss** than the baseline, despite both networks having identical capacity and training data.

![main comparison](results/main_comparison.png)

**Ablation — sweeping dropout rate** (`results/ablation.png`): test accuracy traces the same inverted-U the paper reports — rising from p=0 to a peak around **p=0.5**, then falling off by p=0.7 as too much information is being dropped per step. Train accuracy stays pinned at 100% across every dropout rate tested, confirming the effect is purely on generalization, not on the network's ability to fit.

| dropout_p | test_acc | train_acc | test_loss |
|---|---|---|---|
| 0.0 | 0.9528 | 1.0 | 0.1766 |
| 0.2 | 0.9575 | 1.0 | 0.1626 |
| 0.5 | **0.9601** | 1.0 | **0.1506** |
| 0.7 | 0.9579 | 1.0 | 0.1580 |

## Paper's number vs. mine

The original paper reports its effect on MNIST/CIFAR/ImageNet-scale networks with much larger absolute error-rate drops (e.g. dropout took MNIST test error from ~1.60% to ~1.35% with a much bigger, longer-trained network, and larger relative gains on CIFAR/ImageNet-scale conv nets). My setup is intentionally much smaller. The **direction and shape** of the effect match exactly — reduced generalization gap, an inverted-U over dropout rate peaking near p=0.5 — but the **magnitude** is smaller (~0.7pp here vs. larger absolute gains in the paper), which is expected given the toy scale.

## Discrepancies

- **Scaling convention:** the paper scales weights by `(1-p)` at test time and does *not* scale during training. I implemented the mathematically equivalent "inverted dropout" convention instead (scale by `1/(1-p)` during training, no change at test time), which is now the standard implementation in modern frameworks. See `notes.md` for the equivalence derivation. This is a documented, deliberate deviation, not a bug.
- **Dataset/scale:** the paper's headline numbers are on MNIST (60k train) and larger. I used a 300-sample subset of the much smaller `digits` dataset to fit the ≤6h/CPU-only compute budget for this week, at the cost of a smaller absolute effect size.
- **Optimizer:** the paper uses SGD with momentum and sometimes max-norm weight constraints; I used plain SGD with no momentum or max-norm, for simplicity. The paper notes max-norm constraints further help dropout's performance — untested here.
- **No test-time ensembling comparison:** the paper also frames dropout as approximate model averaging over an exponential ensemble of sub-networks. I did not separately test explicit ensembling of sampled sub-networks against the single scaled network at inference — that would be a natural follow-up ablation.

## Files

```
001-dropout/
├── README.md          # this file
├── notes.md            # reading notes + the scaling-equivalence derivation
├── src/
│   ├── model.py        # from-scratch NumPy MLP + dropout
│   ├── data.py         # digits dataset loader, deliberately overfitting split
│   └── train.py        # main comparison + ablation, saves results/
├── configs/
│   └── base.yaml
├── results/
│   ├── metrics.csv          # full per-epoch history, all seeds/settings
│   ├── final_summary.csv    # final-epoch mean/std by dropout_p
│   ├── ablation.csv
│   ├── main_comparison.png
│   └── ablation.png
├── run.sh
└── requirements.txt
```

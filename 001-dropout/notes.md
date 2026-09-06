# Notes — Dropout (Srivastava et al., 2014)

## Pass 1 — skim

- Problem: large nets overfit, especially with limited data. Standard fixes (early
  stopping, weight decay, careful architecture) only go so far.
- Proposed fix: at each training step, randomly delete (zero out) each hidden unit
  with probability p, independently. Forces units to be individually useful rather
  than co-adapted with specific other units.
- At test time: use the full network, but the paper's original convention
  multiplies each weight by (1-p) first, to account for the fact that at test time
  roughly (1-p) fraction of units are "there" compared to training on average.
- Framed two ways in the paper: (1) a cheap way to approximate training and
  averaging an exponential number of "thinned" sub-networks, and (2) a way to
  prevent complex co-adaptations between feature detectors.

## Pass 2 — full read, key points

- Applied per-layer, typically only to hidden layers (input dropout used more
  sparingly at lower rates like 0.2 in some of their experiments, since dropping
  raw inputs destroys information directly).
- p=0.5 for hidden units is the rate they recommend as a good default across many
  of their experiments; input layer dropout, when used, is smaller (~0.2).
- Works well combined with max-norm constraints on weights (clip weight vector
  norms), which they found lets you use larger learning rates safely alongside
  dropout.
- Reported gains across MNIST, CIFAR-10/100, ImageNet (via a big conv net),
  speech, and even a text classification / genomics dataset — the mechanism is
  architecture-agnostic, which is part of the paper's point.
- The "20 units, 2 units active" toy figure in the paper is a nice intuition pump:
  with only 2 of 20 units surviving on average per step, there's no way the
  network can rely on any fixed pair or triple of units always co-firing to
  produce the answer, since that co-firing group is very unlikely to all survive
  together on any given step.

## Pass 3 — re-deriving the key equation: inverted dropout vs. the paper's convention

The paper's presentation:

- **Train:** for each hidden unit `i`, sample `r_i ~ Bernoulli(1-p)` independently.
  The unit's output becomes `y_i = r_i * a_i` (no rescaling at train time).
- **Test:** use every unit, but scale its outgoing weights by `(1-p)`:
  `y_i = (1-p) * a_i`.

Why the `(1-p)` factor at test time? Because at train time, unit `i`'s expected
contribution to the next layer is:

```
E[y_i] = E[r_i] * a_i = (1-p) * a_i
```

(since `E[r_i] = 1-p` for a Bernoulli with keep-probability `1-p`). At test time
we want that same expected contribution but without the randomness, so we
multiply the deterministic activation by the same `(1-p)` factor. This keeps the
expected magnitude flowing into the next layer consistent between train and test.

**Inverted dropout** (what `src/model.py` implements, and what modern frameworks
default to) instead rescales at *train* time:

```
mask_i ~ Bernoulli(1-p) / (1-p)        # note the extra division
y_i = mask_i * a_i
E[y_i] = E[mask_i] * a_i = [(1-p) * 1/(1-p)] * a_i = a_i
```

So the expected activation during training already equals the undropped
activation `a_i` — meaning at test time you use the network exactly as-is, no
`(1-p)` scaling needed at all.

**Why they're equivalent:** both conventions make train-time expected activation
and test-time activation match up to the same constant relationship; inverted
dropout just moves the `(1-p)` scalar from "applied once at test time" to
"baked into training's random mask." The trained weights end up differing by a
constant factor `(1-p)` between the two conventions, but the function the
network computes at test time is the same. Inverted dropout is preferred in
practice because it means test-time code has zero dropout-related logic at all
— you can always just run the "plain" forward pass.

## The "approximate model averaging" framing

With `n` hidden units and independent dropout, there are `2^n` possible "thinned"
sub-networks (one per subset of surviving units), and every minibatch trains a
different random one of them, but they all **share weights**. Using the full
network with scaled weights at test time is presented as a cheap approximation
to actually averaging the predictions of all `2^n` sub-networks — exact
averaging is intractable, but the shared-weight structure means one forward
pass at the right scale approximates the geometric mean of that huge ensemble's
predictions reasonably well in practice (exact only for networks without
nonlinearities between the dropout layer and the output — an approximation
elsewhere, which the paper is explicit about).

## Undocumented tricks worth flagging (Day 3-4 checklist item)

- Max-norm constraint on incoming weight vectors per hidden unit, paired with a
  higher learning rate + momentum than you'd use without dropout, is called out
  as important for getting dropout's best results in their large-scale
  experiments. Not implemented here (see Discrepancies in README.md).
- They mention dropout trains slower / needs more epochs to converge than a
  non-dropout network for a given architecture, since each step only updates a
  "thinned" sub-network. Consistent with what I observed: dropout's train loss
  converges more slowly during the first ~30-50 epochs before catching up.

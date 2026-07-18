# ml-papers
reproducing the central claim of machine learning papers to learn how the mechanism works

---

## Index

| # | Paper | Year | Status | Result / Takeaway |
|---|-------|------|--------|-------------------|
| 001 | Dropout | 2014 | ⬜ Not started | |
| 002 | Batch Normalization | 2015 | ⬜ Not started | |
| 003 | Adam | 2014 | ⬜ Not started | |
| 004 | ResNet | 2015 | ⬜ Not started | |
| 005 | Word2Vec | 2013 | ⬜ Not started | |
| 006 | Layer Normalization | 2016 | ⬜ Not started | |
| 007 | VAE | 2013 | ⬜ Not started | |
| 008 | GAN | 2014 | ⬜ Not started | |
| 009 | DCGAN | 2015 | ⬜ Not started | |
| 010 | Attention Is All You Need | 2017 | ⬜ Not started | |

Status key: ⬜ Not started · 🟡 In progress · ✅ Reproduced · ⚠️ Partial / failed to match

---

## Weekly Checklist

Copy this into each `00X-paper-name/README.md` at the start of the week.

### Day 1 — Read & scope
- [ ] Pass 1: skim title, abstract, figures, conclusion
- [ ] Pass 2: full read, notes into `notes.md`
- [ ] Pass 3: re-derive the key equations by hand
- [ ] Identify the **single central claim**
- [ ] Write the target sentence: "By Friday I will show ___ on ___ at ___ scale"
- [ ] Confirm it fits the compute budget (< 6h total training)

### Day 2 — Baseline & scaffolding
- [ ] Data pipeline written and verified (shapes, ranges, a sample plotted)
- [ ] **Baseline** model implemented (the thing the paper compares against)
- [ ] Training loop runs end to end
- [ ] Logging in place (CSV / W&B)
- [ ] Seeds pinned, config file created
- [ ] Overfit a single batch to zero loss — sanity check

### Day 3–4 — Implement the method
- [ ] Implemented from the **paper**, not the authors' repo
- [ ] Unit-checked the core component in isolation
- [ ] Runs without crashing, loss goes down
- [ ] *Only now:* diff against reference implementation
- [ ] Every discrepancy logged in `notes.md` (undocumented tricks go here)

### Day 5 — Experiments
- [ ] Baseline vs. method, identical settings otherwise
- [ ] ≥ 3 seeds (or documented why not)
- [ ] Metrics saved to `results/metrics.csv`
- [ ] Main figure saved to `results/`
- [ ] Ablation on the one hyperparameter that matters most

### Day 6 — Write up
- [ ] Claim stated
- [ ] Setup documented (data, model size, hardware, runtime)
- [ ] Results table: paper's number vs. mine
- [ ] **Discrepancies section** — what didn't match and my hypothesis why
- [ ] `run.sh` reproduces the main result in one command
- [ ] `requirements.txt` pinned
- [ ] Root index table updated
- [ ] Committed and pushed

### Day 7 — Buffer
- [ ] Rest. No work planned here.

---

## Definition of Done

A week is complete when **all four** are true:

- [ ] One command regenerates the main result from a clean clone
- [ ] Results are recorded as files, not just remembered
- [ ] The README argues a conclusion, not just describes code
- [ ] Failures and mismatches are documented, not deleted

---

## Repo Structure

```
ml-papers/
├── README.md              # this file — index + checklist
├── template/              # copy to start each week
├── 001-dropout/
│   ├── README.md          # claim, setup, results, discrepancies
│   ├── notes.md           # reading notes, derivations
│   ├── src/               # model.py, data.py, train.py
│   ├── configs/           # base.yaml
│   ├── results/           # metrics.csv, plots
│   ├── run.sh             # one command → main result
│   └── requirements.txt
└── 002-batch-normalization/
```

---

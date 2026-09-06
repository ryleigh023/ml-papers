# ml-papers

reproducing the central claim of machine learning papers to learn how the mechanism works

---

## index

| # | paper | year | status | result / takeaway |
|---|-------|------|--------|--------------------|
| 001 | dropout | 2014 | not started | |
| 002 | batch normalization | 2015 | not started | |
| 003 | adam | 2014 | not started | |
| 004 | resnet | 2015 | not started | |
| 005 | word2vec | 2013 | not started | |
| 006 | layer normalization | 2016 | not started | |
| 007 | vae | 2013 | not started | |
| 008 | gan | 2014 | not started | |
| 009 | dcgan | 2015 | not started | |
| 010 | attention is all you need | 2017 | not started | |

status is one of: not started, in progress, done, partial (didn't fully match).

---

## weekly checklist

copy this into each `00X-paper-name/readme.md` at the start of the week.

### day 1 — read & scope
- [ ] pass 1: skim title, abstract, figures, conclusion
- [ ] pass 2: full read, notes into `notes.md`
- [ ] pass 3: re-derive the key equations by hand
- [ ] identify the single central claim
- [ ] write the target sentence: "by friday i will show ___ on ___ at ___ scale"
- [ ] confirm it fits the compute budget (< 6h total training)

### day 2 — baseline & scaffolding
- [ ] data pipeline written and verified (shapes, ranges, a sample plotted)
- [ ] baseline model implemented (the thing the paper compares against)
- [ ] training loop runs end to end
- [ ] logging in place (csv / w&b)
- [ ] seeds pinned, config file created
- [ ] overfit a single batch to zero loss — sanity check

### day 3–4 — implement the method
- [ ] implemented from the paper, not the authors' repo
- [ ] unit-checked the core component in isolation
- [ ] runs without crashing, loss goes down
- [ ] only now: diff against reference implementation
- [ ] every discrepancy logged in `notes.md` (undocumented tricks go here)

### day 5 — experiments
- [ ] baseline vs. method, identical settings otherwise
- [ ] 3+ seeds (or documented why not)
- [ ] metrics saved to `results/metrics.csv`
- [ ] main figure saved to `results/`
- [ ] ablation on the one hyperparameter that matters most

### day 6 — write up
- [ ] claim stated
- [ ] setup documented (data, model size, hardware, runtime)
- [ ] results table: paper's number vs. mine
- [ ] discrepancies section — what didn't match and my hypothesis why
- [ ] `run.sh` reproduces the main result in one command
- [ ] `requirements.txt` pinned
- [ ] root index table updated
- [ ] committed and pushed

### day 7 — buffer
- [ ] rest. no work planned here.

---

## definition of done

a week is complete when all four are true:
- one command regenerates the main result from a clean clone
- results are recorded as files, not just remembered
- the readme argues a conclusion, not just describes code
- failures and mismatches are documented, not deleted

---

## repo structure

```
ml-papers/
├── readme.md              # this file — index + checklist
├── template/              # copy to start each week
├── 001-dropout/
│   ├── readme.md          # claim, setup, results, discrepancies
│   ├── notes.md           # reading notes, derivations
│   ├── src/               # model.py, data.py, train.py
│   ├── configs/           # base.yaml
│   ├── results/           # metrics.csv, plots
│   ├── run.sh             # one command → main result
│   └── requirements.txt
└── 002-batch-normalization/
```

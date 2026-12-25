# Research log

Newest first. Record every run that informs a decision, including failures.

Template:

```
## YYYY-MM-DD - short title
config:   configs/....json, overrides
commit:   <git sha>
result:   key numbers (table from scripts/compare.py)
takeaway: one or two sentences
next:     what this changes
```

## Open: literature check

Before claiming novelty, read and summarise how each of these differs:
MAML, OML, ANML, Editable Neural Networks, MEND, SEAL (self-adapting LMs),
Titans, test-time training layers, sparse memory fine-tuning.

## 2026-12-25 - baseline reproduces the problem

config:   configs/small.json (100/100/50 people, 4 layers, 128 dim), standard mode, CPU
result:   retain_before/paraphrase 0.975 -> retain_after/paraphrase 0.450
          final/recall 0.110, final/paraphrase 0.050, final/inference 0.160 (chance 0.20)
          lm_before 0.145 -> lm_after 0.599
takeaway: the testbed works. The model memorises its pretraining world, and sequential
          one-step SGD on 100 new facts barely learns them and halves old knowledge.
next:     run malleable mode on the same config (GPU), then sweep eval_lr for the baseline.

## 2026-12-25 - setup notes from first runs

- 400 people / 2000 steps: model had not memorised pretraining facts (retain about 0.04),
  so evaluation was meaningless. Smaller world or longer training fixes it.
- eval_lr 0.1 destroys the model (lm 0.65 -> 3.1). 0.01 still damages it. 0.003 is the
  current default for both eval_lr and inner_lr; this needs a proper sweep.
- lr 3e-3 memorised slightly better (0.995) but forgot as badly; kept 1e-3.

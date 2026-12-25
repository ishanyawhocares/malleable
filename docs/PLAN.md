# Plan

## Question

Does adding a "learn through one SGD step" objective to pretraining make later SGD
updates generalise better and forget less, beyond what simple baselines achieve?

## Experiments, in order

1. **Signal at small scale.** `configs/small.json`, standard vs malleable, 3 seeds each.
   Compare `final/paraphrase`, `final/inference`, `retain_after/*`.
2. **Strong baselines.** For the standard model, sweep `eval_lr` and add `eval_replay`.
   The malleable model must beat the *best* baseline, not the default one.
3. **Compute matching.** The malleable step costs roughly 3-4x a standard step.
   Train the standard model for 3-4x more steps and compare again.
4. **First-order approximation.** Does `--first_order` keep most of the gain?
5. **Length.** Learn 1,000 and 5,000 facts in sequence. Does the gap hold?
6. **Scale.** 3 model sizes. Does the gap grow, hold or shrink?

## Decision rules

- **Continue** if malleable beats the best tuned baseline by a clear margin across
  seeds in steps 1-3.
- **Stop or rethink** if a tuned standard model with replay matches it, or if the gain
  disappears under compute matching.

## Possible extensions, only if the above works

- Real text (for example, TinyStories plus synthetic facts).
- Learning the inner learning rate per parameter.
- Multi-step and multi-fact inner loops.

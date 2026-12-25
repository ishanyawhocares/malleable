"""Metrics go to stdout, a JSONL file in the run directory and, optionally, Weights & Biases."""

import json
import os
import time


class Tracker:
    def __init__(self, out_dir, cfg, use_wandb=False, name=None):
        os.makedirs(out_dir, exist_ok=True)
        self.file = open(os.path.join(out_dir, "metrics.jsonl"), "a")
        self.start = time.time()
        self.wandb = None
        if use_wandb:
            import wandb
            self.wandb = wandb.init(project="malleable", name=name, config=cfg.to_dict())

    def log(self, step, **metrics):
        row = {"step": step, "time": round(time.time() - self.start, 1), **metrics}
        self.file.write(json.dumps(row) + "\n")
        self.file.flush()
        if self.wandb:
            self.wandb.log(metrics, step=step)
        shown = " ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items())
        print(shown, flush=True)

    def close(self):
        self.file.close()
        if self.wandb:
            self.wandb.finish()


def read_metrics(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]

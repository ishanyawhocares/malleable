"""Re-run the sequential-learning evaluation on a saved model, optionally with other settings.

    python scripts/evaluate.py runs/malleable/model.pt --eval_lr 0.05 --eval_replay 8
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from malleable.checkpoint import load  # noqa: E402
from malleable.data import build_data  # noqa: E402
from malleable.evaluate import evaluate_sequential  # noqa: E402
from malleable.utils import pick_device  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--eval_facts", type=int)
    ap.add_argument("--eval_lr", type=float)
    ap.add_argument("--eval_steps", type=int)
    ap.add_argument("--eval_replay", type=int)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", help="write the metrics to this JSON file")
    args = ap.parse_args()

    device = pick_device(args.device)
    model, cfg, _ = load(args.checkpoint, device)
    for key in ("eval_facts", "eval_lr", "eval_steps", "eval_replay"):
        if getattr(args, key) is not None:
            setattr(cfg, key, getattr(args, key))
    metrics = evaluate_sequential(model, build_data(cfg), cfg, device)
    print(json.dumps(metrics, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()

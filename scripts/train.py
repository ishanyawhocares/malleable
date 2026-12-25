"""Train one model and run the sequential-learning evaluation at the end.

    python scripts/train.py configs/small.json --mode malleable --out_dir runs/malleable
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from malleable.config import Config  # noqa: E402
from malleable.train import train  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--mode", choices=["standard", "malleable"])
    ap.add_argument("--out_dir")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--device")
    ap.add_argument("--first_order", action="store_true", default=None)
    ap.add_argument("--wandb", action="store_true", default=None)
    args = vars(ap.parse_args())
    cfg = Config.load(args.pop("config"), **args)
    train(cfg)


if __name__ == "__main__":
    main()

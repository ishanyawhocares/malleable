"""Print a comparison table for several runs and save their curves.

    python scripts/compare.py runs/standard runs/malleable --plot runs/compare.png
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from malleable.report import markdown_table, plot_curves  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--plot", help="save training curves to this image")
    args = ap.parse_args()
    print(markdown_table(args.runs))
    if args.plot:
        plot_curves(args.runs, args.plot)
        print(f"saved {args.plot}")


if __name__ == "__main__":
    main()

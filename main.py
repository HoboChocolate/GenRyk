#!/usr/bin/env python3
"""genryk - sandbox continent and terrain generator.

Run:  python3 main.py [--seed N] [--size small|medium|large|huge]
"""

import argparse
import sys

from genryk.config import DEFAULT_SIZE, GenParams, SIZE_PRESETS


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog="genryk", description=__doc__)
    parser.add_argument("--seed", type=int, default=None, help="world seed")
    parser.add_argument("--size", choices=list(SIZE_PRESETS), default=DEFAULT_SIZE,
                        help="map grid size")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    params = GenParams(size=args.size)
    if args.seed is not None:
        params.seed = args.seed

    from genryk.ui.app import App
    App(params).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())

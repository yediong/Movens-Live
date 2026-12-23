"""Run the motion quality evaluator with its forward kinematics split by sample."""

import argparse
from pathlib import Path
import runpy
import sys


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--omg-src", type=Path, required=True)
    parser.add_argument("--fk-chunk-size", type=int, default=16)
    options, forwarded = parser.parse_known_args()
    if options.fk_chunk_size < 1:
        parser.error("--fk-chunk-size must be positive")

    script = options.official.resolve(strict=True)
    source = options.omg_src.resolve(strict=True)
    sys.path[:0] = [str(script.parent), str(source), str(Path(__file__).resolve().parents[2])]
    from hfd_bench.official_execution import batched_official_fk
    from omg.benchmarks.runners import common

    common._motion_for_evaluator = batched_official_fk(
        common._motion_for_evaluator, chunk_size=options.fk_chunk_size
    )
    sys.argv = [str(script), *forwarded]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()

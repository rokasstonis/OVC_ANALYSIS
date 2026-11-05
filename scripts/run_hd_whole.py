"""Head-direction tuning of every unit over the whole experiment, cached for the notebooks.

Runs tuning_functions.hd_cells.whole_tuning outside the notebook (e.g. on the HPC, scripts/hpc/hd_whole.sh, where
the spike blobs are read straight from Ceph). Each unit is tuned over its own recorded time (its blocks ∩ ephys
chunks), for all time / light / dark, and per unit-matching block. Results go to the cache files the notebook reads
(results/hd_whole/<experiment>__<settings hash>.pkl); run with the notebook's settings so the hashes match.

    uv run python scripts/run_hd_whole.py ProjectAeonOVC-2026-09-14_001 --min-speed 3
    uv run python scripts/run_hd_whole.py ProjectAeonOVC-2026-09-14_001 --min-speed 3 --no-per-block
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tuning_functions import hd_cells as hd  # noqa: E402
from utils.dj_queries import connect  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiments", nargs="+", help="experiment names")
    parser.add_argument("--min-speed", type=float, default=None, help="cm/s; frames slower than this are dropped")
    parser.add_argument("--n-shuffles", type=int, default=hd.N_SHUFFLES, help="circular shifts per unit")
    parser.add_argument("--no-per-block", action="store_true", help="skip the per-block tuning")
    parser.add_argument("--cache-dir", type=Path, default=hd.WHOLE_CACHE_DIR, help="where the per-experiment results go")
    args = parser.parse_args()

    db = connect()
    units, summary = hd.whole_tuning(args.experiments, min_speed=args.min_speed, n_shuffles=args.n_shuffles,
                                     per_block=not args.no_per_block, cache_dir=args.cache_dir, db=db)
    print(summary.drop(columns=["cache_version"], errors="ignore").round(2).to_string())
    print(f"done: {len(summary)} scope x light rows, {len(units)} unit rows in {args.cache_dir}")


if __name__ == "__main__":
    main()

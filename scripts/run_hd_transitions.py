"""Head-direction tuning of every period taking part in a landmark transition, cached for notebooks/HD_cells.ipynb.

Runs tuning_functions.hd_cells.transition_tuning outside the notebook (e.g. on the HPC, scripts/hpc/hd_transitions.sh,
where the spike blobs are read straight from Ceph). Results go to the same cache files the notebook reads
(results/hd_transitions/<experiment>__<settings hash>.pkl); run with the notebook's settings so the hashes match.

    uv run python scripts/run_hd_transitions.py ProjectAeonOVC-2026-09-14_001 --min-speed 3
    uv run python scripts/run_hd_transitions.py ProjectAeonOVC-2026-09-14_001 --list    # transitions only, no fetch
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
    parser.add_argument("--cache-dir", type=Path, default=hd.CACHE_DIR, help="where the per-experiment results go")
    parser.add_argument("--list", action="store_true", help="print the transitions and exit (no spikes fetched)")
    args = parser.parse_args()

    db = connect()
    transitions = hd.landmark_transitions(args.experiments, db=db)
    print(transitions.drop(columns=["from_h", "to_h"]).round(1).to_string())
    print(transitions.groupby(["pool", "type"]).size().to_string())
    if args.list:
        return
    units, summary = hd.transition_tuning(args.experiments, transitions, min_speed=args.min_speed,
                                          n_shuffles=args.n_shuffles, cache_dir=args.cache_dir, db=db)
    print(f"done: {len(summary)} period x light rows, {len(units)} unit rows in {args.cache_dir}")


if __name__ == "__main__":
    main()

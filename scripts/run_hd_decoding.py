"""Bayesian decoding of head direction across landmark transitions, cached for notebooks/HD_cells.ipynb.

Runs tuning_functions.hd_decoding.transition_decoding outside the notebook (on the HPC: scripts/hpc/hd_decoding.sh,
where the spike blobs are read straight from Ceph). Needs the transition_tuning cache with the same tuning settings
(scripts/run_hd_transitions.py; computed here if missing). Results go to the cache files the notebook reads
(results/hd_decoding/<experiment>__<settings hash>.pkl); run with the notebook's settings so the hashes match.

    uv run python scripts/run_hd_decoding.py ProjectAeonOVC-2026-09-14_001 --min-speed 3 --min-mvl 0.1
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tuning_functions import hd_cells as hd  # noqa: E402
from tuning_functions import hd_decoding as dec  # noqa: E402
from utils.dj_queries import connect  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiments", nargs="+", help="experiment names")
    parser.add_argument("--min-speed", type=float, default=None, help="cm/s, as in the tuning run (cache key)")
    parser.add_argument("--n-shuffles", type=int, default=hd.N_SHUFFLES, help="as in the tuning run (cache key)")
    parser.add_argument("--min-mvl", type=float, default=dec.MIN_MVL, help="HD cells: Rayleigh vector length above this")
    parser.add_argument("--min-stability", type=float, default=dec.MIN_STABILITY, help="HD cells: stability_r above this")
    parser.add_argument("--no-mi", action="store_true", help="HD cells: don't require p_mi < ALPHA")
    parser.add_argument("--bin-s", type=float, default=dec.BIN_S, help="decoding bin (s)")
    parser.add_argument("--min-cells", type=int, default=dec.MIN_CELLS, help="fewer cells: not decoded")
    parser.add_argument("--n-decode-shuffles", type=int, default=dec.N_DECODE_SHUFFLES,
                        help="time-shifted decodes per part for the chance level")
    parser.add_argument("--cache-dir", type=Path, default=dec.CACHE_DIR, help="where the decoding results go")
    parser.add_argument("--tuning-cache-dir", type=Path, default=hd.CACHE_DIR, help="the transition_tuning cache")
    args = parser.parse_args()

    db = connect()
    transitions = hd.landmark_transitions(args.experiments, db=db)
    print(transitions.groupby(["pool", "type"]).size().to_string())
    results = dec.transition_decoding(args.experiments, transitions, min_speed=args.min_speed,
                                      n_shuffles=args.n_shuffles, min_mvl=args.min_mvl,
                                      min_stability=args.min_stability, use_mi=not args.no_mi, bin_s=args.bin_s,
                                      min_cells=args.min_cells, n_decode_shuffles=args.n_decode_shuffles,
                                      cache_dir=args.cache_dir,
                                      tuning_cache_dir=args.tuning_cache_dir, db=db)
    print(results.groupby(["light", "part", "status"]).size().to_string())
    print(f"done: {len(results)} rows in {args.cache_dir}")


if __name__ == "__main__":
    main()

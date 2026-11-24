"""Object-vector cells (OV score and Bayesian fields), cached for notebooks/OV_cells.ipynb.

Runs tuning_functions.ov_cells.ov_analysis and ov_field_hd.field_hd_analysis outside the notebook (on the HPC:
scripts/hpc/ov_cells.sh, where the spike blobs are read straight from Ceph). Caches in results/ov_cells/:
<experiment>__data__<hash>.pkl (frames, head direction and spikes, the slow part), <experiment>__<hash>.pkl (the OV
results) and <experiment>__fieldhd__<hash>.pkl (head direction in the OV fields); the notebook reads the last two.
Run with the notebook's settings so the hashes match.

    uv run python scripts/run_ov_cells.py ProjectAeonOVC-2026-09-14_001 --min-speed 3
    uv run python scripts/run_ov_cells.py ProjectAeonOVC-2026-09-14_001 --list    # periods only, no fetch
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tuning_functions import ov_cells as ov  # noqa: E402
from tuning_functions import ov_field_hd as ovh  # noqa: E402
from utils.dj_queries import connect  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiments", nargs="+", help="experiment names")
    parser.add_argument("--min-speed", type=float, default=None, help="cm/s; frames slower than this are dropped")
    parser.add_argument("--n-shuffles", type=int, default=ov.N_SHUFFLES, help="circular shifts per test")
    parser.add_argument("--cache-dir", type=Path, default=ov.CACHE_DIR, help="where the data and results go")
    parser.add_argument("--list", action="store_true", help="print the periods analysed and exit (no spikes fetched)")
    args = parser.parse_args()

    db = connect()
    for exp in args.experiments:
        periods = ov.epoch_periods(exp, db)
        print(f"{exp}:\n" + periods.groupby(["identity", "position"])["sole_h"].agg(["size", "sum"])
              .rename(columns={"size": "periods", "sum": "hours"}).round(2).to_string())
        if args.list:
            continue
        # frames + spikes (periods cached without head direction are loaded again; the OV results stay valid)
        ovd = ov.load_ov_data(exp, min_speed=args.min_speed, cache_dir=args.cache_dir, db=db)
        units, fields = ov.ov_analysis(exp, min_speed=args.min_speed, n_shuffles=args.n_shuffles,
                                       cache_dir=args.cache_dir, db=db, data=ovd)
        tested = units[units["tested"]]
        print(tested.groupby("identity")[["ov_cell_score", "ov_cell_bayes_paper", "ov_cell_bayes_corrected"]]
              .sum().to_string())
        print(f"done: {len(tested)} unit-identities tested, {len(fields)} fields in {args.cache_dir}")
        ovh.field_hd_analysis(exp, units, min_speed=args.min_speed, cache_dir=args.cache_dir, db=db, data=ovd)
        del ovd


if __name__ == "__main__":
    main()

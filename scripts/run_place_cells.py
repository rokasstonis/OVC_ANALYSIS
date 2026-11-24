"""Place cells (spatial information vs circular shifts, half-session stability, field size), cached for
notebooks/place_cells.ipynb.

Runs tuning_functions.place_cells.place_analysis outside the notebook. Reads the OV-cell data cache
(results/ov_cells/<experiment>__data__<hash>.pkl; fetched first if it isn't there, which is slow: run
scripts/run_ov_cells.py on the HPC for that) and writes results/place_cells/<experiment>__<hash>.pkl. Run with the
notebook's settings so the hashes match.

    uv run python scripts/run_place_cells.py ProjectAeonOVC-2026-09-14_001 --min-speed 3
    uv run python scripts/run_place_cells.py ProjectAeonOVC-2026-09-14_001 --min-speed 3 --periods all
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tuning_functions import ov_cells as ov  # noqa: E402
from tuning_functions import place_cells as pc  # noqa: E402
from utils.dj_queries import connect  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiments", nargs="+", help="experiment names")
    parser.add_argument("--min-speed", type=float, default=None, help="cm/s; as the OV data cache (its key)")
    parser.add_argument("--periods", default=pc.PERIODS,
                        help='"empty" (default), "all", "Shelter", "Object" or one landmark, e.g. "Shelter 1"')
    parser.add_argument("--n-shuffles", type=int, default=pc.N_SHUFFLES, help="circular shifts per unit")
    parser.add_argument("--smooth-cm", type=float, default=pc.SMOOTH_CM, help="sd of the map smoothing (cm)")
    parser.add_argument("--cache-dir", type=Path, default=pc.CACHE_DIR, help="where the results go")
    parser.add_argument("--data-dir", type=Path, default=ov.CACHE_DIR, help="where the OV data cache is")
    args = parser.parse_args()

    db = connect()
    for exp in args.experiments:
        units, _ = pc.place_analysis(exp, periods=args.periods, min_speed=args.min_speed, n_shuffles=args.n_shuffles,
                                     smooth_cm=args.smooth_cm, cache_dir=args.cache_dir, data_dir=args.data_dir, db=db)
        print(f"{exp}: {int(pc.is_place_cell(units).sum())} place cells of {int(units['tested'].sum())} tested")


if __name__ == "__main__":
    main()

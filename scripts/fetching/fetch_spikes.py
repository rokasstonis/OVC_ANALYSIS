"""Fetch spike times and bombcell labels of the global units that have a 'good' entry; save them to one file.

Every sorted unit has a global unit. A global unit has one entry (per-block unit) per block it was
found in: one entry if it was not matched, several if unit matching linked it across blocks. A global
unit is fetched if any of its entries is labelled 'good', whether it has one entry or several; all of
its entries are kept, each with its own label.

Spike times come from UnitMatching.Spikes, where each ephys chunk belongs to one entry (the block that
owns it), so concatenating a global unit's entries gives its spikes with block overlaps counted once.

Fast on the HPC (files read straight from Ceph): sbatch scripts/hpc/fetch_spikes.sh, then copy
results/spikes/ back. Locally it also works over the SSH tunnel with /Volumes/aeon mounted, but slowly.

    uv run python scripts/fetching/fetch_spikes.py

The output is a pickled DataFrame, one row per entry:
insertion_number, electrode_group, global_unit, block_start, block_end, unit, bombcell_label, n_spikes,
spike_times (sorted datetime64[ns], HARP time). Load it with

    import numpy as np, pandas as pd
    df = pd.read_pickle("results/spikes/ProjectAeonOVC-2026-08-31_001__ps405__good.pkl")
    unit = df[df.global_unit == 12]
    spikes = np.sort(np.concatenate(unit.spike_times.to_list()))   # whole global unit
"""

import hashlib
import sys
from datetime import datetime, timedelta
from pathlib import Path, PurePath

import datajoint as dj
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from utils.dj_queries import connect  # noqa: E402

# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------
EXPERIMENT_NAME = "ProjectAeonOVC-2026-09-14_001"
PARAMSET_ID = 405  # spike sorting paramset
# None = all blocks, or a block folder name (as under ephys_blocks/, same as BLOCK in step03 in AEON_OVC),
# or a list of them, e.g. ["2026-09-14T16-35-05_2026-09-15T21-35-05", "2026-09-15T15-35-05_2026-09-16T20-35-05"]
# Only entries in these blocks are fetched; a global unit counts as good if any of its entries is good.
BLOCK = None
OUT_DIR = REPO / "results" / "spikes"

UNIT_KEY = ["insertion_number", "global_unit"]


def block_restriction(block):
    """Restriction selecting the block(s) named by folder name ``{block_start}_{block_end}``.

    Folder names drop the microseconds stored in the DB, so each bound is matched within 1 s.
    A list gives a list of restrictions, which DataJoint combines with OR.
    """
    if isinstance(block, (list, tuple)):
        return [block_restriction(b) for b in block]
    name = PurePath(str(block).rstrip("/")).name
    start, end = (datetime.strptime(s, "%Y-%m-%dT%H-%M-%S") for s in name.split("_"))
    one_s = timedelta(seconds=1)
    return (
        f"block_start >= '{start}' AND block_start < '{start + one_s}' AND "
        f"block_end >= '{end}' AND block_end < '{end + one_s}'"
    )


def fetch_good_global_units(experiment_name, paramset_id, block=None, db=None):
    """One row per entry of every global unit with at least one bombcell 'good' entry (see module docstring)."""
    db = db or connect()
    r = {"experiment_name": experiment_name, "paramset_id": str(paramset_id)}
    labels = (db.bombcell.BombcellLabel.Unit & r & {"bombcell_paramset_id": 1}).proj("bombcell_label")

    # Global units with at least one 'good' entry, judged over all blocks
    ins, gu = (db.spike_sorting.UnitMatching.Unit & r & (labels & {"bombcell_label": "good"}).proj()).to_arrays(
        "insertion_number", "global_unit"
    )
    good_units = sorted({(int(i), int(g)) for i, g in zip(ins, gu)})
    print(f"{experiment_name}, paramset {paramset_id}: {len(good_units)} good global units")

    # Their entries (in the selected blocks), each with its own label
    entries_q = db.spike_sorting.UnitMatching.Unit & r
    spikes_q = db.spike_sorting.UnitMatching.Spikes & r
    if block is not None:
        entries_q = entries_q & block_restriction(block)
        spikes_q = spikes_q & block_restriction(block)
    entries = pd.DataFrame(entries_q.proj("global_unit").to_dicts())
    entries = entries[pd.MultiIndex.from_frame(entries[UNIT_KEY]).isin(good_units)]
    lab = pd.DataFrame(labels.to_dicts())
    entries = entries.merge(lab, on=[c for c in entries.columns if c in lab.columns], how="left")

    # Spike times are files in dj_store; an unmounted share otherwise shows up as "Missing external file"
    store = Path(dj.config["stores"]["dj_store"]["location"])
    if not store.is_dir():
        raise SystemExit(f"Spike-time store {store} is not reachable: mount the aeon share (or run on the HPC).")

    # One query per global unit, so progress shows during the fetch; chunks grouped into entries by block
    spikes = {}
    units_in_selection = sorted(set(map(tuple, entries[UNIT_KEY].to_numpy().tolist())))
    for n, (i, g) in enumerate(units_in_selection, 1):
        block_starts, times = (spikes_q & {"insertion_number": i, "global_unit": g}).to_arrays(
            "block_start", "spike_times"
        )
        for b in set(block_starts):
            parts = [t for bs, t in zip(block_starts, times) if bs == b]
            spikes[(i, g, b)] = np.sort(np.concatenate(parts).astype("datetime64[ns]"))
        print(f"{n}/{len(units_in_selection)} global unit {g}: {sum(len(t) for t in times):,} spikes", flush=True)

    empty = np.array([], dtype="datetime64[ns]")
    entries["spike_times"] = [
        spikes.get((i, g, b), empty)
        for i, g, b in zip(entries["insertion_number"], entries["global_unit"], entries["block_start"])
    ]
    entries["n_spikes"] = entries["spike_times"].map(len)
    cols = ["insertion_number", "electrode_group", "global_unit", "block_start", "block_end", "unit",
            "bombcell_label", "n_spikes", "spike_times"]
    return entries[cols].sort_values(["insertion_number", "global_unit", "block_start"]).reset_index(drop=True)


def output_path(experiment_name, paramset_id, block=None):
    """results/spikes/<experiment>__ps<paramset>__good[__blocks-<hash>].pkl"""
    tag = "" if block is None else "__blocks-" + hashlib.md5(str(block).encode()).hexdigest()[:8]
    return OUT_DIR / f"{experiment_name}__ps{paramset_id}__good{tag}.pkl"


if __name__ == "__main__":
    df = fetch_good_global_units(EXPERIMENT_NAME, PARAMSET_ID, BLOCK)
    path = output_path(EXPERIMENT_NAME, PARAMSET_ID, BLOCK)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_pickle(path)

    n_entries = df.groupby(UNIT_KEY).size()
    print(f"\n{len(n_entries)} global units by number of entries: {n_entries.value_counts().sort_index().to_dict()}")
    print(f"{len(df)} entries by label: {df['bombcell_label'].value_counts(dropna=False).to_dict()}")
    print(f"{df['n_spikes'].sum():,} spikes -> {path}")

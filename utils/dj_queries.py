"""Read-only helpers for the aeon_foragingOVC_* DataJoint schemas (see docs/querying_the_database.md).

Tables are opened by schema name (dj.VirtualModule), so only datajoint + aeon_mecha (for the storage
codecs) are needed. All times are HARP times: timezone-naive datetimes for table attributes,
datetime64[ns] arrays for spike times and behaviour.

    from utils.dj_queries import connect, spikes_between, align, presence_periods
    db = connect()
    spikes = spikes_between(db, "ProjectAeonOVC-2026-09-14_001", start, end, labels=["good"])
"""

import os
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

# HDF5 file locking fails on the SMB-mounted dj_store ("NetCDF: HDF error" opening xarray values); reads only here
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import numpy as np
import pandas as pd

SCHEMA_PREFIX = "aeon_foragingOVC_"
GOOD = "good"
GLOBAL_UNIT_KEY = ["subject", "insertion_number", "global_unit"]
FETCH_THREADS = 16          # external blobs are one file each on the SMB share (~1.5 s per read): parallel is ~2x faster


def connect(prefix=SCHEMA_PREFIX):
    """Open the schemas used for analysis; returns a namespace of virtual modules.

    db.acquisition, db.ephys, db.spike_sorting (UnitMatching, SyncedSpikes, ...), db.behav
    (ovc_behav: Kinematics, ObjectRegistration, SoundStimulus, EscapeTrial, LightPeriod, ...),
    db.bombcell (ovc_bombcell), db.pose (foragingABC pose).
    """
    import datajoint as dj

    import aeon.dj_pipeline  # noqa: F401  registers the <xarray> / <blob@dj_store> / <aeon_stream> codecs

    names = {
        "acquisition": "acquisition",
        "ephys": "ephys",
        "spike_sorting": "spike_sorting",
        "behav": "ovc_behav",
        "bombcell": "ovc_bombcell",
        "pose": "pose",
    }
    return SimpleNamespace(**{attr: dj.VirtualModule(attr, prefix + schema) for attr, schema in names.items()})


def _ts(t):
    """Timestamp -> naive datetime usable in a restriction string / dict."""
    return pd.Timestamp(t).tz_localize(None).to_pydatetime()


def unit_labels(db, experiment_name):
    """Matched units per block with bombcell_label (as stored, per block) and effective_label: 'good' in every
    block of a global unit that bombcell labels good in any of its blocks, otherwise the block's own label."""
    exp = {"experiment_name": experiment_name}
    units = pd.DataFrame((db.spike_sorting.UnitMatching.Unit & exp).proj("global_unit").to_dicts())
    lab = pd.DataFrame((db.bombcell.BombcellLabel.Unit & exp).proj("bombcell_label").to_dicts())
    if units.empty or lab.empty:
        return pd.DataFrame(columns=["block_start", "electrode_group", "global_unit", "bombcell_label",
                                     "effective_label"])
    units = units.merge(lab, on=[c for c in units.columns if c in lab.columns], how="left")
    good = units.groupby(GLOBAL_UNIT_KEY)["bombcell_label"].transform(lambda s: (s == GOOD).any())
    units["effective_label"] = units["bombcell_label"].mask(good, GOOD)
    return units


def labelled_blocks(db, experiment_name, labels):
    """Set of (block_start, electrode_group, global_unit) whose unit's effective label (see unit_labels) is one of
    `labels`; for ["good"], every block of a global unit that is good in any block."""
    units = unit_labels(db, experiment_name)
    units = units[units["effective_label"].isin(labels)]
    return set(zip(units["block_start"], units["electrode_group"], units["global_unit"]))


def spikes_between(db, experiment_name, start, end, labels=None):
    """Spike times of matched (global) units between start and end.

    Returns {(electrode_group, global_unit): datetime64[ns] array}, sorted. Each ephys chunk's spikes
    come from the one block that owns it, so block overlaps are not double counted. With `labels`
    (bombcell, e.g. ["good"]) a unit's spikes are kept only from blocks where its effective label is one
    of them; a global unit good in any block is good in all of them (unit_labels).
    Only the ephys chunks overlapping [start, end] are fetched.
    """
    return spikes_in_windows(db, experiment_name, [(start, end)], labels)


def merge_windows(windows):
    """[(start, end), ...] -> sorted, non-overlapping (starts, ends) datetime64[ns] arrays."""
    w = sorted((np.datetime64(_ts(a), "ns"), np.datetime64(_ts(b), "ns")) for a, b in windows)
    merged = [list(w[0])] if w else []
    for a, b in w[1:]:
        if a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return (np.array([m[0] for m in merged], dtype="datetime64[ns]"),
            np.array([m[1] for m in merged], dtype="datetime64[ns]"))


def spikes_in_windows(db, experiment_name, windows, labels=None, by_insertion=False):
    """Spike times of matched (global) units within any of `windows` [(start, end), ...], as spikes_between.

    Returns {(electrode_group, global_unit): datetime64[ns] array}, or keyed (insertion_number, electrode_group,
    global_unit) with by_insertion. Spike times are external blobs (one file per unit and ephys chunk), so only the
    ephys chunks overlapping a window are fetched, and with `labels` only the global units that carry one of them
    in some block (selected in the query, before any blob is read). The files are read FETCH_THREADS at a time.
    """
    from datajoint.codecs import decode_attribute

    exp = {"experiment_name": experiment_name}
    starts, ends = merge_windows(windows)
    if not len(starts):
        return {}
    overlap = [f"chunk_start <= '{_ts(b)}' AND chunk_end >= '{_ts(a)}'" for a, b in zip(starts, ends)]
    chunk_starts = np.unique((db.ephys.EphysChunk & exp & overlap).to_arrays("chunk_start"))
    if len(chunk_starts) == 0:
        return {}
    q = db.spike_sorting.UnitMatching.Spikes & exp & [{"chunk_start": c} for c in chunk_starts]
    allowed = None
    if labels:
        units = unit_labels(db, experiment_name)
        units = units[units["effective_label"].isin(labels)]
        if units.empty:
            return {}
        allowed = set(zip(units["block_start"], units["electrode_group"], units["global_unit"]))
        q = q & units[GLOBAL_UNIT_KEY].drop_duplicates().to_dict("records")
    q = q.proj("spike_times")
    decode = lambda name, value: decode_attribute(q.heading[name], value, False, connection=q.connection)
    rows = []
    for raw in q.cursor(as_dict=True):  # keys and blob metadata only; no file is read yet
        r = {k: decode(k, v) for k, v in raw.items() if k != "spike_times"}
        if allowed is None or (r["block_start"], r["electrode_group"], r["global_unit"]) in allowed:
            rows.append((r, raw["spike_times"]))
    with ThreadPoolExecutor(FETCH_THREADS) as pool:
        blobs = list(pool.map(lambda row: decode("spike_times", row[1]), rows))
    out = {}
    for (r, _), spike_times in zip(rows, blobs):
        t = np.asarray(spike_times, dtype="datetime64[ns]")
        i = np.searchsorted(starts, t, side="right") - 1
        t = t[(i >= 0) & (t < ends[np.clip(i, 0, None)])]
        key = (r["electrode_group"], int(r["global_unit"]))
        if by_insertion:
            key = (int(r["insertion_number"]),) + key
        out[key] = np.concatenate([out[key], t]) if key in out else t
    return {k: np.sort(v) for k, v in sorted(out.items())}


def to_seconds(t, ref):
    """datetime(s) -> float seconds relative to ref (what pynapple's t= expects)."""
    return (np.asarray(t, dtype="datetime64[ns]") - np.datetime64(_ts(ref), "ns")) / np.timedelta64(1, "s")


def align(spikes, t0):
    """{unit: datetime64 spike times} -> {unit: seconds relative to t0}."""
    return {u: to_seconds(t, t0) for u, t in spikes.items()}


def unit_coverage(db, experiment_name):
    """Per global unit, the blocks it was matched in: DataFrame electrode_group, global_unit, block_start,
    block_end. Use it to compute rates only over time the unit was actually tracked."""
    rows = (db.spike_sorting.UnitMatching.Unit & {"experiment_name": experiment_name}).proj("global_unit").to_dicts()
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df[["electrode_group", "global_unit", "block_start", "block_end"]].drop_duplicates()


def sound_events(db, experiment_name, with_light=True):
    """All sound stimuli: stim_onset, stim_offset, sound_index, sound_name, duration_s, and (with_light)
    light_condition at onset ('light' / 'dark' / 'unknown') from LightPeriod."""
    exp = {"experiment_name": experiment_name}
    cols = ["stim_onset", "stim_offset", "sound_index", "sound_name", "duration_s"]
    ev = pd.DataFrame((db.behav.SoundStimulus.Event & exp).to_dicts(order_by="stim_onset"))
    if ev.empty:
        return pd.DataFrame(columns=cols)
    ev = ev[cols]
    if with_light:
        periods = pd.DataFrame((db.behav.LightPeriod.Period & exp).to_dicts(order_by="period_start"))
        ev["light_condition"] = None
        for p in periods.itertuples():
            inside = (ev["stim_onset"] >= p.period_start) & (ev["stim_onset"] < p.period_end)
            ev.loc[inside, "light_condition"] = p.condition
    return ev.reset_index(drop=True)


def presence_periods(db, experiment_name, identity, position):
    """Periods when a shelter/object (identity 'Shelter' / 'Object', position e.g. '1', 'sleep') was present.

    Registrations that continue into each other (merged_into_next: re-registered at the same place)
    are joined into one period. Returns DataFrame start, end (NaT = until the end of the experiment),
    object_ids, duration_h, numbered in time order ('occurrence' 1 = first time at that position).
    """
    q = (db.behav.ObjectRegistration.Object & {"experiment_name": experiment_name}
         & {"identity": identity, "position_category": str(position)})
    rows = pd.DataFrame(q.to_dicts(order_by="object_onset"))
    if rows.empty:
        return pd.DataFrame(columns=["occurrence", "start", "end", "object_ids", "duration_h"])
    periods = []
    for r in rows.itertuples():
        if periods and periods[-1]["end"] == r.object_onset:
            periods[-1]["end"] = r.object_offset
            periods[-1]["object_ids"].append(r.object_id)
        else:
            periods.append({"start": r.object_onset, "end": r.object_offset, "object_ids": [r.object_id]})
    out = pd.DataFrame(periods)
    out.insert(0, "occurrence", np.arange(1, len(out) + 1))
    out["end"] = pd.to_datetime(out["end"])
    out["duration_h"] = (out["end"] - pd.to_datetime(out["start"])).dt.total_seconds() / 3600
    return out


def experiment_end(db, experiment_name):
    """End of the last behaviour chunk (use for presence periods with end = NaT)."""
    ends = (db.acquisition.Chunk & {"experiment_name": experiment_name}).to_arrays("chunk_end")
    return pd.Timestamp(max(ends)) if len(ends) else pd.NaT


def _chunk_xarrays(db, table, attr, experiment_name, start, end, restriction=None):
    """Concatenate the per-chunk xarrays in `attr` of `table` between start and end (None if there are none)."""
    import xarray as xr

    exp = {"experiment_name": experiment_name}
    start, end = _ts(start), _ts(end)
    chunks = (db.acquisition.Chunk & exp & f"chunk_start <= '{end}'" & f"chunk_end >= '{start}'").to_arrays("chunk_start")
    if not len(chunks):
        return None
    q = table & exp & [{"chunk_start": c} for c in chunks]
    if restriction is not None:
        q = q & restriction
    rows = q.to_dicts(order_by="chunk_start")
    parts = [r[attr].sel(time=slice(np.datetime64(start), np.datetime64(end))) for r in rows]
    parts = [p for p in parts if p.sizes.get("time", 0)]
    if not parts:
        return None
    ds = xr.concat(parts, dim="time").sortby("time")
    _, idx = np.unique(ds["time"].values, return_index=True)
    return ds.isel(time=np.sort(idx))


def kinematics_between(db, experiment_name, start, end, camera="CameraTop"):
    """Kinematics (xarray Dataset: positions, speed, head/body/movement direction, ...) between start and end."""
    return _chunk_xarrays(db, db.behav.Kinematics, "kinematics_data", experiment_name, start, end,
                          {"device_name": camera})


def object_kinematics_between(db, experiment_name, object_ids, start, end, camera="CameraTop"):
    """ObjectKinematics (distances, bearings, object-centred position, radial velocity) relative to the
    registered object(s) `object_ids` between start and end. Pass the object_ids of one presence period
    (presence_periods(...)["object_ids"]); frames exist only while those objects are present."""
    ids = [{"object_id": int(i)} for i in np.atleast_1d(object_ids)]
    return _chunk_xarrays(db, db.behav.ObjectKinematics, "object_kinematics", experiment_name, start, end,
                          [{"device_name": camera, **i} for i in ids])


def tracked_seconds(coverage, unit, windows):
    """Seconds of `windows` [(start, end), ...] during which `unit` (electrode_group, global_unit) was tracked,
    i.e. covered by one of its blocks (coverage = unit_coverage(db, exp)). Overlapping blocks count once."""
    shank, gu = unit
    blocks = coverage[(coverage["electrode_group"] == shank) & (coverage["global_unit"] == gu)]
    total = 0.0
    for a, b in windows:
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        spans = sorted((max(a, pd.Timestamp(s)), min(b, pd.Timestamp(e)))
                       for s, e in zip(blocks["block_start"], blocks["block_end"]))
        cur_s = cur_e = None
        for s, e in spans:
            if e <= s:
                continue
            if cur_e is None or s > cur_e:
                if cur_e is not None:
                    total += (cur_e - cur_s).total_seconds()
                cur_s, cur_e = s, e
            else:
                cur_e = max(cur_e, e)
        if cur_e is not None:
            total += (cur_e - cur_s).total_seconds()
    return total

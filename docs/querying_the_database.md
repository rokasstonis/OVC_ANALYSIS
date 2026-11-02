# Querying the AEON OVC database from OVC_ANALYSIS

How to get spikes and behaviour out of DataJoint (`aeon_foragingOVC_*` schemas on `aeondj`) in this repo.
Everything here is read-only: nothing below inserts or deletes.

## 1. Before you start

1. **Environment.** Use this repo's `.venv` (kernel `.../OVC_ANALYSIS/.venv/bin/python`). It has `datajoint` and
   `aeon-mecha`; the latter is only imported to register the storage codecs.
2. **Database tunnel.** `datajoint.json` points at `127.0.0.1:3307`, so open your SSH tunnel to `aeondj` first.
   "Connection refused" on `127.0.0.1` means the tunnel is down.
3. **Data store.** Large values (spike times, trajectories) live in files under `dj_store`, configured as
   `/Volumes/aeon/aeon/dj_store`, so `/Volumes/aeon` must be mounted.
4. **Credentials** are read from `.secrets/` (`database.user`, `database.password`).
5. **Working directory.** Run from the repo root (or a notebook in `notebooks/` that `chdir`s to the root, as the
   example notebooks do), so `datajoint.json` and `utils/` are found.

Quick check: `uv run python smoke_test.py --db`.

## 2. Connecting

```python
from utils.dj_queries import connect

db = connect()          # namespace of schemas, opened by name
db.behav.ObjectRegistration.Object    # a table
```

`connect()` opens these schemas (prefix `aeon_foragingOVC_`):

| `db.` | schema | what's in it |
|---|---|---|
| `acquisition` | `acquisition` | experiments, epochs, hourly behaviour chunks (`Chunk`), light / message logs |
| `ephys` | `ephys` | ephys epochs, ephys chunks (`EphysChunk`), blocks (`EphysBlock`), sync models |
| `spike_sorting` | `spike_sorting` | sorting, `SortedSpikes`, `SyncedSpikes` (HARP spike times per block unit), `UnitMatching` (global units across blocks) |
| `bombcell` | `ovc_bombcell` | `BombcellLabel.Unit`: good / mua / noise / non_soma per block unit |
| `behav` | `ovc_behav` | `Kinematics`, `ObjectRegistration`, `ObjectKinematics`, `SoundStimulus`, `LightPeriod`, `ObjectLightOverlap`, `EscapeTrial` |
| `pose` | `pose` | foragingABC SLEAP pose tables |

To explore a table: `db.behav.Kinematics.describe()` prints its definition; `db.behav.Kinematics.heading` lists
attributes; `len(table & restriction)` counts rows without fetching.

## 3. DataJoint in five lines

```python
exp = {"experiment_name": "ProjectAeonOVC-2026-09-14_001"}
q = db.behav.SoundStimulus.Event & exp                    # restrict with a dict (AND of equalities)
q = q & "sound_index = 20"                                 # ... or an SQL condition string
q = q & [{"sound_index": 12}, {"sound_index": 20}]         # ... a list of dicts means OR
df = q.to_pandas()                                         # fetch: to_pandas / to_dicts / to_arrays("attr") / fetch1("attr")
```

- Nothing is fetched until `to_*` / `fetch1`; restrict first, then fetch.
- `.proj("a", "b")` keeps only the primary key plus `a`, `b`. Use it to avoid fetching big columns (spike times,
  xarray datasets) when you only need keys or numbers.
- `A * B` joins on shared attribute names. Across schemas, DataJoint 2 may refuse a join whose shared attributes
  have different origins ("lineage" error); `.proj()` both sides, or fetch both as DataFrames and `merge` in pandas
  (this is what `utils/dj_queries.py` does).
- MariaDB returns `json` columns as strings: `json.loads(value)`.

## 4. Where things are and their conventions

- **Clock.** Every time is HARP time: table attributes are naive `datetime`s (UTC), spike times and behaviour are
  `datetime64[ns]` arrays. Spikes and behaviour are already aligned; just subtract.
- **Spikes.** Use global (matched) units: `spike_sorting.UnitMatching.Spikes`, one row per (global unit, ephys
  chunk) with `spike_times`. Each chunk's spikes come from one block, so overlapping blocks aren't double counted.
  A global unit only exists during the blocks it was matched in (`UnitMatching.Unit`: `block_start`, `block_end`);
  use those when computing rates over long periods (`unit_coverage()`).
- **Unit labels.** `ovc_bombcell.BombcellLabel.Unit.bombcell_label` per block unit (`good`, `mua`, `noise`,
  `non_soma`). Only Kilosort-`good` clusters reached the database (sorting paramset 403 keeps
  `keep_good_only=True`). For filtering, a global unit that is `good` in any of its blocks counts as `good` in all of
  them (`effective_label`, see `unit_labels()`); the stored labels are unchanged.
- **Sound.** `ovc_behav.SoundStimulus.Event`: `stim_onset`, `stim_offset` (= onset + nominal duration from the
  sound file name; the sound card logs no stop event), `sound_index`, `sound_name`.
- **Light.** `ovc_behav.LightPeriod.Period`: `light` / `dark` / `unknown` intervals from Environment LightEvents
  channels 3/7 only. A dark period ends at the next logged light sample (up to ~60 s late).
- **Shelter / object.** `ovc_behav.ObjectRegistration.Object`: `identity` (`Shelter` / `Object`),
  `position_category` (`1`, `2`, `3`, `sleep`, `trace`, `dario's bit`), `object_onset` / `object_offset`
  (NULL = until the end), `polygon_cm`, centre. Present from registration until 5 min before the next
  registration, without a gap when re-registered at the same place (`merged_into_next`).
- **Behaviour.** `ovc_behav.Kinematics` (one xarray per hourly chunk, 50 Hz): `centroid_position`,
  `head_position` (ear midpoint), `speed`, `head_direction`, `body_direction`, `movement_direction`,
  `angular_head_velocity`. `ovc_behav.ObjectKinematics` per (chunk, object present): distances, bearings,
  object-centred position, radial velocity. Angles in degrees in the arena cm frame: 0° = +x, counter-clockwise,
  −180..180; egocentric bearings: 0 = ahead, + = left.
- **Trials.** `ovc_behav.EscapeTrial`: per stimulus, light at onset (`is_dark`), speeds, latencies, and a −5..+15 s
  `trajectory`; `EscapeTrial.Object`: per shelter/object present at onset, distances / bearings / time to enter.

## 5. Helpers in `utils/dj_queries.py`

| function | returns |
|---|---|
| `connect()` | the schema namespace above |
| `spikes_between(db, exp, start, end, labels=None)` | `{(shank, global_unit): datetime64 spike times}` in `[start, end)`; fetches only overlapping ephys chunks |
| `spikes_in_windows(db, exp, windows, labels=None, by_insertion=False)` | the same for several `[(start, end), ...]` windows in one query; with `labels`, only those units' spike blobs are read |
| `align(spikes, t0)` | the same with times in seconds relative to `t0` |
| `unit_labels(db, exp)` | matched units per block with `bombcell_label` (stored) and `effective_label` |
| `sound_events(db, exp)` | DataFrame of stimuli with `light_condition` at onset |
| `presence_periods(db, exp, identity, position)` | DataFrame of presence periods (`occurrence` 1 = first time) |
| `unit_coverage(db, exp)` | blocks each global unit was matched in |
| `kinematics_between(db, exp, start, end)` | Kinematics xarray for a time window |
| `object_kinematics_between(db, exp, object_ids, start, end)` | ObjectKinematics xarray (distances, bearings) relative to those objects |
| `to_seconds(t, ref)` | datetimes → float seconds from `ref` (pynapple's `t=`) |
| `experiment_end(db, exp)` | end of the last behaviour chunk |
| `tracked_seconds(coverage, unit, windows)` | time within `windows` that a unit's blocks cover (for rates) |

`labels=["good"]` keeps every global unit that bombcell labels good in at least one of its blocks, with its spikes
from all its blocks; other labels (`"mua"`, `"non_soma"`, ...) select by the block's own label among the rest.
`labels=None` keeps every matched unit.

## 6. Examples

Common setup:

```python
import numpy as np
import pandas as pd
from utils.dj_queries import (align, connect, experiment_end, kinematics_between, object_kinematics_between,
                              presence_periods, sound_events, spikes_between, to_seconds, tracked_seconds,
                              unit_coverage)

db = connect()
EXP = "ProjectAeonOVC-2026-09-14_001"
```

### 6.1 Spikes around the onset of a specific sound stimulus

```python
events = sound_events(db, EXP)
print(events[["stim_onset", "sound_name", "light_condition"]])

# e.g. the second presentation of the 17-20 kHz sweep
stim = events[events["sound_name"] == "MAX_17kHz_to_20kHz_3x3s"].iloc[1]
t0 = stim["stim_onset"]

pre, post = 5, 10                                   # seconds around onset
spikes = spikes_between(db, EXP, t0 - pd.Timedelta(seconds=pre), t0 + pd.Timedelta(seconds=post), labels=["good"])
rel = align(spikes, t0)                             # {(shank, global_unit): seconds from onset}

import matplotlib.pyplot as plt
units = sorted(rel)
plt.eventplot([rel[u] for u in units], linelengths=0.8)
plt.axvspan(0, stim["duration_s"], color="0.9", zorder=0)
plt.xlabel("time from sound onset (s)"); plt.ylabel("global unit")
```

### 6.2 All sound stimuli in the dark

`light_condition` is the `LightPeriod` condition at onset (`EscapeTrial.is_dark` gives the same per trial).

```python
events = sound_events(db, EXP)
dark = events[events["light_condition"] == "dark"].reset_index(drop=True)
print(f"{len(dark)} of {len(events)} stimuli in the dark")

pre, post = 5, 10
trials = []                                         # one dict per stimulus: {(shank, unit): seconds from onset}
for t0 in dark["stim_onset"]:
    s = spikes_between(db, EXP, t0 - pd.Timedelta(seconds=pre), t0 + pd.Timedelta(seconds=post), labels=["good"])
    trials.append(align(s, t0))

# PSTH of one unit across the dark stimuli (50 ms bins)
unit = sorted(set().union(*trials))[0]
bins = np.arange(-pre, post + 0.05, 0.05)
counts = np.mean([np.histogram(tr.get(unit, []), bins)[0] for tr in trials], axis=0) / 0.05   # Hz
plt.step(bins[:-1], counts, where="post"); plt.axvline(0, color="k")
```

### 6.3 Spikes while the shelter is at position 1 for the first time

```python
periods = presence_periods(db, EXP, "Shelter", "1")
print(periods)                                      # occurrence, start, end, object_ids, duration_h

first = periods.iloc[0]
end = first["end"] if pd.notna(first["end"]) else experiment_end(db, EXP)
spikes = spikes_between(db, EXP, first["start"], end, labels=["good"])
print(f"{len(spikes)} units, {sum(len(t) for t in spikes.values())} spikes in "
      f"{(end - first['start']).total_seconds() / 3600:.2f} h")
```


### 6.4 All spikes while the shelter is at position 1

Concatenate every presence period. For rates, divide by the time each unit was actually tracked (the overlap of
the periods with the unit's blocks), not by the total duration.

```python
periods = presence_periods(db, EXP, "Shelter", "1")
spikes_all, windows = {}, []
for p in periods.itertuples():
    end = p.end if pd.notna(p.end) else experiment_end(db, EXP)
    windows.append((pd.Timestamp(p.start), pd.Timestamp(end)))
    for unit, t in spikes_between(db, EXP, p.start, end, labels=["good"]).items():
        spikes_all[unit] = np.concatenate([spikes_all.get(unit, np.array([], "datetime64[ns]")), t])

# firing rate per unit over the time it was tracked while the shelter was at position 1
cov = unit_coverage(db, EXP)
rates = {u: len(t) / max(tracked_seconds(cov, u, windows), 1e-9) for u, t in spikes_all.items()}
pd.Series(rates, name="rate_hz").sort_values(ascending=False).head()
```

### 6.5 Behaviour (head direction, position, speed) as pynapple Tsd

`kinematics_between` returns an `xarray.Dataset` on the SLEAP frame times (~50 Hz, `datetime64` HARP time) with
dims `time` and `space` (`x`, `y`). Variables:

| variable | dims | unit |
|---|---|---|
| `centroid_position`, `head_position` (ear midpoint) | time × space | cm |
| `velocity` (centroid) | time × space | cm/s |
| `speed` | time | cm/s |
| `head_direction`, `body_direction`, `movement_direction` (NaN below 5 cm/s) | time | deg, −180..180 |
| `head_direction_confidence` | time | 0–1 (ear separation / its median; halved if the sign check fell back) |
| `angular_head_velocity` | time | deg/s, + = counter-clockwise |

Frames without a usable pose are NaN. pynapple wants float seconds (`to_seconds`) and radians. Use the **same
`ref`** for behaviour and spikes so they share a time axis.

```python
import pynapple as nap

# e.g. the first time the shelter is at position 1 (6.3)
first = presence_periods(db, EXP, "Shelter", "1").iloc[0]
start = first["start"]
end = first["end"] if pd.notna(first["end"]) else experiment_end(db, EXP)
ref = pd.Timestamp(start)                           # time zero for everything below

kin = kinematics_between(db, EXP, start, end)
t = to_seconds(kin["time"].values, ref)

hd = nap.Tsd(t=t, d=np.deg2rad(kin["head_direction"].values) % (2 * np.pi))   # radians, 0..2pi
hd_conf = nap.Tsd(t=t, d=kin["head_direction_confidence"].values)
speed = nap.Tsd(t=t, d=kin["speed"].values)
ahv = nap.Tsd(t=t, d=np.deg2rad(kin["angular_head_velocity"].values))          # rad/s
pos = nap.TsdFrame(t=t, d=kin["head_position"].values, columns=["x", "y"])     # cm

# epochs where head direction is usable: not NaN and confident; optionally only while moving
hd_ok = hd.dropna().time_support.intersect(hd_conf.threshold(0.5).time_support)
moving = speed.threshold(5).time_support                                       # > 5 cm/s
print(f"{hd_ok.tot_length() / 60:.1f} of {(end - start).total_seconds() / 60:.1f} min with valid head direction")

# spikes on the same time axis, then head-direction tuning curves
spikes = spikes_between(db, EXP, start, end, labels=["good"])
units = sorted(spikes)
group = nap.TsGroup({i: nap.Ts(t=to_seconds(spikes[u], ref)) for i, u in enumerate(units)},
                    time_support=nap.IntervalSet(0, to_seconds(end, ref)))
group.set_info(shank=[u[0] for u in units], global_unit=[u[1] for u in units])

tc = nap.compute_tuning_curves(data=group, features=hd, bins=60, range=(0, 2 * np.pi),
                               epochs=hd_ok.intersect(moving))                 # xarray: unit × bin, Hz
si = nap.compute_mutual_information(tc)                                        # bits/spike per unit
```

Other angles work the same way: `body_direction` / `movement_direction` with `range=(0, 2 * np.pi)` after `% (2 * np.pi)`;
for egocentric bearings to an object keep −π..π:

```python
ok = object_kinematics_between(db, EXP, first["object_ids"], start, end)       # shelter at position 1
ego = nap.Tsd(t=to_seconds(ok["time"].values, ref), d=np.deg2rad(ok["egocentric_bearing_head"].values))
dist = nap.Tsd(t=to_seconds(ok["time"].values, ref), d=ok["distance_to_centre"].values)        # cm
tc_ego = nap.compute_tuning_curves(data=group, features=ego, bins=36, range=(-np.pi, np.pi),
                                   epochs=ego.dropna().time_support)
```

`ObjectKinematics` also has `distance_to_edge` (cm, < 0 inside the polygon), `allocentric_bearing`,
`egocentric_bearing_body` / `_movement`, `object_centred_position` (time × space) and `radial_velocity` (cm/s, < 0 =
approaching).

Notes:
- Over long windows a global unit may only be tracked in some blocks. Restrict its epochs to its blocks
  (`unit_coverage`) before computing its tuning curve, as `notebooks/pynapple_hd_tuning_object.ipynb` does; otherwise
  untracked time counts as silence.
- Kinematics is ~20 MB per hour in memory and each hourly chunk is a file read from `dj_store`; fetch the window you
  need rather than the whole session.

## 7. To pynapple

The same pattern for the spikes of 6.4 (several windows):

```python
import pynapple as nap

ref = windows[0][0]                                                   # any reference time; reuse it for behaviour
units = sorted(spikes_all)                                            # TsGroup needs int keys
group = nap.TsGroup({i: nap.Ts(t=to_seconds(spikes_all[u], ref)) for i, u in enumerate(units)})
group.set_info(shank=[u[0] for u in units], global_unit=[u[1] for u in units])
epochs = nap.IntervalSet(start=[to_seconds(a, ref) for a, _ in windows], end=[to_seconds(b, ref) for _, b in windows])
```

Behaviour: see 6.5.

## 8. Troubleshooting

| message | cause / fix |
|---|---|
| `Can't connect to MySQL server on '127.0.0.1'` | SSH tunnel not open |
| `Codec <xarray> is not registered` | `import aeon.dj_pipeline` (done by `connect()`) |
| `No such file or directory: /Volumes/aeon/...` | `/Volumes/aeon` not mounted |
| `OSError: [Errno -101] NetCDF: HDF error: '/Volumes/aeon/.../*.nc'` | HDF5 file locking on the SMB mount: `utils/dj_queries.py` sets `HDF5_USE_FILE_LOCKING=FALSE` on import; restart the kernel if `netCDF4` / `h5py` were imported before it. If one file still fails while others open, that file is damaged: delete and repopulate its row on the server |
| lineage error on a join | `.proj()` both sides, or merge in pandas |
| empty results | check `experiment_name`, and that the tables are populated (`len(db.behav.Kinematics & exp)`) |

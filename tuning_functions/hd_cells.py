"""Head-direction tuning of matched units over chosen landmark configurations, with pynapple. Used by
notebooks/HD_cells.ipynb.

    from tuning_functions import hd_cells as hd
    sess = hd.load_session("ProjectAeonOVC-2026-09-14_001", periods=[("none", 0), ("Shelter 1", None)])
    res = hd.hd_tuning(sess, periods=[("Shelter 1", None)])
    res.summary, res.units[res.units["hd_cell"]]
    hd.plot_tuning_curves(res)
    hd.compare({"empty": hd.hd_tuning(sess, periods=("none", 0)), "Shelter 1": res})

periods  (lm_pos, instance) as exploration_patterns.plot_centroid: ("Shelter 1", 0) = the first presence period of
         Shelter 1, ("none", 0) = before the first landmark; instance None = every instance of that landmark; a list
         pools several; "all" = the whole experiment. exploration_patterns.landmark_periods(exp) lists them.
Loading  load_session fetches head direction and spikes once for the periods you will analyse; hd_tuning then works
         on any of them without going back to the database. Spike times are external blobs (one file per unit and
         ephys chunk), so only the ephys chunks overlapping the periods and only the units with the chosen bombcell
         labels are read (utils.dj_queries.spikes_in_windows). Whole multi-day sessions ("all") take a while.
Units    UnitMatching global units, one ID across blocks. uid = insertion_number * 100000 + global_unit (TsGroup keys
         must be int); the units table keeps subject, insertion_number, electrode_group (shank), global_unit, label
         and the per-block sorter unit ids (block_units: [(block_start, unit), ...]).
Tracking A unit's spikes exist only during its blocks (with the chosen labels) and recorded ephys chunks: its
         coverage = union of those blocks ∩ EphysChunks of its insertion. Per period selection, each unit gets
         tracked_s / tracked_fraction of the epoch and tracked_throughout (>= THROUGHOUT of it). Its tuning is computed
         over epoch ∩ valid head direction ∩ its coverage only, so untracked time doesn't lower its rates.
Test     Tuning curves (BINS bins over 0..2pi): each spike goes to its closest analysed frame and that frame's bin;
         rate = spikes per bin / time per bin (frames / fs). Mutual information with pynapple's formula (Skaggs,
         bits/spike); mean vector length r and preferred direction theta from x = sum(cos(angle) * rate) / sum(rate),
         y = the same with sin, r = sqrt(x^2 + y^2), theta = arctan2(y, x). The observed values and every shuffle go
         through the same code (_curve / _shuffle_null). Null: the unit's spike train circularly shifted along its
         own analysed frames (valid head-direction frames joined end to end) by a random MIN_SHIFT_S .. T -
         MIN_SHIFT_S, N_SHUFFLES times, which keeps its firing statistics and the behaviour but breaks their
         alignment; the same occupancy gives the null MI and r. p_mi = (1 + #null >= observed) / (1 + N_SHUFFLES),
         p_mvl the same for r.
         hd_cell (is_hd_cell) = p_mvl < ALPHA: r above the (1 - ALPHA) quantile of its own shuffles, among units
         with >= MIN_TIME_S analysed and >= MIN_SPIKES spikes in it. The MI test (mi_bits_per_spike, p_mi) is
         stored but not part of it. Also reported: preferred direction (theta), peak rate (smoothed) and
         stability_r (Pearson r of the smoothed curves of the first and second half of the analysed frames). Add
         criteria on these if you want stricter HD cells (e.g. mvl > 0.15 and stability_r > 0.5).
         Cached results are relabelled with the current is_hd_cell when they load.
Coverage min_bin_s (time facing the least visited bin) and occupancy_mvl (how unevenly directions were sampled, 0 =
         evenly) over each tested unit's analysed time, to drop poorly or unevenly sampled periods.
Head direction: Kinematics head_direction (ear axis; deg, 0 = arena +x, counter-clockwise), frames with
head_direction_confidence >= MIN_HD_CONFIDENCE; same frame as the arena plots.

Transitions  landmark_transitions: consecutive landmark configurations A -> B (numbered shelters / objects,
         TRANSITION_LANDMARKS) at most MAX_GAP_MIN apart. Each configuration is analysed only while its landmark is
         the only one present (landmarks sometimes overlap), and the gap is measured between those times, so A ->
         (A and B for > MAX_GAP_MIN) -> B is not a transition. transition_tuning runs hd_tuning on every period
         taking part, for each of LIGHTS, caching each period's results on disk (CACHE_DIR); transition_changes
         classifies each unit tested in both A and B and an HD cell in at least one: kept (HD in both, preferred
         direction within MAX_SHIFT_DEG), shifted (HD in both, further), gained (untuned -> HD), lost (HD -> untuned);
         plot_transition_changes pools them within (shelter -> shelter, object -> object) and across categories,
         plot_transition_shifts shows each unit's change of preferred direction per transition (did the HD cells
         rotate together?) and plot_transition_units the A / B tuning curves of chosen units (cached with the results).
"""

import hashlib
import re
import time
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pynapple as nap
import xarray as xr
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from behavioural_functions.escape_stats import FG, LIGHT_COLOURS
from behavioural_functions.exploration_patterns import _db, landmark_periods
from utils.dj_queries import (experiment_end, kinematics_between, merge_windows, spikes_in_windows, to_seconds,
                              unit_labels)

LABELS = ["good"]          # bombcell effective labels of the units kept (None = every matched unit)
MIN_HD_CONFIDENCE = 0.5    # drop frames with an unreliable ear axis
BINS = 12                  # 30 deg head-direction bins
MIN_TIME_S = 900.0         # min analysed time (valid head direction while tracked) for a unit to be tested
MIN_SPIKES = 100           # min spikes in that time
N_SHUFFLES = 200          # circular shifts per unit
MIN_SHIFT_S = 20.0         # shifts at least this long (and at most T - this), so the null breaks the HD alignment
ALPHA = 0.01               # hd_cell: p_mvl below this (observed r above the 99th percentile of its shuffles)
THROUGHOUT = 0.99          # tracked_throughout: tracked for at least this fraction of the epoch
SMOOTH_SIGMA = 2           # bins, circular smoothing for plots, peak rate and stability only
UID_FACTOR = 100000        # uid = insertion_number * UID_FACTOR + global_unit
ID_COLUMNS = ["subject", "insertion_number", "electrode_group", "global_unit", "label", "n_blocks", "block_units"]
RESULT_COLUMNS = ["tracked_s", "tracked_fraction", "analysed_s", "n_spikes", "tested", "excluded", "mean_rate_hz",
                  "mi_bits_per_spike", "mi_bits_per_s", "mi_null_q", "p_mi", "mvl", "p_mvl", "preferred_deg",
                  "peak_rate_hz", "stability_r", "min_bin_s", "occupancy_mvl"]

# transitions between landmark configurations
TRANSITION_LANDMARKS = r"(shelter|object) [123]"   # configurations compared (lower case); sleep, trace, ... break the chain
MAX_GAP_MIN = 15.0         # A -> B only if B is alone at most this long after A was (empty arena or both present between)
MAX_SHIFT_DEG = 2 * 360 / BINS   # "kept" its preferred direction: within 2 bins (12 deg)
LIGHTS = ("all", "light", "dark")  # tuning over all time, and over light / dark time only (LightPeriod)
CACHE_DIR = Path(__file__).resolve().parents[1] / "results" / "hd_transitions"
CACHE_VERSION = 2          # 1: + tuning curves, 2: + head-direction coverage; periods cached by older ones are recomputed
POOLS = ["within", "across"]
TYPES = ["shelter → shelter", "object → object", "shelter → object", "object → shelter"]
OUTCOMES = ["kept", "shifted", "gained", "lost"]
OUTCOME_COLOURS = {"kept": "#848383", "shifted": "#d95926", "gained": "#199e70", "lost": "#005ec9"}  # CVD-checked on black
AB_COLOURS = ("#3987e5", "#c98500")   # tuning curves in A (before) and B (after) a transition, CVD-checked on black
TRANSITION_KEY = ["experiment", "from_landmark", "from_instance", "to_landmark", "to_instance"]


# ---------------------------------------------------------------------------------------------------------------
# periods and intervals

def select_periods(experiment, periods="all", db=None):
    """DataFrame landmark, instance, start, end, duration_h of the selected presence periods (see module doc)."""
    db = _db(db)
    end = experiment_end(db, experiment)
    if isinstance(periods, str):
        if periods != "all":
            raise ValueError('periods should be "all", (lm_pos, instance) or a list of them')
        start = pd.Timestamp(min((db.acquisition.Chunk & {"experiment_name": experiment}).to_arrays("chunk_start")))
        return pd.DataFrame([{"landmark": "all", "instance": 0, "start": start, "end": end,
                              "duration_h": (end - start).total_seconds() / 3600}])
    if isinstance(periods, tuple):
        periods = [periods]
    table = landmark_periods(experiment, db)
    out = []
    for lm_pos, instance in periods:
        rows = table[table["landmark"].str.lower() == lm_pos.strip().lower()]
        if instance is not None:
            rows = rows[rows["instance"].isin(np.atleast_1d(instance))]
        if rows.empty:
            raise ValueError(f"No {lm_pos!r} instance {instance} in {experiment}; landmark_periods(exp) lists them")
        out.append(rows)
    out = pd.concat(out).drop_duplicates(["landmark", "instance"]).sort_values("start").reset_index(drop=True)
    out["end"] = out["end"].fillna(end)
    out["duration_h"] = (out["end"] - out["start"]).dt.total_seconds() / 3600
    return out[["landmark", "instance", "start", "end", "duration_h"]]


def _describe(periods):
    return ", ".join(f"{p.landmark} #{p.instance}" for p in periods.itertuples())


def _empty():
    return nap.IntervalSet(start=[], end=[])


def _intervals(starts, ends):
    """IntervalSet (seconds) from start / end arrays, merged where they overlap."""
    s, e = np.asarray(starts, dtype=float), np.asarray(ends, dtype=float)
    if not len(s):
        return _empty()
    order = np.argsort(s)
    merged = [[s[order[0]], e[order[0]]]]
    for a, b in zip(s[order[1:]], e[order[1:]]):
        if a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    merged = np.array(merged)
    return nap.IntervalSet(start=merged[:, 0], end=merged[:, 1])


def _frame_intervals(t, mask, dt):
    """IntervalSet of runs of consecutive frames where mask is True, each frame +- dt/2, so an interval holds exactly
    its frames and lasts n_frames * dt (rates and occupancy then agree); a time gap > 1.5 dt also ends a run."""
    idx = np.flatnonzero(mask)
    if not len(idx):
        return _empty()
    breaks = np.flatnonzero((np.diff(idx) > 1) | (np.diff(t[idx]) > 1.5 * dt))
    first, last = idx[np.r_[0, breaks + 1]], idx[np.r_[breaks, len(idx) - 1]]
    return nap.IntervalSet(start=t[first] - dt / 2, end=t[last] + dt / 2)


# ---------------------------------------------------------------------------------------------------------------
# loading

def load_session(experiment, periods="all", labels=LABELS, db=None, verbose=True):
    """Head direction, spikes, unit IDs and coverage for the selected periods (load every period you will analyse).

    Returns a namespace: experiment, ref (time 0 of the pynapple seconds), periods, loaded_ep, frames (t, hd rad,
    speed, valid, x / y = head position in cm), dt, fs, hd (Tsd of valid frames, rad 0..2pi), spikes (TsGroup keyed by uid), units (indexed by
    uid), unit_blocks (one row per unit and block), coverage {uid: IntervalSet}, ephys_ep, labels."""
    db = _db(db)
    exp = {"experiment_name": experiment}
    table = select_periods(experiment, periods, db)
    ref = pd.Timestamp(min((db.acquisition.Chunk & exp).to_arrays("chunk_start")))
    starts, ends = merge_windows(zip(table["start"], table["end"]))
    loaded_ep = nap.IntervalSet(start=to_seconds(starts, ref), end=to_seconds(ends, ref))

    parts = []
    for a, b in zip(starts, ends):
        k = kinematics_between(db, experiment, a, b)
        if k is not None:
            head = k["head_position"].transpose("time", "space").values   # cm, arena frame (ear midpoint)
            parts.append(pd.DataFrame({"t": to_seconds(k["time"].values, ref), "hd": k["head_direction"].values,
                                       "conf": k["head_direction_confidence"].values, "speed": k["speed"].values,
                                       "x": head[:, 0], "y": head[:, 1]}))
    if not parts:
        raise ValueError(f"No Kinematics for {experiment} in {_describe(table)}")
    frames = pd.concat(parts).drop_duplicates("t").sort_values("t").reset_index(drop=True)
    frames["valid"] = frames["hd"].notna() & (frames["conf"] >= MIN_HD_CONFIDENCE)
    frames["hd"] = np.deg2rad(frames["hd"]) % (2 * np.pi)
    dt = float(np.median(np.diff(frames["t"])))
    ok = frames[frames["valid"]]
    hd = nap.Tsd(t=ok["t"].values, d=ok["hd"].values, time_support=loaded_ep)

    if labels:
        blocks = unit_labels(db, experiment)
        blocks = blocks[blocks["effective_label"].isin(labels)].copy()
    else:
        blocks = pd.DataFrame((db.spike_sorting.UnitMatching.Unit & exp).proj("global_unit").to_dicts())
        blocks["effective_label"] = None
    blocks["uid"] = blocks["insertion_number"].astype(int) * UID_FACTOR + blocks["global_unit"].astype(int)

    chunks = pd.DataFrame((db.ephys.EphysChunk & exp).proj("chunk_end").to_dicts())
    ephys = {ins: _intervals(to_seconds(g["chunk_start"], ref), to_seconds(g["chunk_end"], ref))
             for ins, g in chunks.groupby("insertion_number")}
    ephys_ep = _intervals(to_seconds(chunks["chunk_start"], ref), to_seconds(chunks["chunk_end"], ref)).intersect(loaded_ep)
    coverage = {}
    for uid, g in blocks.groupby("uid"):
        cov = _intervals(to_seconds(g["block_start"], ref), to_seconds(g["block_end"], ref))
        cov = cov.intersect(ephys.get(g["insertion_number"].iloc[0], _empty())).intersect(loaded_ep)
        if cov.tot_length() > 0:
            coverage[uid] = cov

    blocks = blocks.sort_values(["uid", "block_start"])
    units = blocks.groupby("uid").agg(subject=("subject", "first"), insertion_number=("insertion_number", "first"),
                                      electrode_group=("electrode_group", "first"),
                                      global_unit=("global_unit", "first"),
                                      label=("effective_label", lambda s: "/".join(sorted(set(s.dropna())))),
                                      n_blocks=("block_start", "nunique"))
    units["block_units"] = blocks.groupby("uid").apply(lambda g: list(zip(g["block_start"], g["unit"])))
    units = units.loc[sorted(coverage)]
    units["covered_s"] = [coverage[u].tot_length() for u in units.index]

    times = spikes_in_windows(db, experiment, list(zip(starts, ends)), labels, by_insertion=True)
    empty = np.array([], dtype="datetime64[ns]")
    spikes = nap.TsGroup({int(uid): nap.Ts(t=to_seconds(times.get((int(u.insertion_number), u.electrode_group,
                                                                    int(u.global_unit)), empty), ref))
                          for uid, u in units.iterrows()}, time_support=loaded_ep)
    spikes.set_info(electrode_group=units["electrode_group"], global_unit=units["global_unit"])  # aligned by uid

    sess = SimpleNamespace(db=db, experiment=experiment, ref=ref, periods=table, loaded_ep=loaded_ep, frames=frames,
                           dt=dt, fs=1 / dt, hd=hd, spikes=spikes, units=units, unit_blocks=blocks,
                           coverage=coverage, ephys_ep=ephys_ep, labels=labels)
    if verbose:
        print(f"{experiment}: {_describe(table)}\n  {loaded_ep.tot_length() / 3600:.2f} h loaded, "
              f"{ephys_ep.tot_length() / 3600:.2f} h with ephys, {len(ok) * dt / 3600:.2f} h valid head direction; "
              f"{len(units)} units ({'/'.join(labels) if labels else 'all labels'}) tracked at some point, "
              f"{sum(len(spikes[u]) for u in spikes.keys())} spikes")
    return sess


# ---------------------------------------------------------------------------------------------------------------
# tuning and the shuffle test

def _bin_index(values, edges):
    """Bin of each value as np.histogramdd assigns it (last bin closed)."""
    return np.clip(np.searchsorted(edges, values, side="right") - 1, 0, len(edges) - 2)


def _closest_frame(t_frames, t_spikes):
    """Index of the closest frame to each spike (pynapple value_from mode='closest')."""
    i = np.clip(np.searchsorted(t_frames, t_spikes), 1, len(t_frames) - 1)
    return i - ((t_spikes - t_frames[i - 1]) <= (t_frames[i] - t_spikes))


def _rates(counts, occupancy, fs):
    with np.errstate(divide="ignore", invalid="ignore"):
        return counts / occupancy * fs


def _smooth(curve, sigma=SMOOTH_SIGMA):
    return gaussian_filter1d(np.nan_to_num(curve), sigma, mode="wrap", axis=-1)


def _mean_vector(firing, angles):
    """(mean vector length r, preferred direction theta in deg 0..360) of tuning curve(s) `firing` (rate per bin,
    last axis) at bin centres `angles` (rad). Unvisited (NaN) bins count as 0."""
    firing = np.nan_to_num(firing)
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.sum(np.cos(angles) * firing, axis=-1) / np.sum(firing, axis=-1)
        y = np.sum(np.sin(angles) * firing, axis=-1) / np.sum(firing, axis=-1)
    theta = np.arctan2(y, x)
    r = np.sqrt(x**2 + y**2)
    return r, np.degrees(theta) % 360


def _curve(frame_bins, spike_frames, occupancy, fs):
    """Tuning curve (Hz per bin) of spikes at frames `spike_frames`: spikes per bin / time per bin. The observed curve
    and every shuffle (_shuffle_null) are built this way."""
    return _rates(np.bincount(frame_bins[spike_frames], minlength=len(occupancy)), occupancy, fs)


def _mutual_information(curves, occupancy, centres, rate):
    """bits/spike of each row of `curves` (same occupancy and rate), with pynapple's formula."""
    tc = xr.DataArray(curves, coords={"unit": np.arange(len(curves)), "head_direction": centres},
                      attrs={"occupancy": occupancy})
    return nap.compute_mutual_information(tc, rates=np.full(len(curves), rate))["bits/spike"].values


def _shuffle_null(spike_frames, frame_bins, occupancy, centres, fs, rate, n_shuffles, min_shift, rng):
    """(MI bits/spike, mean vector length) of n_shuffles circular shifts of the spike train along the frames."""
    n_frames, n_bins = len(frame_bins), len(occupancy)
    shifts = rng.integers(min_shift, n_frames - min_shift, n_shuffles)
    batch = max(1, int(2e7 // max(len(spike_frames), 1)))  # bounds memory: batch x n_spikes indices
    mi, mvl = [], []
    for i in range(0, n_shuffles, batch):
        sh = shifts[i:i + batch]
        b = frame_bins[(spike_frames[None, :] + sh[:, None]) % n_frames]
        rows = np.repeat(np.arange(len(sh)), len(spike_frames))
        counts = np.bincount(rows * n_bins + b.ravel(), minlength=len(sh) * n_bins).reshape(len(sh), n_bins)
        curves = _rates(counts, occupancy, fs)
        mi.append(_mutual_information(curves, occupancy, centres, rate))
        mvl.append(_mean_vector(curves, centres)[0])
    return np.concatenate(mi), np.concatenate(mvl)


def _window_intervals(windows, ref):
    """IntervalSet (seconds from ref) of [(start, end), ...] datetimes."""
    windows = list(windows)
    if not windows:
        return _empty()
    starts, ends = zip(*windows)
    return _intervals(to_seconds(starts, ref), to_seconds(ends, ref))


def analysis_epoch(session, periods=None, light=None, min_speed=None, restrict=None):
    """(periods table, epoch, analysis_ep) as hd_tuning uses them: epoch = the selected periods (default: all loaded)
    ∩ restrict ∩ the light condition; analysis_ep = epoch ∩ valid head-direction frames at >= min_speed."""
    s = session
    table = s.periods if periods is None else select_periods(s.experiment, periods, s.db)
    epoch = _intervals(to_seconds(table["start"], s.ref), to_seconds(table["end"], s.ref))
    missing = epoch.set_diff(s.loaded_ep).tot_length()
    if missing > 1:
        raise ValueError(f"{missing / 3600:.2f} h of {_describe(table)} not loaded: add them to load_session(periods=)")
    if restrict is not None:
        epoch = epoch.intersect(_window_intervals(restrict, s.ref))
    if light is not None:
        lp = pd.DataFrame((s.db.behav.LightPeriod.Period & {"experiment_name": s.experiment, "condition": light})
                          .to_dicts())
        epoch = epoch.intersect(_intervals(to_seconds(lp["period_start"], s.ref), to_seconds(lp["period_end"], s.ref))
                                if len(lp) else _empty())
    mask = s.frames["valid"].values.copy()
    if min_speed is not None:
        mask &= s.frames["speed"].values >= min_speed
    return table, epoch, epoch.intersect(_frame_intervals(s.frames["t"].values, mask, s.dt))


def is_hd_cell(units, alpha=ALPHA):
    """The hd_cell flag: tested and mean vector length r significantly above its own shuffles (p_mvl < alpha)."""
    return units["tested"].eq(True) & (units["p_mvl"] < alpha)


def _relabel(cache, keys):
    """Cached results with hd_cell (and the summary's hd_cells count per `keys`) from the current is_hd_cell."""
    units, summary = cache["units"], cache["summary"]
    if not len(units):
        return cache
    units = units.assign(hd_cell=is_hd_cell(units))
    counts = units.groupby(keys, dropna=False)["hd_cell"].sum().rename("hd_cells")
    summary = summary.drop(columns="hd_cells").join(counts, on=keys).astype({"hd_cells": "Int64"})
    return {**cache, "units": units, "summary": summary}


def hd_tuning(session, periods=None, light=None, min_speed=None, bins=BINS, n_shuffles=N_SHUFFLES, alpha=ALPHA,
              min_time_s=MIN_TIME_S, min_spikes=MIN_SPIKES, restrict=None, seed=0, verbose=True):
    """Head-direction tuning and significance of every loaded unit over the selected periods (default: all loaded).

    light "light" / "dark" keeps only that light condition (LightPeriod); min_speed (cm/s) drops slower frames;
    restrict [(start, end), ...] (datetimes) keeps only that time of the periods.
    Returns a namespace: summary (Series: hours of the epoch, with ephys, analysed; unit counts), units (one row
    per unit with IDs, tracked_s, tracked_fraction, tracked_throughout, analysed_s, n_spikes, tested, excluded,
    mean_rate_hz, mi_bits_per_spike, mi_bits_per_s, mi_null_q, p_mi, mvl, p_mvl, preferred_deg, peak_rate_hz,
    stability_r, min_bin_s, occupancy_mvl, hd_cell), tuning_curves (xarray unit x head_direction, Hz, tested units),
    occupancy_s {uid: s per bin}, null_mi {uid: array}, epoch, analysis_ep, periods.
    Head-direction coverage (tested units, over the unit's own analysed time): min_bin_s = time facing the least
    visited bin; occupancy_mvl = vector length of the time per direction (0 = every direction sampled equally,
    1 = always one direction; a biased sampling can make state-dependent firing look tuned)."""
    s = session
    table, epoch, analysis_ep = analysis_epoch(s, periods, light, min_speed, restrict)
    edges = np.linspace(0, 2 * np.pi, bins + 1)
    centres = (edges[:-1] + edges[1:]) / 2
    epoch_s = epoch.tot_length()

    rows, groups = {}, {}
    for uid in s.spikes.keys():
        cov = s.coverage[uid]
        tracked_s = epoch.intersect(cov).tot_length() if epoch_s else 0.0
        ep_u = analysis_ep.intersect(cov)
        analysed_s = ep_u.tot_length()
        n_spikes = len(s.spikes[uid].restrict(ep_u)) if analysed_s > 0 else 0
        if tracked_s == 0:
            excluded = "not tracked"
        elif analysed_s < min_time_s:
            excluded = f"< {min_time_s:g} s analysed"
        elif n_spikes < min_spikes:
            excluded = f"< {min_spikes} spikes"
        else:
            excluded = ""
            groups.setdefault(ep_u.values.round(6).tobytes(), (ep_u, []))[1].append(uid)  # units sharing an epoch
        rows[uid] = {"uid": uid, "tracked_s": tracked_s, "tracked_fraction": tracked_s / epoch_s if epoch_s else 0.0,
                     "analysed_s": analysed_s, "n_spikes": n_spikes, "tested": not excluded, "excluded": excluded}

    rng = np.random.default_rng(seed)
    min_shift = int(round(MIN_SHIFT_S * s.fs))
    curves, null_mi, occupancy_s = [], {}, {}
    for ep_u, uids in groups.values():
        frames = s.hd.restrict(ep_u)
        t_f, b_f = frames.index.values, _bin_index(frames.values, edges)
        occupancy = np.bincount(b_f, minlength=bins).astype(float)
        coverage = {"min_bin_s": float(occupancy.min() / s.fs), "occupancy_mvl": float(_mean_vector(occupancy, centres)[0])}
        half = len(b_f) // 2
        for uid in uids:
            idx = _closest_frame(t_f, s.spikes[uid].restrict(ep_u).index.values)
            assert len(idx) == rows[uid]["n_spikes"], uid
            rate = len(idx) / (len(b_f) / s.fs)   # spikes / analysed frame time, as the shuffles
            observed = _curve(b_f, idx, occupancy, s.fs)
            null, null_mvl = _shuffle_null(idx, b_f, occupancy, centres, s.fs, rate, n_shuffles, min_shift, rng)
            mi_obs = float(_mutual_information(observed[None], occupancy, centres, rate)[0])
            mvl, preferred = _mean_vector(observed, centres)
            first = _rates(np.bincount(b_f[idx[idx < half]], minlength=bins), np.bincount(b_f[:half], minlength=bins), s.fs)
            second = _rates(np.bincount(b_f[idx[idx >= half]], minlength=bins), np.bincount(b_f[half:], minlength=bins),
                            s.fs)
            rows[uid].update({
                "mean_rate_hz": rate, "mi_bits_per_spike": mi_obs, "mi_bits_per_s": mi_obs * rate,
                "mi_null_q": float(np.quantile(null, 1 - alpha)),
                "p_mi": (1 + np.sum(null >= mi_obs)) / (1 + n_shuffles),
                "mvl": float(mvl), "p_mvl": (1 + np.sum(null_mvl >= mvl)) / (1 + n_shuffles),
                "preferred_deg": float(preferred), "peak_rate_hz": float(_smooth(observed).max()),
                "stability_r": float(np.corrcoef(_smooth(first), _smooth(second))[0, 1]), **coverage,
            })
            null_mi[uid] = null
            occupancy_s[uid] = occupancy / s.fs
            curves.append(xr.DataArray(observed[None], coords={"unit": [uid], "head_direction": centres},
                                       dims=("unit", "head_direction")))

    units = pd.DataFrame(list(rows.values())).set_index("uid").reindex(columns=RESULT_COLUMNS)  # all, if none tested
    units = s.units[ID_COLUMNS].join(units).reset_index()
    units["tracked_throughout"] = units["tracked_fraction"] >= THROUGHOUT
    units["hd_cell"] = is_hd_cell(units, alpha)
    summary = pd.Series({
        "experiment": s.experiment, "periods": _describe(table), "light": light or "all", "min_speed": min_speed,
        "epoch_h": epoch_s / 3600, "ephys_h": epoch.intersect(s.ephys_ep).tot_length() / 3600,
        "analysed_h": analysis_ep.tot_length() / 3600, "units": len(units),
        "tracked_any": int((units["tracked_s"] > 0).sum()), "tracked_throughout": int(units["tracked_throughout"].sum()),
        "tested": int(units["tested"].sum()), "hd_cells": int(units["hd_cell"].sum()),
    })
    if verbose:
        print(f"{summary['periods']} ({summary['light']}): {summary['epoch_h']:.2f} h, ephys {summary['ephys_h']:.2f} h, "
              f"valid HD {summary['analysed_h']:.2f} h | {summary['units']} units: {summary['tracked_any']} tracked at "
              f"some point, {summary['tracked_throughout']} throughout (>= {THROUGHOUT:.0%}), {summary['tested']} "
              f"tested, {summary['hd_cells']} HD cells (p_mvl < {alpha})")
    tuning_curves = xr.concat(curves, dim="unit") if curves else None
    return SimpleNamespace(summary=summary, units=units, tuning_curves=tuning_curves, occupancy_s=occupancy_s,
                           null_mi=null_mi, epoch=epoch, analysis_ep=analysis_ep, periods=table, centres=centres)


def compare(results, metrics=("tracked_fraction", "tested", "hd_cell", "mi_bits_per_spike", "p_mi", "preferred_deg")):
    """One row per unit (uid) across conditions {label: hd_tuning result}: IDs, then each metric per condition, and
    tested_in_all / hd_in_any / hd_in_all. Units missing from a condition (not loaded there) are NaN."""
    ids = pd.concat([r.units.set_index("uid")[ID_COLUMNS] for r in results.values()])
    ids = ids[~ids.index.duplicated()]
    per = pd.concat({label: r.units.set_index("uid")[list(metrics)] for label, r in results.items()}, axis=1)
    per.columns = [f"{m} [{label}]" for label, m in per.columns]
    out = ids.join(per)
    tested = out[[f"tested [{label}]" for label in results]].fillna(False).astype(bool)
    hd = out[[f"hd_cell [{label}]" for label in results]].fillna(False).astype(bool)
    out["tested_in_all"] = tested.all(axis=1)
    out["hd_in_any"] = hd.any(axis=1)
    out["hd_in_all"] = hd.all(axis=1)
    counts = ", ".join(f"{label} {int(hd[f'hd_cell [{label}]'][out['tested_in_all']].sum())}" for label in results)
    print(f"{int(out['tested_in_all'].sum())} units tested in every condition; HD cells among them: {counts}; "
          f"HD in all: {int((out['hd_in_all'] & out['tested_in_all']).sum())}")
    return out


def _settings_tag(lights, min_speed, n_shuffles, labels, **extra):
    """Short hash of every setting that changes the cached results (cache file names)."""
    # types normalised so 3 and 3.0 (notebook vs scripts/run_hd_*.py) share one cache file
    settings = {"lights": tuple(map(str, lights)), "min_speed": None if min_speed is None else float(min_speed),
                "n_shuffles": int(n_shuffles), "labels": tuple(map(str, labels or ())), "bins": int(BINS),
                "min_hd_confidence": float(MIN_HD_CONFIDENCE), "min_time_s": float(MIN_TIME_S),
                "min_spikes": int(MIN_SPIKES), "min_shift_s": float(MIN_SHIFT_S), "alpha": float(ALPHA),
                "method": 2, **extra}   # 2: observed curves binned as the shuffles (_curve), not by pynapple
    return hashlib.md5(repr(sorted(settings.items())).encode()).hexdigest()[:8]


def _result_rows(r, key):
    """hd_tuning result -> (unit rows with `key`, tuning_curve and occupancy_s; summary row with `key`)."""
    tc = {} if r.tuning_curves is None else dict(zip(r.tuning_curves["unit"].values, r.tuning_curves.values))
    units = r.units.drop(columns="block_units").assign(**key, tuning_curve=r.units["uid"].map(lambda uid: tc.get(uid)),
                                                       occupancy_s=r.units["uid"].map(lambda uid: r.occupancy_s.get(uid)))
    return units, {**key, **r.summary.drop(["experiment", "light"]).to_dict(), "cache_version": CACHE_VERSION}


# ---------------------------------------------------------------------------------------------------------------
# the whole recording

WHOLE_CACHE_DIR = Path(__file__).resolve().parents[1] / "results" / "hd_whole"


def whole_tuning(experiments, lights=LIGHTS, min_speed=None, n_shuffles=N_SHUFFLES, labels=LABELS, per_block=True,
                 cache_dir=WHOLE_CACHE_DIR, db=None, verbose=True):
    """hd_tuning of every unit over the whole experiment ("all": every landmark configuration, empty arena, sleep,
    ...), each unit over its own recorded time only (its blocks ∩ ephys chunks, see hd_tuning), for each light
    condition in `lights`. per_block also tunes each unit-matching block on its own (all time only), to check a
    pooled unit kept the same tuning across blocks (a matching error or drift broadens the pooled curve).

    Slow: every spike of the experiment is fetched (run scripts/hpc/hd_whole.sh on the HPC). Each experiment's
    results go to cache_dir/<experiment>__<settings hash>.pkl once computed, and load from there afterwards.
    Returns (units, summary): one row per unit x scope x light (experiment, scope "whole" / "block", block_start,
    block_end (NaT for whole), light, IDs, the hd_tuning columns, tuning_curve, occupancy_s; block rows only for units
    tracked in that block), and one row per scope x light (the hd_tuning summary)."""
    db = _db(db)
    experiments = [experiments] if isinstance(experiments, str) else list(experiments)
    tag = _settings_tag(lights, min_speed, n_shuffles, labels, scope="whole", per_block=bool(per_block))
    units, summary = [], []
    for exp in experiments:
        path = Path(cache_dir) / f"{exp}__{tag}.pkl"
        if path.exists():
            cache = pd.read_pickle(path)
            if verbose:
                print(f"{exp}: cached -> {path}")
        else:
            t0 = time.time()
            sess = load_session(exp, periods="all", labels=labels, db=db, verbose=verbose)
            new_units, new_summary = [], []
            for light in lights:
                r = hd_tuning(sess, light=None if light == "all" else light, min_speed=min_speed,
                              n_shuffles=n_shuffles, verbose=verbose)
                u, s = _result_rows(r, {"experiment": exp, "scope": "whole", "block_start": pd.NaT,
                                        "block_end": pd.NaT, "light": light})
                new_units.append(u)
                new_summary.append(s)
            if per_block:
                windows = sess.unit_blocks[["block_start", "block_end"]].drop_duplicates().sort_values("block_start")
                for w in windows.itertuples():
                    r = hd_tuning(sess, min_speed=min_speed, n_shuffles=n_shuffles,
                                  restrict=[(w.block_start, w.block_end)], verbose=verbose)
                    u, s = _result_rows(r, {"experiment": exp, "scope": "block", "block_start": w.block_start,
                                            "block_end": w.block_end, "light": "all"})
                    new_units.append(u[u["tracked_s"] > 0])
                    new_summary.append(s)
            cache = {"units": pd.concat(new_units, ignore_index=True), "summary": pd.DataFrame(new_summary)}
            path.parent.mkdir(parents=True, exist_ok=True)
            pd.to_pickle(cache, path)
            if verbose:
                print(f"{exp}: done in {(time.time() - t0) / 60:.1f} min, saved -> {path}")
            del sess
        cache = _relabel(cache, ["experiment", "scope", "block_start", "light"])
        units.append(cache["units"])
        summary.append(cache["summary"])
    keep = lambda frames: [d for d in frames if len(d)] or [pd.DataFrame()]  # noqa: E731
    return pd.concat(keep(units), ignore_index=True), pd.concat(keep(summary), ignore_index=True)


# ---------------------------------------------------------------------------------------------------------------
# transitions between landmark configurations

def _subtract(start, end, others):
    """Pieces of [start, end) not covered by any of others [(start, end), ...]."""
    pieces = [(start, end)]
    for s, e in others:
        pieces = [p for a, b in pieces for p in ((a, min(b, s)), (max(a, e), b)) if p[1] > p[0]]
    return pieces


def landmark_sequence(experiment, db=None):
    """Landmark periods (no "none"), each trimmed to when it was the only landmark present, in time order:
    experiment, landmark, instance, category (shelter / object), start, end, sole [(start, end), ...], sole_start,
    sole_end, sole_h. Periods fully overlapped by others are dropped."""
    db = _db(db)
    p = landmark_periods(experiment, db)
    p = p[p["landmark"] != "none"].copy()
    p["end"] = p["end"].fillna(experiment_end(db, experiment))
    spans = list(zip(p["start"], p["end"]))
    p["sole"] = [_subtract(s, e, spans[:i] + spans[i + 1:]) for i, (s, e) in enumerate(spans)]
    p = p[p["sole"].map(len) > 0].copy()
    p["sole_start"] = [w[0][0] for w in p["sole"]]
    p["sole_end"] = [w[-1][1] for w in p["sole"]]
    p["sole_h"] = [sum((b - a).total_seconds() for a, b in w) / 3600 for w in p["sole"]]
    p["category"] = p["landmark"].str.split().str[0].str.lower()
    p.insert(0, "experiment", experiment)
    cols = ["experiment", "landmark", "instance", "category", "start", "end", "sole", "sole_start", "sole_end", "sole_h"]
    return p.sort_values("sole_start").reset_index(drop=True)[cols]


def landmark_transitions(experiments, max_gap_min=MAX_GAP_MIN, landmarks=TRANSITION_LANDMARKS, db=None):
    """Consecutive configurations A -> B of each experiment, both matching `landmarks` (regex on the lower-case
    name) and B alone at most max_gap_min after A was (landmark_sequence). Columns experiment, from_landmark,
    from_instance, to_landmark, to_instance, from_h, to_h (hours alone), gap_min, type ("shelter → object", ...),
    pool ("within" / "across" category)."""
    rows = []
    for exp in [experiments] if isinstance(experiments, str) else experiments:
        seq = landmark_sequence(exp, db)
        for a, b in zip(seq.iloc[:-1].itertuples(), seq.iloc[1:].itertuples()):
            gap = (b.sole_start - a.sole_end).total_seconds() / 60
            if (re.fullmatch(landmarks, a.landmark.lower()) and re.fullmatch(landmarks, b.landmark.lower())
                    and 0 <= gap <= max_gap_min):
                rows.append({"experiment": exp, "from_landmark": a.landmark, "from_instance": int(a.instance),
                             "to_landmark": b.landmark, "to_instance": int(b.instance), "from_h": a.sole_h,
                             "to_h": b.sole_h, "gap_min": gap, "type": f"{a.category} → {b.category}",
                             "pool": "within" if a.category == b.category else "across"})
    return pd.DataFrame(rows, columns=["experiment", "from_landmark", "from_instance", "to_landmark", "to_instance",
                                       "from_h", "to_h", "gap_min", "type", "pool"])


def transition_tuning(experiments, transitions=None, lights=LIGHTS, min_speed=None, n_shuffles=N_SHUFFLES,
                      labels=LABELS, cache_dir=CACHE_DIR, db=None, verbose=True):
    """hd_tuning of every period taking part in `transitions` (default: landmark_transitions(experiments)), over
    the time its landmark was alone, for each light condition in `lights` ("all", "light", "dark").

    Slow the first time: spikes are fetched period by period. Each period's results are saved to
    cache_dir/<experiment>__<settings hash>.pkl as soon as they are computed (the hash covers every setting that
    changes them), so an interrupted run resumes where it stopped and a finished one loads in seconds. Periods cached
    by an older version (CACHE_VERSION) are recomputed (their old rows stay until then).
    Returns (units, summary): one row per unit x period x light (experiment, landmark, instance, light, IDs, the
    hd_tuning columns, tuning_curve: Hz per head-direction bin, unsmoothed, and occupancy_s: s per bin, both for
    tested units only; no block_units), and one row per period x light (the hd_tuning summary)."""
    db = _db(db)
    experiments = [experiments] if isinstance(experiments, str) else list(experiments)
    if transitions is None:
        transitions = landmark_transitions(experiments, db=db)
    tag = _settings_tag(lights, min_speed, n_shuffles, labels)
    units, summary = [], []
    for exp in experiments:
        t = transitions[transitions["experiment"] == exp]
        needed = set(zip(t["from_landmark"], t["from_instance"])) | set(zip(t["to_landmark"], t["to_instance"]))
        seq = landmark_sequence(exp, db).set_index(["landmark", "instance"])
        path = Path(cache_dir) / f"{exp}__{tag}.pkl"
        cache = pd.read_pickle(path) if path.exists() else {"units": pd.DataFrame(), "summary": pd.DataFrame()}
        s = cache["summary"]
        ok = (s["cache_version"].ge(CACHE_VERSION) if "cache_version" in s
              else pd.Series(False, index=s.index))   # older caches lack curves / coverage
        cached = set(zip(s["landmark"], s["instance"])) if len(s) else set()
        done = set(zip(s["landmark"][ok], s["instance"][ok])) if len(s) else set()
        todo = sorted(needed - done, key=lambda k: seq.loc[k, "sole_start"])
        if verbose:
            hours = sum(seq.loc[k, "sole_h"] for k in todo)
            stale = len(needed & cached - done)
            print(f"{exp}: {len(needed)} periods, {len(needed) - len(todo)} cached, {len(todo)} to compute "
                  f"({hours:.1f} h of recording{f'; {stale} cached by an older version' if stale else ''}) -> {path}")
        for lm, inst in todo:
            t0 = time.time()
            sess = load_session(exp, periods=(lm, int(inst)), labels=labels, db=db, verbose=verbose)
            new_units, new_summary = [], []
            for light in lights:
                r = hd_tuning(sess, periods=(lm, int(inst)), light=None if light == "all" else light,
                              min_speed=min_speed, n_shuffles=n_shuffles, restrict=seq.loc[(lm, inst), "sole"],
                              verbose=verbose)
                u, s = _result_rows(r, {"experiment": exp, "landmark": lm, "instance": int(inst), "light": light})
                new_units.append(u)
                new_summary.append(s)
            other = lambda d: d[~(d["landmark"].eq(lm) & d["instance"].eq(inst))] if len(d) else d  # drops stale rows
            cache = {"units": pd.concat([d for d in (other(cache["units"]), *new_units) if len(d)], ignore_index=True),
                     "summary": pd.concat([d for d in (other(cache["summary"]), pd.DataFrame(new_summary)) if len(d)],
                                          ignore_index=True)}
            path.parent.mkdir(parents=True, exist_ok=True)
            pd.to_pickle(cache, path)
            if verbose:
                print(f"  {lm} #{inst} done in {(time.time() - t0) / 60:.1f} min, saved")
            del sess
        cache = _relabel(cache, ["experiment", "landmark", "instance", "light"])
        units.append(cache["units"])
        summary.append(cache["summary"])
    keep = lambda frames: [d for d in frames if len(d)] or [pd.DataFrame()]
    return pd.concat(keep(units), ignore_index=True), pd.concat(keep(summary), ignore_index=True)


def transition_changes(units, transitions, is_hd=None, max_shift_deg=MAX_SHIFT_DEG):
    """One row per transition, light condition and unit tested in both configurations and an HD cell in at least
    one of them. outcome: "kept" (HD in both, preferred directions within max_shift_deg), "shifted" (HD in both,
    further apart), "gained" (untuned -> HD) or "lost" (HD -> untuned); delta_deg = preferred direction of B - A
    (-180..180, NaN unless HD in both). is_hd(units) -> boolean Series picks the HD cells (default: the hd_cell
    column, p_mvl < ALPHA); units = transition_tuning(...)[0]."""
    u = units.copy()
    u["hd"] = (is_hd(u) if is_hd is not None else u["hd_cell"]).eq(True) & u["tested"].eq(True)
    cols = ["experiment", "landmark", "instance", "light", "uid", "tested", "hd", "preferred_deg"]
    a = u[cols + ["electrode_group", "global_unit"]].rename(columns={"landmark": "from_landmark",
                                                                     "instance": "from_instance"})
    b = u[cols].rename(columns={"landmark": "to_landmark", "instance": "to_instance"})
    m = (transitions.merge(a, on=["experiment", "from_landmark", "from_instance"])
         .merge(b, on=["experiment", "to_landmark", "to_instance", "light", "uid"], suffixes=("_from", "_to")))
    m = m[m["tested_from"].eq(True) & m["tested_to"].eq(True) & (m["hd_from"] | m["hd_to"])].copy()
    both = m["hd_from"] & m["hd_to"]
    m["delta_deg"] = np.where(both, (m["preferred_deg_to"] - m["preferred_deg_from"] + 180) % 360 - 180, np.nan)
    m["outcome"] = np.select([both & (m["delta_deg"].abs() <= max_shift_deg), both, m["hd_from"]],
                             ["kept", "shifted", "lost"], "gained")
    m = m.reset_index(drop=True)
    m.attrs["max_shift_deg"] = max_shift_deg
    return m


def transition_summary(changes, by="pool"):
    """Per light condition and `by` ("pool": within / across category, or "type": shelter → shelter, ...): n
    (unit-transitions), n_units, n_transitions, n_experiments and the fraction of each outcome."""
    groups = POOLS if by == "pool" else TYPES
    rows = []
    for (light, group), g in changes.groupby(["light", by]):
        counts = g["outcome"].value_counts()
        rows.append({"light": light, by: group, "n": len(g),
                     "n_units": len(g[["experiment", "uid"]].drop_duplicates()),
                     "n_transitions": len(g[["experiment", "from_landmark", "from_instance", "to_landmark",
                                             "to_instance"]].drop_duplicates()),
                     "n_experiments": g["experiment"].nunique(), **{o: counts.get(o, 0) / len(g) for o in OUTCOMES}})
    out = pd.DataFrame(rows, columns=["light", by, "n", "n_units", "n_transitions", "n_experiments", *OUTCOMES])
    order = {v: i for i, v in enumerate([*LIGHTS, *groups])}
    return out.sort_values(["light", by], key=lambda c: c.map(order)).reset_index(drop=True)


# ---------------------------------------------------------------------------------------------------------------
# plots

def plot_tuning_curves(results, units=None, n=20, sigma=SMOOTH_SIGMA, ncol=5):
    """Polar tuning curves (Hz, smoothed for display) of `units` (uids; default: the HD cells, highest MI first, at
    most n). results = one hd_tuning result, or {label: result} to overlay conditions. 0 deg = arena +x, CCW."""
    results = results if isinstance(results, dict) else {None: results}
    if units is None:
        table = pd.concat([r.units for r in results.values()])
        table = table[table["hd_cell"]]
        units = table.groupby("uid")["mi_bits_per_spike"].max().sort_values(ascending=False).index[:n]
    units = list(units)
    if not units:
        print("No units to plot")
        return None
    ids = pd.concat([r.units.set_index("uid") for r in results.values()])
    ids = ids[~ids.index.duplicated()]
    nrow = int(np.ceil(len(units) / ncol))
    fig, axes = plt.subplots(nrow, ncol, subplot_kw={"projection": "polar"}, figsize=(3 * ncol, 3.3 * nrow),
                             squeeze=False)
    for ax, uid in zip(axes.ravel(), units):
        for k, (label, r) in enumerate(results.items()):
            if r.tuning_curves is None or uid not in r.tuning_curves["unit"].values:
                continue
            c = _smooth(r.tuning_curves.sel(unit=uid).values, sigma)
            a = r.centres
            ax.plot(np.r_[a, a[0]], np.r_[c, c[0]], color=f"C{k}", lw=1.5, label=label)
        u = ids.loc[uid]
        title = f"shank {u['electrode_group']} · unit {u['global_unit']}"
        if len(results) == 1:
            title += f"\nMI {u['mi_bits_per_spike']:.2f} b/spk, p {u['p_mi']:.3f}, R {u['mvl']:.2f}"
        ax.set_title(title, fontsize=8)
        ax.set_xticks(np.deg2rad([0, 90, 180, 270]))
        ax.set_xticklabels(["0", "90", "180", "270"], fontsize=7)
        ax.tick_params(axis="y", labelsize=6)
    for ax in axes.ravel()[len(units):]:
        ax.set_visible(False)
    if len(results) > 1:
        axes.ravel()[0].legend(fontsize=7, loc="lower left", bbox_to_anchor=(-0.3, -0.35))
    fig.tight_layout()
    return fig


def _whole_rows(units, keys, lights):
    """whole_tuning rows (scope "whole") of keys [(experiment, uid), ...] x lights, indexed by (experiment, uid, light)."""
    w = units[units["scope"] == "whole"].set_index(["experiment", "uid", "light"]).sort_index()
    return w[w.index.isin([(e, u, light) for e, u in keys for light in lights])]


def _unit_name(experiment, row):
    date = re.search(r"\d{4}-(\d{2}-\d{2})", experiment)
    return f"{date.group(1) if date else experiment} · {row['electrode_group']} · unit {row['global_unit']}"


def plot_whole_tuning(units, keys, lights=LIGHTS, ncol=5):
    """Polar tuning curves (Hz per bin, unsmoothed) over the whole recording of `keys` [(experiment, uid), ...]
    (units = whole_tuning(...)[0]), each light condition overlaid; the all-time statistics in the title, dashed =
    preferred direction. 0 deg = arena +x, CCW."""
    w = _whole_rows(units, keys, lights)
    colours = {"all": FG, **LIGHT_COLOURS}
    ncol = min(ncol, len(keys))
    nrow = int(np.ceil(len(keys) / ncol))
    fig, axes = plt.subplots(nrow, ncol, subplot_kw={"projection": "polar"}, figsize=(3.4 * ncol, 3.9 * nrow),
                             squeeze=False)
    for ax, (exp, uid) in zip(axes.ravel(), keys):
        for light in lights:
            if (exp, uid, light) not in w.index or not isinstance(w.loc[(exp, uid, light), "tuning_curve"], np.ndarray):
                continue
            row = w.loc[(exp, uid, light)]
            c = row["tuning_curve"]
            a = (np.arange(len(c)) + 0.5) * 2 * np.pi / len(c)
            ax.plot(np.r_[a, a[0]], np.r_[c, c[0]], color=colours.get(light, FG), lw=2 if light == "all" else 1.2,
                    label=f"{light} (R {row['mvl']:.2f})")
        u = w.loc[(exp, uid, "all")]
        if isinstance(u["tuning_curve"], np.ndarray):
            p = np.deg2rad(u["preferred_deg"])
            ax.plot([p, p], [0, np.nanmax(u["tuning_curve"])], color=FG, lw=1, ls="--")
        ax.set_title(f"{_unit_name(exp, u)}\nR {u['mvl']:.2f} (p {u['p_mvl']:.3f}) · MI {u['mi_bits_per_spike']:.2f} b/spk\n"
                     f"{u['preferred_deg']:.0f}° · stability {u['stability_r']:.2f} · {u['analysed_s'] / 3600:.1f} h",
                     fontsize=8)
        ax.set_xticks(np.deg2rad([0, 90, 180, 270]))
        ax.set_xticklabels(["0", "90", "180", "270"], fontsize=7)
        ax.yaxis.set_major_locator(plt.MaxNLocator(3))   # Hz rings
        ax.set_rlabel_position(67.5)
        ax.tick_params(axis="y", labelsize=6)
        ax.legend(fontsize=6, loc="lower left", bbox_to_anchor=(-0.25, -0.3), frameon=False)
    for ax in axes.ravel()[len(keys):]:
        ax.set_visible(False)
    fig.tight_layout()
    return fig


WHOLE_METRICS = {"mvl": "mean vector length R", "mi_bits_per_spike": "MI (bits/spike)", "stability_r": "stability r",
                 "peak_rate_hz": "peak rate (Hz)"}


def plot_whole_stats(units, keys, metrics=WHOLE_METRICS, lights=LIGHTS):
    """Grouped bars of `metrics` {column: label} per unit of `keys` [(experiment, uid), ...] and light condition over
    the whole recording (units = whole_tuning(...)[0]); missing bars = not tested in that light condition."""
    w = _whole_rows(units, keys, lights)
    colours = {"all": FG, **LIGHT_COLOURS}
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.2 * len(metrics), 3.6), squeeze=False)
    step = 0.8 / len(lights)
    offs = (np.arange(len(lights)) - (len(lights) - 1) / 2) * step
    names = [_unit_name(e, w.loc[(e, u, "all")]).replace(" · ", "\n", 1) for e, u in keys]
    for ax, (col, label) in zip(axes[0], metrics.items()):
        for off, light in zip(offs, lights):
            y = [w.loc[(e, u, light), col] if (e, u, light) in w.index and w.loc[(e, u, light), "tested"] else np.nan
                 for e, u in keys]
            ax.bar(np.arange(len(keys)) + off, y, width=step * 0.9, color=colours.get(light, FG), label=light)
        ax.set_xticks(np.arange(len(keys)), names, fontsize=6, rotation=90)
        ax.set_title(label, fontsize=9)
    axes[0, 0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    return fig


def second_peak_ratio(curve):
    """How strong a circular tuning curve's second peak is: the prominence of its second most prominent peak (how
    far it rises above the dip separating it from a higher peak) as a fraction of the main peak's height above the
    curve's minimum (0 = one peak, 1 = two equal, well separated peaks). Prominence, not height, so wiggles on the
    flank of the main peak and a shallow one-bin dip in a broad peak barely count."""
    c = np.nan_to_num(np.asarray(curve, dtype=float))
    n = len(c)
    peaks, props = find_peaks(np.tile(c, 3), prominence=0)   # tiled: the curve is circular
    prominence = np.sort(props["prominences"][(peaks >= n) & (peaks < 2 * n)])
    height = c.max() - c.min()
    return float(prominence[-2] / height) if len(prominence) > 1 and height > 0 else 0.0


def select_hd_cells(units, criterion="hd_cell", rank_by="mvl", top=None, min_value=None, light="all",
                    max_second_peak=None):
    """The units to pool in plot_hd_population / plot_hd_conditions, ranked: rows in `light` (and, for
    whole_tuning rows, over the whole recording: scope "whole") that are tested and have a tuning curve, passing
    `criterion` (a column, e.g. "hd_cell"; a boolean Series on units' index, e.g. the notebook's
    is_hd_whole(units); or None = every tested unit), with rank_by >= min_value and, if max_second_peak is given,
    one prevalent peak (second_peak_ratio <= max_second_peak, e.g. 0.5 = any second peak at most half as prominent
    as the main one is high), then the `top` highest by rank_by (None = all; experiments pooled). rank_by = any
    numeric column, e.g. "mvl", "mi_bits_per_spike", "stability_r", "peak_rate_hz", "second_peak_ratio". Returns
    those rows with second_peak_ratio."""
    has_curve = units["tuning_curve"].map(lambda c: isinstance(c, np.ndarray))
    units = units.assign(second_peak_ratio=[second_peak_ratio(c) if ok else np.nan
                                            for c, ok in zip(units["tuning_curve"], has_curve)])
    keep = units["light"].eq(light) & units["tested"].eq(True) & units[rank_by].notna() & has_curve
    if "scope" in units:
        keep &= units["scope"].eq("whole")
    if criterion is not None:
        flag = units[criterion] if isinstance(criterion, str) else pd.Series(criterion, index=units.index)
        keep &= flag.astype("boolean").fillna(False).astype(bool)
    if min_value is not None:
        keep &= units[rank_by] >= min_value
    if max_second_peak is not None:
        keep &= units["second_peak_ratio"] <= max_second_peak
    chosen = units[keep].sort_values(rank_by, ascending=False)
    return chosen if top is None else chosen.head(top)


def condition_tuning(units, is_hd=is_hd_cell, by="identity", light="all"):
    """Each unit's tuning per landmark condition, from per-period rows (units = transition_tuning(...)[0]) in
    `light`: condition = the landmark's identity ("Shelter" / "Object", by="identity") or the landmark itself
    ("Shelter 1", by="landmark"). A unit counts in a condition over the periods it was tested in there, so it needn't
    be recorded for the whole session. One row per experiment x condition x uid (IDs, light, tested):
    tuning_curve = its period curves pooled exactly (rate x time summed over the periods / their time: as if they
    were analysed together), occupancy_s, analysed_s and n_spikes summed, mean_rate_hz, peak_rate_hz, and mvl /
    preferred_deg of the pooled curve (no shuffle test of its own: use the per-period ones); n_periods (tested),
    n_hd (HD cells there by is_hd, e.g. the notebook's is_hd), hd_frac, hd_all, hd_any and hd_cell = hd_all (the
    default criterion of select_hd_cells); pref_consistency = mean resultant length of the per-period preferred
    directions (1 = the same in every period; low = the pooled curve mixes directions and can look blurred or
    two-peaked). For select_hd_cells / plot_hd_conditions."""
    u = units[units["light"].eq(light) & units["tested"].eq(True)]
    u = u[u["tuning_curve"].map(lambda c: isinstance(c, np.ndarray))].copy()
    u["hd"] = is_hd(u).eq(True).to_numpy()
    u["condition"] = u["landmark"].str.split().str[0] if by == "identity" else u["landmark"]
    ids = [c for c in ("subject", "insertion_number", "electrode_group", "global_unit", "label") if c in u]
    rows = []
    for (exp, condition, uid), g in u.groupby(["experiment", "condition", "uid"], sort=False):
        occ = np.stack(g["occupancy_s"].to_numpy()).astype(float)
        time_per_bin = occ.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            curve = np.nansum(np.stack(g["tuning_curve"].to_numpy()).astype(float) * occ, axis=0) / time_per_bin
        r, theta = _mean_vector(curve, (np.arange(len(curve)) + 0.5) * 2 * np.pi / len(curve))
        pref = np.deg2rad(g["preferred_deg"].to_numpy(dtype=float))
        n_hd = int(g["hd"].sum())
        rows.append({"experiment": exp, "condition": condition, "uid": uid, **g.iloc[0][ids].to_dict(),
                     "light": light, "tested": True, "n_periods": len(g), "n_hd": n_hd, "hd_frac": n_hd / len(g),
                     "hd_all": n_hd == len(g), "hd_any": n_hd > 0, "hd_cell": n_hd == len(g),
                     "pref_consistency": float(np.hypot(np.cos(pref).mean(), np.sin(pref).mean())),
                     "analysed_s": float(g["analysed_s"].sum()), "n_spikes": int(g["n_spikes"].sum()),
                     "mean_rate_hz": float(g["n_spikes"].sum() / g["analysed_s"].sum()),
                     "peak_rate_hz": float(np.nanmax(curve)), "mvl": float(r), "preferred_deg": float(theta),
                     "tuning_curve": curve, "occupancy_s": time_per_bin})
    return pd.DataFrame(rows)


def _scaled(curve, normalise):
    """curve / its max ("peak"), (curve - min) / (max - min) ("minmax"), (curve - mean) / sd ("z") or curve (None)."""
    if normalise is None:
        return curve
    with np.errstate(invalid="ignore", divide="ignore"):
        if normalise == "z":
            return (curve - np.nanmean(curve)) / np.nanstd(curve)
        top, bottom = np.nanmax(curve), np.nanmin(curve)
        return (curve - bottom) / (top - bottom) if normalise == "minmax" else curve / top


POPULATION_COLOUR = "#00479e"   # single units in plot_hd_population (the OV-cell blue, ov_cells.SUMMARY_COLOURS)
ROSE_BINS = 12                  # preferred-direction histogram: 30 deg bins whatever the curves' binning


def _round(values, x, period, upsample):
    """(points, values) to draw a circular curve, measured at x (one period), round: a shape-preserving cubic
    through the measured values (PCHIP: no overshoot, so no peak above the data and no dip below 0), wrapped round
    the circle, at `upsample` points per bin over [x[0], x[0] + period]. upsample <= 1: the measured points, closed."""
    if not upsample or upsample <= 1:
        return np.r_[x, x[0] + period], np.r_[values, values[:1]]
    at = np.linspace(x[0], x[0] + period, len(x) * int(upsample) + 1)
    return at, PchipInterpolator(np.r_[x - period, x, x + period], np.tile(values, 3))(at)


NORMALISE_LABELS = {"peak": "rate / unit peak", "minmax": "rate, min–max per unit", "z": "rate z-score per unit",
                    None: "rate (Hz)"}


def _population_row(fig, n_rows, row, chosen, title, normalise, sigma, upsample, fg):
    """The three panels of plot_hd_population for the units `chosen`, in row `row` of n_rows."""
    axes = [fig.add_subplot(n_rows, 3, 3 * row + 1, projection="polar"), fig.add_subplot(n_rows, 3, 3 * row + 2),
            fig.add_subplot(n_rows, 3, 3 * row + 3, projection="polar")]
    if not len(chosen):
        axes[0].set_title(f"{title}tuning curves", fontsize=9, color=fg)
        for ax in axes:
            ax.text(0.5, 0.5, "no units", ha="center", va="center", color=fg, transform=ax.transAxes)
            ax.set_axis_off()
        return
    label = NORMALISE_LABELS[normalise]
    curves = np.stack([_scaled(c if sigma is None else _smooth(c, sigma), normalise) for c in chosen["tuning_curve"]])
    n = curves.shape[1]
    angles = (np.arange(n) + 0.5) * 2 * np.pi / n

    ax = axes[0]
    for c in curves:
        ax.plot(*_round(c, angles, 2 * np.pi, upsample), color=POPULATION_COLOUR, lw=0.9, alpha=0.7)
    ax.set_title(f"{title}tuning curves ({len(chosen)} units)", fontsize=9, color=fg)

    ax = axes[1]
    peaks = np.nanargmax(curves, axis=1)
    aligned = np.stack([np.roll(c, n // 2 - p) for c, p in zip(curves, peaks)])   # peak bin in the middle
    relative = (np.arange(n) - n // 2) * 360 / n                                  # -180 .. 180 - one bin
    for c in aligned:
        ax.plot(*_round(c, relative, 360, upsample), color=POPULATION_COLOUR, lw=0.9, alpha=0.7)
    ax.plot(*_round(np.nanmean(aligned, axis=0), relative, 360, upsample), color=fg, lw=2)
    if normalise == "z":
        ax.axhline(0, color=fg, lw=0.6, alpha=0.4)   # each unit's mean
    ax.set_xticks([-180, -90, 0, 90, 180])
    ax.set_xlabel("direction relative to the unit's peak bin (°)", color=fg)
    ax.set_ylabel(label, color=fg)
    ax.set_title("aligned on each unit's peak", fontsize=9, color=fg)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(fg)

    ax = axes[2]
    counts, edges = np.histogram(chosen["preferred_deg"] % 360, bins=ROSE_BINS, range=(0, 360))
    ax.bar(np.deg2rad(edges[:-1]), counts, width=2 * np.pi / ROSE_BINS, align="edge", color=POPULATION_COLOUR,
           edgecolor=fg, lw=0.5)
    ax.yaxis.set_major_locator(plt.MaxNLocator(3, integer=True))
    ax.set_title("preferred directions (units)", fontsize=9, color=fg)

    for ax in axes[::2]:
        ax.set_xticks(np.deg2rad([0, 90, 180, 270]))
        ax.set_xticklabels(["0", "90", "180", "270"], fontsize=7)
        ax.set_rlabel_position(67.5)
        ax.spines["polar"].set_color(fg)
    axes[0].yaxis.set_major_locator(plt.MaxNLocator(3))
    for ax in axes:
        ax.tick_params(colors=fg, labelsize=7)


def _selection_text(criterion, top, rank_by, max_second_peak):
    what = "every tested unit" if criterion is None else criterion if isinstance(criterion, str) else "selection"
    if max_second_peak is not None:
        what += f", second peak <= {max_second_peak:g} of the main"
    return f"{what}; {'all' if top is None else f'top {top}'} by {rank_by}"


def plot_hd_population(units, criterion="hd_cell", rank_by="mvl", top=20, min_value=None, light="all",
                       max_second_peak=None, normalise="peak", sigma=None, upsample=10, fg=FG):
    """Summary of the best-tuned HD cells over the whole recording (units = whole_tuning(...)[0]; select_hd_cells
    picks them, with the same arguments; max_second_peak keeps cells with one prevalent peak). Left: their tuning
    curves overlaid (0 = arena +x, counter-clockwise), each scaled by normalise ("peak": rate / its max, "minmax",
    "z": (rate - its mean) / its sd, or None: Hz). Middle: the same curves rotated so each unit's peak bin is at 0,
    and their mean (thick; the shared tuning shape; aligning on the peak lifts the mean there a little even for
    noise). Right: their preferred directions (mean vector angle, ROSE_BINS bins). Display only: sigma = circular
    smoothing of the curves in bins (None = none, as plot_whole_tuning); upsample = curves drawn round through the
    measured points (_round, this many points per bin; 1 = straight lines between the bins). fg = colour of the
    axes, labels, titles and the mean: FG (white) for a black background, e.g. "black" for a white one."""
    chosen = select_hd_cells(units, criterion, rank_by, top, min_value, light, max_second_peak)
    fig = plt.figure(figsize=(13.5, 4.6))
    _population_row(fig, 1, 0, chosen, "", normalise, sigma, upsample, fg)
    fig.suptitle(f"HD cells over the whole recording ({light} time): "
                 f"{_selection_text(criterion, top, rank_by, max_second_peak)}; {NORMALISE_LABELS[normalise]}",
                 fontsize=9, color=fg)
    fig.tight_layout(rect=(0, 0, 1, 0.93))   # room for the suptitle above the polar titles
    return fig


def plot_hd_conditions(conditions, criterion="hd_cell", rank_by="mvl", top=20, min_value=None, light="all",
                       max_second_peak=None, normalise="peak", sigma=None, upsample=10, fg=FG):
    """plot_hd_population per landmark condition: one row of the same three panels per condition of `conditions`
    (= condition_tuning(...): each unit's curve pooled over the condition's periods it was tested in), shelters
    first; the best units are picked within each condition (select_hd_cells, same arguments; default criterion
    "hd_cell" = an HD cell in every period of the condition it was tested in). A unit can appear in several rows."""
    names = sorted(conditions["condition"].unique(), key=lambda c: (not c.lower().startswith("shelter"), c))
    fig = plt.figure(figsize=(13.5, 4.3 * len(names) + 0.4))
    for row, name in enumerate(names):
        mine = conditions[conditions["condition"] == name]
        flag = criterion if criterion is None or isinstance(criterion, str) else criterion.loc[mine.index]
        chosen = select_hd_cells(mine, flag, rank_by, top, min_value, light, max_second_peak)
        _population_row(fig, len(names), row, chosen, f"{name}: ", normalise, sigma, upsample, fg)
    fig.suptitle(f"HD cells per landmark condition ({light} time): "
                 f"{_selection_text(criterion, top, rank_by, max_second_peak)}; {NORMALISE_LABELS[normalise]}",
                 fontsize=9, color=fg)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / (4.3 * len(names) + 0.4)))
    return fig


def plot_null(result, uid, ax=None):
    """The unit's shuffled MI distribution, its (1 - ALPHA) quantile and the observed MI."""
    if ax is None:
        _, ax = plt.subplots(figsize=(4, 3))
    u = result.units.set_index("uid").loc[uid]
    ax.hist(result.null_mi[uid], bins=40, color="0.6")
    ax.axvline(u["mi_null_q"], color="0.3", ls="--", label="null quantile")
    ax.axvline(u["mi_bits_per_spike"], color="C3", label="observed")
    ax.set(xlabel="MI (bits/spike)", ylabel="shuffles",
           title=f"shank {u['electrode_group']} · unit {u['global_unit']}: p {u['p_mi']:.3f}")
    ax.legend(fontsize=7)
    return ax


def plot_transition_changes(changes, by="pool", lights=LIGHTS):
    """100% stacked bars, one panel per light condition and one bar per transition group (by="pool": within /
    across category; "type": shelter → shelter, object → object, shelter → object, object → shelter): the share
    of HD cells that kept or shifted their preferred direction, or gained or lost tuning (transition_changes).
    n above each bar = unit-transitions (a unit counts once per transition it takes part in)."""
    table = transition_summary(changes, by)
    groups = POOLS if by == "pool" else TYPES
    shift = changes.attrs.get("max_shift_deg", MAX_SHIFT_DEG)
    names = {"kept": f"kept preferred direction (≤ {shift:g}°)", "shifted": f"preferred direction shifted (> {shift:g}°)",
             "gained": "untuned → tuned", "lost": "tuned → untuned"}
    ticks = {"within": "within\ncategory", "across": "across\ncategories"}
    fig, axes = plt.subplots(1, len(lights), figsize=(1.0 + 1.0 * len(groups) * len(lights), 4.6), sharey=True,
                             squeeze=False)
    x = np.arange(len(groups))
    for ax, light in zip(axes[0], lights):
        t = table[table["light"] == light].set_index(by).reindex(groups)
        bottom = np.zeros(len(groups))
        for o in OUTCOMES:
            f = t[o].fillna(0).to_numpy() * 100
            ax.bar(x, np.clip(f - 0.5, 0, None), bottom=bottom + 0.25, width=0.62, color=OUTCOME_COLOURS[o],
                   label=names[o])   # 0.5 % gap between segments (the background is transparent)
            for xi in np.flatnonzero(f >= 8):
                ax.text(xi, bottom[xi] + f[xi] / 2, f"{f[xi]:.0f}%", ha="center", va="center", fontsize=8,
                        color="black")   # >= 5:1 on every outcome colour
            bottom += f
        for xi, n in enumerate(t["n"].to_numpy()):
            ax.text(xi, 101.5, "no data" if np.isnan(n) else f"n = {int(n)}", ha="center", va="bottom", fontsize=8,
                    color=FG)
        ax.set_xticks(x, [ticks.get(g, g.replace(" → ", "\n→ ")) for g in groups], fontsize=8)
        ax.set_title({"all": "all time"}.get(light, light))
        ax.set_ylim(0, 110)
        ax.set_yticks([0, 25, 50, 75, 100])
    axes[0, 0].set_ylabel("HD cells (% of unit-transitions)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    return fig


def _period_name(landmark, instance, short=False):
    return f"{landmark[0]}{landmark.split()[-1]}#{instance}" if short else f"{landmark} #{instance}"  # S1#0 / Shelter 1 #0


def _transition_name(key, short=False):
    experiment, lm_a, inst_a, lm_b, inst_b = key
    date = re.search(r"\d{4}-(\d{2}-\d{2})", experiment)
    return (f"{date.group(1) if date else experiment}  {_period_name(lm_a, inst_a, short)} → "
            f"{_period_name(lm_b, inst_b, short)}")


def plot_transition_shifts(changes, lights=LIGHTS, min_units=3):
    """Change of preferred direction (B - A) of every unit that is an HD cell in both configurations: one row per
    transition (in time order within each experiment), one panel per light condition, a dot per unit (kept /
    shifted; the shaded band is "kept"). With at least min_units such units the white tick marks the circular mean
    of the changes and R is their mean resultant length: R near 1 = the HD cells rotated together by that angle,
    near 0 = unrelated shifts. Units gaining or losing tuning have no change of preferred direction and are left
    out. changes = transition_changes(...)."""
    keys = list(changes[TRANSITION_KEY].drop_duplicates().itertuples(index=False, name=None))
    row = {k: i for i, k in enumerate(keys)}
    shift = changes.attrs.get("max_shift_deg", MAX_SHIFT_DEG)
    fig, axes = plt.subplots(1, len(lights), figsize=(1.8 + 3.6 * len(lights), 1.6 + 0.24 * len(keys)), sharey=True,
                             squeeze=False)
    rng = np.random.default_rng(0)
    for ax, light in zip(axes[0], lights):
        g = changes[(changes["light"] == light) & changes["outcome"].isin(["kept", "shifted"])]
        y = np.array([row[k] for k in g[TRANSITION_KEY].itertuples(index=False, name=None)], dtype=float)
        ax.axvspan(-shift, shift, color=FG, alpha=0.12, lw=0)
        for i in range(1, len(keys)):
            if keys[i][0] != keys[i - 1][0]:
                ax.axhline(i - 0.5, color=FG, alpha=0.35, lw=0.8)   # next experiment
        for o in ("kept", "shifted"):
            m = (g["outcome"] == o).to_numpy()
            ax.scatter(g["delta_deg"].to_numpy()[m], y[m] + rng.uniform(-0.2, 0.2, m.sum()), s=16, lw=0,
                       color=OUTCOME_COLOURS[o], label=f"{o} (≤ {shift:g}°)" if o == "kept" else f"{o} (> {shift:g}°)")
        for k, d in g.groupby(TRANSITION_KEY, sort=False)["delta_deg"]:
            text = f"{len(d)}"
            if len(d) >= min_units:
                z = np.exp(1j * np.deg2rad(d.to_numpy())).mean()
                ax.plot(np.rad2deg(np.angle(z)), row[k], marker="|", ms=13, mew=2, color=FG)
                text += f"  R {abs(z):.2f}"
            ax.annotate(text, xy=(1.03, row[k]), xycoords=("axes fraction", "data"), va="center", fontsize=7,
                        color=FG, annotation_clip=False)
        ax.set_xlim(-180, 180)
        ax.set_xticks([-180, -90, 0, 90, 180])
        ax.set_xlabel("Δ preferred direction, B − A (°)")
        ax.set_title({"all": "all time"}.get(light, light))
    ax = axes[0, 0]
    ax.set_yticks(range(len(keys)), [_transition_name(k, short=True) for k in keys], fontsize=7)
    ax.set_ylim(len(keys) - 0.5, -0.5)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=FG, marker="|", ms=10, mew=2, ls=""))
    labels.append(f"circular mean (≥ {min_units} units); right: units, R")
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.45 / fig.get_figheight()))
    return fig


def plot_transition_units(changes, units, sigma=SMOOTH_SIGMA, ncol=6):
    """Polar tuning curves (Hz, smoothed for display) in A and B of the units in `changes` (rows of
    transition_changes for one transition and light condition, e.g. its shifted units), sorted by the change of
    preferred direction; dashed = preferred direction where the unit is an HD cell. 0 deg = arena +x, CCW.
    units = transition_tuning(...)[0], which holds the tuning curves."""
    if "tuning_curve" not in units:
        raise ValueError("no tuning curves in `units`: re-run transition_tuning (it recomputes the periods cached "
                         "before tuning curves were stored)")
    keys = changes[TRANSITION_KEY + ["light"]].drop_duplicates()
    if len(keys) != 1:
        raise ValueError(f"changes span {len(keys)} transition x light combinations: pass one, e.g. "
                         "for _, g in changes.groupby(hd.TRANSITION_KEY + ['light']): ...")
    key, light = tuple(keys.iloc[0][TRANSITION_KEY]), keys.iloc[0]["light"]
    experiment, lm_a, inst_a, lm_b, inst_b = key
    curves = units.set_index(["experiment", "landmark", "instance", "light", "uid"])["tuning_curve"]
    edges = np.linspace(0, 2 * np.pi, BINS + 1)
    angles = (edges[:-1] + edges[1:]) / 2
    rows = changes.sort_values(["delta_deg", "uid"])
    ncol = min(ncol, len(rows))
    nrow = int(np.ceil(len(rows) / ncol))
    height = 2.9 * nrow + 0.9
    fig, axes = plt.subplots(nrow, ncol, subplot_kw={"projection": "polar"}, figsize=(max(2.6 * ncol, 7), height),
                             squeeze=False)
    for ax, u in zip(axes.ravel(), rows.itertuples()):
        for side, lm, inst, colour in (("from", lm_a, inst_a, AB_COLOURS[0]), ("to", lm_b, inst_b, AB_COLOURS[1])):
            c = curves.get((experiment, lm, inst, light, u.uid))
            if not isinstance(c, np.ndarray):
                continue
            c = _smooth(c, sigma)
            ax.plot(np.r_[angles, angles[0]], np.r_[c, c[0]], color=colour, lw=1.5)
            if getattr(u, f"hd_{side}"):
                p = np.deg2rad(getattr(u, f"preferred_deg_{side}"))
                ax.plot([p, p], [0, c.max()], color=colour, lw=1, ls="--")
        title = f"{u.electrode_group} · unit {u.global_unit}"
        if not np.isnan(u.delta_deg):
            title += f"\nΔ {u.delta_deg:+.0f}°"
        ax.set_title(title, fontsize=8)
        ax.set_xticks(np.deg2rad([0, 90, 180, 270]))
        ax.set_xticklabels(["0", "90", "180", "270"], fontsize=7)
        ax.yaxis.set_major_locator(plt.MaxNLocator(3))   # Hz rings
        ax.set_rlabel_position(67.5)
        ax.tick_params(axis="y", labelsize=6)
    for ax in axes.ravel()[len(rows):]:
        ax.set_visible(False)
    counts = ", ".join(f"{n} {o}" for o, n in rows["outcome"].value_counts().items())
    fig.suptitle(f"{_transition_name(key)} · {({'all': 'all time'}).get(light, light)} · {counts}", fontsize=10,
                 y=1 - 0.1 / height, va="top")
    handles = [plt.Line2D([], [], color=c, lw=1.5) for c in AB_COLOURS]
    fig.legend(handles, [f"A: {_period_name(lm_a, inst_a)}", f"B: {_period_name(lm_b, inst_b)}"], loc="upper center",
               bbox_to_anchor=(0.5, 1 - 0.4 / height), ncol=2, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.8 / height))
    return fig

"""Place cells: does a unit fire at a fixed place in the room? Used by notebooks/place_cells.ipynb and
scripts/run_place_cells.py. Needs only the OV-cell data cache (results/ov_cells/<experiment>__data__<hash>.pkl, from
scripts/run_ov_cells.py); with it, every unit of an experiment takes well under a minute.

    from tuning_functions import place_cells as pc
    units, landmarks = pc.place_cells(EXPERIMENTS, min_speed=3, periods="empty", db=db)   # cached per experiment
    fig = pc.plot_place_overlay(units, landmarks, criterion="place_cell", rank_by="info_bits", top=30)

Data     The OV-cell data cache (ov_cells.load_ov_data: frames at speed >= min_speed and spikes of every Shelter /
         Object / empty period, only the time each landmark was alone), so units, uids (join with the OV and HD
         results on experiment + uid) and frames are the same as there. periods = "empty" (the arena without
         landmarks, default), "all" (every period), "Shelter" / "Object" (every position of that identity) or one
         landmark ("Shelter 1"). The chosen periods are joined end to end in time order, in the room frame (not
         aligned on the object), within each unit's recorded time. With landmarks, a cell tied to them gets a field
         at each place the landmark stood, and since every position comes up in both halves of the session, that
         map is stable too: "all" mixes landmark and place cells; "empty" doesn't.
Map      Room-frame rate map over the arena square, as ov_cells._place_map (ov.PLACE_BIN_CM bins, spike counts and
         time smoothed separately, NaN where never visited) but smoothed with a Gaussian of sd smooth_cm (SMOOTH_CM);
         the shuffles and the halves use the same smoothing.
Test     info_bits = Skaggs spatial information (bits / spike) of the map, against N_SHUFFLES circular shifts of the
         spike train on the joined clock (>= MIN_SHIFT_S): info_threshold = PERCENTILE of the shifts, p_info.
         stability_r = Pearson r of the maps of the first and second half of the joined time (bins with
         >= ov.MIN_OCCUPANCY_S in both). Tested: >= MIN_SPIKES spikes in >= MIN_TIME_S analysed.
Field    The main field = the visited bins >= FIELD_LEVEL x peak connected to the peak bin (the highest bin with
         >= ov.MIN_OCCUPANCY_S): peak_x / peak_y (centre of the peak bin, cm), peak_rate_hz, field_area_cm2,
         field_fraction (its share of the visited bins; ~1 = the cell
         fires at over half its peak almost everywhere, i.e. broadly modulated, not a place field), mean_rate_hz.
Flag     place_cell (is_place_cell) = p_info < ALPHA, stability_r > MIN_STABILITY and field_fraction <=
         MAX_FIELD_FRACTION; set when the results load, so other thresholds need no rerun. Hours of data make weak,
         broad modulation significant, hence the field-size limit.
"""

import hashlib
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage

from behavioural_functions.escape_stats import FG
from tuning_functions import hd_cells as hd
from tuning_functions import ov_cells as ov
from tuning_functions import ov_score as ovs
from tuning_functions import spatial_score as sps

PERIODS = "empty"
MIN_SPIKES = 100           # in the analysed time, for a unit to be tested ...
MIN_TIME_S = 600.0         # ... and at least this much analysed time
N_SHUFFLES = 200
MIN_SHIFT_S = 20.0
PERCENTILE = 99.0
SMOOTH_CM = 15.0           # sd of the Gaussian smoothing the maps (cm; ov_cells' room maps use 2 bins = 10 cm)
ALPHA = 0.01               # place_cell: p_info below this,
MIN_STABILITY = 0.5        # first- vs second-half map r above this
MAX_FIELD_FRACTION = 0.25  # and a main field covering at most this share of the visited arena
FIELD_LEVEL = 0.5          # field = bins >= this x the peak rate
SPOT_CM = 10.0             # landmark locations closer than this are drawn as one spot
FIELD_COLOUR = ov.SUMMARY_COLOURS[0]
UNVISITED = (0.5, 0.5, 0.5, 0.35)   # rate-map bins inside the arena that were never visited (grey on any background)
RESULTS_VERSION = 3        # 2: field_fraction, MIN_TIME_S; 3: peak in a bin with >= ov.MIN_OCCUPANCY_S
CACHE_DIR = Path(__file__).resolve().parents[1] / "results" / "place_cells"


# ---------------------------------------------------------------------------------------------------------------
# analysis

def _room_periods(ovd, periods):
    """The data of the chosen periods in time order, with no object location, so ov._unit_epoch keeps them in the
    room frame (it aligns pooled periods on the object only when every period has one)."""
    p = ovd.periods
    if periods == "all":
        sel = np.ones(len(p), dtype=bool)
    elif periods in (ov.EMPTY, *ov.IDENTITIES):
        sel = (p["identity"] == periods).to_numpy()
    else:
        sel = (p["landmark"] == periods).to_numpy()
    keys = [(r.landmark, r.instance) for r in p[sel].itertuples() if (r.landmark, r.instance) in ovd.data]
    if not keys:
        raise ValueError(f"no {periods!r} periods in {ovd.experiment}")
    return {k: {**ovd.data[k], "object_xy": (np.nan, np.nan)} for k in keys}


def _info(rate_map, occupancy):
    """Skaggs information (bits / spike) of a rate map with NaN where never visited."""
    ok = np.isfinite(rate_map) & (occupancy > 0)
    return sps.skaggs_spatial_info(np.where(ok, rate_map, 0.0), np.where(ok, occupancy, 0.0))["info_content"]


def _main_field(rate_map, occupancy, level=FIELD_LEVEL):
    """(mask of the visited bins >= level x peak connected to the peak bin, (iy, ix) of the peak bin). The peak is
    the highest bin with >= ov.MIN_OCCUPANCY_S: at the edge of the visited area a few frames can give one bin a
    high rate that would pass for a peak."""
    sampled = np.where(np.asarray(occupancy) >= ov.MIN_OCCUPANCY_S, rate_map, np.nan)
    iy, ix = np.unravel_index(np.nanargmax(sampled), rate_map.shape)
    labels, _ = ndimage.label(np.nan_to_num(rate_map) >= level * rate_map[iy, ix])
    return labels == labels[iy, ix], (iy, ix)


def _field(rate_map, occupancy, origin):
    """peak_x / peak_y, peak_rate_hz, field_area_cm2 and field_fraction of a rate map whose first bin starts at
    origin (x, y)."""
    field, (iy, ix) = _main_field(rate_map, occupancy)
    return {"peak_x": float(origin[0] + (ix + 0.5) * ov.PLACE_BIN_CM),
            "peak_y": float(origin[1] + (iy + 0.5) * ov.PLACE_BIN_CM), "peak_rate_hz": float(rate_map[iy, ix]),
            "field_area_cm2": float(field.sum() * ov.PLACE_BIN_CM ** 2),
            "field_fraction": float(field.sum() / np.isfinite(rate_map).sum())}


def _smoothed(x, smooth_cm):
    """x (counts or time per bin) smoothed with a Gaussian of sd smooth_cm, zero outside the arena square."""
    return ndimage.gaussian_filter(x, smooth_cm / ov.PLACE_BIN_CM, mode="constant")


def _map(ctx, spike_frames, smoothed_occupancy, smooth_cm):
    """Rate map as ov._place_map (spike counts and time smoothed separately, NaN where never visited) of spikes in
    frames `spike_frames` of ctx; smoothed_occupancy = _smoothed(ctx.occupancy_map, smooth_cm), the same for every
    shuffle. The observed map, every shuffle and the halves are built here."""
    n_y, n_x = ctx.occupancy_map.shape
    counts = np.bincount(ctx.position_bin_iy[spike_frames] * n_x + ctx.position_bin_ix[spike_frames],
                         minlength=n_y * n_x).reshape(n_y, n_x).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(ctx.occupancy_map > 0, _smoothed(counts, smooth_cm) / smoothed_occupancy, np.nan)


def _epoch_map(epoch, smooth_cm):
    ctx = epoch.ctx
    return _map(ctx, sps.match_spikes_to_position(epoch.spikes, ctx.pos_t), _smoothed(ctx.occupancy_map, smooth_cm),
                smooth_cm)


def _unit(epoch, arena, n_shuffles, rng, smooth_cm):
    """Map, information against circular shifts, half-vs-half stability and field of one unit."""
    ctx = epoch.ctx
    occ, smoothed = ctx.occupancy_map, _smoothed(ctx.occupancy_map, smooth_cm)
    frames = sps.match_spikes_to_position(epoch.spikes, ctx.pos_t)
    rate = _map(ctx, frames, smoothed, smooth_cm)
    info = _info(rate, occ)
    # circular shifts of the spike train against the frames: on the joined clock (frame index x dt) a shift of s
    # seconds moves every spike round(s / dt) frames on, wrapping at the end
    n, dt = len(ctx.pos_t), ctx.pos_t[1] - ctx.pos_t[0]
    shifts = np.round(rng.uniform(MIN_SHIFT_S, n * dt - MIN_SHIFT_S, n_shuffles) / dt).astype(int)
    null = np.array([_info(_map(ctx, (frames + k) % n, smoothed, smooth_cm), occ) for k in shifts])
    null = null[np.isfinite(null)]
    halves = [ov._epoch_part(epoch, part, arena) for part in ((0, 0.5), (0.5, 1))]
    stability = ovs.ov_score_from_maps([_epoch_map(h, smooth_cm) for h in halves],
                                       [h.ctx.occupancy_map for h in halves], ov.MIN_OCCUPANCY_S)
    (cx, cy), r = arena
    return {"info_bits": info, "info_threshold": float(np.percentile(null, PERCENTILE)) if len(null) else np.nan,
            "p_info": (1 + int(np.sum(null >= info))) / (1 + len(null)) if len(null) else np.nan,
            "stability_r": stability, "mean_rate_hz": len(epoch.spikes) / epoch.time_s,
            **_field(rate, occ, (cx - r, cy - r)), "rate_map": rate.astype(np.float32),
            "occupancy_s": occ.astype(np.float32)}


def _settings(periods, min_speed, labels, n_shuffles, seed, smooth_cm):
    names = ["MIN_SPIKES", "MIN_TIME_S", "MIN_SHIFT_S", "PERCENTILE", "FIELD_LEVEL", "RESULTS_VERSION"]
    return {"periods": str(periods), "min_speed": None if min_speed is None else float(min_speed),
            "labels": tuple(map(str, labels or ())), "n_shuffles": int(n_shuffles), "seed": int(seed),
            "smooth_cm": float(smooth_cm), "place_bin_cm": ov.PLACE_BIN_CM, "min_occupancy_s": ov.MIN_OCCUPANCY_S,
            **{n.lower(): float(globals()[n]) for n in names}}


def _results_path(experiment, settings, cache_dir):
    return Path(cache_dir) / f"{experiment}__{hashlib.md5(repr(sorted(settings.items())).encode()).hexdigest()[:8]}.pkl"


def place_analysis(experiment, periods=PERIODS, min_speed=None, labels=hd.LABELS, n_shuffles=N_SHUFFLES, seed=0,
                   smooth_cm=SMOOTH_CM, cache_dir=CACHE_DIR, data_dir=ov.CACHE_DIR, db=None, verbose=True, data=None):
    """Every unit of an experiment over `periods` (module doc), its maps smoothed with a Gaussian of sd smooth_cm,
    cached in cache_dir/<experiment>__<hash>.pkl. data = ov_cells.load_ov_data(...) (loaded from data_dir, or
    fetched, if not given). Returns (units, landmarks): units = one row per uid (IDs, n_spikes, time_s, tested, the
    test and field columns, rate_map / occupancy_s for the plots, arena); landmarks = one row per Shelter / Object
    landmark (mean registered centre over its instances)."""
    settings = _settings(periods, min_speed, labels, n_shuffles, seed, smooth_cm)
    path = _results_path(experiment, settings, cache_dir)
    if path.exists():
        cache = pd.read_pickle(path)
        if verbose:
            print(f"{experiment}: loaded {path}")
        return cache["units"], cache["landmarks"]
    t0 = time.time()
    ovd = data if data is not None else ov.load_ov_data(experiment, min_speed, labels, data_dir, db, verbose,
                                                        head_direction=False)
    room = _room_periods(ovd, periods)
    arena = (ovd.arena_centre, ovd.arena_radius)
    ids = ovd.units.set_index("uid")
    rows = []
    for uid in sorted(ids.index):
        epoch = ov._unit_epoch(room, list(room), uid, arena)
        row = {"experiment": experiment, "uid": int(uid), **ids.loc[uid].to_dict(), "periods": periods,
               "n_spikes": 0 if epoch is None else len(epoch.spikes),
               "time_s": 0.0 if epoch is None else epoch.time_s}
        row["tested"] = (epoch is not None and row["n_spikes"] >= MIN_SPIKES
                         and row["time_s"] >= max(MIN_TIME_S, 2 * MIN_SHIFT_S))
        if row["tested"]:
            row |= {**_unit(epoch, arena, n_shuffles, np.random.default_rng([seed, int(uid)]), smooth_cm),
                    "arena_centre": tuple(ovd.arena_centre), "arena_radius": ovd.arena_radius}
        rows.append(row)
    lm = ovd.periods[ovd.periods["identity"] != ov.EMPTY]
    landmarks = pd.DataFrame([{"experiment": experiment, "landmark": name, "identity": g["identity"].iloc[0],
                               "position": g["position"].iloc[0], "x": np.mean([xy[0] for xy in g["object_xy"]]),
                               "y": np.mean([xy[1] for xy in g["object_xy"]])} for name, g in lm.groupby("landmark")])
    units = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle({"units": units, "landmarks": landmarks, "settings": settings}, path)
    if verbose:
        print(f"{experiment}: {int(units['tested'].sum())} of {len(units)} units tested over {periods!r} periods, "
              f"{(time.time() - t0) / 60:.1f} min -> {path}")
    return units, landmarks


def is_place_cell(units, alpha=ALPHA, min_stability=MIN_STABILITY, max_field_fraction=MAX_FIELD_FRACTION):
    """The place_cell flag: tested, information above its shifts (p_info < alpha), a stable map (stability_r >
    min_stability) and a compact main field (field_fraction <= max_field_fraction; None = any)."""
    compact = units["field_fraction"] <= (np.inf if max_field_fraction is None else max_field_fraction)
    return units["tested"].eq(True) & (units["p_info"] < alpha) & (units["stability_r"] > min_stability) & compact


def place_cells(experiments, alpha=ALPHA, min_stability=MIN_STABILITY, max_field_fraction=MAX_FIELD_FRACTION,
                **kwargs):
    """place_analysis for several experiments, concatenated, with place_cell = is_place_cell(alpha, min_stability,
    max_field_fraction): (units, landmarks)."""
    experiments = [experiments] if isinstance(experiments, str) else list(experiments)
    out = [place_analysis(exp, **kwargs) for exp in experiments]
    units = pd.concat([u for u, _ in out], ignore_index=True)
    landmarks = pd.concat([lm for _, lm in out], ignore_index=True)
    return units.assign(place_cell=is_place_cell(units, alpha, min_stability, max_field_fraction)), landmarks


def place_cells_by_condition(experiments, by="landmark", empty=True, alpha=ALPHA, min_stability=MIN_STABILITY,
                             max_field_fraction=MAX_FIELD_FRACTION, min_speed=None, labels=hd.LABELS,
                             n_shuffles=N_SHUFFLES, seed=0, smooth_cm=SMOOTH_CM, cache_dir=CACHE_DIR,
                             data_dir=ov.CACHE_DIR, db=None, verbose=True):
    """place_analysis once per condition of each experiment: the empty arena (if `empty`) and each landmark
    configuration ("Shelter 1", ..., by="landmark") or each identity ("Shelter" / "Object", every position pooled,
    by="identity"). Each unit is tested in every condition it was recorded in (>= MIN_TIME_S and MIN_SPIKES there),
    so it can be a place cell in one condition without being recorded in the others. Each condition is cached like
    place_analysis (the OV data cache is loaded only for conditions not cached yet). Returns (units, landmarks):
    units = one row per experiment x condition x uid (the place_analysis columns, condition, place_cell, and
    nearest_landmark_cm = the distance from the field peak to the condition's landmark, or the nearest of its
    landmarks with by="identity"; NaN in the empty arena: a field on the landmark may be tied to it rather than to
    the room)."""
    db = hd._db(db)
    experiments = [experiments] if isinstance(experiments, str) else list(experiments)
    units, landmarks = [], []
    for exp in experiments:
        periods = ov.epoch_periods(exp, db)
        present = periods[periods["identity"] != ov.EMPTY]
        names = sorted(present["landmark" if by == "landmark" else "identity"].unique(),
                       key=lambda c: (not c.lower().startswith("shelter"), c))
        data = None
        for condition in ([ov.EMPTY] if empty else []) + names:
            settings = _settings(condition, min_speed, labels, n_shuffles, seed, smooth_cm)
            if data is None and not _results_path(exp, settings, cache_dir).exists():
                data = ov.load_ov_data(exp, min_speed, labels, data_dir, db, verbose, head_direction=False)
            u, lm = place_analysis(exp, condition, min_speed, labels, n_shuffles, seed, smooth_cm, cache_dir,
                                   data_dir, db, verbose, data)
            mine = lm[lm["landmark" if by == "landmark" else "identity"] == condition][["x", "y"]].to_numpy()
            peaks = u.reindex(columns=["peak_x", "peak_y"]).to_numpy(dtype=float)
            nearest = (np.hypot(peaks[:, None, 0] - mine[None, :, 0], peaks[:, None, 1] - mine[None, :, 1]).min(axis=1)
                       if len(mine) else np.full(len(u), np.nan))
            units.append(u.assign(condition=condition, nearest_landmark_cm=nearest))
            landmarks.append(lm)
    units = pd.concat(units, ignore_index=True)
    landmarks = pd.concat(landmarks, ignore_index=True).drop_duplicates(["experiment", "landmark"])
    return units.assign(place_cell=is_place_cell(units, alpha, min_stability, max_field_fraction)), landmarks


SAME_PLACE_CM = 20.0       # place_summary: field peaks this close in different conditions = the same room place


def place_summary(units, max_shift_cm=SAME_PLACE_CM):
    """One row per experiment x uid from place_cells_by_condition rows: n_tested (conditions it was tested in),
    tested_in / place_in (those conditions; where it is a place cell), n_place, and, over the conditions where it is
    a place cell, peak_shift_cm = the largest distance between their field peaks (NaN with fewer than two) and
    same_place = a place cell in >= 2 conditions with every peak within max_shift_cm of the others (a field fixed
    in the room; a cell tied to a landmark moves its field with it)."""
    rows = []
    for (exp, uid), g in units[units["tested"].eq(True)].groupby(["experiment", "uid"], sort=False):
        place = g[g["place_cell"].eq(True)]
        xy = place[["peak_x", "peak_y"]].to_numpy(dtype=float)
        shift = float(np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1)).max()) if len(xy) > 1 else np.nan
        rows.append({"experiment": exp, "uid": uid, **g.iloc[0][["electrode_group", "global_unit"]].to_dict(),
                     "n_tested": len(g), "tested_in": ", ".join(g["condition"]), "n_place": len(place),
                     "place_in": ", ".join(place["condition"]), "peak_shift_cm": shift,
                     "same_place": len(place) > 1 and shift <= max_shift_cm})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------
# selection and plots

def second_field_ratio(rate_map, occupancy, n_levels=50):
    """How strong a rate map's second field is: the prominence of its second most prominent peak (how far it rises
    above the highest pass joining it to a higher field, found by lowering a threshold in n_levels steps) as a
    fraction of the main peak's height above the map's minimum (0 = one field, 1 = two equal, separate fields), as
    second_peak_ratio for HD curves. Over the bins with >= ov.MIN_OCCUPANCY_S (a few frames at the edge of the
    visited area can give one bin a high rate); poorly sampled bins inside that area take the nearest sampled bin's
    rate, so they don't cut a field in two."""
    m = np.where(np.asarray(occupancy) >= ov.MIN_OCCUPANCY_S, rate_map, np.nan)
    sampled = np.isfinite(m)
    if sampled.sum() < 2:
        return np.nan
    nearest = ndimage.distance_transform_edt(~sampled, return_distances=False, return_indices=True)
    m = np.where(ndimage.binary_fill_holes(sampled), m[tuple(nearest)], np.nan)
    low, peak = np.nanmin(m), np.nanmax(m)
    if peak <= low:
        return 0.0
    main = np.unravel_index(np.nanargmax(m), m.shape)
    filled = np.nan_to_num(m, nan=low - 1)
    best = 0.0
    for t in np.linspace(peak, low, n_levels + 1)[1:]:
        labels, n = ndimage.label(filled >= t)
        if n > 1:   # the highest point of every field not joined to the main one yet, above this threshold
            tops = np.asarray(ndimage.maximum(filled, labels, index=np.arange(1, n + 1)))
            tops[labels[main] - 1] = -np.inf
            best = max(best, tops.max() - t)
    return float(best / (peak - low))


def select_place_cells(units, criterion="place_cell", rank_by="info_bits", top=None, min_value=None,
                       max_second_field=None, one_per_unit=False):
    """The units to plot, ranked: tested, passing `criterion` (a column of units, e.g. "place_cell"; a boolean
    Series on units' index, e.g. units["stability_r"] > 0.7; or None = every tested unit), with rank_by >=
    min_value and, if max_second_field is given, a single prevalent field (second_field_ratio <= max_second_field,
    e.g. 0.3 = any second field at most 30 % as prominent as the main one is high), then the `top` highest by
    rank_by (None = all; experiments pooled, the arena is the same). one_per_unit: with place_cells_by_condition
    rows, each unit only once, in its best-ranked condition. rank_by = any numeric column, e.g. "info_bits",
    "stability_r", "peak_rate_hz". Returns those rows with second_field_ratio."""
    keep = units["tested"].eq(True) & units[rank_by].notna()
    if criterion is not None:
        flag = units[criterion] if isinstance(criterion, str) else pd.Series(criterion, index=units.index)
        keep &= flag.astype("boolean").fillna(False).astype(bool)
    if min_value is not None:
        keep &= units[rank_by] >= min_value
    chosen = units[keep]
    chosen = chosen.assign(second_field_ratio=[second_field_ratio(m, o) for m, o in
                                               zip(chosen["rate_map"], chosen["occupancy_s"])])
    if max_second_field is not None:
        chosen = chosen[chosen["second_field_ratio"] <= max_second_field]
    chosen = chosen.sort_values(rank_by, ascending=False)
    if one_per_unit:
        chosen = chosen.drop_duplicates(["experiment", "uid"])   # ranked, so each unit's best condition stays
    return chosen if top is None else chosen.head(top)


def _spots(landmarks, experiments):
    """Landmark locations of `experiments`, those closer than SPOT_CM merged: [(x, y, label)]; label = the position
    number(s) with a single experiment (the same position numbers sit at different spots in different
    experiments), else empty."""
    lm = landmarks[landmarks["experiment"].isin(experiments)] if landmarks is not None else pd.DataFrame()
    spots = []
    for r in lm.itertuples():
        near = [s for s in spots if np.hypot(s["x"] - r.x, s["y"] - r.y) < SPOT_CM]
        if near:
            near[0]["positions"].add(r.position)
        else:
            spots.append({"x": r.x, "y": r.y, "positions": {r.position}})
    single = len(set(experiments)) == 1
    return [(s["x"], s["y"], "/".join(sorted(s["positions"])) if single else "") for s in spots]


def _show_map(ax, m, row, extent, cmap, **kwargs):
    """A map over the arena square, clipped to the arena wall; NaN bins (never visited) in UNVISITED grey."""
    im = ax.imshow(m, origin="lower", extent=extent, cmap=cmap.with_extremes(bad=UNVISITED),
                   interpolation="nearest", **kwargs)
    im.set_clip_path(plt.Circle(row["arena_centre"], row["arena_radius"], transform=ax.transData))
    return im


def _arena(ax, row, spots, fg):
    """Arena wall and landmark spots on a room-frame axis; returns the map extent."""
    (cx, cy), rad = row["arena_centre"], row["arena_radius"]
    n_y, n_x = row["rate_map"].shape
    ax.add_patch(plt.Circle((cx, cy), rad, fill=False, color=fg, lw=1, zorder=3))
    for x, y, label in spots:
        ax.plot(x, y, marker="x", color=fg, ms=7, mew=1.5, zorder=4)
        if label:
            ax.annotate(label, (x, y), xytext=(5, 5), textcoords="offset points", color=fg, fontsize=7)
    ax.set_xlim(cx - rad - 3, cx + rad + 3)
    ax.set_ylim(cy - rad - 3, cy + rad + 3)
    ax.set_aspect("equal")
    ax.set_axis_off()
    return (cx - rad, cx - rad + n_x * ov.PLACE_BIN_CM, cy - rad, cy - rad + n_y * ov.PLACE_BIN_CM)


def _selection_title(chosen, criterion, rank_by, top):
    what = "every tested unit" if criterion is None else criterion if isinstance(criterion, str) else "selection"
    return f"{len(chosen)} units ({what}), {'all' if top is None else f'top {top}'} by {rank_by}"


def _draw_fields(ax, chosen, spots, level, fg):
    """The arena with each unit's main field (bins >= level x its peak connected to the peak) of `chosen` as a
    translucent outline and its peak as a dot; returns (maps / peak, field masks, map extent)."""
    first = chosen.iloc[0]
    maps = np.stack([np.asarray(m, dtype=float) / p for m, p in zip(chosen["rate_map"], chosen["peak_rate_hz"])])
    extent = _arena(ax, first, spots, fg)
    n_y, n_x = maps.shape[1:]
    xc = extent[0] + (np.arange(n_x) + 0.5) * ov.PLACE_BIN_CM
    yc = extent[2] + (np.arange(n_y) + 0.5) * ov.PLACE_BIN_CM
    fields = [_main_field(m, o, level)[0] for m, o in zip(maps, chosen["occupancy_s"])]
    for m, f in zip(maps, fields):
        holes = ndimage.binary_fill_holes(f) & ~np.isfinite(m)   # never-visited bins inside the field: drawn as field
        m, f = np.where(holes, 1.0, m), f | holes
        # the main field and one bin around it (all below level, else they'd be in it), so the outline is smooth;
        # capped at 1 (= the peak) as poorly sampled bins next to the field can be higher
        shown = np.minimum(np.where(ndimage.binary_dilation(f), np.nan_to_num(m), 0.0), 1.0)
        for cs in (ax.contourf(xc, yc, shown, levels=[level, 1.01], colors=[FIELD_COLOUR], alpha=0.25),
                   ax.contour(xc, yc, shown, levels=[level], colors=[FIELD_COLOUR], linewidths=1)):
            cs.set_clip_path(plt.Circle(first["arena_centre"], first["arena_radius"], transform=ax.transData))
    ax.plot(chosen["peak_x"], chosen["peak_y"], "o", ms=3, color=fg, ls="", zorder=4)
    return maps, fields, extent


def plot_place_overlay(units, landmarks=None, criterion="place_cell", rank_by="info_bits", top=30, min_value=None,
                       level=FIELD_LEVEL, cmap=ov.POPULATION_CMAP, fg=FG, max_second_field=None):
    """The fields of the best place cells (select_place_cells, same arguments) in the arena, to show how they cover
    it. Left: each unit's main field (the bins >= level x its peak rate connected to the peak) as a translucent
    outline, so overlaps look darker; dot = peak. Right: the fraction of these units with their main field in each
    bin (grey where none of their maps was sampled). x = landmark locations (shelter / object positions; labelled
    with the position number when one experiment is shown). Units of different experiments are pooled (same arena).
    fg = colour of the arena, labels and titles (FG = white for a black background, "black" for a white one)."""
    chosen = select_place_cells(units, criterion, rank_by, top, min_value, max_second_field)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.2))
    fig.suptitle(f"Place fields in the arena: {_selection_title(chosen, criterion, rank_by, top)}; field = "
                 f">= {level:.0%} of the unit's peak", fontsize=9, color=fg)
    if not len(chosen):
        for ax in axes:
            ax.text(0.5, 0.5, "no units", ha="center", va="center", color=fg, transform=ax.transAxes)
            ax.set_axis_off()
        return fig
    spots = _spots(landmarks, chosen["experiment"].unique())
    first = chosen.iloc[0]
    maps, fields, extent = _draw_fields(axes[0], chosen, spots, level, fg)
    axes[0].set_title("main fields (outline) and peaks (dot)", fontsize=9, color=fg)
    ax = axes[1]
    _arena(ax, first, spots, fg)
    cover = np.where(np.isfinite(maps).any(axis=0), np.mean(fields, axis=0), np.nan)
    im = _show_map(ax, cover, first, extent, cmap, vmin=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.04)
    cb.set_label("fraction of these units with a field here", fontsize=8, color=fg)
    cb.ax.tick_params(colors=fg, labelsize=7)
    cb.outline.set_edgecolor(fg)
    ax.set_title("coverage", fontsize=9, color=fg)
    fig.tight_layout()
    return fig


def plot_place_examples(units, landmarks=None, criterion="place_cell", rank_by="info_bits", top=12, min_value=None,
                        n_cols=6, cmap=ov.POPULATION_CMAP, fg=FG, max_second_field=None, one_per_unit=False):
    """Rate maps of the best place cells (select_place_cells, same arguments; max_second_field = only cells with
    one prevalent field, one_per_unit = each unit once, in its best condition), ranked (#rank in the title), one
    panel each on its own scale (0 to its peak, in the title; grey = never visited), with the arena wall and the
    landmark locations (x; with place_cells_by_condition rows, only where the panel's condition had its landmark)."""
    chosen = select_place_cells(units, criterion, rank_by, top, min_value, max_second_field, one_per_unit)
    n = max(len(chosen), 1)
    n_cols = min(n_cols, n)
    n_rows = int(np.ceil(n / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.3 * n_cols, 2.6 * n_rows + 0.4), squeeze=False)
    for ax in axes.flat:
        ax.set_axis_off()
    if not len(chosen):
        axes[0, 0].text(0.5, 0.5, "no units", ha="center", va="center", color=fg, transform=axes[0, 0].transAxes)
        return fig
    experiments = chosen["experiment"].unique()
    for rank, (ax, (_, r)) in enumerate(zip(axes.flat, chosen.iterrows()), start=1):
        condition = r.get("condition")
        here = landmarks
        if isinstance(condition, str) and landmarks is not None:   # only the landmark present in this condition
            here = None if condition == ov.EMPTY else \
                landmarks[landmarks["landmark"].eq(condition) | landmarks["identity"].eq(condition)]
        extent = _arena(ax, r, _spots(here, [r["experiment"]]), fg)
        _show_map(ax, r["rate_map"], r, extent, cmap, vmin=0, vmax=r["peak_rate_hz"])
        exp = r["experiment"].removeprefix("ProjectAeonOVC-") if len(experiments) > 1 else ""
        where = f" {condition}" if isinstance(condition, str) else ""
        ax.set_title(f"#{rank} {exp}{where} uid {r['uid']}\n{r['info_bits']:.2f} bits/spike · r "
                     f"{r['stability_r']:.2f} · {r['peak_rate_hz']:.1f} Hz", fontsize=7, color=fg)
    single = "" if max_second_field is None else f", second field <= {max_second_field:g} of the main"
    fig.suptitle(f"Best place cells: {_selection_title(chosen, criterion, rank_by, top)}{single} (colour 0 to each "
                 f"unit's peak; x = landmark locations, labelled by position)", fontsize=9, color=fg)
    fig.tight_layout()
    return fig


def plot_place_overlaid(units, criterion="place_cell", rank_by="info_bits", top=12, min_value=None,
                        max_second_field=None, one_per_unit=False, floor=0.3, fill_cm=10.0, cmap=ov.POPULATION_CMAP,
                        ranks=False, fg=FG):
    """The rate maps of the cells plot_place_examples shows (select_place_cells, same arguments) overlaid in one
    arena, in the same style: each map scaled to its own peak, its never-visited bins filled from the visited bins
    around them (ov._filled, sd fill_cm; None = not filled, so a field has holes where the animal never was, e.g. under
    an object), then (map - floor) / (1 - floor) so a unit's firing below `floor` x its peak shows white, and each
    bin takes the highest of these over the units (0 to 1 on `cmap`; grey = no data from any of them). Every field
    keeps its own shape and full colour. No landmarks; ranks=True writes each unit's rank (#rank of
    plot_place_examples) at its peak. Units of different experiments / conditions are pooled (same arena). fg =
    colour of the arena wall, the ranks and the title."""
    chosen = select_place_cells(units, criterion, rank_by, top, min_value, max_second_field, one_per_unit)
    fig, ax = plt.subplots(figsize=(6.0, 6.2))
    single = "" if max_second_field is None else f", second field <= {max_second_field:g} of the main"
    fig.suptitle(f"Place fields: {_selection_title(chosen, criterion, rank_by, top)}{single}\n(each map 0 to its "
                 f"peak, white below {floor:.0%} of it; overlapping fields: the highest)", fontsize=9, color=fg)
    if not len(chosen):
        ax.text(0.5, 0.5, "no units", ha="center", va="center", color=fg, transform=ax.transAxes)
        ax.set_axis_off()
        return fig
    first = chosen.iloc[0]
    extent = _arena(ax, first, [], fg)
    maps = [np.asarray(m, dtype=float) / p for m, p in zip(chosen["rate_map"], chosen["peak_rate_hz"])]
    scaled = np.stack([np.clip(((m if fill_cm is None else ov._filled(m, fill_cm)) - floor) / (1 - floor), 0, 1)
                       for m in maps])
    visited = np.isfinite(scaled).any(axis=0)
    _show_map(ax, np.where(visited, np.nanmax(np.where(np.isfinite(scaled), scaled, -1), axis=0), np.nan), first,
              extent, cmap, vmin=0, vmax=1)
    if ranks:
        for rank, (_, r) in enumerate(chosen.iterrows(), start=1):
            ax.annotate(str(rank), (r["peak_x"], r["peak_y"]), ha="center", va="center", fontsize=8, color=fg,
                        fontweight="bold", zorder=5)
    fig.tight_layout()
    return fig


def plot_place_conditions(units, landmarks=None, criterion="place_cell", rank_by="info_bits", top=10,
                          min_value=None, level=FIELD_LEVEL, n_cols=4, fg=FG, max_second_field=None):
    """The main fields of the best place cells of each condition (units = place_cells_by_condition(...)[0]; picked
    within each condition by select_place_cells, same arguments), one arena per condition: translucent outline per
    unit (overlaps look darker), dot = peak, x = where that condition's landmark stood (one per experiment shown;
    none in the empty arena). Units of different experiments are pooled (same arena); a unit can appear in several
    conditions. fg = colour of the arena, labels and titles."""
    names = list(dict.fromkeys(units["condition"]))   # in the order place_cells_by_condition ran them
    n_cols = min(n_cols, len(names))
    n_rows = int(np.ceil(len(names) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.3 * n_cols, 3.6 * n_rows + 0.5), squeeze=False)
    for ax in axes.flat:
        ax.set_axis_off()
    for ax, name in zip(axes.flat, names):
        mine = units[units["condition"] == name]
        flag = criterion if criterion is None or isinstance(criterion, str) else criterion.loc[mine.index]
        chosen = select_place_cells(mine, flag, rank_by, top, min_value, max_second_field)
        ax.set_title(f"{name}: {len(chosen)} of {int(mine['tested'].eq(True).sum())} tested", fontsize=9, color=fg)
        if not len(chosen):
            ax.text(0.5, 0.5, "no units", ha="center", va="center", color=fg, transform=ax.transAxes)
            continue
        here = None if landmarks is None or name == ov.EMPTY else \
            landmarks[landmarks["landmark"].eq(name) | landmarks["identity"].eq(name)]
        _draw_fields(ax, chosen, _spots(here, chosen["experiment"].unique()), level, fg)
    what = "every tested unit" if criterion is None else criterion if isinstance(criterion, str) else "selection"
    fig.suptitle(f"Place fields per condition: {what}, {'all' if top is None else f'top {top}'} by {rank_by} per "
                 f"condition; field = >= {level:.0%} of the unit's peak; x = the condition's landmark",
                 fontsize=9, color=fg)
    fig.tight_layout()
    return fig

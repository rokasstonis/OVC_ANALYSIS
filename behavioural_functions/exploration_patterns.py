"""Exploration patterns over one presence period of a shelter/object: the raw centroid position and a knot-scribbling
(path curvature) heatmap. Used by notebooks/exploration_patterns.ipynb.

    from behavioural_functions import exploration_patterns as expt
    expt.landmark_periods("ProjectAeonOVC-2026-09-14_001")                     # what lm_pos / instance can be
    expt.plot_centroid(experiment="ProjectAeonOVC-2026-09-14_001", lm_pos="Shelter 1", instance=0)
    expt.plot_knot_scribbling(experiment="ProjectAeonOVC-2026-09-14_001", lm_pos="Shelter 1", instance=0)
    period, pos = expt.centroid_positions("ProjectAeonOVC-2026-09-14_001", "Shelter 1", 0)

Knot-scribbling: at each centroid point B, A and C are the nearest points before and after B at least H_CM (20 cm)
from it; theta = signed direction change from AB to BC (0 = straight, > 0 left, < 0 right) and curvature =
theta / (2 H_CM) in deg/cm, a monotone transform of the turning per fixed h rather than mathematical curvature.
The map: BIN_CM (5 cm) square bins, each visited bin = the QUANTILE (95th) of |curvature| at its points, unvisited
bins 0, smoothed with a Gaussian of SMOOTH_SIGMA_BINS bins.

lm_pos    landmark as "<identity> <position category>": "Shelter 1", "Object 2", "Shelter sleep", "Shelter trace", ...,
          or "none": no shelter/object present
instance  which presence period of that landmark, 0 = the first time it was there (registrations continuing at the
          same place are one period, as presence_periods); for "none", 0 = before the first landmark, then the
          removal gaps when nothing is present
Centroid = Kinematics centroid_position (cm, arena frame), unsmoothed; the arena wall is the ObjectRegistration circle.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scipy.ndimage import gaussian_filter

from behavioural_functions.escape_stats import FG
from utils.dj_queries import connect, experiment_end, kinematics_between, presence_periods

TARGET_COLOUR = "#F0E442"   # the selected landmark
OTHER_COLOUR = "#56B4E9"    # other landmarks present during the period
H_CM = 20.0                 # knot-scribbling: A and C are the nearest points at least this far from B
MAX_SEARCH_S = 30.0         # look for A / C at most this long before / after B (curvature NaN otherwise, e.g. resting)
BIN_CM = 5.0                # square bins of the curvature map
QUANTILE = 0.95             # value per bin = this quantile of the curvature at the points in it
SMOOTH_SIGMA_BINS = 1.0     # Gaussian smoothing of the map, in bins

_DB = None


def _db(db=None):
    """The given connection, or one opened on first use and reused."""
    global _DB
    if db is not None:
        return db
    if _DB is None:
        _DB = connect()
    return _DB


def _objects(db, experiment):
    q = (db.behav.ObjectRegistration.Object & {"experiment_name": experiment}).proj(
        "identity", "position_category", "object_onset", "object_offset", "polygon_cm")
    rows = pd.DataFrame(q.to_dicts(order_by="object_onset"))
    rows["object_onset"] = pd.to_datetime(rows["object_onset"])
    rows["object_offset"] = pd.to_datetime(rows["object_offset"])
    rows["landmark"] = rows["identity"] + " " + rows["position_category"].astype(str)
    return rows


def _no_landmark_periods(db, experiment, objects):
    """Periods with no shelter/object present, from the first chunk: instance 0 = before the first landmark."""
    chunk_starts = (db.acquisition.Chunk & {"experiment_name": experiment}).to_arrays("chunk_start")
    t, end = pd.Timestamp(min(chunk_starts)), experiment_end(db, experiment)
    gaps = []
    for o in objects.sort_values("object_onset").itertuples():
        if o.object_onset > t:
            gaps.append({"start": t, "end": o.object_onset})
        t = max(t, end if pd.isna(o.object_offset) else o.object_offset)
    if t < end:
        gaps.append({"start": t, "end": end})
    out = pd.DataFrame(gaps, columns=["start", "end"])
    out.insert(0, "landmark", "none")
    out.insert(1, "instance", np.arange(len(out)))
    out["object_ids"] = [[] for _ in range(len(out))]
    out["duration_h"] = (out["end"] - out["start"]).dt.total_seconds() / 3600
    return out


def landmark_periods(experiment, db=None):
    """Every presence period of the experiment: landmark, instance (0 = first), start, end, duration_h, object_ids.
    landmark "none" = no shelter/object present; its instance 0 is the time before the first landmark."""
    db = _db(db)
    objects = _objects(db, experiment)
    out = [_no_landmark_periods(db, experiment, objects)]
    for (identity, position), _ in objects.groupby(["identity", "position_category"], sort=False):
        p = presence_periods(db, experiment, identity, position)
        p.insert(0, "landmark", f"{identity} {position}")
        p.insert(1, "instance", p.pop("occurrence") - 1)
        out.append(p)
    return pd.concat(out).sort_values("start").reset_index(drop=True)


def _period(db, experiment, lm_pos, instance):
    periods = landmark_periods(experiment, db)
    mine = periods[periods["landmark"].str.lower() == lm_pos.strip().lower()].reset_index(drop=True)
    if mine.empty:
        raise ValueError(f"No landmark {lm_pos!r} in {experiment}; there are {sorted(periods['landmark'].unique())}")
    if not 0 <= instance < len(mine):
        raise ValueError(f"{lm_pos} has instances 0..{len(mine) - 1} in {experiment}, not {instance}")
    period = mine.iloc[instance].copy()
    if pd.isna(period["end"]):
        period["end"] = experiment_end(db, experiment)
    return period


def centroid_positions(experiment, lm_pos, instance=0, minutes=None, db=None):
    """(period, positions) for one presence period. period: landmark, instance, start, end, object_ids, ...;
    positions: DataFrame time, t_min (minutes from the period start), x, y (cm; NaN where untracked).
    minutes=(from, to) keeps only that part of the period, in minutes from its start."""
    db = _db(db)
    period = _period(db, experiment, lm_pos, instance)
    start, end = pd.Timestamp(period["start"]), pd.Timestamp(period["end"])
    if minutes is not None:
        start, end = start + pd.Timedelta(minutes=minutes[0]), min(end, start + pd.Timedelta(minutes=minutes[1]))
    kin = kinematics_between(db, experiment, start, end)
    if kin is None:
        return period, pd.DataFrame(columns=["time", "t_min", "x", "y"])
    xy = kin["centroid_position"].transpose("time", "space").values
    time = pd.to_datetime(kin["time"].values)
    pos = pd.DataFrame({"time": time, "t_min": (time - pd.Timestamp(period["start"])).total_seconds() / 60,
                        "x": xy[:, 0], "y": xy[:, 1]})
    return period, pos


def _draw_polygon(ax, poly, colour, label, lw):
    poly = np.asarray(poly, dtype=float)
    closed = np.vstack([poly, poly[:1]])
    ax.plot(closed[:, 0], closed[:, 1], color=colour, lw=lw, zorder=3)
    ax.text(*poly.mean(axis=0), label, color=colour, fontsize=8, ha="center", va="center", zorder=4)


def _arena(db, experiment):
    """(centre (2,), radius) of the arena wall in cm, from ObjectRegistration."""
    cx, cy, r = (db.behav.ObjectRegistration & {"experiment_name": experiment}).fetch1(
        "arena_centre_x_cm", "arena_centre_y_cm", "arena_radius_cm")
    return np.array([cx, cy], dtype=float), float(r)


def _draw_context(ax, db, experiment, period, pos, instance, minutes):
    """Arena wall, landmarks (selected yellow, others present during the period blue), title, limits and labels."""
    (cx, cy), r = _arena(db, experiment)
    ax.add_patch(plt.Circle((cx, cy), r, fill=False, color=FG, lw=1, zorder=2))

    objects = _objects(db, experiment)
    start, end = pd.Timestamp(period["start"]), pd.Timestamp(period["end"])
    overlap = (objects["object_onset"] < end) & (objects["object_offset"].isna() | (objects["object_offset"] > start))
    target_ids = set(int(i) for i in period["object_ids"])
    for o in objects[overlap & ~objects["object_id"].isin(target_ids)].drop_duplicates("landmark", keep="last").itertuples():
        _draw_polygon(ax, o.polygon_cm, OTHER_COLOUR, o.landmark, lw=1.5)
    if target_ids:  # lm_pos "none" has no target
        target = objects[objects["object_id"].isin(target_ids)].iloc[-1]  # the last registration's polygon
        _draw_polygon(ax, target["polygon_cm"], TARGET_COLOUR, target["landmark"], lw=2.5)

    tracked = pos["x"].notna().mean() if len(pos) else 0.0
    window = "" if minutes is None else f", minutes {minutes[0]}-{minutes[1]}"
    ax.set_title(f"{experiment}\n{period['landmark']} #{instance}: {start:%m-%d %H:%M} - {end:%m-%d %H:%M}"
                 f" ({(end - start).total_seconds() / 3600:.1f} h{window}, {tracked:.0%} tracked)", fontsize=9)
    ax.set_xlim(cx - r - 5, cx + r + 5)
    ax.set_ylim(cy - r - 5, cy + r + 5)
    ax.set_aspect("equal")
    ax.set_xlabel("x (cm)")
    ax.set_ylabel("y (cm)")


def plot_centroid(experiment, lm_pos, instance=0, minutes=None, colour_by_time=False, db=None, ax=None):
    """Raw centroid path during one presence period of `lm_pos` (e.g. "Shelter 1"), `instance` 0 = its first.
    The selected landmark is outlined in yellow, other landmarks present at any time during it in blue, the arena
    wall in white. minutes=(from, to) plots only that part of the period; colour_by_time colours points by minute.
    Returns the axes."""
    db = _db(db)
    period, pos = centroid_positions(experiment, lm_pos, instance, minutes, db)
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 7))
    if colour_by_time:
        sc = ax.scatter(pos["x"], pos["y"], c=pos["t_min"], s=0.5, cmap="viridis", zorder=1, rasterized=True)
        plt.colorbar(sc, ax=ax, shrink=0.7, label="minutes from period start")
    else:
        ax.plot(pos["x"], pos["y"], color=FG, lw=0.3, alpha=0.5, zorder=1, rasterized=True)
    _draw_context(ax, db, experiment, period, pos, instance, minutes)
    return ax


# ---------------------------------------------------------------------------------------------------------------
# knot-scribbling: path curvature per location

def _first_beyond(xy, t, h, max_search_s, step):
    """Index of the nearest point before (step -1) / after (step +1) each point that is >= h cm from it, searching
    at most max_search_s away in time; -1 where there is none."""
    n = len(xy)
    found = np.full(n, -1)
    todo = np.arange(n)
    lag = 0
    while len(todo):
        lag += step
        j = todo + lag
        keep = (j >= 0) & (j < n)
        todo, j = todo[keep], j[keep]
        keep = np.abs(t[j] - t[todo]) <= max_search_s  # times are sorted: once too far, every larger lag is too
        todo, j = todo[keep], j[keep]
        far = np.hypot(*(xy[j] - xy[todo]).T) >= h
        found[todo[far]] = j[far]
        todo = todo[~far]
    return found


def curvature(x, y, t_s, h=H_CM, max_search_s=MAX_SEARCH_S):
    """Direction change per distance (deg/cm) at each point B: A / C = the nearest points before / after B that are
    at least h cm from B, theta = signed angle from AB to BC (0 = straight on, > 0 = curving left, < 0 = right, in
    the arena frame with y up), curvature = theta / (2h). NaN where B is untracked, or no A or C is found within
    max_search_s of B (e.g. resting). Untracked frames are skipped when looking for A and C. Dvorkin et al., 2010"""
    x, y, t_s = (np.asarray(v, dtype=float) for v in (x, y, t_s))
    out = np.full(len(x), np.nan)
    ok = np.flatnonzero(np.isfinite(x) & np.isfinite(y))
    xy, t = np.column_stack([x[ok], y[ok]]), t_s[ok]
    a = _first_beyond(xy, t, h, max_search_s, step=-1)
    c = _first_beyond(xy, t, h, max_search_s, step=+1)
    b = np.flatnonzero((a >= 0) & (c >= 0))
    ab, bc = xy[b] - xy[a[b]], xy[c[b]] - xy[b]
    theta = np.degrees(np.arctan2(ab[:, 0] * bc[:, 1] - ab[:, 1] * bc[:, 0], (ab * bc).sum(axis=1)))
    out[ok[b]] = theta / (2 * h)
    return out


def curvature_map(x, y, values, arena, bin_cm=BIN_CM, quantile=QUANTILE, sigma_bins=SMOOTH_SIGMA_BINS):
    """Square bins of bin_cm over the arena; each visited bin gets the `quantile` of `values` at the points in it,
    bins never visited (or with no value) 0; then a Gaussian of sigma_bins bins. Bins with their centre outside the
    arena are NaN. Returns (x_edges, y_edges, map[y, x])."""
    (cx, cy), r = arena
    x_edges = np.arange(cx - r, cx + r + bin_cm, bin_cm)
    y_edges = np.arange(cy - r, cy + r + bin_cm, bin_cm)
    x, y, values = (np.asarray(v, dtype=float) for v in (x, y, values))
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(values)
    ix = np.digitize(x[ok], x_edges) - 1
    iy = np.digitize(y[ok], y_edges) - 1
    inside = (ix >= 0) & (ix < len(x_edges) - 1) & (iy >= 0) & (iy < len(y_edges) - 1)
    q = pd.Series(values[ok][inside]).groupby([iy[inside], ix[inside]]).quantile(quantile)
    grid = np.zeros((len(y_edges) - 1, len(x_edges) - 1))
    grid[q.index.get_level_values(0), q.index.get_level_values(1)] = q.values
    grid = gaussian_filter(grid, sigma_bins)
    xc, yc = (x_edges[:-1] + x_edges[1:]) / 2, (y_edges[:-1] + y_edges[1:]) / 2
    grid[np.hypot(*np.meshgrid(xc - cx, yc - cy)) > r] = np.nan
    return x_edges, y_edges, grid


def knot_scribbling(experiment, lm_pos, instance=0, minutes=None, h=H_CM, max_search_s=MAX_SEARCH_S,
                    absolute=True, bin_cm=BIN_CM, quantile=QUANTILE, sigma_bins=SMOOTH_SIGMA_BINS, db=None):
    """(period, positions with a 'curvature' column (signed deg/cm), (x_edges, y_edges, map)) for one presence
    period, as centroid_positions. The map is of |curvature| (absolute=False: signed, left > 0)."""
    db = _db(db)
    period, pos = centroid_positions(experiment, lm_pos, instance, minutes, db)
    t_s = (pos["time"] - pos["time"].iloc[0]).dt.total_seconds() if len(pos) else []
    pos["curvature"] = curvature(pos["x"], pos["y"], t_s, h, max_search_s)
    values = pos["curvature"].abs() if absolute else pos["curvature"]
    grid = curvature_map(pos["x"], pos["y"], values, _arena(db, experiment), bin_cm, quantile, sigma_bins)
    return period, pos, grid


def plot_knot_scribbling(experiment, lm_pos, instance=0, minutes=None, h=H_CM, max_search_s=MAX_SEARCH_S,
                         absolute=True, bin_cm=BIN_CM, quantile=QUANTILE, sigma_bins=SMOOTH_SIGMA_BINS, vmax=None,
                         db=None, ax=None):
    """Knot-scribbling heatmap of one presence period of `lm_pos`, selected as plot_centroid: the smoothed
    `quantile` of |curvature| per bin_cm bin, with the arena and landmarks as plot_centroid. Pass the same vmax to
    compare periods on one colour scale. Returns the axes."""
    db = _db(db)
    period, pos, (x_edges, y_edges, grid) = knot_scribbling(experiment, lm_pos, instance, minutes, h, max_search_s,
                                                           absolute, bin_cm, quantile, sigma_bins, db)
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 7))
    if absolute:
        im = ax.pcolormesh(x_edges, y_edges, grid, cmap="jet", vmin=0, vmax=vmax, zorder=0, rasterized=True)
    else:
        lim = vmax if vmax is not None else np.nanmax(np.abs(grid))
        im = ax.pcolormesh(x_edges, y_edges, grid, cmap="RdBu_r", vmin=-lim, vmax=lim, zorder=0, rasterized=True)
    label = f"{quantile:.0%} quantile {'|curvature|' if absolute else 'curvature (left > 0)'} (deg/cm)"
    plt.colorbar(im, ax=ax, shrink=0.7, label=label)
    _draw_context(ax, db, experiment, period, pos, instance, minutes)
    return ax

#bin the smooth animal's position and spikes into bins of distance (bin_size) and angle (10 degrees in Andersson et al., 2021).
#firing rate for each distance and angle bin is calculated as n spikes per bin / time spent in bin
#the maps are circularly smoothed with a 2D Gaussian kernel with s.d. of 1.5 bins (for both distance and angle)

#the OV score is calculated as Pearson correlation between maps across different object position experiment epochs. 
#this is a concervative masure to ensure that the object's position at a specific distance and angle is encoded by the cell.

#I believe this could also be used to calculate the egocentric bearing cells as they are just not distance tuned. 

#to find the significant tuning cut-off values, the entire spike timestamp sequnce is circularly shifted relative to the positional sequence by a random number, wrapping around the session,
#The shift amount is drawn from the unifrom distribution such that p(t_shift) = 1/(b-a), where a is the minimum shift (e.g., 20 seconds in Andersson et al., 2021) and b is the maximum shift (e.g., total recording time - 20 second).
#this is done based on cell-by-cell basis, at least 200 shuffles.
#set the significance threshold for the tuning value and save whether the cell meets that (they used 99th percentile in Andersson et al., 2021)


"""
ov_score.py
===========
 
Object-vector (OV) cell / egocentric-bearing tuning analysis. Reuses the
smoothed position data, spike-position matching, and circular-shift shuffle
functions from `spatial_score.py`.

Pipeline implemented here:
 

1. Having the landmark position, the animal's smoothed position and head direction are converted into distance and bearing to the landmark.
2. The animal's distance and bearing to the landmark are then binned into a 2D grid of (distance, angle) bins. 
3. The resulting map is circularly smoothed and the OV score is computed as the Pearson correlation between maps obtained across different object-position epochs. 
4. The significance is assessed via circular-shift shuffling of the spike train relative to the positional trace (Andersson et al., 2021).

Egocentric bearing cells
-------------------------
Object-vector cells are tuned to a fixed (distance, allocentric-direction)
vector to the object. Egocentric bearing cells are tuned to direction only,
expressed relative to the animal's own heading rather than to the room.
Both fall out of the exact same pipeline here: pass the animal's heading
(`heading_deg`, in degrees) to `compute_distance_bearing` / `prepare_ov_position`
and the angle axis becomes egocentric bearing instead of allocentric bearing.
An egocentric bearing cell should then show angular tuning with no
consistent distance tuning (i.e. tuning is roughly constant across distance
bins) — that's a property of the resulting map to check, not a different
code path.
 
Conventions
-----------
- Animal's position data is used from `spatial_context.smoothed_x` and `spatial_context.smoothed_y`. 
- The head direction is calculated by triangulating the positional data of left and right ear positions. 
- The head direction is vectorised and smoothed with a Gaussian kernel and converted to degrees in [0, 2*pi).
- `obj_x`, `obj_y` are the object's (fixed, for a given epoch) coordinates,
  in the same units/frame as the smoothed position.
- Angles are in radians, wrapped to [0, 2*pi).
"""

from __future__ import annotations
 
from dataclasses import dataclass
from typing import Optional, Sequence, Hashable, Mapping, Any
 
import numpy as np
from scipy.ndimage import gaussian_filter

from tuning_functions.spatial_score import (match_spikes_to_position, SpatialContext, ShuffleResult,
                                            circular_shift_spike_times)

# --------------------------------------------------------------------------
# 1. Computing distance and bearing to the landmark
# --------------------------------------------------------------------------

def compute_distance_bearing(
    pos_x: np.ndarray,
    pos_y: np.ndarray,
    obj_x: float,
    obj_y: float,
    heading_deg: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Distance and bearing of the animal from an object at each timestep.

    The bearing is the direction of the vector object -> animal, so a map bin (distance, bearing) is the place
    object + distance * (cos, sin)(bearing): the same convention as a Bayesian field's vector (field - object).

    Parameters
    ----------
    pos_x, pos_y : smoothed positional coordinates.
    obj_x, obj_y : object location (scalar; the object is fixed within an epoch).
    heading_deg : optional per-sample animal heading (rads, 0-2*pi). If
        given, the returned angle is the *egocentric* bearing of the object
        (direction animal -> object relative to the animal's own facing direction) rather
        than the allocentric (room-referenced) bearing.

    Returns
    -------
    distance : 1D array, same units as pos_x/pos_y.
    bearing_deg : 1D array in [0, 2*pi): allocentric (object -> animal), or egocentric if heading_deg is given.
    """
    pos_x = np.asarray(pos_x, dtype=float)
    pos_y = np.asarray(pos_y, dtype=float)

    dx = pos_x - obj_x
    dy = pos_y - obj_y
    distance = np.hypot(dx, dy)
    allocentric_bearing = (np.arctan2(dy, dx)) % (2 * np.pi)

    if heading_deg is None:
        return distance, allocentric_bearing

    heading_deg = np.asarray(heading_deg, dtype=float)
    egocentric_bearing = (allocentric_bearing + np.pi - heading_deg) % (2 * np.pi)   # animal -> object vs heading
    return distance, egocentric_bearing

# --------------------------------------------------------------------------
# 2. Polar data (distance x angle) binning
# --------------------------------------------------------------------------
 
@dataclass
class PolarBins:
    distance_edges: np.ndarray
    angle_bin_rad: float
    bin_size: float  # distance bin width
 
    @property
    def n_bins_distance(self) -> int:
        return len(self.distance_edges) - 1
 
    @property
    def n_bins_angle(self) -> int:
        return int(round(2 * np.pi / self.angle_bin_rad))
 
def make_polar_bins(
    distance: np.ndarray,
    bin_size: float,
    angle_bin_rad: float = np.pi / 18,  # 10 degrees
    max_distance: Optional[float] = None,
) -> PolarBins:
    """Build distance x angle bin edges.
 
    Distance bins span [0, max_distance] in steps of `bin_size` (max_distance
    defaults to the observed maximum distance, rounded up to a whole bin).
    Angle bins are `angle_bin_rad`-wide and tile the full circle [0, 2*pi).
    2*pi must be evenly divisible by `angle_bin_rad`.
    """
    n_angle = 2 * np.pi / angle_bin_rad
    if not np.isclose(n_angle, round(n_angle)):   # 2*pi % (pi/18) is not exactly 0 in floating point
        raise ValueError("angle_bin_rad must evenly divide 2*pi")
 
    if max_distance is None:
        max_distance = float(np.nanmax(distance))
 
    n_bins_distance = max(1, int(np.ceil(max_distance / bin_size)))
    distance_edges = np.arange(n_bins_distance + 1) * bin_size
 
    return PolarBins(distance_edges=distance_edges, angle_bin_rad=angle_bin_rad, bin_size=bin_size)
 
 
def assign_polar_bin_indices(
    distance: np.ndarray,
    bearing_deg: np.ndarray,
    bins: PolarBins,
) -> tuple[np.ndarray, np.ndarray]:
    """Sort each sample into a (distance_bin, angle_bin) pair.
 
    Distance samples beyond the last edge are clipped into the outermost
    distance bin. Angle indices wrap naturally (bin 0 and bin n-1 are
    circular neighbours).
    """
    idist = np.digitize(distance, bins.distance_edges) - 1
    idist = np.clip(idist, 0, bins.n_bins_distance - 1)
 
    iangle = np.floor((np.asarray(bearing_deg, dtype=float) % (2 * np.pi)) / bins.angle_bin_rad)
    iangle = (iangle.astype(int)) % bins.n_bins_angle
    return idist, iangle

# --------------------------------------------------------------------------
# OV context: polar binning built on top of an SpatialContext from spatial_score
# --------------------------------------------------------------------------
 
@dataclass
class OVContext:
    """Everything derived from one epoch's object-centred polar coordinates
    (no spikes yet). Keeps a reference to the `SpatialContext` it was built
    from, so that context's `.bins`/`.ix`/`.iy` (Cartesian) and smoothed
    x/y/pos_t are available alongside the polar fields added here — nothing
    Cartesian is recomputed. Computed once via `prepare_ov_position` and
    reused across every neuron and every shuffle for that epoch.
    """
    spatial_context: SpatialContext
    distance: np.ndarray
    bearing_deg: np.ndarray
    bins: PolarBins
    idist: np.ndarray
    iangle: np.ndarray
    occupancy_map: np.ndarray   # seconds per bin, shape (n_bins_distance, n_bins_angle)
    total_time: float
 
    @property
    def pos_t(self) -> np.ndarray:
        return self.spatial_context.pos_t
 
 
def prepare_ov_position(
    spatial_context: SpatialContext,
    obj_x: float,
    obj_y: float,
    bin_size: float,
    angle_bin_rad: float = np.pi / 18,  # 10 degrees
    heading_deg: Optional[np.ndarray] = None,
    max_distance: Optional[float] = None,
) -> OVContext:
    """Build the object-centred polar (distance, angle) context for one
    epoch, on top of an already-built `SpatialContext` for that same epoch.
 
    Nothing Cartesian is recomputed: the returned `OVContext` keeps a
    reference to `spatial_context` (`.spatial_context`), so its
    `.bins`/`.ix`/`.iy`/smoothed x/y/pos_t remain directly accessible
    alongside the polar fields built here.
 
    heading_deg : optional per-sample heading (degrees). If omitted, falls
        back to `spatial_context.heading_deg` — set automatically when the
        context was built with ear coordinates via
        `spatial_score.compute_head_direction_from_ears`/
        `prepare_spatial_context`. Pass `heading_deg=None` on a context that
        *does* have head direction attached to force allocentric OV bearing
        instead of egocentric bearing (there's no separate "force allocentric"
        flag — just don't pass a heading and don't rely on the context's).
    """
    if heading_deg is None:
        heading_deg = spatial_context.heading_deg
 
    distance, bearing_deg = compute_distance_bearing(
        spatial_context.smoothed_x, spatial_context.smoothed_y, obj_x, obj_y, heading_deg=heading_deg
    )
 
    bins = make_polar_bins(distance, bin_size, angle_bin_rad=angle_bin_rad, max_distance=max_distance)
    idist, iangle = assign_polar_bin_indices(distance, bearing_deg, bins)
 
    dt = np.diff(spatial_context.pos_t)
    dt = np.append(dt, dt[-1] if len(dt) else 0.0)
    occupancy_map = np.zeros((bins.n_bins_distance, bins.n_bins_angle), dtype=float)
    np.add.at(occupancy_map, (idist, iangle), dt)
 
    return OVContext(
        spatial_context=spatial_context,
        distance=distance,
        bearing_deg=bearing_deg,
        bins=bins,
        idist=idist,
        iangle=iangle,
        occupancy_map=occupancy_map,
        total_time=float(occupancy_map.sum()),
    )
 
# --------------------------------------------------------------------------
# 3. Rate map per neuron per epoch (circularly smoothed in angle)
# --------------------------------------------------------------------------

def compute_ov_rate_map(
    spike_times: np.ndarray,
    ov_context: OVContext,
    smooth_sd_bins: float = 1.5,
    min_occupancy_s: float = 0.0,
) -> dict:
    """Distance x angle rate map for one neuron in one epoch.
 
    Matches spikes to position (reusing `spatial_score.match_spikes_to_position`),
    occupancy-normalises, then smooths with a 2D Gaussian (s.d. = `smooth_sd_bins`
    bins) that wraps around the angle axis ("nearest" at the distance edges,
    "wrap" around the angle edges) since the map is circular in angle.
    """
    bins = ov_context.bins
    spike_pos_idx = match_spikes_to_position(spike_times, ov_context.pos_t)
    spike_idist = ov_context.idist[spike_pos_idx]
    spike_iangle = ov_context.iangle[spike_pos_idx]
 
    spike_count_map = np.zeros((bins.n_bins_distance, bins.n_bins_angle), dtype=float)
    np.add.at(spike_count_map, (spike_idist, spike_iangle), 1)
 
    with np.errstate(divide="ignore", invalid="ignore"):
        raw_rate_map = np.where(
            ov_context.occupancy_map > min_occupancy_s,
            spike_count_map / ov_context.occupancy_map,
            0.0,
        )
 
    rate_map = gaussian_filter(raw_rate_map, sigma=smooth_sd_bins, mode=("nearest", "wrap"))
 
    n_spikes = spike_count_map.sum()
    mean_rate = n_spikes / ov_context.total_time if ov_context.total_time > 0 else np.nan
 
    return {
        "rate_map": rate_map,
        "raw_rate_map": raw_rate_map,
        "spike_count_map": spike_count_map,
        "mean_rate": mean_rate,
    }

# --------------------------------------------------------------------------
# 3. cont. OV score: cross-epoch map correlation
# --------------------------------------------------------------------------
def ov_score_from_maps(
    rate_maps: Sequence[np.ndarray],
    occupancy_maps: Sequence[np.ndarray],
    min_occupancy_s: float = 0.0,
) -> float:
    """OV score = Pearson correlation between (distance, angle) rate maps
    from different object-position epochs.
 
    Only bins with occupancy above `min_occupancy_s` in *both* maps of a
    given pair contribute to that pair's correlation, so poorly-sampled
    bins don't distort the comparison. With more than two epochs, the score
    is the mean of all pairwise correlations. Pairs with fewer than two
    shared, variable bins are skipped (undefined correlation).
    """
    n = len(rate_maps)
    if n < 2:
        raise ValueError("Need at least two epochs to compute an OV score")
 
    correlations = []
    for i in range(n):
        for j in range(i + 1, n):
            valid = (occupancy_maps[i] > min_occupancy_s) & (occupancy_maps[j] > min_occupancy_s)
            if valid.sum() < 2:
                continue
            a = rate_maps[i][valid]
            b = rate_maps[j][valid]
            if np.std(a) == 0 or np.std(b) == 0:
                correlations.append(0.0)
            else:
                correlations.append(float(np.corrcoef(a, b)[0, 1]))
 
    return float(np.mean(correlations)) if correlations else np.nan
 
def compute_ov_maps_and_score(
    spike_times_per_epoch: Sequence[np.ndarray],
    ov_contexts_per_epoch: Sequence[OVContext],
    smooth_sd_bins: float = 1.5,
    min_occupancy_s: float = 0.0,
) -> dict:
    """Rate maps for one neuron across its object-position epochs, plus the
    resulting OV score."""
    rate_maps = []
    occupancy_maps = []
    for spikes, ov_context in zip(spike_times_per_epoch, ov_contexts_per_epoch):
        result = compute_ov_rate_map(
            spikes, ov_context, smooth_sd_bins=smooth_sd_bins, min_occupancy_s=min_occupancy_s
        )
        rate_maps.append(result["rate_map"])
        occupancy_maps.append(ov_context.occupancy_map)
 
    score = ov_score_from_maps(rate_maps, occupancy_maps, min_occupancy_s=min_occupancy_s)
    return {"rate_maps": rate_maps, "ov_score": score}

# --------------------------------------------------------------------------
# 4. Circular-shift shuffle significance test (Andersson et al., 2021)
# --------------------------------------------------------------------------

def ov_score_shuffle_test(
    spike_times_per_epoch: Sequence[np.ndarray],
    ov_contexts_per_epoch: Sequence[OVContext],
    n_shuffles: int = 200,
    min_shift_s: float = 20.0,
    max_shift_s: Optional[float] = None,
    percentile: float = 99.0,
    smooth_sd_bins: float = 1.5,
    min_occupancy_s: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> ShuffleResult:
    """Assess significance of the OV score via circular-shift shuffling.
 
    Each epoch's spike train is independently circularly shifted relative to
    its own positional trace (reusing `spatial_score.circular_shift_spike_times`)
    by an amount drawn from Uniform(min_shift_s, epoch_duration - min_shift_s),
    wrapping within that epoch. The OV score is recomputed from the shuffled
    maps and this is repeated `n_shuffles` (>= 200) times. Significance =
    observed OV score exceeds the `percentile`-th percentile of the shuffle
    distribution.
    """
    if n_shuffles < 200:
        raise ValueError("Andersson et al. (2021) requires at least 200 shuffles")
 
    rng = rng or np.random.default_rng()
 
    durations = [ctx.pos_t[-1] - ctx.pos_t[0] for ctx in ov_contexts_per_epoch]
    if max_shift_s is None:
        max_shifts = [d - min_shift_s for d in durations]
    else:
        max_shifts = [max_shift_s] * len(ov_contexts_per_epoch)
    for d, ms in zip(durations, max_shifts):
        if ms <= min_shift_s:
            raise ValueError(
                "max_shift_s must exceed min_shift_s; an epoch may be too short "
                "for the requested min_shift_s"
            )
 
    observed = compute_ov_maps_and_score(
        spike_times_per_epoch, ov_contexts_per_epoch, smooth_sd_bins, min_occupancy_s
    )["ov_score"]
 
    shuffled_values = np.empty(n_shuffles, dtype=float)
    for i in range(n_shuffles):
        shifted_spikes_per_epoch = []
        for spikes, ov_context, max_shift in zip(spike_times_per_epoch, ov_contexts_per_epoch, max_shifts):
            # t_shift ~ Uniform(a, b): p(t_shift) = 1 / (b - a), drawn independently per epoch
            shift = rng.uniform(low=min_shift_s, high=max_shift)
            shifted_spikes_per_epoch.append(circular_shift_spike_times(spikes, ov_context.pos_t, shift))
 
        rate_maps, occupancy_maps = [], []
        for spikes, ov_context in zip(shifted_spikes_per_epoch, ov_contexts_per_epoch):
            result = compute_ov_rate_map(
                spikes, ov_context, smooth_sd_bins=smooth_sd_bins, min_occupancy_s=min_occupancy_s
            )
            rate_maps.append(result["rate_map"])
            occupancy_maps.append(ov_context.occupancy_map)
 
        shuffled_values[i] = ov_score_from_maps(rate_maps, occupancy_maps, min_occupancy_s=min_occupancy_s)
 
    threshold = float(np.nanpercentile(shuffled_values, percentile))
    is_significant = bool(observed > threshold)
 
    return ShuffleResult(
        observed=observed,
        shuffled=shuffled_values,
        threshold=threshold,
        percentile=percentile,
        is_significant=is_significant,
        n_shuffles=n_shuffles,
    )

# --------------------------------------------------------------------------
# Top-level convenience wrapper
# --------------------------------------------------------------------------
 
@dataclass
class OVScoreResult:
    rate_maps: list[np.ndarray]  # one per epoch
    ov_score: float
    shuffle: ShuffleResult
 
 
def compute_ov_spatial_score(
    spike_times_per_epoch: Sequence[np.ndarray],
    ov_contexts_per_epoch: Sequence[OVContext],
    n_shuffles: int = 200,
    min_shift_s: float = 20.0,
    percentile: float = 99.0,
    smooth_sd_bins: float = 1.5,
    min_occupancy_s: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> OVScoreResult:
    """Rate maps + OV score + shuffle significance for one neuron, given a
    set of epochs already processed with `prepare_ov_position`."""
    maps_and_score = compute_ov_maps_and_score(
        spike_times_per_epoch, ov_contexts_per_epoch, smooth_sd_bins, min_occupancy_s
    )
    shuffle_result = ov_score_shuffle_test(
        spike_times_per_epoch,
        ov_contexts_per_epoch,
        n_shuffles=n_shuffles,
        min_shift_s=min_shift_s,
        percentile=percentile,
        smooth_sd_bins=smooth_sd_bins,
        min_occupancy_s=min_occupancy_s,
        rng=rng,
    )
    return OVScoreResult(
        rate_maps=maps_and_score["rate_maps"],
        ov_score=maps_and_score["ov_score"],
        shuffle=shuffle_result,
    )
 
 
def compute_ov_score_for_multiple_cells(
    spike_times_by_neuron: Sequence[Sequence[np.ndarray]],
    spatial_contexts_per_epoch: Sequence[SpatialContext],
    obj_xy_per_epoch: Sequence[tuple[float, float]],
    bin_size: float,
    angle_bin_deg: float = 10.0,
    heading_deg_per_epoch: Optional[Sequence[Optional[np.ndarray]]] = None,
    neuron_ids: Optional[Sequence[Hashable]] = None,
    n_shuffles: int = 200,
    min_shift_s: float = 20.0,
    percentile: float = 99.0,
    smooth_sd_bins: float = 1.5,
    max_distance: Optional[float] = None,
    min_occupancy_s: float = 0.0,
    seed: Optional[int] = None,
) -> tuple[dict[Hashable, OVScoreResult], list[OVContext]]:
    """Run the OV-score pipeline across a population of neurons recorded
    across a set of object-position epochs within the same session.
 
    Parameters
    ----------
    spike_times_by_neuron : sequence of length n_neurons; each element is a
        sequence of length n_epochs of that neuron's spike-time arrays
        (one array per epoch, in the same order as `spatial_contexts_per_epoch`).
    spatial_contexts_per_epoch : sequence of length n_epochs of
        `spatial_score.SpatialContext` — one per object-position epoch,
        typically the same objects returned by
        `spatial_score.compute_spatial_score_for_multiple_cells` (or built
        directly via `spatial_score.prepare_spatial_context`) for that
        epoch's place/grid-style scoring. Nothing here re-smooths or
        rebuilds them.
    obj_xy_per_epoch : sequence of length n_epochs of (obj_x, obj_y) giving
        the object's location during that epoch.
    heading_deg_per_epoch : optional sequence of length n_epochs of
        per-sample heading arrays (or None per epoch). Defaults to each
        epoch's `spatial_context.heading_deg` (auto-attached from ear
        coordinates upstream, if any) — pass an explicit all-None sequence
        here to force allocentric OV bearing even when head direction is
        available.
    neuron_ids : optional labels used as the keys of the returned dict.
    seed : optional seed; each neuron gets an independently-spawned child
        RNG so shuffle draws don't correlate across cells, while the whole
        run stays reproducible.
 
    Returns
    -------
    (results, ov_contexts_per_epoch): dict mapping neuron_id -> OVScoreResult,
    and the list of per-epoch OVContext objects (each carrying its source
    SpatialContext, for further cross-referencing with Cartesian bins).
    """
    if heading_deg_per_epoch is None:
        heading_deg_per_epoch = [ctx.heading_deg for ctx in spatial_contexts_per_epoch]
 
    # Distance bins must be identical across epochs for the maps to be
    # correlated bin-for-bin, so resolve a single shared max_distance up
    # front (from all epochs combined) unless the caller fixed one.
    if max_distance is None:
        per_epoch_max = []
        for ctx, (ox, oy), hd in zip(spatial_contexts_per_epoch, obj_xy_per_epoch, heading_deg_per_epoch):
            d, _ = compute_distance_bearing(ctx.smoothed_x, ctx.smoothed_y, ox, oy, heading_deg=hd)
            per_epoch_max.append(np.nanmax(d))
        max_distance = float(np.max(per_epoch_max))
 
    ov_contexts_per_epoch = [
        prepare_ov_position(
            ctx, ox, oy,
            bin_size=bin_size,
            angle_bin_rad=np.deg2rad(angle_bin_deg),
            heading_deg=hd,
            max_distance=max_distance,
        )
        for ctx, (ox, oy), hd in zip(spatial_contexts_per_epoch, obj_xy_per_epoch, heading_deg_per_epoch)
    ]
 
    if neuron_ids is None:
        neuron_ids = range(len(spike_times_by_neuron))
    elif len(neuron_ids) != len(spike_times_by_neuron):
        raise ValueError("neuron_ids must be the same length as spike_times_by_neuron")
 
    parent_rng = np.random.default_rng(seed)
    child_rngs = parent_rng.spawn(len(spike_times_by_neuron))
 
    results: dict[Hashable, OVScoreResult] = {}
    for neuron_id, spikes_per_epoch, child_rng in zip(neuron_ids, spike_times_by_neuron, child_rngs):
        spikes_per_epoch = [np.asarray(s, dtype=float) for s in spikes_per_epoch]
        results[neuron_id] = compute_ov_spatial_score(
            spikes_per_epoch,
            ov_contexts_per_epoch,
            n_shuffles=n_shuffles,
            min_shift_s=min_shift_s,
            percentile=percentile,
            smooth_sd_bins=smooth_sd_bins,
            min_occupancy_s=min_occupancy_s,
            rng=child_rng,
        )
    return results, ov_contexts_per_epoch
 
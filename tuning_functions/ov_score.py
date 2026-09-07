#bin the smooth animal's position and spikes into bins of distance (bin_size) and angle (10 degrees in Anderssen et al., 2003).
#firing rate for each distance and angle bin is calculated as n spikes per bin / time spent in bin
#the maps are circularly smoothed with a 2D Gaussian kernel with s.d. of 1.5 bins (for both distance and angle)

#the OV score is calculated as Pearson correlation between maps across different object position experiment epochs. 
#this is a concervative masure to ensure that the object's position at a specific distance and angle is encoded by the cell.

#I believe this could also be used to calculate the egocentric bearing cells as they are just not distance tuned. 

#to find the significant tuning cut-off values, the entire spike timestamp sequnce is circularly shifted relative to the positional sequence by a random number, wrapping around the session,
#The shift amount is drawn from the unifrom distribution such that p(t_shift) = 1/(b-a), where a is the minimum shift (e.g., 20 seconds in Anderssen et al., 2003) and b is the maximum shift (e.g., total recording time - 20 second).
#this is done based on cell-by-cell basis, at least 200 shuffles.
#set the significance threshold for the tuning value and save whether the cell meets that (they used 99th percentile in Anderssen et al., 2003)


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
4. The significance is assessed via circular-shift shuffling of the spike train relative to the positional trace (Anderssen et al., 2003).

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

from spatial_score import match_spikes_to_position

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
    """Distance and bearing from the animal to an object at each timestep.
 
    Parameters
    ----------
    pos_x, pos_y : smoothed positional coordinates.
    obj_x, obj_y : object location (scalar; the object is fixed within an epoch).
    heading_deg : optional per-sample animal heading (rads, 0-2*pi). If
        given, the returned angle is the *egocentric* bearing to the object
        (direction relative to the animal's own facing direction) rather
        than the allocentric (room-referenced) bearing.
 
    Returns
    -------
    distance : 1D array, same units as pos_x/pos_y.
    bearing_deg : 1D array in [0, 2*pi).
    """
    pos_x = np.asarray(pos_x, dtype=float)
    pos_y = np.asarray(pos_y, dtype=float)
 
    dx = obj_x - pos_x
    dy = obj_y - pos_y
    distance = np.hypot(dx, dy)
    allocentric_bearing = (np.arctan2(dy, dx)) % (2 * np.pi)
 
    if heading_deg is None:
        return distance, allocentric_bearing
 
    heading_deg = np.asarray(heading_deg, dtype=float)
    egocentric_bearing = (allocentric_bearing - heading_deg) % (2 * np.pi)
    return distance, allocentric_bearing, egocentric_bearing

# --------------------------------------------------------------------------
# 2. Polar data binning
# --------------------------------------------------------------------------
 
@dataclass
class PolarBins:
    distance_edges: np.ndarray
    angle_bin_deg: float
    bin_size: float  # distance bin width
 
    @property
    def n_bins_distance(self) -> int:
        return len(self.distance_edges) - 1
 
    @property
    def n_bins_angle(self) -> int:
        return int(round(2 * np.pi / self.angle_bin_deg))
 
 
def make_polar_bins(
    distance: np.ndarray,
    bin_size: float,
    angle_bin_rad: float = 10.0,
    max_distance: Optional[float] = None,
) -> PolarBins:
    """Build distance x angle bin edges.
 
    Distance bins span [0, max_distance] in steps of `bin_size` (max_distance
    defaults to the observed maximum distance, rounded up to a whole bin).
    Angle bins are `angle_bin_rad`-wide and tile the full circle [0, 2*pi).
    2*pi must be evenly divisible by `angle_bin_rad`.
    """
    if 2 * np.pi % angle_bin_rad != 0:
        raise ValueError("angle_bin_rad must evenly divide 2*pi")
 
    if max_distance is None:
        max_distance = float(np.nanmax(distance))
 
    n_bins_distance = max(1, int(np.ceil(max_distance / bin_size)))
    distance_edges = np.arange(n_bins_distance + 1) * bin_size
 
    return PolarBins(distance_edges=distance_edges, angle_bin_deg=angle_bin_rad, bin_size=bin_size)
 
 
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
 
    iangle = np.floor((np.asarray(bearing_deg, dtype=float) % (2 * np.pi)) / bins.angle_bin_deg)
    iangle = (iangle.astype(int)) % bins.n_bins_angle
    return idist, iangle

# --------------------------------------------------------------------------
# Shared, once-per-epoch position preparation
# --------------------------------------------------------------------------
 
@dataclass
class PreparedOVPosition:
    """Everything derived from one epoch's (already-smoothed) position +
    object location (no spikes yet). Computed once via `prepare_ov_position`
    and reused across every neuron and every shuffle for that epoch."""
    smoothed_pos: np.ndarray  #will need to truncate the stuff imported from spatial_cotnext
    distance: np.ndarray
    bearing_deg: np.ndarray
    bins: PolarBins
    idist: np.ndarray
    iangle: np.ndarray
    occupancy_map: np.ndarray   # seconds per bin, shape (n_bins_distance, n_bins_angle)
    total_time: float
 
    @property
    def pos_t(self) -> np.ndarray:
        return self.smoothed_pos.pos_t
 
 
def prepare_ov_position(
    smoothed_pos: np.ndarray,
    obj_x: float,
    obj_y: float,
    bin_size: float,
    angle_bin_deg: float = 10.0,
    heading_deg: Optional[np.ndarray] = None,
    max_distance: Optional[float] = None,
) -> PreparedOVPosition:
    """Convert an already-smoothed positional trace to object-centred polar
    coordinates, bin, and compute occupancy for one object-position epoch.
 
    Takes a `spatial_score.SmoothedPosition` — the same smoothed trace
    `spatial_score.prepare_position`/`prepare_position_from_smoothed` uses
    for Cartesian binning — rather than raw x/y, so the (identical)
    smoothing step is never repeated across modules. Call once per epoch,
    reuse the result across every neuron recorded during that epoch.
    """
    distance, bearing_deg = compute_distance_bearing(
        smoothed_pos.x, smoothed_pos.y, obj_x, obj_y, heading_deg=heading_deg
    )
 
    bins = make_polar_bins(distance, bin_size, angle_bin_deg=angle_bin_deg, max_distance=max_distance)
    idist, iangle = assign_polar_bin_indices(distance, bearing_deg, bins)
 
    dt = np.diff(smoothed_pos.pos_t)
    dt = np.append(dt, dt[-1] if len(dt) else 0.0)
    occupancy_map = np.zeros((bins.n_bins_distance, bins.n_bins_angle), dtype=float)
    np.add.at(occupancy_map, (idist, iangle), dt)
 
    return PreparedOVPosition(
        smoothed_pos=smoothed_pos,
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
    prepared: PreparedOVPosition,
    smooth_sd_bins: float = 1.5,
    min_occupancy_s: float = 0.0,
) -> dict:
    """Distance x angle rate map for one neuron in one epoch.
 
    Matches spikes to position (reusing `spatial_score.match_spikes_to_position`),
    occupancy-normalises, then smooths with a 2D Gaussian (s.d. = `smooth_sd_bins`
    bins) that wraps around the angle axis ("nearest" at the distance edges,
    "wrap" around the angle edges) since the map is circular in angle.
    """
    #TODO: cross-validate the smoothing parameter (Anderssen et al., 2003 used 1.5 bins for both distance and angle)

    bins = prepared.bins
    spike_pos_idx = match_spikes_to_position(spike_times, prepared.pos_t)
    spike_idist = prepared.idist[spike_pos_idx]
    spike_iangle = prepared.iangle[spike_pos_idx]
 
    spike_count_map = np.zeros((bins.n_bins_distance, bins.n_bins_angle), dtype=float)
    np.add.at(spike_count_map, (spike_idist, spike_iangle), 1)
 
    with np.errstate(divide="ignore", invalid="ignore"):
        raw_rate_map = np.where(
            prepared.occupancy_map > min_occupancy_s,
            spike_count_map / prepared.occupancy_map,
            0.0,
        )
 
    rate_map = gaussian_filter(raw_rate_map, sigma=smooth_sd_bins, mode=("nearest", "wrap"))
 
    n_spikes = spike_count_map.sum()
    mean_rate = n_spikes / prepared.total_time if prepared.total_time > 0 else np.nan
 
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
    min_n_shared_bins: int = 2,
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
            if valid.sum() < min_n_shared_bins:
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
    prepared_per_epoch: Sequence[PreparedOVPosition],
    smooth_sd_bins: float = 1.5,
    min_occupancy_s: float = 0.0,
) -> dict:
    """Rate maps for one neuron across its object-position epochs, plus the
    resulting OV score."""
    rate_maps = []
    occupancy_maps = []
    for spikes, prepared in zip(spike_times_per_epoch, prepared_per_epoch):
        result = compute_ov_rate_map(
            spikes, prepared, smooth_sd_bins=smooth_sd_bins, min_occupancy_s=min_occupancy_s
        )
        rate_maps.append(result["rate_map"])
        occupancy_maps.append(prepared.occupancy_map)
 
    score = ov_score_from_maps(rate_maps, occupancy_maps, min_occupancy_s=min_occupancy_s)
    return {"rate_maps": rate_maps, "ov_score": score}

# --------------------------------------------------------------------------
# 4. Circular-shift shuffle significance test (Anderssen et al., 2003)
# --------------------------------------------------------------------------

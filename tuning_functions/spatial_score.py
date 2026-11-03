#smooth the positional data using 35 point gaussian filter
#sort the coordinates into bin_size x bin_size bins
#after matching the spike timestamps to the positional timestamps, calculate the firing rate for each cell per each bin as n spikes per bin / time spent in bin
#the obtained map is then smoothed using a 2D Gaussian kernel with s.d. of two bins (bin_size) in both the x and the y directions

#spatial information rate (bits/spike) for each cells calculated as in Skaggs et al., 1997 sum(p_i * (lambda_i / lambda) * log2(lambda_i / lambda)) 
#where p_i is the probability of the animal being in bin i, lambda_i is the mean firing rate in bin i, and lambda is the overall mean firing rate
#the the spatial information content is calculated by normalization, dividing the spatial information rate by the overall mean firing rate, giving a measure of bits per spike


#to find the significant tuning cut-off values, the entire spike timestamp sequnce is circularly shifted relative to the positional sequence by a random number, wrapping around the session,
#The shift amount is drawn from the unifrom distribution such that p(t_shift) = 1/(b-a), where a is the minimum shift (e.g., 20 seconds in Andersson et al., 2021) and b is the maximum shift (e.g., total recording time - 20 second).
#this is done based on cell-by-cell basis, at least 200 shuffles.
#set the significance threshold for the tuning value and save whether the cell meets that (they used 99th percentile in Andersson et al., 2021)

#TODO: refactor for individual cell tuning. 

"""
spatial_score.py
=================
 
Spatial tuning analysis for extracellularly recorded cells (e.g. Neuropixels).
 
Pipeline implemented here:
 
1.  Smooth raw x,y positional data with a 35-point Gaussian filter.
2.  Bin the (smoothed) positions into a bin_size x bin_size spatial grid.
3.  Match spike timestamps to positional timestamps, then compute an
    occupancy-normalised firing-rate map (spikes per bin / time spent per bin).
(TODO:  Smooth the rate map with a 2D Gaussian kernel (s.d. = 2 bins) in x and y.)
4.  Compute Skaggs spatial information rate (bits/sec) and spatial information
    content (bits/spike), Skaggs et al. 1997.
5.  Assess significance of spatial tuning via a circular-shift shuffle
    procedure (Andersson et al., 2021). Significance = observed value
    exceeds the 99th percentile of the shuffle distribution.
 
Assumptions
-----------
- Position arrays (`pos_x`, `pos_y`, `pos_t`) are 1D arrays of equal length,
  regularly (or near-regularly) sampled, `pos_t` in seconds.
- Spike times (`spike_times`) are 1D arrays of spike timestamps in seconds,
  in the same clock/reference frame as `pos_t`.
- All bin-related computations use pixel/cm units for x, y depending on
  what the calling code passes in; `bin_size` is in those same units.
"""

from __future__ import annotations
 
from dataclasses import dataclass, field
from typing import Optional
import time
from tqdm import tqdm
 
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d

# --------------------------------------------------------------------------
# 1. Position smoothing
# --------------------------------------------------------------------------
 
def smooth_position(
    pos_x: np.ndarray,
    pos_y: np.ndarray,
    window_points: int = 35,
) -> tuple[np.ndarray, np.ndarray]:
    """Smooth x/y positional traces with a Gaussian filter.
 
    A `window_points`-point Gaussian window is applied independently to the
    x and y traces. sigma is derived from the window length so that the
    window spans roughly +/- 3 sigma (i.e. sigma = window_points / 6),
    matching the common convention for an N-point Gaussian filter.
 
    Parameters
    ----------
    pos_x, pos_y : 1D arrays of raw positional coordinates.
    window_points : number of points spanned by the Gaussian filter (default 35).
 
    Returns
    -------
    smoothed_x, smoothed_y : 1D arrays, same shape as inputs.
    """

    #TODO: consider running the Kalman filter on the tracking data before grabbing the animal's centroid/head location to be used here. 

    pos_x = np.asarray(pos_x, dtype=float)
    pos_y = np.asarray(pos_y, dtype=float)
    if pos_x.shape != pos_y.shape:
        raise ValueError("pos_x and pos_y must have the same shape")
 
    sigma = window_points / 6.0  # ~99.7% of the Gaussian mass within the window
    truncate = (window_points / 2.0) / sigma if sigma > 0 else 4.0
 
    smoothed_x = gaussian_filter1d(pos_x, sigma=sigma, truncate=truncate, mode="nearest")
    smoothed_y = gaussian_filter1d(pos_y, sigma=sigma, truncate=truncate, mode="nearest")
    return smoothed_x, smoothed_y

# --------------------------------------------------------------------------
# 2. Spatial binning
# --------------------------------------------------------------------------
 
@dataclass
class SpatialBins:
    x_edges: np.ndarray
    y_edges: np.ndarray
    bin_size: float
 
    @property
    def n_bins_x(self) -> int:
        return len(self.x_edges) - 1
 
    @property
    def n_bins_y(self) -> int:
        return len(self.y_edges) - 1


@dataclass
class SpatialContext:
    """Position-dependent data shared by rate-map calculations. pos_t = the frame times (s) the positions belong to;
    heading_deg = optional per-frame head direction (rad, 0..2pi), used by ov_score for egocentric bearing."""

    bins: SpatialBins
    position_bin_ix: np.ndarray
    position_bin_iy: np.ndarray
    occupancy_map: np.ndarray
    smoothed_x: np.ndarray
    smoothed_y: np.ndarray
    pos_t: Optional[np.ndarray] = None
    heading_deg: Optional[np.ndarray] = None


def prepare_spatial_context(
    pos_x: np.ndarray,
    pos_y: np.ndarray,
    frame_times: np.ndarray,
    bin_size: float,
    x_range: Optional[tuple[float, float]] = None,
    y_range: Optional[tuple[float, float]] = None,
    position_smooth_window: Optional[int] = 35,
    heading_deg: Optional[np.ndarray] = None,
) -> SpatialContext:
    """Precompute position-dependent data reused across cells and shuffles. position_smooth_window=None uses the
    positions as given (e.g. already smoothed, or frames joined across gaps that must not be smoothed over)."""
    if position_smooth_window is None:
        smoothed_x, smoothed_y = np.asarray(pos_x, dtype=float), np.asarray(pos_y, dtype=float)
    else:
        smoothed_x, smoothed_y = smooth_position(pos_x, pos_y, position_smooth_window)
    bins = make_spatial_bins(smoothed_x, smoothed_y, bin_size, x_range, y_range)
    ix, iy = assign_bin_indices(smoothed_x, smoothed_y, bins)

    frame_times = np.asarray(frame_times, dtype=float)
    dt = np.diff(frame_times)
    dt = np.append(dt, dt[-1] if len(dt) else 0.0)
    occupancy_map = compute_occupancy_map(ix, iy, bins, dt)

    return SpatialContext(bins, ix, iy, occupancy_map, smoothed_x, smoothed_y, pos_t=frame_times,
                          heading_deg=heading_deg)
 
 
def make_spatial_bins(
    pos_x: np.ndarray,
    pos_y: np.ndarray,
    bin_size: float,
    x_range: Optional[tuple[float, float]] = None,
    y_range: Optional[tuple[float, float]] = None,
) -> SpatialBins:
    """Build bin_size x bin_size spatial bin edges spanning the position data.
 
    Parameters
    ----------
    pos_x, pos_y : positional coordinates used to determine the extent of the
        arena if x_range / y_range are not given explicitly.
    bin_size : width/height of each square spatial bin (same units as pos_x/pos_y, which is pixels).
    x_range, y_range : optional (min, max) to force a fixed arena extent
        (recommended when comparing maps across sessions/cells).
    """
    if x_range is None:
        x_range = (np.nanmin(pos_x), np.nanmax(pos_x))
    if y_range is None:
        y_range = (np.nanmin(pos_y), np.nanmax(pos_y))
 
    n_bins_x = max(1, int(np.ceil((x_range[1] - x_range[0]) / bin_size)))
    n_bins_y = max(1, int(np.ceil((y_range[1] - y_range[0]) / bin_size)))
 
    x_edges = x_range[0] + np.arange(n_bins_x + 1) * bin_size
    y_edges = y_range[0] + np.arange(n_bins_y + 1) * bin_size
    return SpatialBins(x_edges=x_edges, y_edges=y_edges, bin_size=bin_size)
 
 
def assign_bin_indices(
    pos_x: np.ndarray,
    pos_y: np.ndarray,
    bins: SpatialBins,
) -> tuple[np.ndarray, np.ndarray]:
    """Sort each position sample into an (ix, iy) spatial bin.
 
    Samples outside the bin edges are clipped to the nearest edge bin.
    """
    ix = np.digitize(pos_x, bins.x_edges) - 1
    iy = np.digitize(pos_y, bins.y_edges) - 1
    ix = np.clip(ix, 0, bins.n_bins_x - 1)
    iy = np.clip(iy, 0, bins.n_bins_y - 1)
    return ix, iy
 

# --------------------------------------------------------------------------
# 3. Spike-position matching + occupancy-normalised rate map
# --------------------------------------------------------------------------
 
def match_spikes_to_position(
    spike_times: np.ndarray,
    frame_times: np.ndarray,
) -> np.ndarray:
    """Return, for each spike, the index of the nearest positional sample.
 
    Uses nearest-neighbour matching (searchsorted + comparison of the two surrounding candidates), 
    which is appropriate for regularly-sampled tracking data.
    """
    spike_times = np.asarray(spike_times, dtype=float)
    frame_times = np.asarray(frame_times, dtype=float)
 
    # restrict to spikes that fall within the tracked session
    valid = (spike_times >= frame_times[0]) & (spike_times <= frame_times[-1])
    spike_times = spike_times[valid]
 
    idx = np.searchsorted(frame_times, spike_times, side="left")
    idx = np.clip(idx, 1, len(frame_times) - 1)
    left = frame_times[idx - 1]
    right = frame_times[idx]
    choose_left = (spike_times - left) < (right - spike_times)
    idx = idx - choose_left.astype(int)
    return idx
 
 
def compute_occupancy_map(
    ix: np.ndarray,
    iy: np.ndarray,
    bins: SpatialBins,
    sample_dt: np.ndarray | float,
) -> np.ndarray:
    """Time spent (ms in the case of HARP clock) in each spatial bin.
 
    Parameters
    ----------
    ix, iy : per-sample bin indices (see `assign_bin_indices`).
    sample_dt : either a scalar (constant sampling period if the acquisition really flopped) or a per-sample
        array of dt values (e.g. from np.diff(pos_t), padded to match length).
    """
    n = len(ix)
    if np.isscalar(sample_dt):
        dt = np.full(n, float(sample_dt))
    else:
        dt = np.asarray(sample_dt, dtype=float)
        if len(dt) != n:
            raise ValueError("sample_dt must match length of ix/iy, i.e., number of positional samples that are being binned")
 
    occupancy = np.zeros((bins.n_bins_y, bins.n_bins_x), dtype=float)
    np.add.at(occupancy, (iy, ix), dt)
    return occupancy
 
 
def compute_spike_count_map(
    spike_bin_ix: np.ndarray,
    spike_bin_iy: np.ndarray,
    bins: SpatialBins,
) -> np.ndarray:
    """Number of spikes fired in each spatial bin. Takes individual spikes and what spatial x and y bin they belong to."""
    spike_count_map = np.zeros((bins.n_bins_y, bins.n_bins_x), dtype=float)
    np.add.at(spike_count_map, (spike_bin_iy, spike_bin_ix), 1)
    return spike_count_map
 
 
def compute_rate_map(
    spike_times: np.ndarray,
    pos_x: np.ndarray,
    pos_y: np.ndarray,
    frame_times: np.ndarray,
    bin_size: float,
    smooth_sd_bins: float = 2.0,
    x_range: Optional[tuple[float, float]] = None,
    y_range: Optional[tuple[float, float]] = None,
    position_smooth_window: int = 35,
    min_occupancy_s: float = 0.0,
    spatial_context: Optional[SpatialContext] = None,
) -> dict:
    """Full rate-map pipeline: smooth position -> bin -> match spikes ->
    occupancy-normalise -> smooth rate map.
 
    Returns a dict with:
        'rate_map'        : smoothed firing rate map (Hz), shape (n_bins_y, n_bins_x)
        'raw_rate_map'     : unsmoothed occupancy-normalised rate map (Hz)
        'occupancy_map'   : time spent per bin (ms)
        'spike_count_map' : raw spike counts per bin
        'bins'            : SpatialBins used
        'mean_rate'       : overall mean firing rate (Hz), spikes / total tracked time
    """
    if spatial_context is None:
        spatial_context = prepare_spatial_context(
            pos_x,
            pos_y,
            frame_times,
            bin_size,
            x_range=x_range,
            y_range=y_range,
            position_smooth_window=position_smooth_window,
        )

    bins = spatial_context.bins
    ix = spatial_context.position_bin_ix
    iy = spatial_context.position_bin_iy
    occupancy_map = spatial_context.occupancy_map
 
    spike_pos_idx = match_spikes_to_position(spike_times, frame_times)
    spike_ix = ix[spike_pos_idx]
    spike_iy = iy[spike_pos_idx]
    spike_count_map = compute_spike_count_map(spike_ix, spike_iy, bins)
 
    with np.errstate(divide="ignore", invalid="ignore"):
        raw_rate_map = np.where(
            occupancy_map > min_occupancy_s,
            spike_count_map / occupancy_map,
            0.0,
        )
 
    sigma = smooth_sd_bins  # in units of bins; gaussian_filter operates on array indices
    rate_map = gaussian_filter(raw_rate_map, sigma=sigma, mode="nearest")
 
    total_time = occupancy_map.sum()
    n_spikes_in_arena = spike_count_map.sum()
    mean_rate = n_spikes_in_arena / total_time if total_time > 0 else np.nan
 
    return {
        "rate_map": rate_map,
        "raw_rate_map": raw_rate_map,
        "occupancy_map": occupancy_map,
        "spike_count_map": spike_count_map,
        "bins": bins,
        "mean_rate": mean_rate,
    }
 
 
# --------------------------------------------------------------------------
# 4. Skaggs spatial information
# --------------------------------------------------------------------------
 
def skaggs_spatial_info(
    rate_map: np.ndarray,
    occupancy_map: np.ndarray,
    mean_rate: Optional[float] = None,
) -> dict:
    """Skaggs et al. (1997) spatial information.
 
    info_rate (bits/sec) = sum_i p_i * lambda_i * log2(lambda_i / lambda)
    info_content (bits/spike) = info_rate / lambda
 
    where p_i is the occupancy probability of bin i, lambda_i is the mean
    firing rate in bin i, and lambda is the overall mean firing rate.
 
    Bins with zero occupancy or zero rate do not contribute (0 * log(0) = 0).
    """
    occupancy_map = np.asarray(occupancy_map, dtype=float)
    rate_map = np.asarray(rate_map, dtype=float)
 
    total_time = occupancy_map.sum()
    if total_time <= 0:
        return {"info_rate": np.nan, "info_content": np.nan}
 
    p_i = occupancy_map / total_time
 
    if mean_rate is None:
        mean_rate = np.sum(p_i * rate_map)
 
    valid = (p_i > 0) & (rate_map > 0) & (mean_rate > 0)
    ratio = np.zeros_like(rate_map)
    ratio[valid] = rate_map[valid] / mean_rate
 
    terms = np.zeros_like(rate_map)
    terms[valid] = p_i[valid] * rate_map[valid] * np.log2(ratio[valid])
 
    info_rate = float(np.sum(terms))  # bits/sec
    info_content = info_rate / mean_rate if mean_rate > 0 else np.nan  # bits/spike
 
    return {"info_rate": info_rate, "info_content": info_content, "mean_rate": mean_rate}
 
# --------------------------------------------------------------------------
# 5. Circular-shift shuffle significance test (Andersson et al., 2021)
# --------------------------------------------------------------------------
 
@dataclass
class ShuffleResult:
    observed: float
    shuffled: np.ndarray
    threshold: float
    percentile: float
    is_significant: bool
    n_shuffles: int
 
 
def circular_shift_spike_times(
    spike_times: np.ndarray,
    pos_t: np.ndarray,
    shift: float,
) -> np.ndarray:
    """Circularly shift spike times relative to the position trace by `shift`
    seconds, wrapping around the session duration.
 
    Spike times are re-expressed relative to session start, shifted, wrapped
    modulo the session duration, and re-offset to the session start time.
    """
    pos_t = np.asarray(pos_t, dtype=float)
    t0, t1 = pos_t[0], pos_t[-1]
    duration = t1 - t0
    if duration <= 0:
        raise ValueError("Session duration must be positive")
 
    rel = np.asarray(spike_times, dtype=float) - t0
    shifted = (rel + shift) % duration #wrapping around the session duration
    return shifted + t0

def spatial_info_shuffle_test(
    spike_times: np.ndarray,
    pos_x: np.ndarray,
    pos_y: np.ndarray,
    pos_t: np.ndarray,
    bin_size: float,
    n_shuffles: int = 200,
    min_shift_s: float = 20.0,
    max_shift_s: Optional[float] = None,
    percentile: float = 99.0,
    metric: str = "info_content",
    rng: Optional[np.random.Generator] = None,
    rate_map_kwargs: Optional[dict] = None,
) -> ShuffleResult:
    """Assess significance of spatial tuning via circular-shift shuffling.
 
    Procedure (Andersson et al., 2021):
        - the spike train is circularly shifted relative to position by a
          random amount t_shift ~ Uniform(a, b), wrapping around the session,
          with a = min_shift_s (default 20 s) and b = total_time - min_shift_s
          (i.e. the shift is bounded away from zero/full-duration at both ends)
        - the spatial metric (info rate or info content) is recomputed on the
          shuffled spike train, repeated `n_shuffles` times (>= 200)
        - the observed (unshuffled) value is compared against the shuffle
          distribution; significance = observed > `percentile`-th percentile
          of the shuffle distribution.
    
    #TODO: consider shuffling within the same condition only.
    
    Parameters
    ----------
    metric : 'info_content' (bits/spike, default) or 'info_rate' (bits/sec).
    rng : optional np.random.Generator for reproducibility.
    rate_map_kwargs : extra kwargs forwarded to `compute_rate_map`
        (e.g. bin ranges, smoothing sd, position-smoothing window).
 
    Returns
    -------
    ShuffleResult with the observed value, the full shuffle distribution,
    the significance threshold, and a boolean significance flag.
    """
    if n_shuffles < 200:
        raise ValueError("Andersson et al. (2021) requires at least 200 shuffles")
    if metric not in ("info_content", "info_rate"):
        raise ValueError("metric must be 'info_content' or 'info_rate'")
 
    rate_map_kwargs = rate_map_kwargs or {}
    rng = rng or np.random.default_rng()
 
    pos_t = np.asarray(pos_t, dtype=float)
    shuffling_time = pos_t[-1] - pos_t[0]
    if max_shift_s is None:
        max_shift_s = shuffling_time - min_shift_s
    if max_shift_s <= min_shift_s:
        raise ValueError(
            "max_shift_s must exceed min_shift_s; session may be too short "
            "for the requested min_shift_s"
        )
 
    def _metric_for(spikes: np.ndarray) -> float:
        result = compute_rate_map(spikes, pos_x, pos_y, pos_t, bin_size, **rate_map_kwargs)
        info = skaggs_spatial_info(result["rate_map"], result["occupancy_map"], result["mean_rate"])
        return info[metric]
 
    observed = _metric_for(spike_times)
 
    shuffled_values = np.empty(n_shuffles, dtype=float)
    # t_shift ~ Uniform(a, b): p(t_shift) = 1 / (b - a)
    shifts = rng.uniform(low=min_shift_s, high=max_shift_s, size=n_shuffles)
    for i, shift in enumerate(shifts):
        shifted_spikes = circular_shift_spike_times(spike_times, pos_t, shift)
        shuffled_values[i] = _metric_for(shifted_spikes)
 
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
class SpatialScoreResult:
    rate_map: np.ndarray
    occupancy_map: np.ndarray
    spike_count_map: np.ndarray
    info_rate: float
    info_content: float
    mean_rate: float
    shuffle: ShuffleResult
    bins: SpatialBins = field(repr=False)
 
 
def compute_spatial_score(
    spike_times: np.ndarray,
    pos_x: np.ndarray,
    pos_y: np.ndarray,
    pos_t: np.ndarray,
    bin_size: float,
    n_shuffles: int = 200,
    min_shift_s: float = 20.0,
    percentile: float = 99.0,
    metric: str = "info_content",
    position_smooth_window: int = 35,
    rate_map_smooth_sd_bins: float = 2.0,
    x_range: Optional[tuple[float, float]] = None,
    y_range: Optional[tuple[float, float]] = None,
    rng: Optional[np.random.Generator] = None,
    _spatial_context: Optional[SpatialContext] = None,
) -> SpatialScoreResult:
    """Run the full spatial tuning pipeline for a single cell.
 
    Smooths position -> bins -> matches spikes -> builds and smooths the rate
    map -> computes Skaggs spatial information -> runs the circular-shift
    shuffle significance test.
    """
    rate_map_kwargs = dict(
        smooth_sd_bins=rate_map_smooth_sd_bins,
        x_range=x_range,
        y_range=y_range,
        position_smooth_window=position_smooth_window,
        spatial_context=_spatial_context,
    )
 
    map_result = compute_rate_map(
        spike_times, pos_x, pos_y, pos_t, bin_size, **rate_map_kwargs
    )
    info = skaggs_spatial_info(
        map_result["rate_map"], map_result["occupancy_map"], map_result["mean_rate"]
    )
 
    shuffle_result = spatial_info_shuffle_test(
        spike_times,
        pos_x,
        pos_y,
        pos_t,
        bin_size,
        n_shuffles=n_shuffles,
        min_shift_s=min_shift_s,
        percentile=percentile,
        metric=metric,
        rng=rng,
        rate_map_kwargs=rate_map_kwargs,
    )
 
    return SpatialScoreResult(
        rate_map=map_result["rate_map"],
        occupancy_map=map_result["occupancy_map"],
        spike_count_map=map_result["spike_count_map"],
        info_rate=info["info_rate"],
        info_content=info["info_content"],
        mean_rate=map_result["mean_rate"],
        shuffle=shuffle_result,
        bins=map_result["bins"],
    )

def compute_spatial_score_for_multiple_cells(
    spike_times_list: list[np.ndarray],
    pos_x: np.ndarray,
    pos_y: np.ndarray,
    pos_t: np.ndarray,
    bin_size: float,
    n_shuffles: int = 200,
    min_shift_s: float = 20.0,
    percentile: float = 99.0,
    metric: str = "info_content",
    position_smooth_window: int = 35,
    rate_map_smooth_sd_bins: float = 2.0,
    x_range: Optional[tuple[float, float]] = None,
    y_range: Optional[tuple[float, float]] = None,
    rng: Optional[np.random.Generator] = None,
) -> tuple[list[SpatialScoreResult], SpatialContext]:
    """Run the full spatial tuning pipeline for multiple cells.
 
    Smooths position -> bins -> matches spikes -> builds and smooths the rate
    map -> computes Skaggs spatial information -> runs the circular-shift
    shuffle significance test.
 
    Returns a list of SpatialScoreResult objects, one per cell.
    """
    spatial_context = prepare_spatial_context(
        pos_x,
        pos_y,
        pos_t,
        bin_size,
        x_range=x_range,
        y_range=y_range,
        position_smooth_window=position_smooth_window,
    )

    results = []
    for spike_times in tqdm(
        spike_times_list,
        desc="Computing spatial scores",
        unit="cell",
    ):
        result = compute_spatial_score(
            spike_times,
            pos_x,
            pos_y,
            pos_t,
            bin_size,
            n_shuffles=n_shuffles,
            min_shift_s=min_shift_s,
            percentile=percentile,
            metric=metric,
            position_smooth_window=position_smooth_window,
            rate_map_smooth_sd_bins=rate_map_smooth_sd_bins,
            x_range=x_range,
            y_range=y_range,
            rng=rng,
            _spatial_context=spatial_context,
        )
        results.append(result)
    return results, spatial_context

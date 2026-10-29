"""
homography_calibrations.py - work in progress, currently the redistortion is not right. Waiting for the radial distrortion matrix. 
Pixel <-> cm homography for a hexagonal-tile arena.
 
Click vertices of the center tile + a few visible neighbor tiles. The code
builds the matching real-world points from known regular-hexagon geometry,
fits a homography (RANSAC), and reports the local px<->cm ratio per edge so
you can see how much the camera distorts hexagon size/shape across the frame.
 
Usage in another script:
    from homography_calib import compute_arena_homography, apply_homography
 
    # center tile (all 6 corners) + neighbor tiles in directions 0, 2, 4
    # (immediate neighbors, ~120 deg apart -- see AXIAL_DIRS)
    tile_specs = ([('C', i) for i in range(6)] +
                  [(0, i) for i in range(6)] +
                  [(2, i) for i in range(6)] +
                  [(4, i) for i in range(6)])
 
    result = compute_arena_homography(frame, hex_size_cm=5.0, tile_specs=tile_specs)
    H = result["H"]
    print(result["edge_scale_report"])   # per-edge px->cm sanity check
    cm_pts = apply_homography(pixel_track, H)
"""
 
import cv2
import numpy as np


def tile_specs_for_radius(radius, corners=range(6)):
    """Return all hex-tile corner specs in an axial disk of *radius*."""
    if radius < 0:
        raise ValueError("radius must be non-negative")
    return [
        ((q, r), corner_idx)
        for q in range(-radius, radius + 1)
        for r in range(-radius, radius + 1)
        if max(abs(q), abs(r), abs(q + r)) <= radius
        for corner_idx in corners
    ]
 
# flat-top hex axial neighbor directions, index 0-5, 60 deg apart.
# index i points at angle 60*i deg; same convention used for vertex corners.
AXIAL_DIRS = [(1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1)]
 
 
def _hex_center(hex_size_cm, q, r):
    return np.array([hex_size_cm * 1.5 * q, hex_size_cm * np.sqrt(3) * (r + q / 2)])
 
 
def _hex_vertex(hex_size_cm, q, r, corner_idx):
    c = _hex_center(hex_size_cm, q, r)
    ang = np.deg2rad(60 * corner_idx)
    return c + hex_size_cm * np.array([np.cos(ang), np.sin(ang)])
 
 
def build_world_points(hex_size_cm, tile_specs):
    """
    tile_specs: list of (tile_ref, corner_idx), same order you'll click.
    tile_ref: 'C', an int 0-5 direction, or an (q, r) axial coordinate.
      corner_idx: 0-5, which vertex of that tile (angle = 60*corner_idx).
    hex_size_cm: circumradius = edge length of one regular hex tile.
    Returns Nx2 world coords (cm), matching tile_specs order.
    """
    pts = []
    for tile_ref, corner_idx in tile_specs:
        if tile_ref == 'C':
            q, r = 0, 0
        elif isinstance(tile_ref, int):
            q, r = AXIAL_DIRS[tile_ref]
        else:
            q, r = tile_ref
        pts.append(_hex_vertex(hex_size_cm, q, r, corner_idx))
    return np.array(pts, dtype=np.float64)
 
 
def edge_scale_report(pixel_pts, tile_specs, hex_size_cm):
    """
    For each tile, measures pixel distance between consecutively-clicked
    corners (hexagon edges) and divides the known edge length (hex_size_cm)
    by it to get a local cm_per_px. Compare across tiles/edges: a large
    spread means strong perspective distortion across the frame (expected --
    that's what the homography corrects), near-identical values mean the
    view is close to fronto-parallel already.
    Returns list of dicts: {tile, edge, px_dist, cm_per_px}.
    """
    by_tile = {}
    for (tile_ref, corner_idx), p in zip(tile_specs, pixel_pts):
        by_tile.setdefault(tile_ref, {})[corner_idx] = np.asarray(p, dtype=np.float64)
 
    report = []
    for tile_ref, corners in by_tile.items():
        for i in sorted(corners):
            j = (i + 1) % 6
            if j in corners:
                d_px = float(np.linalg.norm(corners[i] - corners[j]))
                report.append({"tile": tile_ref, "edge": (i, j),
                                "px_dist": d_px, "cm_per_px": hex_size_cm / d_px})
    return report
 
 
def _click_points(frame, n_points, window="click vertices in order"):
    """Pick points interactively, with deletion before confirming."""
    pts = []
    base_frame = frame.copy()

    def _redraw():
        display = base_frame.copy()
        cv2.putText(
            display,
            "Click points in order | d/Backspace: delete last | Enter: confirm | Esc: abort",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        for index, (px, py) in enumerate(pts, start=1):
            cv2.circle(display, (px, py), 4, (0, 0, 255), -1)
            cv2.putText(
                display,
                str(index),
                (px + 6, py - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
        cv2.imshow(window, display)
 
    def _cb(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < n_points:
            pts.append((x, y))
            _redraw()
 
    _redraw()
    cv2.setMouseCallback(window, _cb)
    while True:
        key = cv2.waitKey(20) & 0xFF
        if key == 27:
            pts.clear()
            break
        if key in (ord("d"), 8, 127):
            if pts:
                pts.pop()
                _redraw()
        elif key in (10, 13) and len(pts) == n_points:
            break
    cv2.destroyWindow(window)
    return np.array(pts, dtype=np.float64)
 
 
def compute_homography(pixel_pts, world_pts, method=cv2.RANSAC, thresh=3.0):
    """
    pixel_pts, world_pts: Nx2 matched correspondences, N >= 4.
    Returns (H, cm_per_px, inlier_mask). cm_per_px is a global estimate
    (1-px step warped near the centroid); edge_scale_report gives local ones.
    """
    pixel_pts = np.asarray(pixel_pts, dtype=np.float64)
    world_pts = np.asarray(world_pts, dtype=np.float64)
    if len(pixel_pts) < 4:
        raise ValueError("Need >= 4 point correspondences for a homography.")
 
    H, mask = cv2.findHomography(pixel_pts, world_pts, method, thresh)
    if H is None:
        raise RuntimeError("Homography estimation failed - check correspondences.")
 
    c = pixel_pts.mean(axis=0)
    step = apply_homography(np.array([c, c + [1, 0]]), H)
    cm_per_px = float(np.linalg.norm(step[1] - step[0]))
 
    return H, cm_per_px, mask
 
 
def apply_homography(pts, H):
    """pts: Nx2 array. Returns Nx2 transformed array."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def plot_homography(frame, result, output_path=None, pixels_per_cm=8):
    """Plot the source frame and its world-coordinate homography warp."""
    import matplotlib.pyplot as plt

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    world_pts = result["world_pts"]
    pixel_pts = result["pixel_pts"]
    inlier_mask = result["inlier_mask"].ravel().astype(bool)

    margin_cm = 2.0
    min_xy = world_pts.min(axis=0) - margin_cm
    max_xy = world_pts.max(axis=0) + margin_cm
    width = int(np.ceil((max_xy[0] - min_xy[0]) * pixels_per_cm))
    height = int(np.ceil((max_xy[1] - min_xy[1]) * pixels_per_cm))
    world_to_image = np.array([
        [pixels_per_cm, 0, -min_xy[0] * pixels_per_cm],
        [0, pixels_per_cm, -min_xy[1] * pixels_per_cm],
        [0, 0, 1],
    ])
    warped = cv2.warpPerspective(
        frame, world_to_image @ result["H"], (width, height)
    )
    warped_rgb = cv2.cvtColor(warped, cv2.COLOR_BGR2RGB)
    warped_points = apply_homography(pixel_pts, world_to_image @ result["H"])

    figure, axes = plt.subplots(1, 2, figsize=(14, 7))
    axes[0].imshow(frame_rgb)
    axes[0].scatter(pixel_pts[inlier_mask, 0], pixel_pts[inlier_mask, 1], s=8, c="lime")
    if (~inlier_mask).any():
        axes[0].scatter(pixel_pts[~inlier_mask, 0], pixel_pts[~inlier_mask, 1], s=12, c="red")
    axes[0].set_title("Original frame: inliers / outliers")
    axes[0].axis("off")

    axes[1].imshow(warped_rgb)
    axes[1].scatter(warped_points[:, 0], warped_points[:, 1], s=8, c="yellow")
    axes[1].set_title("Warped to arena coordinates (cm)")
    axes[1].axis("off")
    figure.tight_layout()
    if output_path is not None:
        figure.savefig(output_path, dpi=150, bbox_inches="tight")
    return figure, warped
 
 
def compute_arena_homography(frame=None, hex_size_cm=None, tile_specs=None,
                              pixel_pts=None, interactive=True):
    """
    Pipeline entry point.
 
    frame: BGR frame for interactive clicking (ignored if pixel_pts given).
    hex_size_cm: known hex edge length / circumradius, cm.
    tile_specs: list of (tile_ref, corner_idx) -- see build_world_points.
    pixel_pts: Nx2 array to bypass interactive clicking (same order as
               tile_specs).
    interactive: open a click window if pixel_pts not supplied.
 
    Returns dict: H, H_inv, cm_per_px, px_per_cm, pixel_pts, world_pts,
                  inlier_mask, edge_scale_report.
    """
    if hex_size_cm is None or tile_specs is None:
        raise ValueError("hex_size_cm and tile_specs are required.")
 
    if pixel_pts is None:
        if not interactive or frame is None:
            raise ValueError("Supply pixel_pts, or frame with interactive=True.")
        pixel_pts = _click_points(frame.copy(), len(tile_specs))

    if len(pixel_pts) != len(tile_specs):
        raise ValueError(
            f"Expected {len(tile_specs)} pixel points, got {len(pixel_pts)}."
        )
 
    world_pts = build_world_points(hex_size_cm, tile_specs)
    H, cm_per_px, mask = compute_homography(pixel_pts, world_pts)
    report = edge_scale_report(pixel_pts, tile_specs, hex_size_cm)
 
    return {
        "H": H,
        "H_inv": np.linalg.inv(H),
        "cm_per_px": cm_per_px,
        "px_per_cm": 1.0 / cm_per_px,
        "pixel_pts": pixel_pts,
        "world_pts": world_pts,
        "inlier_mask": mask,
        "edge_scale_report": report,
    }
 

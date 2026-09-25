"""
homography_calib.py
Pixel <-> cm homography for a hexagonal-tile arena.

Approach: The circumradius, i.e., the distance from a tile's center to any one of its vertices, for an AEON tile is known (426.662/2 = 213.331 mm).
Click (or supply) pixel coords of known hex vertices/centers,
pair them with their real-world coords (derived from axial hex geometry
and known tile size), fit a homography with RANSAC.

Usage in another script:
    from homography_calib import compute_arena_homography, apply_homography

    result = compute_arena_homography(frame, hex_size_cm=5.0,
                                       hex_layout=[(0,0), (1,0), (0,1), (-1,1)])
    H = result["H"]
    cm_pts = apply_homography(pixel_track, H)
"""

import cv2
import numpy as np


def _click_points(frame, n_points, window="click hex points (Esc to abort)"):
    """Interactive point picker. Click n_points in order, return Nx2 pixel array."""
    pts = []

    def _cb(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < n_points:
            pts.append((x, y))
            cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)
            cv2.imshow(window, frame)

    cv2.imshow(window, frame)
    cv2.setMouseCallback(window, _cb)
    while len(pts) < n_points:
        if cv2.waitKey(20) & 0xFF == 27:
            break
    cv2.destroyWindow(window)
    return np.array(pts, dtype=np.float64)


def _hex_center(hex_size_cm, q, r):
    return np.array([hex_size_cm * 1.5 * q, hex_size_cm * np.sqrt(3) * (r + q / 2)])


def hex_world_coords(hex_size_cm, layout):
    """
    layout: list of tile refs, flat-top hex convention, same order as pixel pts.
      (q, r)              -> tile center
      (q, r, corner_idx)  -> tile vertex; corner_idx 0-5, angle = 60*corner_idx deg
                              from center (0 = pointing along +x/east)
    hex_size_cm: circumradius (center-to-vertex distance) of a tile, cm.
    Returns Nx2 array of world coords in cm.

    NOTE: prefer vertices over centers -- they're real corner features you can
    click precisely; centers have no distinct pixel landmark. Pick vertices
    spread across the whole frame (not clustered), so the fit is well
    conditioned out to the edges of the arena, not just near the centroid.
    """
    coords = []
    for ref in layout:
        q, r = ref[0], ref[1]
        c = _hex_center(hex_size_cm, q, r)
        if len(ref) == 3:
            ang = np.deg2rad(60 * ref[2])
            c = c + hex_size_cm * np.array([np.cos(ang), np.sin(ang)])
        coords.append(c)
    return np.array(coords, dtype=np.float64)


def compute_homography(pixel_pts, world_pts, method=cv2.RANSAC, thresh=3.0):
    """
    pixel_pts, world_pts: Nx2 matched correspondences, N >= 4.
    Returns (H, cm_per_px, inlier_mask).
    """
    pixel_pts = np.asarray(pixel_pts, dtype=np.float64)
    world_pts = np.asarray(world_pts, dtype=np.float64)
    if len(pixel_pts) < 4:
        raise ValueError("Need >= 4 point correspondences for a homography.")

    H, mask = cv2.findHomography(pixel_pts, world_pts, method, thresh)
    if H is None:
        raise RuntimeError("Homography estimation failed - check correspondences.")

    # scale estimate: transform a 1-px step near the point cloud centroid
    c = pixel_pts.mean(axis=0)
    step = apply_homography(np.array([c, c + [1, 0]]), H)
    cm_per_px = float(np.linalg.norm(step[1] - step[0]))

    return H, cm_per_px, mask


def apply_homography(pts, H):
    """pts: Nx2 array. Returns Nx2 transformed array (pixel->world or inverse H)."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


# flat-top axial neighbor directions, 60 deg apart; every other one (::2)
# gives 3 directions spaced 120 deg apart for a symmetric tripod layout
AXIAL_DIRS = [(1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1)]


def center_and_tripod_layout(ring, corners=range(6)):
    """
    Layout for: center tile + 3 tiles `ring` hex-steps out, 120 deg apart.
    corners: which vertex indices to use per tile (default all 6; pass a
             subset e.g. [0,2,4] if some corners are occluded in-frame).
    Returns list of (q, r, corner_idx) refs -- click vertices in this order
    (all of tile 1's corners, then tile 2's, etc).
    """
    tiles = [(0, 0)] + [(ring * dq, ring * dr) for dq, dr in AXIAL_DIRS[::2]]
    return [(q, r, c) for q, r in tiles for c in corners]


def compute_arena_homography(frame=None, hex_size_cm=None, hex_layout=None,
                              pixel_pts=None, interactive=True):
    """
    Pipeline entry point.

    frame: BGR frame for interactive clicking (ignored if pixel_pts given).
    hex_size_cm: known hex circumradius (center-to-vertex), cm.
    hex_layout: list of (q, r) or (q, r, corner_idx) refs, same order as
                clicks/pixel_pts -- see hex_world_coords docstring.
    pixel_pts: Nx2 array to bypass interactive clicking.
    interactive: open a click window if pixel_pts not supplied.

    Returns dict: H, H_inv, cm_per_px, px_per_cm, pixel_pts, world_pts, inlier_mask.
    """
    if hex_size_cm is None or hex_layout is None:
        raise ValueError("hex_size_cm and hex_layout are required.")

    if pixel_pts is None:
        if not interactive or frame is None:
            raise ValueError("Supply pixel_pts, or frame with interactive=True.")
        pixel_pts = _click_points(frame.copy(), len(hex_layout))

    world_pts = hex_world_coords(hex_size_cm, hex_layout)
    H, cm_per_px, mask = compute_homography(pixel_pts, world_pts)

    return {
        "H": H,
        "H_inv": np.linalg.inv(H),
        "cm_per_px": cm_per_px,
        "px_per_cm": 1.0 / cm_per_px,
        "pixel_pts": pixel_pts,
        "world_pts": world_pts,
        "inlier_mask": mask,
    }
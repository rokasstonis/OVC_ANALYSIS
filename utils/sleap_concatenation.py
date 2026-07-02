import h5py
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
import argparse


def _decode_strings(values):
    return [value.decode() if isinstance(value, bytes) else value for value in values]


def _infer_layout(h5_file):
    tracks_shape = h5_file["tracks"].shape
    point_scores_shape = h5_file["point_scores"].shape
    instance_scores_shape = h5_file["instance_scores"].shape

    if len(tracks_shape) != 4:
        raise ValueError(f"Unsupported tracks shape: {tracks_shape}")

    if point_scores_shape == (tracks_shape[0], tracks_shape[2], tracks_shape[3]) and instance_scores_shape == (tracks_shape[0], tracks_shape[3]):
        return {
            "tracks_axis": 0,
            "coord_axis": 1,
            "node_axis": 2,
            "frame_axis": 3,
        }

    if point_scores_shape == (tracks_shape[0], tracks_shape[1], tracks_shape[3]) and instance_scores_shape == (tracks_shape[0], tracks_shape[3]):
        return {
            "tracks_axis": 0,
            "coord_axis": 2,
            "node_axis": 1,
            "frame_axis": 3,
        }

    if point_scores_shape == (tracks_shape[0], tracks_shape[1], tracks_shape[3]) and instance_scores_shape == (tracks_shape[0], tracks_shape[1]):
        return {
            "tracks_axis": 3,
            "coord_axis": 2,
            "node_axis": 1,
            "frame_axis": 0,
        }

    if point_scores_shape == (tracks_shape[0], tracks_shape[2], tracks_shape[3]) and instance_scores_shape == (tracks_shape[0], tracks_shape[2]):
        return {
            "tracks_axis": 3,
            "coord_axis": 1,
            "node_axis": 2,
            "frame_axis": 0,
        }

    raise ValueError(
        "Could not infer SLEAP layout from dataset shapes: "
        f"tracks={tracks_shape}, point_scores={point_scores_shape}, instance_scores={instance_scores_shape}"
    )

def concatenate_sleap_output(sleap_folder):
    """
    This function reads a video list file in the sleap_folder and concatenates the 5h output files 
    in the sleap_predictions folder into a single 5h file into a folder concatenated_behaviour.
    """

    video_list = sleap_folder / "video_list.txt"
    results_dir = sleap_folder / "sleap_predictions"
    output_dir = sleap_folder / "concatenated_behaviour"
    output_file = output_dir / "concatenated_predictions.h5"

    videos = [Path(l.strip()) for l in video_list.read_text().splitlines() if l.strip()]
    h5_files = []
    missing  = []

    for v in videos:
        h5 = results_dir / f"{v.stem}.h5"
        if h5.exists() and h5.stat().st_size > 0:
            h5_files.append(h5)
        else:
            missing.append(v.stem)

    if missing:
        print(f"ERROR: {len(missing)} videos have no predictions file:")
        for m in missing:
            print(f"  {m}")
        print("Re-run the array job for these videos before concatenating.")
        exit(1)

    print(f"Concatenating {len(h5_files)} prediction files in temporal order...")

    # -------------------------------------------------------------------
    # Read structure from first file to understand the layout
    # SLEAP h5 analysis files contain:
    #   /tracks          (n_frames, n_nodes, 2, n_tracks)  — x,y per node per animal
    #   /track_names     list of track labels
    #   /node_names      list of skeleton node names
    #   /point_scores    (n_frames, n_nodes, n_tracks)     — confidence per point
    #   /instance_scores (n_frames, n_tracks)              — instance confidence
    #   /tracking_scores (n_frames, n_tracks)
    #   /video_path      string
    # -------------------------------------------------------------------

    with h5py.File(h5_files[0], "r") as f:
        layout = _infer_layout(f)
        node_names = _decode_strings(f["node_names"][:])
        raw_track_names = _decode_strings(f["track_names"][:]) if "track_names" in f else []

        n_nodes = f["tracks"].shape[layout["node_axis"]]
        n_tracks = f["tracks"].shape[layout["tracks_axis"]]
        if raw_track_names and len(raw_track_names) == n_tracks:
            track_names = raw_track_names
        else:
            track_names = [f"track_{i}" for i in range(n_tracks)]

        print(f"  Nodes  : {node_names}")
        print(f"  Tracks : {track_names}")

    # Count total frames
    total_frames = 0
    frame_counts = []
    for h5 in h5_files:
        with h5py.File(h5, "r") as f:
            n = f["tracks"].shape[layout["frame_axis"]]
            frame_counts.append(n)
            total_frames += n

    print(f"  Total frames: {total_frames:,}  across {len(h5_files)} files")

    # Pre-allocate output arrays
    if layout["frame_axis"] == 3:
        tracks = np.full((n_tracks, 2, n_nodes, total_frames), np.nan, dtype=np.float32)
        point_scores = np.full((n_tracks, n_nodes, total_frames), np.nan, dtype=np.float32)
        instance_scores = np.full((n_tracks, total_frames), np.nan, dtype=np.float32)
        tracking_scores = np.full((n_tracks, total_frames), np.nan, dtype=np.float32)
    else:
        tracks = np.full((total_frames, n_nodes, 2, n_tracks), np.nan, dtype=np.float32)
        point_scores = np.full((total_frames, n_nodes, n_tracks), np.nan, dtype=np.float32)
        instance_scores = np.full((total_frames, n_tracks), np.nan, dtype=np.float32)
        tracking_scores = np.full((total_frames, n_tracks), np.nan, dtype=np.float32)

    # Fill chunk by chunk
    offset = 0
    for h5, n_frames in zip(h5_files, frame_counts):
        with h5py.File(h5, "r") as f:
            if layout["frame_axis"] == 3:
                tracks[:, :, :, offset:offset+n_frames] = f["tracks"][:]
                point_scores[:, :, offset:offset+n_frames] = f["point_scores"][:]
                instance_scores[:, offset:offset+n_frames] = f["instance_scores"][:]
                if "tracking_scores" in f:
                    tracking_scores[:, offset:offset+n_frames] = f["tracking_scores"][:]
            else:
                tracks[offset:offset+n_frames] = f["tracks"][:]
                point_scores[offset:offset+n_frames] = f["point_scores"][:]
                instance_scores[offset:offset+n_frames] = f["instance_scores"][:]
                if "tracking_scores" in f:
                    tracking_scores[offset:offset+n_frames] = f["tracking_scores"][:]
        offset += n_frames
        print(f"  Loaded {h5.name} ({n_frames:,} frames)")

    # -------------------------------------------------------------------
    # Write concatenated output
    # -------------------------------------------------------------------
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nWriting {output_file} ...")
    with h5py.File(output_file, "w") as f:
        f.create_dataset("tracks",          data=tracks,          compression="gzip")
        f.create_dataset("point_scores",    data=point_scores,    compression="gzip")
        f.create_dataset("instance_scores", data=instance_scores, compression="gzip")
        f.create_dataset("tracking_scores", data=tracking_scores, compression="gzip")

        # Store metadata
        f.create_dataset("node_names",  data=np.array(node_names,  dtype="S"))
        f.create_dataset("track_names", data=np.array(track_names, dtype="S"))

        # Frame offsets — useful for mapping back to individual video files
        f.create_dataset("frame_offsets", data=np.cumsum([0] + frame_counts[:-1]))
        f.create_dataset("frame_counts",  data=np.array(frame_counts))

        # Source video paths in order
        video_paths = [str(results_dir / f"{v.stem}.h5") for v in videos]
        f.create_dataset("source_files", data=np.array(video_paths, dtype="S"))

        # Sampling rate placeholder (fill in if known)
        f.attrs["n_frames"]       = total_frames
        f.attrs["n_nodes"]        = n_nodes
        f.attrs["n_tracks"]       = n_tracks
        f.attrs["n_source_files"] = len(h5_files)

    size_gb = output_file.stat().st_size / 1e9
    print(f"Done. Output: {output_file}  ({size_gb:.2f} GB)")
    print(f"\nTo load in Python:")
    print(f"  import h5py, numpy as np")
    print(f"  with h5py.File('{output_file}', 'r') as f:")
    print(f"      tracks = f['tracks'][:]  # shape: (n_frames, n_nodes, 2, n_tracks)")
    print(f"      scores = f['point_scores'][:]")

def main():

    parser = argparse.ArgumentParser(description="Concatenate SLEAP output files into a single HDF5 file.")
    parser.add_argument("sleap_folder", type=Path, help="Path to the folder containing video_list.txt and sleap_predictions/")
    args = parser.parse_args()

    concatenate_sleap_output(args.sleap_folder)

if __name__ == "__main__":
    main()

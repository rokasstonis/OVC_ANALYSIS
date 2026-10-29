from pathlib import Path
from dataclasses import dataclass, field
import pandas as pd
import numpy as np
import h5py
import json


@dataclass
class EpochSync:
    epoch_cat: str
    epoch_name: str
    epoch_sync: np.ndarray
    tracking_data: dict[str, np.ndarray] = field(default_factory=dict)

def generate_tracking_metadata(
    tracking_folder: Path,
    metadata_destination: Path,
):
    tracking_folder = Path(tracking_folder)
    metadata_destination = Path(metadata_destination)
    files = sorted(
        file
        for file in tracking_folder.glob("*.h5")
        if file.resolve() != metadata_destination.resolve()
    )
    if not files:
        raise FileNotFoundError(f"No tracking HDF5 files found in {tracking_folder}")

    datasets = ["tracks", "point_scores"]
    node_names = "node_names"

    out = h5py.File(metadata_destination, "w")

    for name in datasets:
        with h5py.File(files[0], "r") as f:
            shape = f[name].shape
            dtype = f[name].dtype

        lengths = []
        for file in files:
            with h5py.File(file, "r") as f:
                lengths.append(f[name].shape[-1])

        layout = h5py.VirtualLayout(
            shape=(*shape[:-1], sum(lengths)),
            dtype=dtype,
        )

        start = 0
        for file, length in zip(files, lengths):
            source = h5py.VirtualSource(
                str(file), name,
                shape=(*shape[:-1], length),
            )
            layout[..., start:start + length] = source
            start += length

        out.create_virtual_dataset(name, layout)

    # node_names from first file
    with h5py.File(files[0], "r") as f:
        ds = f[node_names]
        layout = h5py.VirtualLayout(ds.shape, ds.dtype)
        source = h5py.VirtualSource(
            str(files[0]), node_names, shape=ds.shape
        )
        layout[...] = source

    out.create_virtual_dataset(node_names, layout)

    return out

def get_tracking_ts(
    tracking_metadata: h5py.File,
    camera_table: pd.DataFrame,
) -> np.ndarray:
    tracking_frame_count = tracking_metadata["tracks"].shape[-1]
    video_frame_count = len(camera_table)

    if tracking_frame_count != video_frame_count:
        raise ValueError(
            f"Tracking frames ({tracking_frame_count}) do not match "
            f"video rows ({video_frame_count})"
        )

    return camera_table["Seconds"].to_numpy()

def get_harp_ts_per_epoch(
    combined_registration_file: Path,
    tracking_metadata: h5py.File,
    camera_table: pd.DataFrame,
    output_folder: Path,
):
    with open(combined_registration_file) as registration_file:
        combined_reg = json.load(registration_file)

    annotations = combined_reg.get("objects", [])
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    epoch_sync_by_category = {}
    tracking_length = tracking_metadata["tracks"].shape[-1]

    for idx, annotation in enumerate(annotations):
        epoch_name = annotation["label"]
        epoch_cat = annotation["identity"]
        start_counter = int(annotation["hw_counter"])
        end_counter = (
            int(annotations[idx + 1]["hw_counter"])
            if idx + 1 < len(annotations)
            else tracking_length
        )
        hw_counter_range = np.arange(start_counter, end_counter)

        epoch_rows = camera_table[
            camera_table["Value.ChunkData.FrameID"].isin(hw_counter_range)
        ]
        epoch_times = epoch_rows["Seconds"].to_numpy()
        hw_counters = epoch_rows["Value.ChunkData.FrameID"].to_numpy()

        epoch_sync = np.array([epoch_times, hw_counters]).T
        epoch_record = EpochSync(epoch_cat, epoch_name, epoch_sync)
        epoch_sync_by_category.setdefault(epoch_cat, {}).setdefault(epoch_name, []).append(epoch_record)

        category_folder = output_folder / epoch_cat
        category_folder.mkdir(parents=True, exist_ok=True)
        duplicate_number = len(epoch_sync_by_category[epoch_cat][epoch_name])
        suffix = f"_{duplicate_number}" if duplicate_number > 1 else ""
        np.save(category_folder / f"{epoch_name}_harp_timestamps{suffix}.npy", epoch_sync)
    print(f"Saved harp timestamps for {len(annotations)} epochs to {output_folder}")
    return epoch_sync_by_category

def get_tracking_per_epoch(
    sleap_predictions_folder: Path,
    combined_registration_file: Path,
    camera_table: pd.DataFrame,
    output_folder: Path,
):
    tracking_metadata = generate_tracking_metadata(
        tracking_folder=sleap_predictions_folder,
        metadata_destination= sleap_predictions_folder / "tracking_metadata.h5",
    )

    epoch_sync_by_category = get_harp_ts_per_epoch(
        combined_registration_file = combined_registration_file,
        tracking_metadata=tracking_metadata,
        camera_table=camera_table,
        output_folder=output_folder,
    )

    output_folder = Path(output_folder)
    tracking_times = get_tracking_ts(tracking_metadata, camera_table)
    tracking_length = tracking_metadata["tracks"].shape[-1]
    tracking_data_names = [
        name
        for name in tracking_metadata.keys()
        if hasattr(tracking_metadata[name], "shape")
        and tracking_metadata[name].shape[-1] == tracking_length
    ]

    for epoch_cat, epochs in epoch_sync_by_category.items():
        category_folder = output_folder / epoch_cat
        category_folder.mkdir(parents=True, exist_ok=True)

        for epoch_name, epoch_records in epochs.items():
            for idx, epoch_record in enumerate(epoch_records):
                if epoch_record.epoch_sync.size:
                    start_time = epoch_record.epoch_sync[0, 0]
                    end_time = epoch_record.epoch_sync[-1, 0]
                    mask = (tracking_times >= start_time) & (tracking_times <= end_time)
                else:
                    mask = np.zeros(tracking_length, dtype=bool)

                tracking_indices = np.flatnonzero(mask)
                if tracking_indices.size:
                    first_index = tracking_indices[0]
                    last_index = tracking_indices[-1] + 1
                    relative_indices = tracking_indices - first_index
                    tracking_subset = {
                        name: np.asarray(
                            tracking_metadata[name][..., first_index:last_index]
                        )[..., relative_indices]
                        for name in tracking_data_names
                    }
                else:
                    tracking_subset = {
                        name: np.empty(
                            tracking_metadata[name].shape[:-1] + (0,),
                            dtype=tracking_metadata[name].dtype,
                        )
                        for name in tracking_data_names
                    }
                epoch_record.tracking_data = tracking_subset

                suffix = f"_{idx + 1}" if len(epoch_records) > 1 else ""
                np.savez(category_folder / f"{epoch_name}_tracking{suffix}.npz", **tracking_subset)
    print(f"Saved tracking data for {len(epoch_sync_by_category)} experimental epochs to {output_folder}")
    return epoch_sync_by_category
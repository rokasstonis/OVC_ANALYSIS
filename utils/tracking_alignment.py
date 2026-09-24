#given the folder where the sleap tracking h5 files are, geneartes a metadata file to be able to index the frames indivisually, save this file if it is absent
#access the conbined_registration.json file to get the hw_counter - the onset of the epoch, go to the video data table and create an array of frames and correspondingharp timestamps from that first frame until the frame in the next epoch, making sure the end is handled gracefully, for each epoch. 
#save these arrays individually into a folder called tracking_per_epoch

from pathlib import Path
import pandas as pd
import h5py

def generate_tracking_metadata(
    tracking_folder: Path,
    metadata_destination: Path,
):
    files = sorted(tracking_folder.glob("*.h5"))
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


#######not sure how to integrate the video frame lookup code here
def get_harp_ts_per_epoch(
    combined_registration_path: Path,
    tracking_metadata: h5py.File,
    video_data_table: pd.DataFrame,
    output_folder: Path,
):
    from utils.video_frame_lookup import load_annotation_table, load_video_data_table, select_annotation, find_video_frame

    annotation_table = load_annotation_table(combined_registration_path, heading='Environment_MessageLog')
    video_data_table = load_video_data_table(video_data_table_path)

    for index, row in annotation_table.iterrows():
        annotation_row = select_annotation(annotation_table, index)
        camera_row, video_row, saved_path, frame, n_frame, hw_timestamp, hw_counter, annotation_string = find_video_frame(
            annotation_row=annotation_row,
            camera_table=None,
            video_data_table=video_data_table,
)
from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd
import swc.aeon.io.reader as reader
from swc.aeon.io import api as io_api


def _resolve_column(dataframe: pd.DataFrame, preferred_names: list[str]) -> str:
    lower_lookup = {column.lower(): column for column in dataframe.columns}
    for candidate in preferred_names:
        if candidate in dataframe.columns:
            return candidate
        resolved = lower_lookup.get(candidate.lower())
        if resolved is not None:
            return resolved
    raise KeyError(f"None of the columns {preferred_names} were found in {list(dataframe.columns)}")


def _closest_row(dataframe: pd.DataFrame, target_value: float, column_name: str) -> pd.Series:
    values = pd.to_numeric(dataframe[column_name], errors="coerce")
    if values.isna().all():
        raise ValueError(f"Column {column_name} does not contain numeric values")
    index = (values - target_value).abs().idxmin()
    return dataframe.loc[index]


def as_dataframe(table) -> pd.DataFrame:
    if isinstance(table, pd.DataFrame):
        return table.copy()
    if hasattr(table, "to_dataframe"):
        return table.to_dataframe()
    return pd.DataFrame(table)


def load_video_data_table(root: Path) -> pd.DataFrame:
    stream_reader = reader.Video("CameraTop_*")
    table = io_api.load(root=root, reader=stream_reader)
    return as_dataframe(table)


def select_annotation(annotation_table: pd.DataFrame, annotation_index: int) -> pd.Series:
    if annotation_table.empty:
        raise ValueError("The annotation CSV is empty")
    if annotation_index < 0 or annotation_index >= len(annotation_table):
        raise IndexError(f"annotation_index {annotation_index} is out of range for {len(annotation_table)} rows")
    return annotation_table.iloc[annotation_index]


def format_annotation_preview(annotation_table: pd.DataFrame, max_rows: int = 50) -> str:
    lines = ["Available annotations:"]
    for index, row in annotation_table.head(max_rows).iterrows():
        summary_bits = []
        if "Seconds" in annotation_table.columns:
            summary_bits.append(f"Seconds={row['Seconds']}")
        for column_name in ("Message", "message", "Value.1", "Text", "text"):
            if column_name not in annotation_table.columns:
                continue
            summary_bits.append(f"{column_name}={row[column_name]}")
            break
        summary = ", ".join(summary_bits) if summary_bits else str(row.to_dict())
        lines.append(f"  {index}: {summary}")
    if len(annotation_table) > max_rows:
        lines.append(f"  ... {len(annotation_table) - max_rows} more rows omitted")
    return "\n".join(lines)


def parse_annotation_selection(selection_text: str, max_rows: int) -> list[int]:
    selection_text = selection_text.strip().lower()
    if not selection_text:
        raise ValueError("No annotation indices were provided")
    if selection_text == "all":
        return list(range(max_rows))

    selected_indices: list[int] = []
    for token in selection_text.split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            start_text, end_text = token.split("-", 1)
            start_index = int(start_text)
            end_index = int(end_text)
            if start_index > end_index:
                start_index, end_index = end_index, start_index
            selected_indices.extend(range(start_index, end_index + 1))
        else:
            selected_indices.append(int(token))

    unique_indices = []
    for index in selected_indices:
        if index < 0 or index >= max_rows:
            raise IndexError(f"annotation_index {index} is out of range for {max_rows} rows")
        if index not in unique_indices:
            unique_indices.append(index)
    return unique_indices


def prompt_for_annotation_indices(annotation_table: pd.DataFrame) -> list[int]:
    if annotation_table.empty:
        raise ValueError("The annotation CSV is empty")

    print(format_annotation_preview(annotation_table))
    prompt_text = "Enter one or more annotation indices (comma-separated, ranges like 2-4, or 'all'): "

    if sys.stdin is not None and sys.stdin.isatty():
        raw_selection = input(prompt_text)
        return parse_annotation_selection(raw_selection, len(annotation_table))

    try:
        import tkinter as tk
        from tkinter import messagebox
    except ImportError as exc:
        raise RuntimeError(
            "Interactive stdin is unavailable and tkinter is not installed. "
            "Pass --annotation_index explicitly or run in a terminal with interactive input."
        ) from exc

    selected_indices: list[int] = []
    selected_messages: list[str] = []

    def parse_and_close() -> None:
        nonlocal selected_indices
        try:
            selected_indices = parse_annotation_selection(selection_entry.get(), len(annotation_table))
            dialog.destroy()
        except Exception as error:
            messagebox.showerror("Invalid selection", str(error))

    dialog = tk.Tk()
    dialog.title("Select annotation indices")
    dialog.geometry("780x520")

    instruction = tk.Label(
        dialog,
        text="Select one or more rows, then click OK. You can also type values like 0,2,4-6 or all.",
        wraplength=740,
        justify="left",
    )
    instruction.pack(anchor="w", padx=10, pady=(10, 6))

    list_frame = tk.Frame(dialog)
    list_frame.pack(fill="both", expand=True, padx=10, pady=6)

    scrollbar = tk.Scrollbar(list_frame)
    scrollbar.pack(side="right", fill="y")

    listbox = tk.Listbox(list_frame, selectmode="extended", yscrollcommand=scrollbar.set, width=120, height=18)
    for index, row in annotation_table.iterrows():
        summary_bits = []
        if "Seconds" in annotation_table.columns:
            summary_bits.append(f"Seconds={row['Seconds']}")
        for column_name in ("Message", "message", "Value.1", "Text", "text"):
            if column_name in annotation_table.columns:
                summary_bits.append(f"{column_name}={row[column_name]}")
                break
        summary = ", ".join(summary_bits) if summary_bits else str(row.to_dict())
        listbox.insert(tk.END, f"{index}: {summary}")
    listbox.pack(side="left", fill="both", expand=True)
    scrollbar.config(command=listbox.yview)

    entry_frame = tk.Frame(dialog)
    entry_frame.pack(fill="x", padx=10, pady=(6, 10))

    tk.Label(entry_frame, text="Selection:").pack(side="left")
    selection_entry = tk.Entry(entry_frame)
    selection_entry.pack(side="left", fill="x", expand=True, padx=(8, 8))

    def sync_entry_from_listbox(event=None):
        selected = listbox.curselection()
        selection_entry.delete(0, tk.END)
        if selected:
            selection_entry.insert(0, ",".join(str(int(index)) for index in selected))

    listbox.bind("<<ListboxSelect>>", sync_entry_from_listbox)

    button_frame = tk.Frame(dialog)
    button_frame.pack(fill="x", padx=10, pady=(0, 10))

    ok_button = tk.Button(button_frame, text="OK", command=parse_and_close)
    ok_button.pack(side="right")

    cancel_button = tk.Button(button_frame, text="Cancel", command=dialog.destroy)
    cancel_button.pack(side="right", padx=(0, 8))

    selection_entry.insert(0, "0")
    dialog.mainloop()

    if not selected_indices:
        raise RuntimeError("No annotation indices were selected")

    return selected_indices


def frame_index_for_path(video_data_table: pd.DataFrame, saved_path: str) -> int:
    path_column = _resolve_column(video_data_table, ["_path"])
    frame_column = _resolve_column(video_data_table, ["_frame"])

    path_rows = video_data_table[video_data_table[path_column].astype(str) == str(saved_path)]
    if path_rows.empty:
        raise ValueError(f"No rows found for path {saved_path}")

    # first_frame_value = pd.to_numeric(path_rows[frame_column], errors="coerce").dropna().min()
    # if pd.isna(first_frame_value):
    #     raise ValueError(f"Could not determine first frame for path {saved_path}")

    absolute_frame_value = pd.to_numeric(path_rows[frame_column].iloc[0], errors="coerce")
    if pd.isna(absolute_frame_value):
        raise ValueError(f"Could not read frame value for path {saved_path}")

    return absolute_frame_value #int(absolute_frame_value - first_frame_value)


def read_frame(video_path: str | Path, frame_index: int) -> np.ndarray:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    success, frame = capture.read()
    capture.release()
    if not success:
        raise IOError(f"Could not read frame {frame_index} from {video_path}")
    return frame


def find_video_frame(annotation_row: pd.Series,
                     camera_table: pd.DataFrame,
                     video_data_table: pd.DataFrame,
                     annotation_seconds_column: str = "Seconds") -> tuple[pd.Series, pd.Series, str, np.ndarray, int, int, int, str]:
    annotation_seconds = float(annotation_row[annotation_seconds_column])
    annotation_string = str(annotation_row['Value.1'])
    camera_seconds_column = _resolve_column(camera_table, ["Seconds"])
    camera_timestamp_column = _resolve_column(camera_table, ["Value.ChunkData.Timestamp"])

    camera_row = _closest_row(camera_table, annotation_seconds, camera_seconds_column)
    camera_timestamp = int(camera_row[camera_timestamp_column])

    video_timestamp_column = _resolve_column(
        video_data_table,
        [
            "Value.ChunkData.Timestamp",
            "Seconds",
            "Timestamp",
            "hw_timestamp",
            "hw_counter",
        ],
    )
    video_row = _closest_row(video_data_table, camera_timestamp, video_timestamp_column)
    video_hw_timestamp_column = _resolve_column(
        video_data_table,
        ["hw_timestamp", "Value.ChunkData.Timestamp"],
    )
    video_hw_counter_column = _resolve_column(
        video_data_table,
        ["hw_counter", "Value.ChunkData.Counter"],
    )

    video_path_column = _resolve_column(video_data_table, ["_path"])
    frame_column = _resolve_column(video_data_table, ["_frame"])

    saved_path = str(video_row[video_path_column])
    # frame_index = frame_index_for_path(video_data_table, saved_path)
    n_frame = int(video_row[frame_column])
    hw_timestamp = int(video_row[video_hw_timestamp_column])
    hw_counter = int(video_row[video_hw_counter_column])
    frame = read_frame(saved_path, n_frame)
    frame_time = camera_row[camera_seconds_column]

    print(f"Selected annotation Seconds={annotation_seconds:.6f}")
    print(f"Closest CameraTop Seconds={frame_time}")
    print(f"CameraTop timestamp={camera_timestamp}")
    print(f"Video row path={saved_path}")
    # print(f"Absolute frame index={frame_index}")
    print(f"Displayed frame index={n_frame}")

    return camera_row, video_row, saved_path, frame, n_frame, hw_timestamp, hw_counter, annotation_string #frame_index,

def make_frame_time_lookup(video_data_table: pd.DataFrame,
                           camera_table: pd.DataFrame,
                           saved_path: str | Path):
    """Return lookup(frame_idx) -> (harp_seconds, hw_timestamp, hw_counter) for one video file.

    frame_idx is the frame index within ``saved_path`` (the ``_frame`` column of the
    video data table). The frame's hardware timestamp is matched to the nearest
    CameraTop CSV row, whose ``Seconds`` (HARP clock), ``Value.ChunkData.Timestamp``
    and ``Value.ChunkData.FrameID`` are returned.
    """
    path_column = _resolve_column(video_data_table, ["_path"])
    frame_column = _resolve_column(video_data_table, ["_frame"])
    video_hw_timestamp_column = _resolve_column(video_data_table, ["hw_timestamp", "Value.ChunkData.Timestamp"])

    camera_seconds_column = _resolve_column(camera_table, ["Seconds"])
    camera_timestamp_column = _resolve_column(camera_table, ["Value.ChunkData.Timestamp"])
    camera_counter_column = _resolve_column(camera_table, ["Value.ChunkData.FrameID"])

    # Filter to this video once; string comparison over the full table is slow.
    video_rows = video_data_table[video_data_table[path_column].astype(str) == str(saved_path)]
    if video_rows.empty:
        raise ValueError(f"No video data rows found for path {saved_path}")
    frames = pd.to_numeric(video_rows[frame_column], errors="coerce").to_numpy()
    video_hw_timestamps = pd.to_numeric(video_rows[video_hw_timestamp_column], errors="coerce").to_numpy()

    def lookup(frame_idx: int) -> tuple[float, int, int]:
        matches = np.flatnonzero(frames == int(frame_idx))
        if matches.size == 0:
            raise ValueError(f"Frame {frame_idx} not found in video data for {saved_path}")
        hw_timestamp = video_hw_timestamps[matches[0]]
        camera_row = _closest_row(camera_table, hw_timestamp, camera_timestamp_column)
        return (
            float(camera_row[camera_seconds_column]),
            int(camera_row[camera_timestamp_column]),
            int(camera_row[camera_counter_column]),
        )

    return lookup


def load_annotation_table(folder, heading):
    """Load Environment message logs in chronological filename order."""
    folder = Path(folder)
    if not folder.is_dir():
        raise NotADirectoryError(f"Not a directory: {folder}")

    csv_files = sorted(folder.glob(f"{heading}_*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"No {heading} CSV files were found in {folder}"
        )

    return pd.concat(
        (pd.read_csv(csv_file) for csv_file in csv_files),
        ignore_index=True,
    )
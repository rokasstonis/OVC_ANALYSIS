import argparse
from pathlib import Path
import tempfile

import cv2
import numpy as np
import pandas as pd

from utils.aeon_arena_register import AEONArenaRegister, AEONArenaRegistration
from utils.video_frame_lookup import (
    find_video_frame,
    load_video_data_table,
    prompt_for_annotation_indices,
    select_annotation,
    load_annotation_table,
    make_frame_time_lookup,
)

def main():
    parser = argparse.ArgumentParser(description="Select an annotation, resolve the matching CameraTop frame, and display it for drawing.")
    parser.add_argument('--video_path', type=Path, required=True, help='Root folder used by io_api.load for the video data table')
    parser.add_argument('--annotation_path', type=Path, required=True, help='Folder containing Environment_MessageLog CSV files')
    parser.add_argument('--annotation_index', nargs='*', type=int, help='Optional row index or indices to select from the annotation CSV')
    parser.add_argument('--annotate', action='store_true', help='Launch interactive arena annotation UI for each selected frame')
    parser.add_argument('--registration_output_dir', type=Path, default=Path('.'), help='Directory for saved registration JSON files when --annotate is used')
    args = parser.parse_args()
    args.registration_output_dir.mkdir(parents=True, exist_ok=True)
    combined_output = args.registration_output_dir / "combined_registration.json"
    master_reg = None
    
    annotation_table = load_annotation_table(args.annotation_path, heading='Environment_MessageLog')
    camera_table = load_annotation_table(args.video_path, heading='CameraTop')
    video_data_table = load_video_data_table(args.video_path)

    if combined_output.exists():
            master_reg = AEONArenaRegistration.load(combined_output)
            print(f"Loaded registration with {len(master_reg.objects)} objects from {combined_output}")

    else:
        selected_indices = args.annotation_index if args.annotation_index is not None else prompt_for_annotation_indices(annotation_table)
        results = []

        for annotation_index in selected_indices:
            annotation_row = select_annotation(annotation_table, annotation_index)
            camera_row, video_row, saved_path, frame, n_frame, hw_timestamp, hw_counter, annotation_string = find_video_frame(
                annotation_row=annotation_row,
                camera_table=camera_table,
                video_data_table=video_data_table,
            ) 

            window_name = f"Annotation {annotation_index}: {Path(saved_path).name}"
            cv2.imshow(window_name, frame)
            print("Press any key in the image window to continue to the next selection.")
            cv2.waitKey(0)
            cv2.destroyWindow(window_name)


            existing_boundary = master_reg.arena_boundary if master_reg is not None else None
            capture = cv2.VideoCapture(str(saved_path))
            capture.release()
            #TODO: make sure that the frames increasing in the count are actually being loaded! otherwise the pipeline later would break. 

            print(f"Launching annotation UI for {saved_path} at frame {n_frame} (hw_timestamp={hw_timestamp}, hw_counter={hw_counter})")
            
            reg = AEONArenaRegister(
                video_path=saved_path,
                frames=[n_frame],
                arena_boundary=master_reg.arena_boundary if master_reg is not None else None,
                annotation_info=annotation_string,
                hw_timestamp=hw_timestamp,
                hw_counter=hw_counter,
                frame_time_lookup=make_frame_time_lookup(video_data_table, camera_table, saved_path),
            )
            reg.run()
            
            if master_reg is None:
                master_reg = reg.registration
            else:
                # Append new objects
                master_reg.objects.extend(reg.registration.objects)

            master_reg.save(combined_output)
            print(f"Saved combined registration with {len(master_reg.objects)} objects to {combined_output}")

        results.append((camera_row, video_row, saved_path, frame, n_frame, hw_timestamp, hw_counter)) #frame_index,

        if master_reg is not None:
            master_reg.save(combined_output)
            print(f"Saved combined registration with {len(master_reg.objects)} objects to {combined_output}")
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

#this is completely repurposed, now this is only used for registering the introductiontime and location fo objects in the arena. 
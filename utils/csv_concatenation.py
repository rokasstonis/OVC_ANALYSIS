"""Utilities for concatenating CSV files from the command line."""

from pathlib import Path
import argparse

import pandas as pd


def concatenate_csv_files(folder: Path, prefix: str, saving_path: Path) -> Path:
	"""Concatenate CSV files in *folder* whose names start with *prefix*.

	The matching files are stitched in sorted filename order. The concatenated
	output is written to ``<prefix>_concatenated.csv`` inside *folder*.
	"""

	folder = Path(folder)
	if not folder.is_dir():
		raise NotADirectoryError(f"Not a directory: {folder}")

	csv_files = sorted(
		file_path
		for file_path in folder.iterdir()
		if file_path.is_file()
		and file_path.suffix.lower() == ".csv"
		and file_path.name.startswith(prefix)
	)

	if not csv_files:
		raise FileNotFoundError(
			f"No CSV files starting with '{prefix}' were found in {folder}"
		)

	print("Stitching files in this order:")
	for index, file_path in enumerate(csv_files, start=1):
		print(f"  {index}. {file_path.name}")

	dataframes = [pd.read_csv(file_path) for file_path in csv_files]
	concatenated = pd.concat(dataframes, ignore_index=True)

	output_path = saving_path / f"{prefix}_concatenated.csv"
	concatenated.to_csv(output_path, index=False)

	print(f"Saved concatenated file to: {output_path}")
	return output_path


def main() -> None:
	parser = argparse.ArgumentParser(
		description="Concatenate CSV files whose names start with a given prefix."
	)
	parser.add_argument("folder", type=Path, help="Folder containing the CSV files")
	parser.add_argument(
		"prefix",
		help="Only files beginning with this string will be stitched together",
	)
	parser.add_argument("saving_path", type=Path, help="Folder to save the concatenated CSV file")
	args = parser.parse_args()

	concatenate_csv_files(args.folder, args.prefix, args.saving_path)


if __name__ == "__main__":
	main()

#!/usr/bin/env python3
"""Run the Weathering the Picturesque image-transformation pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from weathering.paths import (
    DEFAULT_CLIMATE_PATH,
    DEFAULT_IMAGE_DIR,
    DEFAULT_LABELS_PATH,
    DEFAULT_METADATA_PATH,
    DEFAULT_SEGMENTATION_DIR,
    OUTPUTS_DIR,
    ensure_project_dirs,
    find_existing_image,
    find_segmentation_ids_file,
    resolve_project_path,
)


FORCE_CHOICES = ["all", "humidity", "precip", "sunlight", "temp", "wind"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate weathering frames and video for one artwork."
    )
    parser.add_argument("--artwork-id", required=True, help="Artwork id, e.g. 2766.")
    parser.add_argument("--painting-year", type=int, help="Override the year from metadata.")
    parser.add_argument("--metadata", default=str(DEFAULT_METADATA_PATH))
    parser.add_argument("--climate", default=str(DEFAULT_CLIMATE_PATH))
    parser.add_argument("--labels", default=str(DEFAULT_LABELS_PATH))
    parser.add_argument("--image-dir", default=str(DEFAULT_IMAGE_DIR))
    parser.add_argument("--image-path", help="Use a specific painting image file.")
    parser.add_argument("--segmentation-dir", default=str(DEFAULT_SEGMENTATION_DIR))
    parser.add_argument("--segmentation-path", help="Use a specific segmentation ids image.")
    parser.add_argument("--output-dir", default=str(OUTPUTS_DIR))
    parser.add_argument("--start-year", type=int, default=1700)
    parser.add_argument("--end-year", type=int, default=2024)
    parser.add_argument(
        "--force",
        choices=FORCE_CHOICES,
        default="all",
        help="Which force set to render.",
    )
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--seconds-per-year", type=float, default=0.5)
    parser.add_argument("--save-frames", action="store_true")
    parser.add_argument("--save-grid", action="store_true")
    return parser.parse_args()


def read_metadata(path: Path):
    import pandas as pd

    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    return pd.read_csv(path)


def get_artwork_row(metadata_path: Path, artwork_id: str):
    metadata = read_metadata(metadata_path)
    if "id" not in metadata.columns:
        raise KeyError("Metadata must contain an 'id' column.")

    metadata = metadata.copy()
    metadata["id"] = (
        metadata["id"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    )
    row = metadata[metadata["id"] == str(artwork_id)]
    if row.empty:
        raise ValueError(f"No artwork found with id {artwork_id} in {metadata_path}")
    return row.iloc[0]


def main() -> None:
    args = parse_args()

    import pandas as pd
    from PIL import Image

    from weathering.climate_indices import build_painting_climate_series_global
    from weathering.render import (
        FORCE_TOGGLES,
        generate_weather_frames_bidirectional,
        save_frame_grid,
        save_frame_images,
        save_frames_to_video,
    )
    from weathering.segmentation import (
        build_segmentation_masks,
        load_label_summary,
        load_segmentation_array,
    )

    ensure_project_dirs()

    artwork_id = str(args.artwork_id).strip()
    metadata_path = resolve_project_path(args.metadata)
    climate_path = resolve_project_path(args.climate)
    labels_path = resolve_project_path(args.labels)
    image_dir = resolve_project_path(args.image_dir)
    segmentation_dir = resolve_project_path(args.segmentation_dir)
    output_dir = resolve_project_path(args.output_dir)

    row = get_artwork_row(metadata_path, artwork_id)
    painting_year = args.painting_year if args.painting_year else int(row["year"])

    image_path = resolve_project_path(args.image_path) if args.image_path else None
    if image_path is None:
        image_path = find_existing_image(artwork_id, image_dir)
    if image_path is None or not image_path.exists():
        raise FileNotFoundError(
            f"No local image found for {artwork_id}. Tried {image_dir}; "
            "pass --image-path to override."
        )

    segmentation_path = (
        resolve_project_path(args.segmentation_path)
        if args.segmentation_path
        else find_segmentation_ids_file(artwork_id, segmentation_dir)
    )

    img_orig = Image.open(image_path).convert("RGB")
    climate = pd.read_csv(climate_path)
    ts_climate = build_painting_climate_series_global(
        climate,
        painting_year,
        start_year=args.start_year,
        end_year=args.end_year,
    )

    label_df = load_label_summary(labels_path)
    seg_arr = load_segmentation_array(segmentation_path, img_orig.size)
    seg_masks = build_segmentation_masks(seg_arr, label_df, artwork_id=artwork_id)

    frames = generate_weather_frames_bidirectional(
        img_orig,
        ts_climate,
        seg_masks,
        painting_year,
        **FORCE_TOGGLES[args.force],
    )

    video_path = output_dir / "videos" / f"{artwork_id}_{args.force}.mp4"
    save_frames_to_video(
        frames,
        video_path,
        fps=args.fps,
        seconds_per_year=args.seconds_per_year,
    )

    if args.save_frames:
        frame_dir = output_dir / "frames" / artwork_id / args.force
        save_frame_images(frames, frame_dir, artwork_id)

    if args.save_grid:
        grid_path = output_dir / "figures" / f"{artwork_id}_{args.force}_grid.jpg"
        save_frame_grid(frames, grid_path)

    print(f"Artwork: {artwork_id}")
    print(f"Painting year: {painting_year}")
    print(f"Frames: {len(frames)}")
    print(f"Video saved: {video_path}")


if __name__ == "__main__":
    main()

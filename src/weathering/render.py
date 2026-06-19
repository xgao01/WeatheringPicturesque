"""Frame generation and export helpers."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


FORCE_TOGGLES = {
    "all": {
        "use_temperature": True,
        "use_precipitation": True,
        "use_humidity": True,
        "use_sunlight": True,
        "use_wind": True,
    },
    "temp": {
        "use_temperature": True,
        "use_precipitation": False,
        "use_humidity": False,
        "use_sunlight": False,
        "use_wind": False,
    },
    "precip": {
        "use_temperature": False,
        "use_precipitation": True,
        "use_humidity": False,
        "use_sunlight": False,
        "use_wind": False,
    },
    "humidity": {
        "use_temperature": False,
        "use_precipitation": False,
        "use_humidity": True,
        "use_sunlight": False,
        "use_wind": False,
    },
    "wind": {
        "use_temperature": False,
        "use_precipitation": False,
        "use_humidity": False,
        "use_sunlight": False,
        "use_wind": True,
    },
    "sunlight": {
        "use_temperature": False,
        "use_precipitation": False,
        "use_humidity": False,
        "use_sunlight": True,
        "use_wind": False,
    },
}


def generate_weather_frames_bidirectional(
    img_orig,
    ts_climate,
    seg_masks,
    painting_year,
    use_temperature=True,
    use_precipitation=True,
    use_humidity=True,
    use_sunlight=True,
    use_wind=True,
):
    """Generate a bidirectional cumulative weathering sequence for one painting."""
    from .transformations import transform_weather

    if "year" not in ts_climate.columns:
        raise KeyError("ts_climate must contain a 'year' column.")

    for col in ["heat_index", "wet_index", "humidity_index"]:
        if col not in ts_climate.columns:
            raise KeyError(f"ts_climate must contain column '{col}'.")

    if painting_year not in ts_climate["year"].values:
        raise ValueError(f"painting_year {painting_year} not found in ts_climate['year'].")

    ts_past = ts_climate[ts_climate["year"] < painting_year].copy().sort_values("year")
    ts_future = ts_climate[ts_climate["year"] > painting_year].copy().sort_values("year")

    base_img = img_orig.copy()
    frames_future = []

    img_forward = base_img.copy()
    for _, row in ts_future.iterrows():
        year = int(row["year"])
        img_forward = transform_weather(
            img_forward,
            seg_masks,
            heat_index=float(row["heat_index"]) if use_temperature else None,
            wet_index=float(row["wet_index"]) if use_precipitation else None,
            humidity_index=float(row["humidity_index"]) if use_humidity else None,
            wind_index=float(row.get("wind_index", 0.0)) if use_wind else None,
            sun_index=float(row.get("sun_index", 0.0)) if use_sunlight else None,
            noise_seed=year,
        )
        frames_future.append((year, img_forward.copy()))

    img_backward = base_img.copy()
    frames_backward_temp = []
    for _, row in ts_past.sort_values("year", ascending=False).iterrows():
        year = int(row["year"])
        img_backward = transform_weather(
            img_backward,
            seg_masks,
            heat_index=float(row["heat_index"]) if use_temperature else None,
            wet_index=float(row["wet_index"]) if use_precipitation else None,
            humidity_index=float(row["humidity_index"]) if use_humidity else None,
            wind_index=float(row.get("wind_index", 0.0)) if use_wind else None,
            sun_index=float(row.get("sun_index", 0.0)) if use_sunlight else None,
            noise_seed=year,
        )
        frames_backward_temp.append((year, img_backward.copy()))

    frames_past = sorted(frames_backward_temp, key=lambda item: item[0])
    frames_merged = frames_past + [(painting_year, base_img)] + frames_future
    return sorted(frames_merged, key=lambda item: item[0])


def save_frames_to_video(frames, output_path: str | Path, fps=4, seconds_per_year=0.5) -> None:
    """Save frames as an MP4 with a simple year label."""
    import imageio.v2 as imageio

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    frames_per_year = max(1, int(round(fps * seconds_per_year)))
    with imageio.get_writer(output_path, fps=fps) as writer:
        for year, img in frames:
            img_labeled = img.copy()
            draw = ImageDraw.Draw(img_labeled)
            draw.rectangle([5, 5, 110, 40], fill=(0, 0, 0))
            draw.text((10, 10), str(year), fill=(255, 255, 255))

            frame_np = np.array(img_labeled)
            for _ in range(frames_per_year):
                writer.append_data(frame_np)


def save_frame_images(frames, output_dir: str | Path, artwork_id: str) -> None:
    """Save individual JPEG frames for one artwork."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for year, img in frames:
        img.save(output_dir / f"{artwork_id}_year_{year}.jpg")


def save_frame_grid(
    frames,
    output_path: str | Path,
    num_cols: int = 13,
    background=(255, 255, 255),
) -> Path:
    """Save all frames in one large contact-sheet grid."""
    if not frames:
        raise ValueError("No frames supplied.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    frame_width, frame_height = frames[0][1].size
    num_frames = len(frames)
    num_rows = math.ceil(num_frames / num_cols)

    combined = Image.new(
        "RGB",
        (num_cols * frame_width, num_rows * frame_height),
        background,
    )

    for idx, (_year, frame_img) in enumerate(frames):
        row = idx // num_cols
        col = idx % num_cols
        combined.paste(frame_img, (col * frame_width, row * frame_height))

    combined.save(output_path)
    return output_path

"""Project-local paths for the weathering prototype."""

from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
FRAMES_DIR = OUTPUTS_DIR / "frames"
IMAGES_DIR = OUTPUTS_DIR / "images"
VIDEOS_DIR = OUTPUTS_DIR / "videos"

DEFAULT_METADATA_PATH = PROCESSED_DATA_DIR / "final_set_with_images.xlsx"
DEFAULT_LABELS_PATH = PROCESSED_DATA_DIR / "labels_summary.csv"
DEFAULT_CLIMATE_PATH = PROCESSED_DATA_DIR / "climate_yearly_z.csv"
DEFAULT_IMAGE_DIR = PROCESSED_DATA_DIR / "images"
DEFAULT_SEGMENTATION_DIR = PROCESSED_DATA_DIR / "DL"


def ensure_project_dirs() -> None:
    """Create the small project directory tree used by the runner."""
    for path in [
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        FIGURES_DIR,
        FRAMES_DIR,
        IMAGES_DIR,
        VIDEOS_DIR,
        DEFAULT_IMAGE_DIR,
        DEFAULT_SEGMENTATION_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)


def resolve_project_path(path: str | Path | None, default: Path | None = None) -> Path | None:
    """Resolve relative paths from the repository root."""
    if path is None:
        return default

    resolved = Path(path).expanduser()
    if resolved.is_absolute():
        return resolved
    return PROJECT_ROOT / resolved


def find_existing_image(artwork_id: str, image_dir: str | Path = DEFAULT_IMAGE_DIR) -> Path | None:
    """Find a local painting image by artwork id across common image extensions."""
    image_dir = Path(image_dir)
    artwork_id = str(artwork_id).strip()

    for ext in [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]:
        candidate = image_dir / f"{artwork_id}{ext}"
        if candidate.exists():
            return candidate
    return None


def find_segmentation_ids_file(
    artwork_id: str,
    segmentation_dir: str | Path = DEFAULT_SEGMENTATION_DIR,
) -> Path:
    """Find the segmentation label image whose filename contains the artwork id and 'ids'."""
    segmentation_dir = Path(segmentation_dir)
    artwork_id = str(artwork_id).strip()

    candidates = sorted(
        p
        for p in segmentation_dir.iterdir()
        if p.is_file() and artwork_id in p.name and "ids" in p.name.lower()
    )
    if not candidates:
        raise FileNotFoundError(
            f"No segmentation '*ids*' file found for artwork {artwork_id} in {segmentation_dir}"
        )
    return candidates[0]

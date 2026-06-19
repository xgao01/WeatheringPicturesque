"""Segmentation loading and semantic grouping helpers."""

from __future__ import annotations

from pathlib import Path

import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
from PIL import Image


BASE_COLORS = {
    "sky": "#87CEEB",
    "water": "#4682B4",
    "vegetation": "#3CB371",
    "ground": "#CD853F",
    "rock": "#A9A9A9",
    "other": "#FFD700",
    "land": "#8B4513",
    "unmatched": "#FF0000",
}

SEGMENT_KEYWORDS = {
    "sky": ["sky", "painting"],
    "vegetation": ["tree", "vegetation", "plant"],
    "ground": ["grass", "ground", "earth", "mountain", "hill"],
    "rock": ["rock", "stone", "building"],
    "water": ["water", "sea", "lake", "road", "river", "waterfall"],
    "other": ["other", "person", "bench", "streetlight"],
}


def load_label_summary(path: str | Path) -> pd.DataFrame:
    """Read and normalize the label summary generated with segmentation outputs."""
    label_df = pd.read_csv(path)
    if "class_id" not in label_df.columns or "label" not in label_df.columns:
        raise KeyError("Label summary must contain 'class_id' and 'label' columns.")

    label_df = label_df.copy()
    label_df["class_id"] = label_df["class_id"].astype(int)

    if "image" in label_df.columns:
        label_df["image"] = label_df["image"].astype(str)
        label_df["image_id"] = label_df["image"].str.extract(r"(\d+)")
        label_df["image_id"] = label_df["image_id"].astype(str).str.strip()

    return label_df


def collect_ids_by_label_keywords(df: pd.DataFrame, keywords: list[str]) -> list[int]:
    """Collect class ids whose label contains any of the given lowercase keywords."""
    mask = pd.Series(False, index=df.index)
    labels = df["label"].astype(str).str.lower()
    for keyword in keywords:
        mask = mask | labels.str.contains(keyword, regex=False)
    return sorted(df.loc[mask, "class_id"].unique().tolist())


def load_segmentation_array(segmentation_path: str | Path, image_size: tuple[int, int]) -> np.ndarray:
    """Load a segmentation id mask and resize it to match the painting if needed."""
    seg_img = Image.open(segmentation_path).convert("L")
    if seg_img.size != image_size:
        seg_img = seg_img.resize(image_size, resample=Image.NEAREST)
    return np.array(seg_img).astype(np.int32)


def build_segmentation_masks(
    segmentation_array: np.ndarray,
    label_df: pd.DataFrame,
    artwork_id: str | None = None,
) -> dict[str, np.ndarray]:
    """Build the semantic masks used by the image transformations."""
    if artwork_id is not None and "image_id" in label_df.columns:
        label_sub = label_df[label_df["image_id"] == str(artwork_id)].copy()
        if label_sub.empty:
            label_sub = label_df.copy()
    else:
        label_sub = label_df.copy()

    ids_by_group = {
        group: collect_ids_by_label_keywords(label_sub, keywords)
        for group, keywords in SEGMENT_KEYWORDS.items()
    }

    masks: dict[str, np.ndarray] = {}
    for group, class_ids in ids_by_group.items():
        if class_ids:
            masks[group] = np.isin(segmentation_array, class_ids).astype(np.float32)
        else:
            masks[group] = np.zeros_like(segmentation_array, dtype=np.float32)

    masks["land"] = np.clip(
        masks["ground"] + masks["vegetation"] + masks["rock"],
        0.0,
        1.0,
    ).astype(np.float32)
    return masks


def create_masks_from_label_names(
    segmentation_array: np.ndarray,
    label_df: pd.DataFrame,
) -> dict[str, np.ndarray]:
    """Create one mask per raw label name for visualizing the segmentation map."""
    id_to_group = dict(zip(label_df["class_id"].values, label_df["label"].astype(str).values))
    height, width = segmentation_array.shape
    seg_masks: dict[str, np.ndarray] = {}

    for label_id in np.unique(segmentation_array):
        group_name = id_to_group.get(int(label_id), "unmatched")
        if group_name not in seg_masks:
            seg_masks[group_name] = np.zeros((height, width), dtype=bool)
        seg_masks[group_name] |= segmentation_array == label_id

    return seg_masks


def semantic_colors_for_groups(groups: list[str]) -> dict[str, str]:
    """Assign stable colors to common groups and deterministic fallback colors to rare groups."""
    colors: dict[str, str] = {}
    rng = np.random.default_rng(0)

    for group in groups:
        if group in BASE_COLORS:
            colors[group] = BASE_COLORS[group]
        else:
            colors[group] = mcolors.to_hex(rng.random(3))

    colors["unmatched"] = BASE_COLORS["unmatched"]
    return colors


def create_colorized_semantic_map_from_masks(
    seg_masks_dict: dict[str, np.ndarray],
    colors_map: dict[str, str],
    group_order: list[str],
) -> np.ndarray:
    """Render an RGB semantic map from binary masks."""
    height, width = next(iter(seg_masks_dict.values())).shape
    colored_map = np.zeros((height, width, 3), dtype=np.uint8)

    for name in group_order:
        mask = seg_masks_dict.get(name)
        if mask is None or mask.sum() == 0:
            continue

        hex_color = colors_map.get(name, colors_map.get("unmatched", "#FF0000"))
        rgb_color = np.array(mcolors.to_rgb(hex_color)) * 255
        colored_map[mask.astype(bool)] = rgb_color.astype(np.uint8)

    return colored_map

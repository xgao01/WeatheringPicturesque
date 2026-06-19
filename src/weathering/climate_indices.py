"""Climate parsing and index construction for Weathering the Picturesque."""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd


START_YEAR = 1700
END_YEAR = 2024
SEASON_ORDER = ["DJF", "MAM", "JJA", "SON"]


WET_WORDS = {
    "rain": 1,
    "showers": 1,
    "wet": 1,
    "damp": 1,
    "unsettled": 1,
    "very wet": 2,
    "much rain": 2,
    "storm": 2,
    "storms": 2,
    "thunder": 2,
    "heavy rain": 3,
    "downpour": 3,
    "continuous rain": 3,
    "flood": 3,
    "flooding": 3,
    "deluge": 3,
    "inundation": 3,
}

DRY_WORDS = {
    "dry": -1,
    "rainless": -1,
    "dusty": -1,
    "heat": -1,
    "very dry": -2,
    "unusually dry": -2,
    "hot and dry": -2,
    "want of rain": -2,
    "scarcity of rain": -2,
    "drought": -3,
    "long drought": -3,
    "continued dryness": -3,
    "excessive heat": -2,
    "parched": -2,
}

WIND_WORDS = {
    "breeze": 1,
    "breezes": 1,
    "windy": 1,
    "high wind": 2,
    "strong wind": 2,
    "strong winds": 2,
    "gale": 3,
    "gales": 3,
    "storm": 3,
    "storms": 3,
    "hurricane": 3,
    "tempest": 3,
    "tempestuous": 3,
}

CALM_WORDS = {
    "calm": -2,
    "very calm": -3,
    "dead calm": -3,
    "light airs": -1,
    "light air": -1,
    "almost calm": -2,
    "little wind": -1,
    "no wind": -2,
    "scarcely any wind": -2,
}

SUN_WORDS = {
    "bright sunshine": 3,
    "sunny": 2,
    "fine day": 1,
    "clear sky": 1,
}

SHADOW_WORDS = {
    "overcast": -1,
    "dull": -2,
    "dark day": -3,
    "fog": -1,
    "thick fog": -2,
}


def load_metoffice_seasonal_with_annual(
    path: str | Path,
    season_col_name: str,
    annual_col_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse MetOffice seasonal text into seasonal and annual dataframes."""
    seasonal_records: list[dict[str, int | float | str]] = []
    annual_records: list[dict[str, int | float]] = []

    with Path(path).open("r", encoding="utf-8") as file:
        for raw_line in file:
            line = raw_line.strip()
            if not line or not line[0].isdigit():
                continue

            parts = line.split()
            if len(parts) < 6:
                continue

            try:
                year = int(parts[0])
                season_vals = [float(x) for x in parts[1:5]]
            except ValueError:
                continue

            for season, val in zip(SEASON_ORDER, season_vals):
                seasonal_records.append(
                    {"year": year, "season": season, season_col_name: val}
                )

            try:
                ann_val = float(parts[5])
            except ValueError:
                continue

            annual_records.append({"year": year, annual_col_name: ann_val})

    return pd.DataFrame(seasonal_records), pd.DataFrame(annual_records)


def merge_instrumental_climate(
    temp_path: str | Path,
    precip_path: str | Path,
) -> pd.DataFrame:
    """Build the yearly temperature and precipitation table used by the prototype."""
    temp_seasonal, temp_yearly = load_metoffice_seasonal_with_annual(
        temp_path,
        season_col_name="temp_season",
        annual_col_name="temp_year_mean",
    )
    prec_seasonal, prec_yearly = load_metoffice_seasonal_with_annual(
        precip_path,
        season_col_name="prec_season",
        annual_col_name="prec_year_total",
    )

    mean_2025 = temp_seasonal.loc[temp_seasonal["year"] == 2025, "temp_season"].mean()
    temp_yearly.loc[temp_yearly["year"] == 2025, "temp_year_mean"] = mean_2025

    sum_2025 = prec_seasonal.loc[prec_seasonal["year"] == 2025, "prec_season"].sum()
    prec_yearly.loc[prec_yearly["year"] == 2025, "prec_year_total"] = sum_2025

    return pd.merge(temp_yearly, prec_yearly, on="year", how="left")


def classify_text_max_abs(
    text: str,
    positive_dict: dict[str, int],
    negative_dict: dict[str, int],
) -> int:
    """Return the matched keyword score with the largest absolute value."""
    text_lower = str(text).lower()
    scores: list[int] = []

    for word, value in positive_dict.items():
        if word.lower() in text_lower:
            scores.append(value)

    for word, value in negative_dict.items():
        if word.lower() in text_lower:
            scores.append(value)

    if not scores:
        return 0
    return max(scores, key=lambda x: abs(x))


def build_weather_text_table(entries: Iterable[tuple[int, str]]) -> pd.DataFrame:
    """Aggregate weather-history text snippets and attach rain, wind, and sun scores."""
    weather_text = pd.DataFrame(entries, columns=["year", "text"])
    weather_text = (
        weather_text.groupby("year", as_index=False)
        .agg({"text": lambda xs: " ".join(str(x) for x in xs)})
        .sort_values("year")
        .reset_index(drop=True)
    )

    weather_text["rain_score"] = weather_text["text"].apply(
        lambda t: classify_text_max_abs(t, WET_WORDS, DRY_WORDS)
    )
    weather_text["wind_score"] = weather_text["text"].apply(
        lambda t: classify_text_max_abs(t, WIND_WORDS, CALM_WORDS)
    )
    weather_text["sun_score"] = weather_text["text"].apply(
        lambda t: classify_text_max_abs(t, SUN_WORDS, SHADOW_WORDS)
    )
    return weather_text


def parse_year_blocks(full_text: str) -> list[tuple[int, str]]:
    """Parse year-led text blocks from the weather-history pages or a saved text file."""
    year_pattern = re.compile(r"(1[6-9]\d{2}|20[0-2]\d)")
    entries: list[tuple[int, str]] = []
    current_year: int | None = None
    current_text: list[str] = []

    for raw_line in full_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        match = year_pattern.search(line)
        if match:
            if current_year is not None and current_text:
                entries.append((current_year, " ".join(current_text)))
            current_year = int(match.group(1))
            current_text = [line]
        elif current_year is not None:
            current_text.append(line)

    if current_year is not None and current_text:
        entries.append((current_year, " ".join(current_text)))

    return entries


def estimate_precip_mm(score: int | float, baseline: float, p66: float) -> float:
    """Convert text rain_score values into estimated precipitation millimeters."""
    if score <= -3:
        return baseline * 0.55
    if score == -2:
        return baseline * 0.70
    if score == -1:
        return baseline * 0.85
    if score == 0:
        return baseline
    if score == 1:
        return p66
    if score == 2:
        return p66 * 1.15
    return p66 * 1.30


def fill_precipitation_from_weather_text(
    climate_yearly: pd.DataFrame,
    hist_weather: pd.DataFrame,
) -> pd.DataFrame:
    """Fill missing yearly precipitation with the notebook's text-score estimate."""
    out = climate_yearly.copy()
    instrumental = out.dropna(subset=["prec_year_total"])
    baseline = instrumental["prec_year_total"].median()
    p66 = instrumental["prec_year_total"].quantile(0.66)

    hist = hist_weather.copy()
    hist["prec_estimate"] = hist["rain_score"].apply(
        lambda score: estimate_precip_mm(score, baseline, p66)
    )
    hist_dict = dict(zip(hist["year"], hist["prec_estimate"]))

    prec_filled = []
    for _, row in out.iterrows():
        year = row["year"]
        orig_prec = row["prec_year_total"]
        prec_filled.append(hist_dict.get(year) if pd.isna(orig_prec) else orig_prec)

    out["prec_filled"] = prec_filled
    for year, val in hist_dict.items():
        out.loc[(out["year"] == year) & out["prec_filled"].isna(), "prec_filled"] = val

    out["prec_filled"] = out["prec_filled"].interpolate(method="linear").bfill().ffill()
    return out


def add_global_z_scores(climate_yearly: pd.DataFrame) -> pd.DataFrame:
    """Compute clipped global z-scores for temperature and filled precipitation."""
    out = climate_yearly.copy()

    temp_mean_glob = out["temp_year_mean"].mean()
    temp_std_glob = out["temp_year_mean"].std()
    out["temp_z"] = (out["temp_year_mean"] - temp_mean_glob) / temp_std_glob

    prec_mean_glob = out["prec_filled"].mean()
    prec_std_glob = out["prec_filled"].std()
    out["prec_z"] = (out["prec_filled"] - prec_mean_glob) / prec_std_glob

    out["temp_z_clipped"] = out["temp_z"].clip(-3, 3)
    out["prec_z_clipped"] = out["prec_z"].clip(-3, 3)
    return out


def add_text_scores(climate_yearly_z: pd.DataFrame, hist_weather: pd.DataFrame) -> pd.DataFrame:
    """Merge wind and sunlight text scores into the climate table."""
    text_vars = hist_weather[["year", "wind_score", "sun_score"]]
    out = climate_yearly_z.merge(text_vars, on="year", how="left")
    for col in ["wind_score", "sun_score"]:
        out[col] = out[col].fillna(0)
    return out


def add_humidity_score(
    climate_yearly_z: pd.DataFrame,
    temp_col: str = "temp_z_clipped",
    prec_col: str = "prec_z_clipped",
    w_prec: float = 0.7,
    w_temp: float = 0.3,
    scale: float = 2.5,
) -> pd.DataFrame:
    """Add the simplified humidity proxy used by the prototype."""
    out = climate_yearly_z.copy()
    if temp_col not in out.columns or prec_col not in out.columns:
        raise KeyError(f"Columns '{temp_col}' or '{prec_col}' not found in dataframe")

    # Humidity is a research proxy: wetter years dominate, temperature contributes subtly.
    temp = out[temp_col].fillna(0).astype(float).values
    precip = out[prec_col].fillna(0).astype(float).values
    temp_norm = np.tanh(temp / scale)
    precip_norm = np.tanh(precip / scale)
    humidity = w_prec * precip_norm + w_temp * temp_norm

    out["humidity_score"] = np.clip(humidity, -1.0, 1.0)
    return out


def build_climate_indices_table(
    climate_yearly: pd.DataFrame,
    hist_weather: pd.DataFrame,
) -> pd.DataFrame:
    """Run the full processed climate-table construction from notebook dataframes."""
    filled = fill_precipitation_from_weather_text(climate_yearly, hist_weather)
    with_z = add_global_z_scores(filled)
    with_text = add_text_scores(with_z, hist_weather)
    return add_humidity_score(with_text)


def build_painting_climate_series_global(
    climate_yearly_z: pd.DataFrame,
    painting_year: int,
    start_year: int = START_YEAR,
    end_year: int = END_YEAR,
) -> pd.DataFrame:
    """Build the relative index series for one painting on the global timeline."""
    if painting_year < start_year or painting_year > end_year:
        raise ValueError(f"Painting year {painting_year} outside [{start_year}, {end_year}]")

    ts = climate_yearly_z[
        (climate_yearly_z["year"] >= start_year) & (climate_yearly_z["year"] <= end_year)
    ].copy()
    if ts.empty:
        raise ValueError("No climate data in the requested global window.")

    for col in ["wind_score", "sun_score", "humidity_score"]:
        if col not in ts.columns:
            ts[col] = 0.0
        ts[col] = ts[col].fillna(0.0)

    row0 = ts[ts["year"] == painting_year]
    if row0.empty:
        raise ValueError(f"No climate data exactly for painting year {painting_year}")

    temp0 = row0["temp_z_clipped"].iloc[0]
    prec0 = row0["prec_z_clipped"].iloc[0]
    wind0 = row0["wind_score"].iloc[0]
    sun0 = row0["sun_score"].iloc[0]
    hum0 = row0["humidity_score"].iloc[0]

    ts["temp_rel"] = ts["temp_z_clipped"] - temp0
    ts["prec_rel"] = ts["prec_z_clipped"] - prec0
    ts["wind_rel"] = ts["wind_score"] - wind0
    ts["sun_rel"] = ts["sun_score"] - sun0
    ts["hum_rel"] = ts["humidity_score"] - hum0

    ts["heat_index"] = np.tanh(ts["temp_rel"] / 2.5).clip(-1.0, 1.0)
    ts["wet_index"] = np.tanh(ts["prec_rel"] / 2.5).clip(-1.0, 1.0)
    ts["wind_index"] = np.tanh(ts["wind_rel"] / 1.5).clip(-1.0, 1.0)
    ts["sun_index"] = np.tanh(ts["sun_rel"] / 1.5).clip(-1.0, 1.0)
    ts["humidity_index"] = np.tanh(ts["hum_rel"] / 1.5).clip(-1.0, 1.0)

    cols_keep = [
        "year",
        "temp_z_clipped",
        "prec_z_clipped",
        "wind_score",
        "sun_score",
        "humidity_score",
        "heat_index",
        "wet_index",
        "wind_index",
        "sun_index",
        "humidity_index",
    ]
    return ts[[c for c in cols_keep if c in ts.columns]].reset_index(drop=True)

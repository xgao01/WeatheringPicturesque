"""Image transformations driven by climate indices."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def apply_temperature_hsv(h, s, v, heat_index):
    """Temperature shifts global hue/saturation while leaving value unchanged."""
    heat = float(heat_index)
    if abs(heat) < 1e-4:
        return h, s, v

    hue_shift = 0.015 * heat
    h_out = (h + hue_shift) % 1.0

    sat_delta = 0.08 * heat
    s_target = np.clip(s + sat_delta, 0.15, 0.85)
    alpha = np.clip(0.15 * abs(heat), 0.0, 0.15)

    s_out = s * (1.0 - alpha) + s_target * alpha
    s_out = np.clip(s_out, 0.15, 0.85)

    return h_out, s_out, v


def apply_temperature_crackle_rgb(rgb, seg_masks, heat_index, rng=None):
    """Add heat-driven crackle noise to ground regions when heat is above baseline."""
    heat = float(heat_index)
    if heat <= 0:
        return rgb

    if rng is None:
        rng = np.random.default_rng()

    ground = seg_masks.get("ground", None)
    if ground is None:
        return rgb

    region = (ground > 0).astype(np.float32)[..., None]
    noise = rng.normal(0.0, 5 * heat, size=rgb.shape).astype(np.float32)
    return np.clip(rgb + noise * region, 0, 255)


def apply_precipitation_rain_noise_rgb(rgb, seg_masks, wet_index, rng=None):
    """Add rain-like vertical streak noise in wetter-than-baseline years."""
    wet_pos = max(float(wet_index), 0.0)
    if wet_pos <= 0.0:
        return rgb

    if rng is None:
        rng = np.random.default_rng()

    height, width, _ = rgb.shape
    sky = seg_masks.get("sky", None)
    sky_m = np.zeros((height, width, 1), dtype=np.float32)
    if sky is not None:
        sky_m = sky.astype(np.float32)[..., None]

    base_noise = rng.normal(0.0, 6 * wet_pos, size=(height, width, 1)).astype(np.float32)
    streak = base_noise.copy()
    k = 2
    for dy in range(1, k + 1):
        streak += np.roll(base_noise, shift=-dy, axis=0)
    streak /= k + 1

    streak *= 0.6 + 1.5 * sky_m
    streak_rgb = np.repeat(streak, 3, axis=2)

    alpha = 0.35 * wet_pos
    rgb_out = rgb * (1.0 - alpha) + (rgb + streak_rgb) * alpha
    return np.clip(rgb_out, 0, 255)


def apply_precipitation_hsv(h, s, v, seg_masks, wet_index):
    """Map wet/dry years into local ground, vegetation, and water color changes."""
    wet = float(wet_index)
    if wet == 0.0:
        return h, s, v

    wet_pos = max(wet, 0.0)
    wet_neg = max(-wet, 0.0)
    height, width = h.shape

    def get_mask(name):
        mask = seg_masks.get(name, None)
        if mask is None:
            return np.zeros((height, width, 1), dtype=np.float32)
        return mask.astype(np.float32)[..., None]

    ground_m = get_mask("ground")
    veg_m = get_mask("vegetation")
    water_m = get_mask("water")

    h_out = h.copy()
    s_out = s.copy()
    v_out = v.copy()

    def blend_channel(orig, modified, mask, blend_strength):
        m = mask[..., 0] if mask.ndim == 3 else mask
        alpha = blend_strength * m
        return orig * (1.0 - alpha) + modified * alpha

    if wet_pos > 0.0:
        v_ground = np.clip(v_out * (1.0 - 0.05 * wet_pos), 0.0, 1.0)
        s_ground = np.clip(s_out * (1.0 + 0.01 * wet_pos), 0.0, 1.0)
        v_out = blend_channel(v_out, v_ground, ground_m, blend_strength=0.1)
        s_out = blend_channel(s_out, s_ground, ground_m, blend_strength=0.1)

        h_veg = h_out * (1.0 - 0.05 * wet_pos) + 0.33 * (0.05 * wet_pos)
        s_target_veg = np.clip(s_out + 0.06 * wet_pos, 0.15, 0.85)
        h_out = blend_channel(h_out, h_veg, veg_m, blend_strength=0.4)
        s_out = blend_channel(s_out, s_target_veg, veg_m, blend_strength=0.5)

        v_water = np.clip(v_out * (1.0 + 0.08 * wet_pos), 0.0, 1.0)
        s_water = np.clip(s_out * (1.0 - 0.08 * wet_pos), 0.0, 1.0)
        v_out = blend_channel(v_out, v_water, water_m, blend_strength=0.3)
        s_out = blend_channel(s_out, s_water, water_m, blend_strength=0.3)

    if wet_neg > 0.0:
        v_ground = np.clip(v_out * (1.0 + 0.08 * wet_neg), 0.0, 1.0)
        s_ground = np.clip(s_out * (1.0 - 0.08 * wet_neg), 0.0, 1.0)
        v_out = blend_channel(v_out, v_ground, ground_m, blend_strength=0.3)
        s_out = blend_channel(s_out, s_ground, ground_m, blend_strength=0.3)

        s_veg = np.clip(s_out * (1.0 - 0.12 * wet_neg), 0.0, 1.0)
        s_out = blend_channel(s_out, s_veg, veg_m, blend_strength=0.6)

        v_water = np.clip(v_out * (1.0 - 0.06 * wet_neg), 0.0, 1.0)
        s_water = np.clip(s_out * (1.0 + 0.06 * wet_neg), 0.0, 1.0)
        v_out = blend_channel(v_out, v_water, water_m, blend_strength=0.3)
        s_out = blend_channel(s_out, s_water, water_m, blend_strength=0.3)

    ground = seg_masks.get("ground")
    if ground is not None:
        gm = ground.astype(np.float32)
        if gm.ndim == 3:
            gm = gm[..., 0]
        v_out = v_out * (1.0 - gm) + np.maximum(v_out, 0.18) * gm

    return np.mod(h_out, 1.0), np.clip(s_out, 0.0, 0.85), np.clip(v_out, 0.0, 0.95)


def apply_humidity_rgb(rgb, seg_masks, humidity_index, rng=None):
    """Humidity hazes/softens positive years and sharpens dry negative years."""
    hum = float(humidity_index)
    if abs(hum) < 1e-4:
        return rgb

    height, width, _ = rgb.shape
    sky = seg_masks.get("sky", None)
    if sky is None:
        sky_m = np.zeros((height, width, 1), dtype=np.float32)
    else:
        sky_m = sky.astype(np.float32)
        if sky_m.ndim == 2:
            sky_m = sky_m[..., None]

    rgb_uint8 = np.clip(rgb, 0, 255).astype(np.uint8)

    if hum > 0.0:
        max_kernel = 9
        k = int(1 + hum * (max_kernel - 1))
        if k % 2 == 0:
            k += 1
        k = max(3, k)

        rgb_blur = cv2.GaussianBlur(rgb_uint8, (k, k), 0).astype(np.float32)
        rgb_sky = rgb * (1.0 - hum * sky_m) + rgb_blur * (hum * sky_m)

        gray = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        edges_dil = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
        edge_mask = (edges_dil > 0).astype(np.float32)[..., None]
        edge_alpha = 0.4 * hum * edge_mask

        return rgb_sky * (1.0 - edge_alpha) + rgb_blur * edge_alpha

    hum_neg = -hum
    rgb_blur_small = cv2.GaussianBlur(rgb_uint8, (3, 3), 0).astype(np.float32)
    high_freq = rgb.astype(np.float32) - rgb_blur_small

    gray = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    edges_dil = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    edge_mask = (edges_dil > 0).astype(np.float32)[..., None]

    sharpen = rgb + (0.7 * hum_neg) * high_freq * (0.5 + 0.5 * edge_mask)
    return np.clip(sharpen, 0, 255).astype(np.float32)


def apply_wind_rgb(rgb, seg_masks, wind_index, rng=None):
    """Wind blurs sky/vegetation/water; calm years lightly sharpen those regions."""
    wind = float(wind_index)
    if abs(wind) < 1e-3:
        return rgb

    height, width, _ = rgb.shape

    def get_mask(name):
        mask = seg_masks.get(name, None)
        if mask is None:
            return np.zeros((height, width), dtype=np.float32)
        mask = mask.astype(np.float32)
        if mask.ndim == 3:
            mask = mask[..., 0]
        return mask

    affected_m = np.clip(get_mask("sky") + get_mask("vegetation") + get_mask("water"), 0.0, 1.0)
    if np.all(affected_m == 0):
        return rgb

    rgb_uint8 = np.clip(rgb, 0, 255).astype(np.uint8)

    if wind > 0:
        mag = min(1.0, wind)
        k = int(3 + mag * (17 - 3))
        if k % 2 == 0:
            k += 1

        kernel = np.zeros((1, k), np.float32)
        kernel[0, :] = 1.0 / k

        blurred = np.zeros_like(rgb_uint8, dtype=np.float32)
        for channel in range(3):
            blurred[..., channel] = cv2.filter2D(
                rgb_uint8[..., channel].astype(np.float32),
                -1,
                kernel,
            )

        alpha = 0.6 * mag * affected_m[..., None]
        return np.clip(rgb * (1.0 - alpha) + blurred * alpha, 0, 255).astype(np.float32)

    mag = min(1.0, -wind)
    rgb_blur = cv2.GaussianBlur(rgb_uint8, (5, 5), 0).astype(np.float32)
    detail = rgb.astype(np.float32) - rgb_blur
    sharpened = rgb + 0.4 * mag * detail

    alpha = 0.4 * mag * affected_m[..., None]
    return np.clip(rgb * (1.0 - alpha) + sharpened * alpha, 0, 255).astype(np.float32)


def apply_sunlight_hsv(h, s, v, seg_masks, sun_index):
    """Sunlight brightens/saturates sunny years and dulls overcast years."""
    sun = float(sun_index)
    if abs(sun) < 1e-3:
        return h, s, v

    height, width = h.shape

    def get_mask(name):
        mask = seg_masks.get(name, None)
        if mask is None:
            return np.zeros((height, width), dtype=np.float32)
        mask = mask.astype(np.float32)
        if mask.ndim == 3:
            mask = mask[..., 0]
        return mask

    sky_m = get_mask("sky")
    water_m = get_mask("water")
    land_m = np.clip(get_mask("ground") + get_mask("vegetation"), 0.0, 1.0)

    h_out = h.copy()
    s_out = np.clip(s.copy() * (1.0 + 0.01 * sun), 0.0, 1.0)
    v_out = np.clip(v.copy() * (1.0 + 0.04 * sun), 0.0, 1.0)

    sky_mag = np.clip(abs(sun), 0.0, 1.0)
    if sun > 0:
        sky_v_factor = 1.0 + 0.10 * sun
        sky_s_factor = 1.0 + 0.07 * sun
    else:
        sky_v_factor = 1.0 + 0.20 * sun
        sky_s_factor = 1.0 + 0.20 * sun

    sky_alpha = 0.6 * sky_mag * sky_m
    v_sky = np.clip(v_out * sky_v_factor, 0.0, 1.0)
    s_sky = np.clip(s_out * sky_s_factor, 0.0, 1.0)
    v_out = v_out * (1.0 - sky_alpha) + v_sky * sky_alpha
    s_out = s_out * (1.0 - sky_alpha) + s_sky * sky_alpha

    water_v_factor = 1.0 + 0.10 * sun
    water_s_factor = 1.0 + 0.10 * sun
    water_alpha = 0.5 * np.clip(abs(sun), 0.0, 1.0) * water_m
    v_water = np.clip(v_out * water_v_factor, 0.0, 1.0)
    s_water = np.clip(s_out * water_s_factor, 0.0, 1.0)
    v_out = v_out * (1.0 - water_alpha) + v_water * water_alpha
    s_out = s_out * (1.0 - water_alpha) + s_water * water_alpha

    if np.any(land_m > 0):
        if sun > 0:
            land_v_factor = 1.0 + 0.08 * sun
            land_s_factor = 1.0 + 0.06 * sun
        else:
            land_v_factor = 1.0 + 0.06 * sun
            land_s_factor = 1.0 + 0.08 * sun

        land_alpha = 0.4 * np.clip(abs(sun), 0.0, 1.0) * land_m
        v_land = np.clip(v_out * land_v_factor, 0.0, 1.0)
        s_land = np.clip(s_out * land_s_factor, 0.0, 1.0)
        v_out = v_out * (1.0 - land_alpha) + v_land * land_alpha
        s_out = s_out * (1.0 - land_alpha) + s_land * land_alpha

    return h_out, np.clip(s_out, 0.0, 1.0), np.clip(v_out, 0.0, 1.0)


def transform_weather(
    img,
    seg_masks,
    heat_index=None,
    wet_index=None,
    humidity_index=None,
    wind_index=None,
    sun_index=None,
    noise_seed=None,
    hsv_orig=None,
    preserve_ground_strength=0.25,
):
    """Apply all active environmental forces to a single image in one pass."""
    arr = np.array(img).astype(np.uint8)
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV).astype(np.float32)

    h = hsv[..., 0] / 255.0
    s = hsv[..., 1] / 255.0
    v = hsv[..., 2] / 255.0

    rng = np.random.default_rng(noise_seed)

    if heat_index is not None:
        h, s, v = apply_temperature_hsv(h, s, v, heat_index)
    if sun_index is not None:
        h, s, v = apply_sunlight_hsv(h, s, v, seg_masks, sun_index)
    if wet_index is not None:
        h, s, v = apply_precipitation_hsv(h, s, v, seg_masks, wet_index)

    hsv_out = np.zeros_like(hsv)
    hsv_out[..., 0] = (h % 1.0) * 255.0
    hsv_out[..., 1] = np.clip(s, 0.0, 1.0) * 255.0
    hsv_out[..., 2] = np.clip(v, 0.0, 1.0) * 255.0

    rgb = cv2.cvtColor(hsv_out.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)

    if heat_index is not None:
        rgb = apply_temperature_crackle_rgb(rgb, seg_masks, heat_index, rng=rng)
    if wet_index is not None:
        rgb = apply_precipitation_rain_noise_rgb(rgb, seg_masks, wet_index, rng=rng)
    if humidity_index is not None:
        rgb = apply_humidity_rgb(rgb, seg_masks, humidity_index, rng=rng)
    if wind_index is not None:
        rgb = apply_wind_rgb(rgb, seg_masks, wind_index, rng=rng)

    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))

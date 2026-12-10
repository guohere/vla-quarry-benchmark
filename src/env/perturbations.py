"""Synthetic harsh-environment outdoor camera degradations and training augmentations.

Supports evaluation modes:
- ``clean``: untouched RGB frame
- ``dust_haze``: alpha-blended tan particulate dust overlay + Gaussian blur + contrast loss
- ``low_light``: gamma darkening + low-light sensor grain + slight glare spot
- ``cam_jitter``: random translation / micro-crop + slight tilt simulating cab vibration

Also provides ``apply_training_augmentation`` for domain-randomized VLA fine-tuning.
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

PERTURB_MODES = ("clean", "dust_haze", "low_light", "cam_jitter")
WEATHER_MODES = (
    "clean",
    "dust_haze",
    "dense_dust",
    "low_light",
    "dust_low_light",
    "cam_jitter",
)


def _apply_dust_haze(
    image: np.ndarray,
    rng: np.random.Generator,
    severity: float = 1.0,
) -> np.ndarray:
    """Simulate airborne quarry dust/haze with particulate veil and optical blur."""
    img = image.astype(np.float32)
    h, w, _ = img.shape

    # Mild optical blur from suspended particulates
    ksize = 3 if severity < 0.8 else 5
    blurred = cv2.GaussianBlur(img, (ksize, ksize), sigmaX=0.9 * severity)

    # Low-frequency cloud mask + fine sand grain noise
    coarse = rng.normal(loc=0.55, scale=0.22, size=(max(4, h // 16), max(4, w // 16))).astype(
        np.float32
    )
    coarse = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC)
    fine = rng.normal(loc=0.0, scale=0.08, size=(h, w)).astype(np.float32)
    # Denser dust near bottom of frame (closer to scoop & ground)
    vertical_grad = np.linspace(0.65, 1.15, h, dtype=np.float32)[:, None]
    alpha = np.clip((coarse + fine) * vertical_grad * 0.42 * severity, 0.08, 0.65)[..., None]

    # Warm sandy/tan quarry dust color (RGB)
    dust_rgb = np.array([196.0, 174.0, 142.0], dtype=np.float32)[None, None, :]
    out = blurred * (1.0 - alpha) + dust_rgb * alpha

    # Subtle particulate specks
    specks = rng.normal(0.0, 4.5 * severity, size=img.shape).astype(np.float32)
    return np.clip(out + specks, 0.0, 255.0).astype(np.uint8)


def _apply_low_light(
    image: np.ndarray,
    rng: np.random.Generator,
    severity: float = 1.0,
) -> np.ndarray:
    """Simulate unlit night-shift quarry lighting with non-invertible exposure clipping & ISO noise."""
    img = image.astype(np.float32) / 255.0

    # Severe night-shift underexposure + gamma crush so dark regions quantize into noise floor
    gamma = 1.0 + 1.60 * severity
    gain = max(0.08, 1.0 - 0.86 * severity)
    dark = np.power(np.clip(img, 0.0, 1.0), gamma) * gain

    # Optional harsh localized cab work-light glare spot in upper third
    h, w, _ = img.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    gx = rng.uniform(0.15, 0.85) * w
    gy = rng.uniform(0.05, 0.30) * h
    dist2 = ((xx - gx) ** 2 + (yy - gy) ** 2) / ((0.28 * w) ** 2)
    glare = (0.18 * severity) * np.exp(-dist2)[..., None]
    glare_color = np.array([1.0, 0.94, 0.82], dtype=np.float32)[None, None, :]

    # Strong ISO sensor read/shot noise (destroys low-level SNR irreversibly after uint8 clip)
    noise = rng.normal(0.0, 0.058 * severity, size=img.shape).astype(np.float32)
    out = np.clip(dark + glare * glare_color + noise, 0.0, 1.0)
    return (out * 255.0).astype(np.uint8)


def _apply_cam_jitter(
    image: np.ndarray,
    rng: np.random.Generator,
    severity: float = 1.0,
) -> np.ndarray:
    """Simulate heavy machinery cab vibration via random crop/translation and slight rotation."""
    h, w, _ = image.shape
    max_shift = max(2, int(round(12 * severity)))
    dx = float(rng.uniform(-max_shift, max_shift))
    dy = float(rng.uniform(-max_shift, max_shift))
    angle = float(rng.uniform(-2.8 * severity, 2.8 * severity))
    scale = float(rng.uniform(1.03, 1.03 + 0.06 * severity))

    mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, scale)
    mat[0, 2] += dx
    mat[1, 2] += dy
    warped = cv2.warpAffine(
        image,
        mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    return warped


def _apply_dense_dust(
    image: np.ndarray,
    rng: np.random.Generator,
    severity: float = 1.0,
) -> np.ndarray:
    """Simulate a blinding quarry dust storm with non-invertible Mie scattering & opaque plumes."""
    img = image.astype(np.float32)
    h, w, _ = img.shape

    ksize = 11 if severity < 0.8 else 15
    blurred = cv2.GaussianBlur(img, (ksize, ksize), sigmaX=4.5 * severity)

    coarse = rng.normal(loc=0.95, scale=0.10, size=(max(4, h // 10), max(4, w // 10))).astype(
        np.float32
    )
    coarse = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC)
    fine = rng.normal(loc=0.0, scale=0.07, size=(h, w)).astype(np.float32)
    vertical_grad = np.linspace(0.92, 1.12, h, dtype=np.float32)[:, None]
    # Dense plumes saturate alpha -> 1.0 so BatchNorm cannot linearly invert the veil
    alpha = np.clip((coarse + fine) * vertical_grad * 0.98 * severity, 0.84, 0.998)[..., None]

    # Slightly randomized tan quarry dust color per frame
    dust_rgb = np.array(
        [
            rng.uniform(182.0, 204.0),
            rng.uniform(160.0, 182.0),
            rng.uniform(128.0, 150.0),
        ],
        dtype=np.float32,
    )[None, None, :]
    out = blurred * (1.0 - alpha) + dust_rgb * alpha
    specks = rng.normal(0.0, 15.0 * severity, size=img.shape).astype(np.float32)
    return np.clip(out + specks, 0.0, 255.0).astype(np.uint8)


def apply_visual_perturbation(
    image: np.ndarray,
    mode: str = "clean",
    rng: Optional[np.random.Generator] = None,
    severity: float = 1.0,
) -> np.ndarray:
    """Apply a named visual perturbation to an ``(H, W, 3)`` uint8 RGB image."""
    if mode not in WEATHER_MODES:
        raise ValueError(f"Unknown perturb_mode={mode!r}. Expected one of {WEATHER_MODES}.")
    if mode == "clean":
        return image

    rng = rng if rng is not None else np.random.default_rng()
    if mode == "dust_haze":
        return _apply_dust_haze(image, rng, severity=severity)
    if mode == "dense_dust":
        return _apply_dense_dust(image, rng, severity=severity)
    if mode == "low_light":
        return _apply_low_light(image, rng, severity=severity)
    if mode == "dust_low_light":
        # Apply dust veil first, then night-shift darkening so dust clouds are dark (not sunny tan!)
        dusty = _apply_dense_dust(image, rng, severity=severity * 0.95)
        return _apply_low_light(dusty, rng, severity=min(1.20, severity * 1.05))
    if mode == "cam_jitter":
        return _apply_cam_jitter(image, rng, severity=severity)
    return image


def apply_training_augmentation(
    image: np.ndarray,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Randomized harsh-environment augmentation used when ``--augment-vision`` is enabled.

    Combines random brightness/contrast jitter, Gaussian blur, synthetic dust haze,
    low-light darkening, and cab camera jitter while keeping ~20% of frames clean.
    """
    rng = rng if rng is not None else np.random.default_rng()
    out = image.copy()

    # Keep ~20% clean so baseline indoor/sunny accuracy stays sharp
    if rng.random() < 0.20:
        return out

    # Random brightness & contrast jitter
    if rng.random() < 0.70:
        alpha = float(rng.uniform(0.70, 1.30))
        beta = float(rng.uniform(-24.0, 24.0))
        out = np.clip(out.astype(np.float32) * alpha + beta, 0.0, 255.0).astype(np.uint8)

    # Random synthetic dust haze
    if rng.random() < 0.45:
        out = _apply_dust_haze(out, rng, severity=float(rng.uniform(0.45, 1.15)))

    # Random low-light / glare shift
    if rng.random() < 0.35:
        out = _apply_low_light(out, rng, severity=float(rng.uniform(0.40, 1.05)))

    # Random cab vibration / jitter
    if rng.random() < 0.45:
        out = _apply_cam_jitter(out, rng, severity=float(rng.uniform(0.40, 1.05)))

    # Optional extra Gaussian blur
    if rng.random() < 0.25:
        out = cv2.GaussianBlur(out, (3, 3), sigmaX=float(rng.uniform(0.4, 1.2)))

    return out

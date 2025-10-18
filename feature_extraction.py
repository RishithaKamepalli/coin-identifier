#!/usr/bin/env python3
"""
Shared feature extraction for coin images.
Ensures consistent preprocessing between training and inference.

Design:
- Resize to a fixed size (e.g., 256x256) to avoid size leakage
- Compute features from a centered region and global color/texture
- Avoid including raw height/width/area to reduce dataset-specific bias
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np


FIXED_SIZE = (256, 256)


def _ensure_bgr(image: np.ndarray) -> np.ndarray:
    """Ensure the image is a BGR uint8 array."""
    if image is None:
        return image
    if image.dtype != np.uint8:
        image = image.astype(np.uint8)
    # Assume input is either BGR already or RGB; heuristically convert if
    # channels order likely RGB. Here we won't convert by default; callers
    # should supply BGR when possible.
    return image


def extract_features(image_bgr: np.ndarray) -> Optional[np.ndarray]:
    """Extract a discriminative feature vector from a BGR image.

    Returns a 1D numpy array, or None on failure.
    """
    try:
        if image_bgr is None:
            return None

        img = _ensure_bgr(image_bgr)

        # Resize to fixed size to avoid size leakage
        img_resized = cv2.resize(img, FIXED_SIZE, interpolation=cv2.INTER_AREA)

        # Grayscale + illumination normalization (CLAHE)
        gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)

        h, w = gray.shape
        crop_size = min(h, w) // 3
        cy, cx = h // 2, w // 2
        center_region = gray[
            cy - crop_size // 2: cy + crop_size // 2,
            cx - crop_size // 2: cx + crop_size // 2,
        ]
        if center_region.size == 0:
            return None

        features: list[float] = []

        # Basic statistics (brightness/contrast/variance)
        features.append(float(np.mean(center_region)))
        features.append(float(np.std(center_region)))
        features.append(float(np.var(center_region)))

        # Edge density
        edges = cv2.Canny(center_region, 50, 150)
        features.append(float(np.sum(edges > 0) / edges.size))

        # Texture variation
        features.append(
            float(np.mean(np.abs(np.diff(center_region.flatten()))))
        )

        # Color stats in center region (use BGR channels directly)
        center_color = img_resized[
            cy - crop_size // 2: cy + crop_size // 2,
            cx - crop_size // 2: cx + crop_size // 2,
        ]
        if center_color.size > 0:
            pixels = center_color.reshape(-1, 3)  # B, G, R channels
            means = np.mean(pixels, axis=0)
            stds = np.std(pixels, axis=0)
            features.extend(means.tolist())
            features.extend(stds.tolist())
        else:
            features.extend([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

        # Histogram features (16 bins from center region)
        hist = cv2.calcHist([center_region], [0], None, [16], [0, 256])
        features.extend(hist.flatten().tolist())

        # Shape features: Hu moments (log-scaled with sign preserved)
        m = cv2.moments(center_region)
        hu = cv2.HuMoments(m).flatten()
        hu_safe = []
        for h in hu:
            h = float(h)
            if h == 0:
                hu_safe.append(0.0)
            else:
                hu_safe.append(-np.sign(h) * np.log10(abs(h)))
        features.extend(hu_safe)

        # Texture features: Local Binary Pattern (LBP) histogram (256 bins)
        # Fast vectorized 8-neighbour LBP (radius=1)
        g = center_region
        c = g[1:-1, 1:-1]
        codes = np.zeros_like(c, dtype=np.uint16)
        # Define neighbours and weights
        shifts = [
            (slice(0, -2), slice(0, -2), 1),   # top-left
            (slice(0, -2), slice(1, -1), 2),   # top
            (slice(0, -2), slice(2, None), 4),  # top-right
            (slice(1, -1), slice(2, None), 8),  # right
            (slice(2, None), slice(2, None), 16),  # bottom-right
            (slice(2, None), slice(1, -1), 32),    # bottom
            (slice(2, None), slice(0, -2), 64),    # bottom-left
            (slice(1, -1), slice(0, -2), 128),     # left
        ]
        for rs, cs, w in shifts:
            neigh = g[rs, cs]
            codes |= (neigh >= c).astype(np.uint16) * w
        lbp_hist, _ = np.histogram(codes, bins=256, range=(0, 256))
        lbp_hist = lbp_hist.astype(np.float32)
        s = float(lbp_hist.sum())
        if s > 0:
            lbp_hist /= s
        features.extend(lbp_hist.astype(float).tolist())

        # Return as numpy array
        return np.array(features, dtype=float)

    except Exception:
        return None


def extract_features_from_path(image_path: Path | str) -> Optional[np.ndarray]:
    image = cv2.imread(str(image_path))
    return extract_features(image)

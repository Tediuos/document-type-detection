"""Preprocessing helpers for prithivMLmods/Document-Type-Detection.

The images are grayscale documents stored as RGB through matplotlib's viridis
colormap (yellow = paper, purple = ink). `viridis_to_gray` inverts the colormap
with a precomputed 32x32x32 RGB lookup table, so converting an image is array
indexing only. Off-palette pixels (e.g. compression artifacts at ink edges) are
mapped to the nearest viridis entry like every other pixel.
"""
import numpy as np
from matplotlib import colormaps
from PIL import Image

# viridis palette: 256 RGB entries in 0-255, entry 0 = dark purple, entry 255 = yellow
VIRIDIS_RGB = (colormaps['viridis'](np.arange(256))[:, :3] * 255).astype(np.float32)

LUT_BITS = 5                    # 32 levels per channel
LUT_LEVELS = 1 << LUT_BITS      # 32
LUT_SHIFT = 8 - LUT_BITS        # each LUT cell covers 8 values per channel
_CHUNK = 4096


def _nearest_viridis(rgb_points):
    # Nearest viridis entry and Euclidean RGB distance for an (N, 3) float array, in chunks
    nearest = np.empty(len(rgb_points), dtype=np.uint8)
    distance = np.empty(len(rgb_points), dtype=np.float32)
    for start in range(0, len(rgb_points), _CHUNK):
        chunk = rgb_points[start:start + _CHUNK]
        squared = ((chunk[:, None, :] - VIRIDIS_RGB[None, :, :]) ** 2).sum(axis=-1)
        nearest[start:start + _CHUNK] = squared.argmin(axis=1)
        distance[start:start + _CHUNK] = np.sqrt(squared.min(axis=1))
    return nearest, distance


def _build_lookup_tables():
    # One entry per LUT cell, evaluated at the cell centre
    centres = (np.arange(LUT_LEVELS) << LUT_SHIFT) + ((1 << LUT_SHIFT) - 1) / 2
    r, g, b = np.meshgrid(centres, centres, centres, indexing='ij')
    grid = np.stack([r, g, b], axis=-1).reshape(-1, 3).astype(np.float32)
    return _nearest_viridis(grid)


# Flat tables indexed by (r >> 3) * 1024 + (g >> 3) * 32 + (b >> 3)
GRAY_LUT, DISTANCE_LUT = _build_lookup_tables()


def _as_rgb_array(img):
    # PIL image or HxWx3 uint8 array -> HxWx3 uint8 array
    if isinstance(img, Image.Image):
        return np.asarray(img.convert('RGB'))
    rgb = np.asarray(img)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError(f'expected an HxWx3 uint8 array, got shape {rgb.shape} and dtype {rgb.dtype}')
    return rgb


def _lut_index(rgb):
    # Flat LUT index for every pixel of an HxWx3 uint8 array
    quantized = (rgb >> LUT_SHIFT).astype(np.int32)
    return (quantized[..., 0] << (2 * LUT_BITS)) | (quantized[..., 1] << LUT_BITS) | quantized[..., 2]


def viridis_to_gray(img, return_distance=False):
    """Invert the viridis colormap: return an HxW uint8 grayscale (0 = ink, 255 = paper).

    img: PIL image or HxWx3 uint8 RGB array.
    return_distance: also return the HxW float32 RGB distance to the nearest viridis
    entry, measured from the LUT cell centre (approximate, error up to ~7).
    """
    index = _lut_index(_as_rgb_array(img))
    gray = GRAY_LUT[index]
    if return_distance:
        return gray, DISTANCE_LUT[index]
    return gray


def viridis_distance_exact(img, step=1):
    """Exact RGB distance of each pixel to the nearest viridis entry (flat float32 array).

    step: keep every step-th pixel, to bound the cost on large images.
    """
    pixels = _as_rgb_array(img).reshape(-1, 3)[::step].astype(np.float32)
    return _nearest_viridis(pixels)[1]


def upscale_gray(gray, scale=2):
    """Upscale an HxW uint8 grayscale by an integer factor (bicubic)."""
    height, width = gray.shape
    resized = Image.fromarray(gray).resize((width * scale, height * scale), Image.BICUBIC)
    return np.asarray(resized)


def otsu_threshold(gray):
    """Otsu threshold of an HxW uint8 grayscale: the level that maximises between-class variance."""
    histogram = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    probability = histogram / histogram.sum()
    weight_low = np.cumsum(probability)
    cumulative_mean = np.cumsum(probability * np.arange(256))
    total_mean = cumulative_mean[-1]
    with np.errstate(divide='ignore', invalid='ignore'):
        between = (total_mean * weight_low - cumulative_mean) ** 2 / (weight_low * (1 - weight_low))
    return int(np.argmax(np.nan_to_num(between, nan=0.0, posinf=0.0, neginf=0.0)))


def binarize_otsu(gray):
    """Binarize an HxW uint8 grayscale with Otsu: 0 = ink, 255 = paper."""
    return np.where(gray > otsu_threshold(gray), 255, 0).astype(np.uint8)

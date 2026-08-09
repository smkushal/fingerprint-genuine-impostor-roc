"""
Synthetic fingerprint dataset generator.

This assignment calls for either (a) self-collecting fingerprint photos from
10+ real people, or (b) downloading the SOCOFing dataset from Kaggle. Neither
is possible for an automated agent running in this environment (no camera, no
human subjects, no interactive Kaggle login). To still exercise the full
pipeline end-to-end, this script synthesizes a stand-in dataset with the same
properties a real one would have:

  - Each person has a unique underlying ridge pattern (unique RNG seed).
  - Each capture of that person is the SAME base pattern distorted by a small
    rotation/translation/scale plus sensor noise, blur and JPEG compression,
    the way multiple real photos of the same finger would vary.
  - Different people get statistically independent patterns.

The output layout (data/person_XX/capture_Y.jpg) is exactly what
collect_scores.py expects from a real dataset, so swapping in real photos or
the real SOCOFing images later requires no code changes -- just replace the
contents of data/.
"""

import numpy as np
import cv2
from pathlib import Path

IMAGE_SIZE = 256
N_PEOPLE = 20
N_CAPTURES = 5
OUTPUT_DIR = Path(__file__).parent / "data"
BASE_SEED = 20260809


def _smooth_random_field(rng, size, grid):
    coarse = rng.normal(size=(grid, grid)).astype(np.float32)
    field = cv2.resize(coarse, (size, size), interpolation=cv2.INTER_CUBIC)
    field -= field.min()
    field /= (field.max() - field.min() + 1e-8)
    return field


def generate_base_pattern(person_seed, size=IMAGE_SIZE):
    """A unique curved ridge-flow texture (loop/whorl style) standing in for one person's fingerprint.

    Ridges are modeled as iso-phase contours of a field built around a random
    "core" point, the way real fingerprint ridge flow circles a core/delta
    singularity. This gives curved, non-repeating ridge lines instead of a
    mechanical grid, plus a subtle high-frequency component so ORB has
    corner-like features to latch onto (standing in for pores/minutiae).
    """
    rng = np.random.default_rng(person_seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)

    cx = size / 2 + rng.uniform(-25, 25)
    cy = size / 2 + rng.uniform(-25, 25)
    rotation = rng.uniform(0, np.pi)
    ellipticity = rng.uniform(0.75, 1.3)

    dx = xx - cx
    dy = yy - cy
    dxr = dx * np.cos(rotation) + dy * np.sin(rotation)
    dyr = -dx * np.sin(rotation) + dy * np.cos(rotation)
    r = np.sqrt(dxr**2 + (dyr / ellipticity) ** 2)
    theta = np.arctan2(dyr, dxr)

    freq = rng.uniform(0.09, 0.13)
    k_spiral = int(rng.choice([-3, -2, -1, 1, 2, 3]))

    warp = _smooth_random_field(rng, size, grid=int(rng.integers(5, 8)))
    warp = (warp - 0.5) * rng.uniform(2.0, 4.0)

    phase = 2 * np.pi * freq * r + k_spiral * theta + warp
    pattern = np.sin(phase)

    micro_mult = rng.uniform(2.0, 3.0)
    micro = np.sin(micro_mult * phase + rng.uniform(0, 2 * np.pi))
    pattern = pattern * 0.82 + micro * 0.18

    pattern -= pattern.min()
    pattern /= (pattern.max() - pattern.min() + 1e-8)
    return pattern.astype(np.float32)


def add_synthetic_minutiae(pattern, rng, size=IMAGE_SIZE, n_minutiae=32):
    """Overlay small fixed-position marks standing in for ridge endings/bifurcations.

    Real fingerprint matchers key off minutiae (point features), not the bulk
    ridge texture, which alone is too self-similar (any ring of a spiral looks
    like any other) for a local descriptor to discriminate people reliably.
    These marks give ORB stable, spatially-distinctive anchors per person,
    the same way real minutiae would.
    """
    marked = pattern.copy()
    margin = size // 8
    for _ in range(n_minutiae):
        x = int(rng.integers(margin, size - margin))
        y = int(rng.integers(margin, size - margin))
        angle = rng.uniform(0, np.pi)
        length = int(rng.integers(5, 10))
        dx = int(round(np.cos(angle) * length))
        dy = int(round(np.sin(angle) * length))
        color = 1.0 if rng.random() > 0.5 else 0.0
        cv2.line(marked, (x - dx, y - dy), (x + dx, y + dy), color, 1, cv2.LINE_AA)
    return marked


def render_capture(base_pattern, rng, size=IMAGE_SIZE):
    """One simulated photo of the same finger: geometric jitter + noise + blur."""
    angle = rng.uniform(-8, 8)
    tx, ty = rng.uniform(-8, 8, size=2)
    scale = rng.uniform(0.95, 1.05)

    center = (size / 2, size / 2)
    M = cv2.getRotationMatrix2D(center, angle, scale)
    M[0, 2] += tx
    M[1, 2] += ty
    warped = cv2.warpAffine(base_pattern, M, (size, size), borderMode=cv2.BORDER_REFLECT)

    img = warped * 255.0
    img = img + rng.normal(0, rng.uniform(4, 9), size=(size, size))

    contrast = rng.uniform(0.85, 1.15)
    brightness = rng.uniform(-15, 15)
    img = img * contrast + brightness
    img = np.clip(img, 0, 255).astype(np.uint8)

    ksize = int(rng.choice([1, 1, 3, 3, 5]))
    if ksize > 1:
        img = cv2.GaussianBlur(img, (ksize, ksize), 0)

    return img


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    master_rng = np.random.default_rng(BASE_SEED)
    total = 0

    for person_idx in range(1, N_PEOPLE + 1):
        person_dir = OUTPUT_DIR / f"person_{person_idx:02d}"
        person_dir.mkdir(exist_ok=True)

        person_seed = int(master_rng.integers(0, 2**31 - 1))
        base = generate_base_pattern(person_seed)
        base = add_synthetic_minutiae(base, np.random.default_rng(person_seed + 1))
        capture_rng = np.random.default_rng(person_seed + 999)

        for cap_idx in range(1, N_CAPTURES + 1):
            img = render_capture(base, capture_rng)
            out_path = person_dir / f"capture_{cap_idx}.jpg"
            cv2.imwrite(str(out_path), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            total += 1

    print(f"Generated {N_PEOPLE} people x {N_CAPTURES} captures = {total} images in '{OUTPUT_DIR}/'")


if __name__ == "__main__":
    main()

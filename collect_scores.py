"""
Part B: Genuine / impostor fingerprint score collection.

Loads every person's captures from a data/person_XX/capture_Y.jpg tree,
extracts an ORB feature descriptor per image, scores every genuine pair
(same person, different captures) and every impostor pair (different
people), and writes the results to scores.json.

Usage:
    python collect_scores.py [--data-dir data] [--output scores.json]
"""

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

MATCHER_DESCRIPTION = (
    "ORB (Oriented FAST and Rotated BRIEF) keypoint descriptors (nfeatures=200, "
    "fastThreshold=35), matched with brute-force Hamming distance + Lowe's ratio "
    "test (threshold 0.75); raw similarity = good_matches / min(n_keypoints_A, "
    "n_keypoints_B). Raw scores are then min-max normalized across the full "
    "genuine+impostor pool so they span [0, 1] -- a standard biometric score-"
    "normalization step. Normalization is monotonic, so it changes threshold "
    "values but not the ROC curve shape, AUC, or EER."
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def load_people(data_dir: Path) -> dict[str, list[Path]]:
    people = {}
    for person_dir in sorted(data_dir.iterdir()):
        if not person_dir.is_dir():
            continue
        images = sorted(p for p in person_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
        if images:
            people[person_dir.name] = images
    return people


def extract_features(image_path: Path, orb):
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")
    img = cv2.equalizeHist(img)
    keypoints, descriptors = orb.detectAndCompute(img, None)
    return keypoints, descriptors


def similarity_score(feat_a, feat_b, ratio_thresh: float = 0.75) -> float:
    kp_a, des_a = feat_a
    kp_b, des_b = feat_b
    if des_a is None or des_b is None or len(des_a) < 2 or len(des_b) < 2:
        return 0.0

    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    matches = bf.knnMatch(des_a, des_b, k=2)

    good = [m for m, n in matches if m.distance < ratio_thresh * n.distance]
    denom = min(len(kp_a), len(kp_b))
    if denom == 0:
        return 0.0
    return float(min(len(good) / denom, 1.0))


def main():
    parser = argparse.ArgumentParser(description="Collect genuine/impostor fingerprint match scores.")
    parser.add_argument("--data-dir", default="data", help="Root folder of person_XX/capture_Y.jpg images")
    parser.add_argument("--output", default="scores.json", help="Output JSON path")
    parser.add_argument("--n-features", type=int, default=200, help="Max ORB features per image")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.is_dir():
        print(f"ERROR: data directory '{data_dir}' not found.", file=sys.stderr)
        print("Run generate_synthetic_data.py first, or point --data-dir at your own dataset.", file=sys.stderr)
        sys.exit(1)

    people = load_people(data_dir)
    if len(people) < 2:
        print(f"ERROR: need at least 2 people with images under '{data_dir}', found {len(people)}.", file=sys.stderr)
        sys.exit(1)

    capture_counts = {len(v) for v in people.values()}
    if len(capture_counts) > 1:
        print(
            f"WARNING: people have differing capture counts {sorted(capture_counts)}; "
            f"using the minimum common count for the genuine-pair formula.",
            file=sys.stderr,
        )
    n_captures = min(capture_counts)
    if n_captures < 2:
        print("ERROR: every person needs at least 2 captures to form genuine pairs.", file=sys.stderr)
        sys.exit(1)

    n_images = sum(len(v) for v in people.values())
    print(f"Found {len(people)} people, {n_images} images total.")
    print("Extracting ORB features...")

    orb = cv2.ORB_create(nfeatures=args.n_features, fastThreshold=35)
    features = {}
    for image_paths in people.values():
        for img_path in image_paths:
            features[img_path] = extract_features(img_path, orb)

    print("Scoring genuine pairs (same person, different captures)...")
    genuine_scores = []
    for image_paths in people.values():
        for path_a, path_b in combinations(image_paths, 2):
            genuine_scores.append(similarity_score(features[path_a], features[path_b]))

    print("Scoring impostor pairs (different people, first capture each)...")
    impostor_scores = []
    person_ids = list(people.keys())
    for person_a, person_b in combinations(person_ids, 2):
        path_a = people[person_a][0]
        path_b = people[person_b][0]
        impostor_scores.append(similarity_score(features[path_a], features[path_b]))

    pool_min = min(min(genuine_scores), min(impostor_scores))
    pool_max = max(max(genuine_scores), max(impostor_scores))
    pool_range = pool_max - pool_min
    if pool_range > 1e-9:
        genuine_scores = [(s - pool_min) / pool_range for s in genuine_scores]
        impostor_scores = [(s - pool_min) / pool_range for s in impostor_scores]

    output = {
        "genuine": genuine_scores,
        "impostor": impostor_scores,
        "metadata": {
            "n_people": len(people),
            "n_captures_per_person": n_captures,
            "n_genuine_pairs": len(genuine_scores),
            "n_impostor_pairs": len(impostor_scores),
            "matcher_used": MATCHER_DESCRIPTION,
            "dataset_source": "synthetic (see generate_synthetic_data.py)",
        },
    }

    with open(args.output, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\nSaved {len(genuine_scores)} genuine + {len(impostor_scores)} impostor scores to '{args.output}'")
    print(f"Genuine  score: mean={np.mean(genuine_scores):.3f}  std={np.std(genuine_scores):.3f}")
    print(f"Impostor score: mean={np.mean(impostor_scores):.3f}  std={np.std(impostor_scores):.3f}")


if __name__ == "__main__":
    main()

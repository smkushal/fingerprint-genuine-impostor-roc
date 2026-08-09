"""
Part C + D: ROC / EER analysis for collected genuine and impostor scores.

Reads scores.json (produced by collect_scores.py), computes the ROC curve,
Equal Error Rate, TAR at fixed FAR operating points, and a threshold
sensitivity table, then saves two plots and prints a terminal report.

Usage:
    python roc_analysis.py [--scores scores.json] [--output-dir .]
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_scores(path: Path):
    if not path.is_file():
        print(f"ERROR: scores file '{path}' not found.", file=sys.stderr)
        print("Run collect_scores.py first to generate it.", file=sys.stderr)
        sys.exit(1)
    with open(path) as f:
        data = json.load(f)
    genuine = np.array(data.get("genuine", []), dtype=float)
    impostor = np.array(data.get("impostor", []), dtype=float)
    if len(genuine) == 0 or len(impostor) == 0:
        print("ERROR: scores.json has no genuine or impostor scores.", file=sys.stderr)
        sys.exit(1)
    return genuine, impostor, data.get("metadata", {})


def compute_roc(genuine: np.ndarray, impostor: np.ndarray, n_points: int = 4001):
    thresh = np.linspace(0.0, 1.0, n_points)
    tar = (genuine[None, :] >= thresh[:, None]).mean(axis=1) * 100
    far = (impostor[None, :] >= thresh[:, None]).mean(axis=1) * 100
    frr = 100.0 - tar
    return thresh, tar, far, frr


def find_eer(thresh, tar, far, frr):
    """Linear-interpolated threshold/value where the FAR and FRR curves cross."""
    diff = far - frr
    sign_changes = np.where(np.diff(np.sign(diff)) != 0)[0]
    if len(sign_changes) == 0:
        idx = int(np.argmin(np.abs(diff)))
        return float(thresh[idx]), float((far[idx] + frr[idx]) / 2)

    idx = int(sign_changes[0])
    d1, d2 = diff[idx], diff[idx + 1]
    frac = 0.0 if (d1 - d2) == 0 else d1 / (d1 - d2)
    eer_threshold = thresh[idx] + frac * (thresh[idx + 1] - thresh[idx])
    eer_far = far[idx] + frac * (far[idx + 1] - far[idx])
    eer_frr = frr[idx] + frac * (frr[idx + 1] - frr[idx])
    return float(eer_threshold), float((eer_far + eer_frr) / 2)


def value_at_far(far, y, target_far_pct):
    """Interpolate y (e.g. TAR) at the point where the ROC curve has the given FAR."""
    order = np.argsort(far)
    return float(np.interp(target_far_pct, far[order], y[order]))


def threshold_sensitivity_table(genuine, impostor, eer_threshold):
    fixed_rows = [
        (0.20, ""),
        (0.30, ""),
        (0.40, "(current project threshold)"),
        (0.50, ""),
        (0.70, ""),
        (0.80, ""),
    ]
    merged = dict(fixed_rows)
    eer_t = round(float(eer_threshold), 3)
    merged[eer_t] = (merged.get(eer_t, "") + " <- EER operating point").strip()

    rows = sorted(merged.items())
    table = []
    for i, (t, note) in enumerate(rows):
        tar_t = (genuine >= t).mean() * 100
        far_t = (impostor >= t).mean() * 100
        frr_t = 100 - tar_t
        if i == 0:
            note = (note + " Too permissive").strip()
        if i == len(rows) - 1:
            note = (note + " Too restrictive").strip()
        table.append((t, tar_t, far_t, frr_t, note))
    return table


def compute_overlap(genuine, impostor):
    lo = max(genuine.min(), impostor.min())
    hi = min(genuine.max(), impostor.max())
    return {
        "has_overlap": bool(hi > lo),
        "overlap_low": float(lo),
        "overlap_high": float(hi),
        "pct_genuine_below_impostor_max": float((genuine <= impostor.max()).mean() * 100),
        "pct_impostor_above_genuine_min": float((impostor >= genuine.min()).mean() * 100),
    }


def plot_distribution(genuine, impostor, eer_threshold, out_path):
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=150)
    bins = np.linspace(0, 1, 31)

    ax.hist(genuine, bins=bins, color="#2ca02c", alpha=0.6, edgecolor="white",
             linewidth=0.5, hatch="//", label=f"Genuine (n={len(genuine)})")
    ax.hist(impostor, bins=bins, color="#d62728", alpha=0.6, edgecolor="white",
             linewidth=0.5, hatch="\\\\", label=f"Impostor (n={len(impostor)})")
    ax.axvline(eer_threshold, color="#333333", linestyle="--", linewidth=1.5,
               label=f"EER threshold = {eer_threshold:.3f}")

    ax.set_xlabel("Similarity Score")
    ax.set_ylabel("Count")
    ax.set_title("Genuine vs Impostor Score Distribution")
    ax.set_xlim(0, 1)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_roc(far, tar, eer_threshold, eer_value, tar_at_far1, tar_at_far01, out_path):
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=150)

    mask = far > 0
    ax.plot(far[mask], tar[mask], color="#1f77b4", linewidth=2, label="ROC curve", zorder=3)

    ax.scatter([eer_value], [100 - eer_value], color="#333333", zorder=5, s=55,
               label=f"EER = {eer_value:.1f}% @ threshold={eer_threshold:.3f}")

    for target_far, tar_val, color in [(1.0, tar_at_far1, "#c2570c"), (0.1, tar_at_far01, "#9467bd")]:
        ax.hlines(tar_val, xmin=0.01, xmax=target_far, color=color, linestyle=":", linewidth=1.5, zorder=4)
        ax.scatter([target_far], [tar_val], color=color, zorder=5, s=45,
                   label=f"TAR @ FAR={target_far}% = {tar_val:.1f}%")

    ax.set_xscale("log")
    ax.set_xlabel("False Accept Rate — FAR (%, log scale)")
    ax.set_ylabel("True Accept Rate — TAR (%)")
    ax.set_title("ROC Curve — Fingerprint Matching")
    ax.set_ylim(0, 102)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    ax.grid(True, which="both", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="ROC / EER analysis for genuine & impostor scores.")
    parser.add_argument("--scores", default="scores.json", help="Path to scores.json from collect_scores.py")
    parser.add_argument("--output-dir", default=".", help="Where to save the plot PNGs")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    genuine, impostor, metadata = load_scores(Path(args.scores))
    thresh, tar, far, frr = compute_roc(genuine, impostor)
    eer_threshold, eer_value = find_eer(thresh, tar, far, frr)
    tar_at_far1 = value_at_far(far, tar, 1.0)
    tar_at_far01 = value_at_far(far, tar, 0.1)
    overlap = compute_overlap(genuine, impostor)

    dist_path = out_dir / "score_distribution.png"
    roc_path = out_dir / "roc_curve.png"
    plot_distribution(genuine, impostor, eer_threshold, dist_path)
    plot_roc(far, tar, eer_threshold, eer_value, tar_at_far1, tar_at_far01, roc_path)

    print("=== ROC Analysis Results ===")
    print(f"Genuine pairs:          {len(genuine)}")
    print(f"Impostor pairs:         {len(impostor)}")
    print(f"EER:                    {eer_value:.1f}%   (threshold = {eer_threshold:.3f})")
    print(f"TAR @ FAR = 1%:         {tar_at_far1:.1f}%")
    print(f"TAR @ FAR = 0.1%:       {tar_at_far01:.1f}%")
    print(f"Recommended threshold:  {eer_threshold:.3f}  (at EER)")

    print("\n=== Threshold Sensitivity Table ===")
    header = f"{'Threshold':>9} | {'TAR (%)':>7} | {'FAR (%)':>7} | {'FRR (%)':>7} | Notes"
    print(header)
    print("-" * len(header))
    for t, tar_t, far_t, frr_t, note in threshold_sensitivity_table(genuine, impostor, eer_threshold):
        print(f"{t:9.3f} | {tar_t:7.1f} | {far_t:7.1f} | {frr_t:7.1f} | {note}")

    print("\n=== Score Overlap (informs report Q5) ===")
    if overlap["has_overlap"]:
        print(f"Genuine and impostor scores overlap over [{overlap['overlap_low']:.3f}, {overlap['overlap_high']:.3f}]")
    else:
        print("No numeric overlap between genuine and impostor score ranges.")
    print(f"{overlap['pct_genuine_below_impostor_max']:.1f}% of genuine scores fall at or below the highest impostor score.")
    print(f"{overlap['pct_impostor_above_genuine_min']:.1f}% of impostor scores fall at or above the lowest genuine score.")

    print(f"\nSaved: {dist_path}")
    print(f"Saved: {roc_path}")
    if metadata:
        print(f"\nMatcher used: {metadata.get('matcher_used', 'unknown')}")


if __name__ == "__main__":
    main()

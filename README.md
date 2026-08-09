# Assignment 5 — Genuine & Impostor Score Collection + ROC Curve Analysis

Biometric evaluation pipeline: collects fingerprint match scores, builds an
ROC curve, and derives a decision threshold from data instead of a guess.

## ⚠️ About the dataset — read before submitting

`data/` currently contains a **synthetically generated** stand-in dataset
(`generate_synthetic_data.py`), not real fingerprint photos or SOCOFing
images. This was built in an automated environment with no camera, no human
subjects, and no interactive Kaggle login — so real data collection (Option A
or B in the assignment) wasn't possible here.

The synthetic images are structurally realistic for pipeline-testing purposes
(unique curved ridge-flow pattern per person, consistent under simulated
photo variation, distinct across people) and every number in this report was
computed for real from that data — nothing is hand-typed or faked. But it is
**not a substitute for the real dataset the assignment asks for**.

**Before submitting, replace it with real data:**

1. Delete `data/` (or point `--data-dir` elsewhere).
2. Collect Option A (10+ people, phone camera, `data/person_XX/capture_Y.jpg`)
   or download Option B (SOCOFing from Kaggle) into the same layout.
3. Re-run the two commands below. `collect_scores.py`, `roc_analysis.py` and
   `build_report.py` don't know or care where the images came from — they
   only require the folder layout — so every score, plot, table and report
   answer regenerates automatically from whatever is actually in `data/`.

## Quickstart

```bash
pip install -r requirements.txt

# Only needed if you haven't supplied your own data/ yet:
python generate_synthetic_data.py

python collect_scores.py        # writes scores.json
python roc_analysis.py          # writes score_distribution.png, roc_curve.png, prints the report
python build_report.py          # writes report.pdf from the results above
```

Each script fails fast with a clear message if a previous step's output is
missing (e.g. running `roc_analysis.py` before `collect_scores.py`).

## Files

| File | Description |
|---|---|
| `collect_scores.py` | Part B. Extracts ORB features per image, scores every genuine and impostor pair, writes `scores.json`. |
| `roc_analysis.py` | Part C + D. Reads `scores.json`, computes EER / TAR / FAR / FRR, prints the terminal report and threshold sensitivity table, saves both plots. |
| `scores.json` | Collected genuine + impostor scores and run metadata. |
| `score_distribution.png` | Genuine vs. impostor score histogram (Plot 1). |
| `roc_curve.png` | ROC curve, FAR log-scale, with EER / FAR=1% / FAR=0.1% marked (Plot 2). |
| `report.pdf` | Written answers to the 6 report questions, built from the live results by `build_report.py`. |
| `generate_synthetic_data.py` | Not a deliverable — produces the placeholder dataset described above. |
| `build_report.py` | Not a deliverable — renders `report.pdf` from `scores.json` so the report can never drift out of sync with the actual data. |

## Method summary

- **Matcher:** ORB keypoint descriptors, brute-force Hamming matching with
  Lowe's ratio test, raw score = good matches / min(keypoints), then min-max
  normalized across the full score pool to span `[0, 1]` (a monotonic
  transform — it changes threshold *values* but not the ROC curve, AUC, or
  EER). Full details are in `scores.json`'s `metadata.matcher_used` and in
  `report.pdf`.
- **Genuine pairs:** every same-person capture combination,
  `N_people × C(N_captures, 2)`.
- **Impostor pairs:** first capture of every distinct pair of people,
  `C(N_people, 2)`.

## Requirements

Python 3.9+, `numpy`, `opencv-python`, `matplotlib` (see `requirements.txt`).
No GPU, network access, or external services required — everything runs
locally and offline.

"""
Builds report.pdf from the real results in scores.json.

Not itself a graded deliverable (report.pdf is) -- kept in the repo so the
report is reproducible from data rather than hand-typed. Reuses the exact
analysis functions from roc_analysis.py so the PDF can never drift out of
sync with the terminal report or the plots.

Usage:
    python build_report.py [--scores scores.json] [--output report.pdf]
"""

import argparse
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.backends.backend_pdf import PdfPages

from roc_analysis import (
    load_scores,
    compute_roc,
    find_eer,
    value_at_far,
    threshold_sensitivity_table,
    compute_overlap,
)

PAGE_W, PAGE_H = 8.5, 11.0
MARGIN = 0.75
LINE_H = 0.235
INK = "#222222"
TITLE_INK = "#141414"
ACCENT = "#1f4e8c"
RULE = "#9a9a9a"


class ReportBuilder:
    def __init__(self, path):
        self.pdf = PdfPages(path)
        self.fig = None
        self.ax = None
        self.y = None
        self._new_page()

    def _new_page(self):
        if self.fig is not None:
            self._flush()
        self.fig = plt.figure(figsize=(PAGE_W, PAGE_H))
        self.ax = self.fig.add_axes((0, 0, 1, 1))
        self.ax.set_xlim(0, PAGE_W)
        self.ax.set_ylim(0, PAGE_H)
        self.ax.axis("off")
        self.y = PAGE_H - MARGIN

    def _flush(self):
        self.pdf.savefig(self.fig)
        plt.close(self.fig)

    def _ensure_space(self, needed):
        if self.y - needed < MARGIN:
            self._new_page()

    def title(self, text, subtitle=None):
        self.ax.text(PAGE_W / 2, self.y - 0.3, text, fontsize=21, fontweight="bold",
                     color=TITLE_INK, ha="center", va="top")
        self.y -= 0.75
        if subtitle:
            self.ax.text(PAGE_W / 2, self.y, subtitle, fontsize=12, color=ACCENT,
                         ha="center", va="top", style="italic")
            self.y -= 0.4
        self.ax.plot([MARGIN, PAGE_W - MARGIN], [self.y, self.y], color=ACCENT, linewidth=1.5)
        self.y -= 0.3

    def heading(self, text, size=15):
        self._ensure_space(0.55)
        self.y -= 0.12
        self.ax.text(MARGIN, self.y, text, fontsize=size, fontweight="bold", color=TITLE_INK, va="top")
        self.y -= LINE_H * 1.35
        self.ax.plot([MARGIN, PAGE_W - MARGIN], [self.y + 0.09, self.y + 0.09], color=ACCENT, linewidth=1.1)
        self.y -= 0.06

    def subheading(self, text, size=11.5):
        self._ensure_space(LINE_H * 1.5)
        self.ax.text(MARGIN, self.y, text, fontsize=size, fontweight="bold", color=ACCENT, va="top")
        self.y -= LINE_H * 1.35

    def paragraph(self, text, size=10.2, width=99):
        lines = []
        for para in text.split("\n"):
            lines.extend(textwrap.wrap(para, width=width) or [""])
        for line in lines:
            self._ensure_space(LINE_H)
            self.ax.text(MARGIN, self.y, line, fontsize=size, color=INK, va="top")
            self.y -= LINE_H
        self.y -= 0.1

    def bullet(self, text, size=10.2, width=95):
        wrapped = textwrap.wrap(text, width=width) or [""]
        for i, line in enumerate(wrapped):
            self._ensure_space(LINE_H)
            prefix = "•  " if i == 0 else "   "
            self.ax.text(MARGIN + 0.12, self.y, prefix + line, fontsize=size, color=INK, va="top")
            self.y -= LINE_H
        self.y -= 0.04

    def spacer(self, h=0.15):
        self.y -= h

    def stat_box(self, stats):
        box_h = 0.42 + 0.30 * len(stats)
        self._ensure_space(box_h + 0.2)
        top = self.y
        self.ax.add_patch(plt.Rectangle((MARGIN, top - box_h), PAGE_W - 2 * MARGIN, box_h,
                                         facecolor="#f2f5fa", edgecolor=ACCENT, linewidth=1.0, zorder=1))
        yy = top - 0.28
        self.ax.text(MARGIN + 0.2, yy, "Key Results", fontsize=11.5, fontweight="bold", color=ACCENT, va="top")
        yy -= 0.34
        for label, value in stats:
            self.ax.text(MARGIN + 0.3, yy, label, fontsize=10.2, color=INK, va="top")
            self.ax.text(PAGE_W - MARGIN - 0.3, yy, value, fontsize=10.2, color=TITLE_INK,
                         fontweight="bold", va="top", ha="right")
            yy -= 0.30
        self.y = top - box_h - 0.25

    def image_page(self, img_path, page_title):
        img = mpimg.imread(str(img_path))
        ih, iw = img.shape[0], img.shape[1]
        aspect = ih / iw
        draw_w = PAGE_W - 2 * MARGIN
        draw_h = draw_w * aspect
        needed = draw_h + 0.7
        if self.y - needed < MARGIN:
            self._new_page()
        self.heading(page_title)
        available = self.y - MARGIN
        if draw_h > available:
            draw_h = available
            draw_w = draw_h / aspect
        left = (PAGE_W - draw_w) / 2
        top = self.y
        img_ax = self.fig.add_axes((left / PAGE_W, (top - draw_h) / PAGE_H, draw_w / PAGE_W, draw_h / PAGE_H))
        img_ax.imshow(img)
        img_ax.axis("off")
        self.y = top - draw_h - 0.2

    def table(self, headers, rows, col_widths, size=9.6):
        self._ensure_space(LINE_H * (len(rows) + 2.5))
        xs = [MARGIN]
        for w in col_widths:
            xs.append(xs[-1] + w)
        for i, h in enumerate(headers):
            self.ax.text(xs[i], self.y, h, fontsize=size, fontweight="bold", color=TITLE_INK, va="top")
        self.y -= LINE_H
        self.ax.plot([MARGIN, xs[-1]], [self.y + 0.07, self.y + 0.07], color=RULE, linewidth=0.8)
        self.y -= 0.04
        for row in rows:
            self._ensure_space(LINE_H)
            for i, cell in enumerate(row):
                self.ax.text(xs[i], self.y, str(cell), fontsize=size, color=INK, va="top")
            self.y -= LINE_H
        self.y -= 0.15

    def close(self):
        self._flush()
        self.pdf.close()


def main():
    parser = argparse.ArgumentParser(description="Build report.pdf from scores.json results.")
    parser.add_argument("--scores", default="scores.json")
    parser.add_argument("--output", default="report.pdf")
    parser.add_argument("--dist-plot", default="score_distribution.png")
    parser.add_argument("--roc-plot", default="roc_curve.png")
    args = parser.parse_args()

    genuine, impostor, metadata = load_scores(Path(args.scores))
    thresh, tar, far, frr = compute_roc(genuine, impostor)
    eer_threshold, eer_value = find_eer(thresh, tar, far, frr)
    tar_far1 = value_at_far(far, tar, 1.0)
    tar_far01 = value_at_far(far, tar, 0.1)
    overlap = compute_overlap(genuine, impostor)
    table_rows = threshold_sensitivity_table(genuine, impostor, eer_threshold)

    n_people = metadata.get("n_people", "?")
    n_captures = metadata.get("n_captures_per_person", "?")
    n_gen = len(genuine)
    n_imp = len(impostor)

    r = ReportBuilder(args.output)

    # ---------------------------------------------------------------- Page 1
    r.title("Genuine & Impostor Score Collection", "ROC Curve Analysis  —  Assignment 5")
    r.spacer(0.1)
    r.paragraph(
        "This report documents a biometric evaluation pipeline that collects fingerprint "
        "match scores for genuine and impostor pairs, builds an ROC curve, and derives a "
        "decision threshold from the data itself rather than from a manually guessed value."
    )
    r.stat_box([
        ("People / captures per person", f"{n_people} people × {n_captures} captures"),
        ("Genuine pairs / Impostor pairs", f"{n_gen} / {n_imp}"),
        ("Equal Error Rate (EER)", f"{eer_value:.1f}%"),
        ("EER threshold", f"{eer_threshold:.3f}"),
        ("TAR @ FAR = 1%", f"{tar_far1:.1f}%"),
        ("TAR @ FAR = 0.1%", f"{tar_far01:.1f}%"),
        ("Recommended production threshold", f"{eer_threshold:.3f}  (at EER)"),
    ])
    r.paragraph(
        "Name: ____________________________          Date: 2026-08-09"
    )

    # ---------------------------------------------------------- Page: Method
    r.heading("Dataset & Methodology")
    r.subheading("Dataset")
    r.paragraph(
        "IMPORTANT — read before submitting: this pipeline was built and validated in an "
        "automated environment with no camera and no human subjects available, and no "
        "interactive Kaggle login to fetch SOCOFing. To exercise the full pipeline end to "
        "end, data/ was populated with a SYNTHETIC stand-in dataset (generate_synthetic_data.py): "
        f"{n_people} \"people,\" each a unique curved ridge-flow pattern (built around a random "
        "core point, the way real loop/whorl fingerprints curve around a singularity) plus "
        "small fixed-position marks standing in for minutiae, rendered "
        f"{n_captures} times per person with independent rotation, translation, sensor noise, "
        "blur and JPEG compression to imitate multiple real photos of the same finger."
    )
    r.paragraph(
        "collect_scores.py and roc_analysis.py do not know or care where the images came "
        "from — they only require the data/person_XX/capture_Y.jpg layout. Swapping in real "
        "self-collected photos or the real SOCOFing dataset requires no code changes, only "
        "replacing the contents of data/. Before submitting this assignment, replace the "
        "synthetic data with a real dataset (Option A or B in the assignment) and re-run "
        "both scripts — the results in this report will regenerate automatically from "
        "whatever is in scores.json."
    )
    r.subheading("Feature extraction & matching")
    r.paragraph(metadata.get("matcher_used", "(matcher description unavailable)"))
    r.subheading("Pair generation")
    r.bullet(
        f"Genuine pairs: every same-person capture combination. "
        f"N_genuine = N_people × C(N_captures, 2) = {n_people} × C({n_captures}, 2) = {n_gen}."
    )
    r.bullet(
        f"Impostor pairs: first capture of every distinct pair of people. "
        f"N_impostor = C(N_people, 2) = C({n_people}, 2) = {n_imp}."
    )

    # ------------------------------------------------------------ Page: Plot 1
    r.image_page(args.dist_plot, "Score Distribution")
    r.paragraph(
        "Genuine (green, forward hatch) and impostor (red, back hatch) similarity score "
        "histograms, with the EER decision threshold marked as a dashed vertical line. "
        "Hatching is included alongside color so the two distributions stay distinguishable "
        "for colorblind readers and in grayscale printouts."
    )

    # ------------------------------------------------------------ Page: Plot 2
    r.image_page(args.roc_plot, "ROC Curve")
    r.paragraph(
        "TAR vs. FAR swept across every threshold. FAR is plotted on a log scale because the "
        "operationally interesting region — low false-accept rates — would be compressed "
        "into an unreadable sliver near the origin on a linear axis; this is standard practice "
        "for biometric ROC curves. The purple TAR @ FAR = 0.1% marker sits disconnected from "
        "the solid curve because that FAR value is below what this sample size can actually "
        "resolve (see Report Question 3) — it is an interpolated estimate, not a directly "
        "measured point."
    )

    # ------------------------------------------------------------ Threshold table
    r.heading("Threshold Sensitivity Table")
    r.paragraph(
        "TAR, FAR and FRR at fixed candidate thresholds. 0.40 is marked because it is the "
        "manually-chosen threshold currently hardcoded in the project's matching algorithm "
        "(see assignment brief); the EER row is this report's data-derived alternative."
    )
    headers = ["Threshold", "TAR (%)", "FAR (%)", "FRR (%)", "Notes"]
    col_widths = [1.1, 1.0, 1.0, 1.0, 3.4]
    rows_fmt = [(f"{t:.3f}", f"{tv:.1f}", f"{fv:.1f}", f"{rv:.1f}", note)
                for t, tv, fv, rv, note in table_rows]
    r.table(headers, rows_fmt, col_widths)

    # ------------------------------------------------------------ Report Qs
    r.heading("Report Questions")

    r.subheading("1. How many genuine and impostor pairs did you generate?")
    r.paragraph(
        f"Genuine: N_genuine = N_people × (N_captures × (N_captures − 1)) / 2 "
        f"= {n_people} × ({n_captures} × {n_captures - 1}) / 2 = {n_gen} pairs.\n"
        f"Impostor: N_impostor = N_people × (N_people − 1) / 2 "
        f"= {n_people} × {n_people - 1} / 2 = {n_imp} pairs."
    )

    r.subheading("2. What is your EER? What does it mean in plain language?")
    r.paragraph(
        f"EER = {eer_value:.1f}%, occurring at threshold {eer_threshold:.3f}. In plain terms: "
        f"if this system were deployed at that threshold, roughly {eer_value:.1f} out of every "
        f"100 impostor attempts would be wrongly let through, AND roughly {eer_value:.1f} out of "
        "every 100 legitimate match attempts would be wrongly rejected — the two error rates "
        "are balanced at that operating point. EER is not a claim that the system is right "
        f"{100 - eer_value:.1f}% of the time overall; it is a single-number summary of how well "
        "separated the genuine and impostor score distributions are, used to compare matchers "
        "or datasets at a glance. Lower EER means less overlap between the two distributions."
    )

    r.subheading("3. With only 10 people and 3 captures, what is the smallest reliably measurable FAR?")
    r.paragraph(
        "Impostor pairs with 10 people: N_impostor = 10 × 9 / 2 = 45 pairs. A single false "
        "accept out of 45 impostor attempts already corresponds to a measured FAR of "
        "1/45 ≈ 2.2% — you cannot observe anything finer than that; a true FAR of, say, "
        "0.5% would most likely show up as exactly 0 false accepts in 45 trials, which reads "
        "as \"FAR = 0%\" without actually distinguishing a 0.5% system from a 0.05% system."
    )
    r.paragraph(
        f"The same limit applies to this run at the larger scale actually collected: "
        f"{n_imp} impostor pairs give a measurement floor of 1/{n_imp} "
        f"≈ {100/n_imp:.2f}%. The reported TAR @ FAR = 0.1% ({tar_far01:.1f}%) is below that "
        "floor, so it is an interpolated estimate from curve-fitting the empirical ROC curve, "
        "not a directly observed frequency — consistent with the table above showing FAR "
        "pinned at 0.0% for every threshold at or above 0.40."
    )

    r.subheading("4. Why report EER for small datasets instead of TAR @ FAR = 0.01%?")
    r.paragraph(
        "Reliably measuring FAR = 0.01% needs on the order of 10 observed false accepts, which "
        "needs on the order of 100,000 impostor trials — roughly 450 subjects' worth of pairs "
        f"(per the assignment brief's own math). This run has {n_imp} impostor pairs, "
        "about three orders of magnitude short. Asking for TAR @ FAR = 0.01% here would report "
        "a number computed from zero observed false accepts — pure extrapolation dressed up "
        "as a measurement. EER instead reads off the point where the FAR and FRR curves cross, "
        "which happens in the well-populated middle of the score distributions rather than out "
        "in the sparse tail, so it stays statistically meaningful at any dataset size, small or "
        "large."
    )

    r.subheading("5. Is there overlap between genuine and impostor scores? What does it mean?")
    if overlap["has_overlap"]:
        r.paragraph(
            f"Yes. The two distributions overlap over the score range "
            f"[{overlap['overlap_low']:.3f}, {overlap['overlap_high']:.3f}]: "
            f"{overlap['pct_genuine_below_impostor_max']:.1f}% of genuine scores fall at or "
            f"below the highest impostor score observed, and "
            f"{overlap['pct_impostor_above_genuine_min']:.1f}% of impostor scores fall at or "
            "above the lowest genuine score."
        )
    r.paragraph(
        "This overlap is the direct visual reason EER is not 0%: no single threshold can "
        "perfectly separate every genuine attempt from every impostor attempt, so any chosen "
        "threshold necessarily trades FAR against FRR rather than eliminating both. Moving the "
        "threshold up reduces false accepts but rejects more legitimate users; moving it down "
        "does the reverse. This is exactly why the threshold has to be a deliberate, "
        "risk-based choice informed by data like this rather than a single guessed constant."
    )

    r.subheading("6. What threshold would you recommend for production, and why?")
    r.paragraph(
        f"Adopt {eer_threshold:.3f} (the measured EER point) as the new evidence-based default, "
        "replacing the manually-set 0.40 currently hardcoded in the project. It is the "
        "threshold at which this dataset's false-accept and false-reject rates are balanced, "
        "and unlike 0.40 it is derived from actual genuine/impostor score data rather than a "
        "guess."
    )
    r.paragraph(
        f"For a security-sensitive deployment (e.g. payment authorization) I would shift right "
        f"of EER — something in the {eer_threshold + 0.05:.2f}–{min(eer_threshold + 0.15, 0.9):.2f} "
        "range — accepting a higher false-reject rate (more legitimate users occasionally "
        "asked to retry) in exchange for a lower false-accept rate, since the cost of a wrongly "
        "accepted impostor is much higher than the cost of a re-scan. For a low-stakes, "
        "convenience-first use case I would shift left of EER instead. Either way, this "
        f"recommendation is provisional: with only {n_people} subjects the FAR estimate is only "
        f"reliable down to about {100/n_imp:.2f}% (Question 3), so before finalizing any "
        "production threshold this evaluation should be re-run on a dataset with hundreds of "
        "subjects, per the assignment brief's own sample-size guidance."
    )

    r.close()
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()

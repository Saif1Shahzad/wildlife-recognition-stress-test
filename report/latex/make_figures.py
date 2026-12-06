"""Build the vector (PDF) and cropped raster figures used by the LaTeX report.

Every number plotted here is either read directly from a committed artifact
(``data/ground_truth.json``, ``data/splits.json``,
``results/summary/public_confirmatory_summary.json``) or taken from the recorded
218-clip audit tables in ``docs/submission_audit.md``,
``docs/failure_analysis.md`` and ``docs/failure_analysis_test.md``.  Values of
the second kind are declared in the AUDIT_* dictionaries below so their
provenance stays explicit.  They are not hand-entered estimates: rescoring the
committed per-clip predictions in ``results/`` with ``eval.metrics.measure``
against the ``test`` split reproduces every one of them.

Usage:  py -3.12 report/latex/make_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "figures"
SUMMARY = ROOT / "results" / "summary" / "public_confirmatory_summary.json"

# ---------------------------------------------------------------- house style

INK = "#1a1a1a"
GRID = "#cfcfcf"
BASE = "#b03a3a"      # baseline / VLM family
SPEC = "#2f6f4f"      # detector-first specialist family
ALT = "#3a5f9f"       # secondary series
MUTE = "#8a8a8a"
WARN = "#c07a20"


def style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": INK,
        "axes.linewidth": 0.6,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.4,
        "grid.linestyle": "-",
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.5,
        "axes.titlesize": 9,
        "axes.titleweight": "normal",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "legend.fontsize": 7.8,
        "legend.frameon": False,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.015,
        "pdf.fonttype": 42,
    })


def despine(ax, keep=("left", "bottom")):
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(side in keep)


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT)}")


def label_bars(ax, bars, fmt="{:.0f}", pad=0.6, size=7.0):
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, height + pad, fmt.format(height),
                ha="center", va="bottom", fontsize=size, color=INK)


# --------------------------------------------- recorded 218-clip audit values
# Source: docs/submission_audit.md ("Measured pipeline comparisons") and
# docs/failure_analysis_test.md.  Verified against the committed per-clip
# predictions in results/ (baseline_qwen_baseline.json, context_qwen_test.json,
# improved.json, improved_speciesnet.json) rescored with eval.metrics.measure.

AUDIT_TEST = {
    "Qwen 7B\nplain": dict(acc=18.6, ef1=0.0, mae=1.22, lat=24.74, fam="vlm"),
    "Detector +\ncontext Qwen": dict(acc=14.2, ef1=36.4, mae=0.99, lat=5.06, fam="vlm"),
    "Detector +\nBioCLIP": dict(acc=17.5, ef1=36.4, mae=0.99, lat=1.84, fam="spec"),
    "Detector +\nSpeciesNet": dict(acc=37.2, ef1=36.4, mae=0.99, lat=2.32, fam="spec"),
}

# Source: docs/submission_audit.md, "Clean clips and stress variants".
AUDIT_STRICT = [
    ("Clean sources\n$n=62$", 25.8, 46.8, (0.0, 41.8)),
    ("Stress variants\n$n=72$", 13.9, 40.3, (9.7, 44.4)),
    ("Combined strict\n$n=134$", 19.4, 43.3, (9.7, 38.2)),
    ("Aerial\n$n=15$", 60.0, 33.3, None),
]

# Source: docs/failure_analysis.md (dev) -- 79 non-empty dev clips, 15 empty.
AUDIT_DEV_PROMPTS = [
    ("plain", 30.4, 0.0, 0.0),
    ("p1", 17.7, 31.8, 59 / 79 * 100),
    ("p2", 21.5, 37.3, 46 / 79 * 100),
]

# Source: docs/failure_analysis_test.md, plain prompt, per category.
AUDIT_TEST_CATS = [
    ("standard_day (21)", 4.8), ("night (21)", 9.5), ("stress (84)", 11.9),
    ("small_camouflaged (21)", 28.6), ("occlusion_multi (21)", 28.6), ("aerial (15)", 60.0),
]

# Source: docs/failure_analysis_test.md, "Detector miss rate on observed animal clips".
AUDIT_DET_MISS = [
    ("standard_day", 0.0), ("night", 0.0), ("aerial", 0.0),
    ("occlusion_multi", 4.8), ("small_camouflaged", 9.5), ("stress", 10.7),
]

ABL_ORDER = [
    ("A0_qwen_baseline", "A0 Qwen plain"),
    ("A0_qwen_p1", "A0 Qwen p1"),
    ("A0_qwen_p2", "A0 Qwen p2"),
    ("A2_bioclip", "A2 BioCLIP"),
    ("A3_speciesnet", "A3 SpeciesNet"),
    ("A3b_speciesnet_temporal", "A3b +gate"),
    ("A4_hybrid_router", "A4 router"),
    ("A5_temporal_gate", "A5 +gate"),
    ("A6_sahi_ir", "A6 +SAHI/IR"),
    ("A7_full_system", "A7 +merge"),
]


def load_summary():
    return json.loads(SUMMARY.read_text(encoding="utf-8"))


# ------------------------------------------------------------------- figures

def fig_dataset():
    """Category composition of the 312-clip manifest and its species split shift."""
    gt = json.loads((ROOT / "data" / "ground_truth.json").read_text(encoding="utf-8"))
    splits = json.loads((ROOT / "data" / "splits.json").read_text(encoding="utf-8"))
    dev, test = set(splits["dev"]), set(splits["test"])
    rows = {r["clip_id"]: r for r in gt}
    cats = sorted({r["category"] for r in gt})
    d = [sum(1 for c in dev if rows[c]["category"] == k) for k in cats]
    t = [sum(1 for c in test if rows[c]["category"] == k) for k in cats]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.6, 2.5),
                                   gridspec_kw={"width_ratios": [1.55, 1]})
    y = np.arange(len(cats))
    ax1.barh(y, d, height=0.62, color=ALT, label="development (94)")
    ax1.barh(y, t, left=d, height=0.62, color=INK, label="held-out test (218)")
    ax1.set_yticks(y, cats)
    ax1.set_xlabel("clips")
    ax1.set_xlim(0, 150)
    ax1.invert_yaxis()
    ax1.xaxis.grid(True)
    ax1.yaxis.grid(False)
    despine(ax1)
    for i, (a, b) in enumerate(zip(d, t)):
        ax1.text(a + b + 2.5, i, f"{a+b}", va="center", fontsize=7.2, color=INK)
    ax1.legend(loc="upper right", handlelength=1.1)
    ax1.set_title("(a) category composition", loc="left")

    dsp = {rows[c]["species"] for c in dev if not rows[c]["is_empty"]}
    tsp = {rows[c]["species"] for c in test if not rows[c]["is_empty"]}
    vals = [len(dsp & tsp), len(tsp - dsp), len(dsp - tsp)]
    names = ["shared", "test only", "dev only"]
    bars = ax2.bar(names, vals, width=0.5, color=[SPEC, WARN, BASE])
    ax2.set_ylabel("species labels (51 total)")
    ax2.set_ylim(0, 36)
    ax2.xaxis.grid(False)
    despine(ax2)
    label_bars(ax2, bars, "{:.0f}", pad=0.7, size=7.5)
    ax2.set_title("(b) species split coverage", loc="left")
    fig.tight_layout(w_pad=1.6)
    save(fig, "fig_dataset.pdf")


def fig_prompt_tradeoff():
    """Dev prompt operating points, and plain-prompt test accuracy per category."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.6, 2.5),
                                   gridspec_kw={"width_ratios": [1.05, 1]})
    names = [p[0] for p in AUDIT_DEV_PROMPTS]
    x = np.arange(len(names))
    w = 0.26
    series = [
        ("species accuracy", [p[1] for p in AUDIT_DEV_PROMPTS], ALT),
        ("empty-rejection F1", [p[2] for p in AUDIT_DEV_PROMPTS], SPEC),
        ("animal clips rejected", [p[3] for p in AUDIT_DEV_PROMPTS], BASE),
    ]
    for i, (lab, vals, col) in enumerate(series):
        bars = ax1.bar(x + (i - 1) * w, vals, w, label=lab, color=col)
        label_bars(ax1, bars, "{:.1f}", pad=1.2, size=6.4)
    ax1.set_xticks(x, names)
    ax1.set_ylim(0, 92)
    ax1.set_ylabel("rate (%)")
    ax1.set_xlabel("prompt variant (dev, 79 animal / 15 empty)")
    ax1.xaxis.grid(False)
    despine(ax1)
    ax1.legend(loc="upper left", handlelength=1.1, ncol=1)
    ax1.set_title("(a) rejection prompting trade-off", loc="left")

    labs = [c[0] for c in AUDIT_TEST_CATS]
    vals = [c[1] for c in AUDIT_TEST_CATS]
    yy = np.arange(len(labs))
    ax2.barh(yy, vals, height=0.6, color=BASE)
    ax2.set_yticks(yy, labs)
    ax2.set_xlim(0, 72)
    ax2.set_xlabel("plain-prompt test accuracy (%)")
    ax2.yaxis.grid(False)
    despine(ax2)
    for i, v in enumerate(vals):
        ax2.text(v + 1.4, i, f"{v:.1f}", va="center", fontsize=7.0, color=INK)
    ax2.set_title("(b) accuracy by test category", loc="left")
    fig.tight_layout(w_pad=1.6)
    save(fig, "fig_prompt_tradeoff.pdf")


def fig_detector_miss():
    """Detector miss rate and empty-clip false firing on the test split."""
    fig, ax = plt.subplots(figsize=(3.25, 2.1))
    labs = [k for k, _ in AUDIT_DET_MISS]
    vals = [v for _, v in AUDIT_DET_MISS]
    cols = [MUTE if v == 0 else BASE for v in vals]
    y = np.arange(len(labs))
    ax.barh(y, vals, height=0.6, color=cols)
    ax.set_yticks(y, labs)
    ax.set_xlim(0, 13)
    ax.set_xlabel("clips with no detection at $\\tau=0.25$ (%)")
    ax.yaxis.grid(False)
    despine(ax)
    for i, v in enumerate(vals):
        ax.text(v + 0.25, i, f"{v:.1f}", va="center", fontsize=7.0, color=INK)
    fig.tight_layout()
    save(fig, "fig_detector_miss.pdf")


def fig_test_pipelines():
    """Recognition, empty rejection and counting on the 218-clip test split."""
    names = list(AUDIT_TEST)
    acc = [AUDIT_TEST[n]["acc"] for n in names]
    ef1 = [AUDIT_TEST[n]["ef1"] for n in names]
    mae = [AUDIT_TEST[n]["mae"] for n in names]
    x = np.arange(len(names))
    w = 0.34

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.6, 2.4),
                                   gridspec_kw={"width_ratios": [1.9, 1]})
    b1 = ax1.bar(x - w / 2, acc, w, label="species accuracy (183 animal clips)", color=ALT)
    b2 = ax1.bar(x + w / 2, ef1, w, label="empty-rejection F1 (35 empty clips)", color=SPEC)
    label_bars(ax1, b1, "{:.1f}", pad=0.8, size=6.8)
    label_bars(ax1, b2, "{:.1f}", pad=0.8, size=6.8)
    ax1.set_xticks(x, names)
    ax1.set_ylim(0, 58)
    ax1.set_ylabel("score (%)")
    ax1.xaxis.grid(False)
    despine(ax1)
    ax1.legend(loc="upper left", handlelength=1.1)
    ax1.set_title("(a) recognition and empty rejection", loc="left")

    cols = [BASE if n.startswith("Qwen") else MUTE for n in names]
    b3 = ax2.bar(np.arange(len(names)), mae, width=0.55, color=cols)
    ax2.set_xticks(np.arange(len(names)), [n.replace("\n", " ") for n in names],
                   rotation=30, ha="right", fontsize=6.4)
    ax2.set_ylim(0, 1.45)
    ax2.set_ylabel("counting MAE (animals/clip)")
    ax2.xaxis.grid(False)
    despine(ax2)
    label_bars(ax2, b3, "{:.2f}", pad=0.025, size=6.8)
    ax2.set_title("(b) counting error", loc="left")
    fig.tight_layout(w_pad=1.6)
    save(fig, "fig_test_pipelines.pdf")


def fig_strict_ci():
    """Strict species-level accuracy with paired bootstrap intervals on the gain."""
    fig, ax = plt.subplots(figsize=(5.0, 2.45))
    x = np.arange(len(AUDIT_STRICT))
    w = 0.33
    q = [r[1] for r in AUDIT_STRICT]
    s = [r[2] for r in AUDIT_STRICT]
    b1 = ax.bar(x - w / 2, q, w, label="Qwen 7B plain", color=BASE)
    b2 = ax.bar(x + w / 2, s, w, label="MegaDetector + SpeciesNet", color=SPEC)
    label_bars(ax, b1, "{:.1f}", pad=1.0, size=6.8)
    label_bars(ax, b2, "{:.1f}", pad=1.0, size=6.8)
    for i, row in enumerate(AUDIT_STRICT):
        ci = row[3]
        gain = row[2] - row[1]
        txt = (f"{gain:+.1f} pp\n[{ci[0]:+.1f}, {ci[1]:+.1f}]" if ci
               else f"{gain:+.1f} pp\n(regression)")
        ax.text(x[i], max(q[i], s[i]) + 6.5, txt, ha="center", va="bottom",
                fontsize=6.6, color=SPEC if ci else BASE)
    ax.set_xticks(x, [r[0] for r in AUDIT_STRICT])
    ax.set_ylim(0, 82)
    ax.set_ylabel("strict species accuracy (%)")
    ax.xaxis.grid(False)
    despine(ax)
    ax.legend(loc="upper left", handlelength=1.1)
    fig.tight_layout()
    save(fig, "fig_strict_ci.pdf")


def fig_pareto():
    """Latency against accuracy on the 218-clip test split."""
    fig, ax = plt.subplots(figsize=(3.3, 2.5))
    pts = [
        ("Qwen 7B plain", 24.74, 18.6, BASE, (-6, 9), "right"),
        ("det. + context Qwen", 5.06, 14.2, MUTE, (0, -16), "center"),
        ("det. + BioCLIP", 1.84, 17.5, ALT, (2, -14), "left"),
        ("det. + SpeciesNet", 2.32, 37.2, SPEC, (4, 3), "left"),
    ]
    ax.plot([1.84, 2.32], [17.5, 37.2], ls="--", lw=0.7, color=SPEC, zorder=2)
    for name, lat, acc, col, off, ha in pts:
        ax.scatter([lat], [acc], s=42, color=col, edgecolors="white", linewidth=0.7, zorder=4)
        ax.annotate(f"{name}\n({lat:.2f} s, {acc:.1f}%)", (lat, acc), xytext=off,
                    textcoords="offset points", fontsize=6.6, color=col, ha=ha)
    ax.set_xscale("log")
    ax.set_xlim(1.3, 55)
    ax.set_ylim(8, 46)
    ax.set_xticks([2, 5, 10, 25], ["2", "5", "10", "25"])
    ax.set_xlabel("mean latency (s/clip, log scale)")
    ax.set_ylabel("species accuracy (%)")
    despine(ax)
    fig.tight_layout()
    save(fig, "fig_pareto.pdf")


def fig_ablation():
    """A0--A7 ladder on the 130-clip confirmatory benchmark, read from the summary."""
    data = {r["id"]: r for r in load_summary()["summary"]}
    pc = load_summary()["per_category"]
    labs = [lab for _, lab in ABL_ORDER]
    acc = [data[k]["accuracy"] * 100 for k, _ in ABL_ORDER]
    ef1 = [(data[k]["empty_f1"] or 0.0) * 100 for k, _ in ABL_ORDER]
    dec = [pc[k]["overall"]["decision_accuracy"] * 100 for k, _ in ABL_ORDER]
    mae = [data[k]["counting_mae"] for k, _ in ABL_ORDER]

    x = np.arange(len(labs))
    w = 0.27
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.6, 4.2),
                                   gridspec_kw={"height_ratios": [1.75, 1]}, sharex=True)
    b1 = ax1.bar(x - w, acc, w, label="species accuracy (100 animal clips)", color=ALT)
    b2 = ax1.bar(x, ef1, w, label="empty-rejection F1 (30 empty clips)", color=SPEC)
    b3 = ax1.bar(x + w, dec, w, label="decision accuracy (all 130 clips)", color=INK)
    for bars in (b1, b2, b3):
        label_bars(ax1, bars, "{:.0f}", pad=0.8, size=6.0)
    ax1.set_ylim(0, 64)
    ax1.set_ylabel("score (%)")
    ax1.xaxis.grid(False)
    despine(ax1)
    ax1.legend(loc="upper left", ncol=3, handlelength=1.1, columnspacing=1.2)
    ax1.set_title("(a) recognition, rejection and combined decision quality", loc="left")

    cols = [BASE if k.startswith("A0") else (SPEC if k == "A3b_speciesnet_temporal" else MUTE)
            for k, _ in ABL_ORDER]
    b4 = ax2.bar(x, mae, width=0.52, color=cols)
    ax2.set_xticks(x, labs, rotation=22, ha="right", fontsize=7.0)
    ax2.set_ylim(0, 1.42)
    ax2.set_ylabel("counting MAE")
    ax2.xaxis.grid(False)
    despine(ax2)
    label_bars(ax2, b4, "{:.2f}", pad=0.025, size=6.4)
    ax2.set_title("(b) counting error", loc="left")
    fig.tight_layout(h_pad=0.7)
    save(fig, "fig_ablation.pdf")


def fig_decision_ci():
    """Paired bootstrap intervals for the change in decision accuracy against A0."""
    pc = load_summary()["per_category"]
    rows = [(lab, pc[k]["overall"]) for k, lab in ABL_ORDER if k != "A0_qwen_baseline"]
    fig, ax = plt.subplots(figsize=(3.3, 2.5))
    y = np.arange(len(rows))[::-1]
    for yi, (lab, m) in zip(y, rows):
        lo, hi = (v * 100 for v in m["ci95"]["delta_decision_accuracy"])
        pt = (m["decision_accuracy"] - pc["A0_qwen_baseline"]["overall"]["decision_accuracy"]) * 100
        sig = lo > 0
        col = SPEC if sig else MUTE
        ax.plot([lo, hi], [yi, yi], color=col, lw=1.4, solid_capstyle="round", zorder=3)
        ax.plot([lo, lo, np.nan, hi, hi], [yi - .16, yi + .16, np.nan, yi - .16, yi + .16],
                color=col, lw=0.8, zorder=3)
        ax.scatter([pt], [yi], s=22, color=col, zorder=4,
                   marker="D" if sig else "o")
    ax.axvline(0, color=INK, lw=0.7, ls="--", zorder=2)
    ax.set_yticks(y, [lab for lab, _ in rows], fontsize=7.2)
    ax.set_xlabel("change in decision accuracy vs. A0 (pp)")
    ax.set_xlim(-32, 32)
    ax.yaxis.grid(False)
    despine(ax)
    fig.tight_layout()
    save(fig, "fig_decision_ci.pdf")


def fig_operating_points():
    """Empty recall against animal false-rejection rate for every configuration."""
    pc = load_summary()["per_category"]
    fig, ax = plt.subplots(figsize=(3.3, 2.5))
    ax.plot([0, 1], [0, 1], color=MUTE, lw=0.6, ls=":", zorder=1)
    marks = {
        "A0_qwen_baseline": ("A0 plain", BASE, (5, -2), "left"),
        "A0_qwen_p1": ("p1", BASE, (-4, 2), "right"),
        "A0_qwen_p2": ("p2", BASE, (-4, -8), "right"),
        "A2_bioclip": ("A2/A3/A4", ALT, (6, -3), "left"),
        "A3b_speciesnet_temporal": ("A3b/A5", SPEC, (6, 1), "left"),
        "A6_sahi_ir": ("A6/A7", WARN, (5, -9), "left"),
    }
    for key, (lab, col, off, ha) in marks.items():
        m = pc[key]["overall"]
        xx, yy = m["animal_false_rejection_rate"], m["empty_recall"]
        ax.scatter([xx], [yy], s=40, color=col, edgecolors="white", lw=0.7, zorder=4)
        ax.annotate(lab, (xx, yy), xytext=off, textcoords="offset points",
                    fontsize=6.8, color=col, ha=ha)
    ax.set_xlabel("animal clips wrongly rejected")
    ax.set_ylabel("empty clips correctly rejected")
    ax.set_xlim(-0.05, 0.8)
    ax.set_ylim(-0.06, 1.1)
    despine(ax)
    fig.tight_layout()
    save(fig, "fig_operating_points.pdf")


def fig_subset_matrix():
    """Per-subset species accuracy for every configuration on the confirmatory set."""
    pc = load_summary()["per_category"]
    subs = [("public_trap", "clean trap\n$n{=}39$"), ("stress", "stress\n$n{=}60$")]
    mat = np.array([[pc[k][s]["accuracy"] * 100 for s, _ in subs] for k, _ in ABL_ORDER])
    fig, ax = plt.subplots(figsize=(3.3, 3.0))
    im = ax.imshow(mat, cmap="BuGn", vmin=0, vmax=75, aspect="auto")
    ax.set_xticks(range(len(subs)), [n for _, n in subs], fontsize=7.2)
    ax.set_yticks(range(len(ABL_ORDER)), [lab for _, lab in ABL_ORDER], fontsize=7.2)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7.0,
                    color="white" if v > 48 else INK)
    ax.grid(False)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.04)
    cb.set_label("species accuracy (%)", fontsize=7.5)
    cb.ax.tick_params(labelsize=7)
    cb.outline.set_linewidth(0.4)
    fig.tight_layout()
    save(fig, "fig_subset_matrix.pdf")


# ----------------------------------------------------------- raster excerpts

def crop(src: Path, box, dest: str, width=None) -> None:
    from PIL import Image

    with Image.open(src) as im:
        out = im.crop(box)
        if width and out.width > width:
            h = round(out.height * width / out.width)
            out = out.resize((width, h), Image.LANCZOS)
        out.save(OUT / dest)
    print(f"wrote {(OUT / dest).relative_to(ROOT)}")


def raster_excerpts() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fa = ROOT / "docs" / "report_assets" / "failure_analysis" / "015.png"
    # top block: sa_fari_000542_low_light.mp4, the clip mislabelled standard_day
    crop(fa, (0, 28, 936, 232), "fig_curation.png")

    comp = ROOT / "docs" / "report_assets" / "public_comparisons"
    # improvements.png: case 1 (IR badger), case 3 (empty burst), case 5 (distant coyote)
    stack(comp / "improvements.png", [(45, 272), (505, 732), (965, 1192)],
          "fig_qual_improve.png")
    # regressions.png: case 1 (aerial zebra herd), case 2 (lizard misread)
    stack(comp / "regressions.png", [(45, 272), (275, 502)], "fig_qual_regress.png")


def stack(src: Path, bands, dest: str) -> None:
    from PIL import Image

    with Image.open(src) as im:
        parts = [im.crop((0, a, im.width, b)) for a, b in bands]
        total = sum(p.height for p in parts)
        canvas = Image.new("RGB", (im.width, total), (17, 27, 48))
        y = 0
        for p in parts:
            canvas.paste(p, (0, y))
            y += p.height
        canvas.save(OUT / dest)
    print(f"wrote {(OUT / dest).relative_to(ROOT)}")


def main() -> None:
    style()
    fig_dataset()
    fig_prompt_tradeoff()
    fig_detector_miss()
    fig_test_pipelines()
    fig_strict_ci()
    fig_pareto()
    fig_ablation()
    fig_decision_ci()
    fig_operating_points()
    fig_subset_matrix()
    raster_excerpts()


if __name__ == "__main__":
    main()

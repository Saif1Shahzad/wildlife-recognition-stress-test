"""Generate dark-theme 300-DPI charts and poster render for the PowerPoint presentation."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

from config import DATA, read_json

OUT = Path(__file__).resolve().parent / 'assets' / 'charts'

BG = '#0B1120'
CARD = '#131C31'
GRID = '#1E293B'
TEXT = '#F8FAFC'
MUTED = '#94A3B8'
CYAN = '#38BDF8'
INDIGO = '#818CF8'
VIOLET = '#C084FC'
EMERALD = '#34D399'
AMBER = '#FBBF24'
CORAL = '#FB7185'


def setup_dark():
    plt.rcParams.update({
        'figure.facecolor': BG,
        'axes.facecolor': CARD,
        'axes.edgecolor': GRID,
        'axes.labelcolor': TEXT,
        'axes.titlecolor': TEXT,
        'xtick.color': MUTED,
        'ytick.color': MUTED,
        'text.color': TEXT,
        'axes.grid': True,
        'grid.color': GRID,
        'grid.linestyle': '--',
        'grid.linewidth': 0.8,
        'font.family': 'sans-serif',
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.facecolor': BG,
    })


def chart_dataset_dark():
    gt = read_json(DATA / 'ground_truth.json')
    splits = read_json(DATA / 'splits.json')
    dev_set, test_set = set(splits['dev']), set(splits['test'])
    row_map = {r['clip_id']: r for r in gt}
    cats = sorted({r['category'] for r in gt})
    dev_c = [sum(1 for c in dev_set if row_map[c]['category'] == k) for k in cats]
    test_c = [sum(1 for c in test_set if row_map[c]['category'] == k) for k in cats]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), gridspec_kw={'width_ratios': [1.35, 1]})
    y = np.arange(len(cats))
    ax1.barh(y, dev_c, label='Dev (94)', color=CYAN)
    ax1.barh(y, test_c, left=dev_c, label='Test (218)', color=INDIGO)
    ax1.set_yticks(y)
    ax1.set_yticklabels(cats, color=TEXT, fontsize=10)
    ax1.set_xlabel('Clips')
    ax1.set_title('312 Clips Across 7 Categories (0 Leaks)', fontsize=12, fontweight='bold')
    ax1.set_xlim(0, 145)
    ax1.legend(loc='lower right', facecolor=BG, edgecolor=GRID)
    for i, (d, t) in enumerate(zip(dev_c, test_c)):
        ax1.text(d + t + 2, i, f'{d + t}', va='center', fontsize=9.5, fontweight='bold', color=TEXT)

    dev_sp = {row_map[c]['species'] for c in dev_set if not row_map[c]['is_empty']}
    test_sp = {row_map[c]['species'] for c in test_set if not row_map[c]['is_empty']}
    vals = [len(dev_sp & test_sp), len(test_sp - dev_sp), len(dev_sp - test_sp)]
    lbls = ['Shared\n(17)', 'Test-Only\n(30)', 'Dev-Only\n(4)']
    bars = ax2.bar(lbls, vals, color=[EMERALD, AMBER, CORAL], width=0.52)
    ax2.set_ylim(0, 36)
    ax2.set_ylabel('Species Labels (51 Total)')
    ax2.set_title('Category-Stratified Species Shift', fontsize=12, fontweight='bold')
    for b in bars:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f'{int(b.get_height())}',
                 ha='center', fontweight='bold', color=TEXT)

    fig.tight_layout()
    fig.savefig(OUT / 'dark_dataset.png')
    plt.close(fig)


def chart_failure_dark():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    prompts = ['Plain', 'p1 (Reject)', 'p2 (Morph)']
    acc = [30.4, 17.7, 21.5]
    ef1 = [0.0, 31.8, 37.3]
    frej = [0.0, 74.7, 58.2]
    x = np.arange(len(prompts))
    w = 0.25
    b1 = ax1.bar(x - w, acc, w, label='Species Acc', color=CYAN)
    b2 = ax1.bar(x, ef1, w, label='Empty F1', color=EMERALD)
    b3 = ax1.bar(x + w, frej, w, label='Animal False-Rej', color=CORAL)
    ax1.set_xticks(x)
    ax1.set_xticklabels(prompts, color=TEXT)
    ax1.set_ylim(0, 88)
    ax1.set_ylabel('Rate (%)')
    ax1.set_title('Dev Prompt Paradox (94 Clips)', fontsize=12, fontweight='bold')
    ax1.legend(loc='upper left', facecolor=BG, edgecolor=GRID, fontsize=8.5)
    for b in list(b1) + list(b2) + list(b3):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f'{b.get_height():.1f}%',
                 ha='center', fontsize=8, color=TEXT)

    cats = ['aerial (15)', 'occlusion (21)', 'small_camo (21)', 'stress (84)', 'night (21)', 'std_day (21)']
    vals = [60.0, 28.6, 28.6, 11.9, 9.5, 4.8]
    bars = ax2.barh(cats[::-1], vals[::-1], color=CORAL)
    ax2.set_xlim(0, 72)
    ax2.set_xlabel('Plain Qwen Test Accuracy (%)')
    ax2.set_title('Test Baseline Collapse by Category', fontsize=12, fontweight='bold')
    ax2.tick_params(axis='y', colors=TEXT)
    for b in bars:
        ax2.text(b.get_width() + 1.5, b.get_y() + b.get_height() / 2, f'{b.get_width():.1f}%',
                 va='center', fontsize=9, fontweight='bold', color=TEXT)

    fig.tight_layout()
    fig.savefig(OUT / 'dark_failures.png')
    plt.close(fig)


def chart_comparative_dark():
    cohorts = ['Clean\n(n=62)', 'Stress\n(n=72)', 'Combined\n(n=134)', 'Aerial\n(n=15)']
    qwen = [25.8, 13.9, 19.4, 60.0]
    snet = [46.8, 40.3, 43.3, 33.3]
    deltas = ['+21.0 pp\n[0.0, +41.8]', '+26.4 pp\n[+9.7, +44.4]', '+23.9 pp\n[+9.7, +38.2]', '-26.7 pp\nAerial Drop']

    x = np.arange(len(cohorts))
    w = 0.34
    fig, ax = plt.subplots(figsize=(8.6, 4.5))
    b1 = ax.bar(x - w / 2, qwen, w, label='Qwen 7B Plain', color=CORAL)
    b2 = ax.bar(x + w / 2, snet, w, label='MegaDetector + SpeciesNet', color=EMERALD)
    ax.set_xticks(x)
    ax.set_xticklabels(cohorts, color=TEXT, fontsize=10)
    ax.set_ylim(0, 78)
    ax.set_ylabel('Exact Species Accuracy (%)')
    ax.set_title('Strict Species Accuracy & Paired 95% CIs (Test Split)', fontsize=12, fontweight='bold')
    ax.legend(loc='upper left', facecolor=BG, edgecolor=GRID)
    for b in b1:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f'{b.get_height():.1f}%', ha='center', fontsize=9)
    for i, b in enumerate(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f'{b.get_height():.1f}%', ha='center', fontsize=9)
        top = max(qwen[i], snet[i]) + 7.5
        ax.text(x[i], top, deltas[i], ha='center', va='bottom', fontsize=8.5, fontweight='bold',
                color=EMERALD if i < 3 else AMBER)
    fig.tight_layout()
    fig.savefig(OUT / 'dark_comparative.png')
    plt.close(fig)


def chart_pareto_dark():
    pts = [
        ('Qwen 7B Plain', 24.74, 18.6, CORAL, (-15, 12)),
        ('Context Qwen', 5.06, 14.2, AMBER, (10, -14)),
        ('Detector + BioCLIP', 1.84, 17.5, INDIGO, (10, -12)),
        ('Detector + SpeciesNet', 2.32, 37.2, EMERALD, (10, -4)),
    ]
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for name, lat, acc, col, off in pts:
        ax.scatter([lat], [acc], s=210, color=col, edgecolors=TEXT, linewidth=1.3, zorder=5)
        ax.annotate(f'{name}\n({lat:.2f}s, {acc:.1f}%)', (lat, acc),
                    xytext=off, textcoords='offset points', fontsize=9, fontweight='bold', color=TEXT)
    ax.plot([1.84, 2.32], [17.5, 37.2], linestyle='--', color=EMERALD, alpha=0.8)
    ax.set_xscale('log')
    ax.set_xlim(1.2, 42)
    ax.set_ylim(8, 46)
    ax.set_xlabel('Mean Latency (s/clip, log scale)')
    ax.set_ylabel('Exact Label Accuracy (183 non-empty, %)')
    ax.set_title('Speed–Accuracy Pareto Frontier', fontsize=12, fontweight='bold')
    fig.tight_layout()
    fig.savefig(OUT / 'dark_pareto.png')
    plt.close(fig)


def render_poster_png():
    """Render a crisp 16:9 high-DPI project poster raster matching presentation/assets/project_poster.svg."""
    fig, ax = plt.subplots(figsize=(16, 9), dpi=150)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 1600)
    ax.set_ylim(0, 900)
    ax.invert_yaxis()
    ax.axis('off')

    def box(x, y, w, h, fc=CARD, ec=GRID, lw=2):
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=14',
                                      facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(rect)

    # Header
    box(28, 22, 1544, 108, fc=CARD, ec=CYAN, lw=2.2)
    ax.text(60, 68, 'WILDLIFE RECOGNITION STRESS TEST', fontsize=26, fontweight='bold', color=TEXT)
    ax.text(60, 104, 'Detector-First Specialist Pipelines vs. Real-Wild-VLM Qwen2.5-VL-7B Across Camera-Trap, Aerial, and Stress Video',
            fontsize=12.5, color=CYAN)
    ax.text(1540, 82, 'Saif Shahzad & Shahoud Shahid', fontsize=12, color=MUTED, ha='right')

    # Column 1
    box(28, 152, 492, 718)
    ax.text(56, 195, '1. PROBLEM & 312-CLIP BENCHMARK', fontsize=14.5, fontweight='bold', color=CYAN)
    for idx, (col, txt) in enumerate([
        (CORAL, 'Empty Bias: 100% false positives on plain prompt'),
        (AMBER, 'Over-Rejection: p1/p2 drop 58%–75% of animals'),
        (INDIGO, 'Latency Bottleneck: 24.74 s/clip full-frame VLM'),
    ]):
        y0 = 230 + idx * 74
        box(56, y0, 436, 58, fc=BG, ec=col, lw=1.6)
        ax.text(72, y0 + 35, txt, fontsize=10.0, fontweight='bold', color=col)

    ax.text(56, 485, 'Grouped Splits (94 Dev / 218 Test, 0 Leaks)', fontsize=13, fontweight='bold', color=CYAN)
    for idx, line in enumerate([
        '• SA-FARI (120): standard_day, night, small_camo, occlusion',
        '• Stress Variants (120): low_light, blur, downscale, occlusion',
        '• Caltech Empty Bursts (50): camera-grouped negatives',
        '• KABR Aerial Drone (22): zebra & giraffe herds (2–21)',
        '• 51 Species (30 test-only, 26 clean singletons)',
    ]):
        ax.text(56, 525 + idx * 34, line, fontsize=10.8, color='#CBD5E1')

    # Column 2
    box(548, 152, 504, 718)
    ax.text(576, 195, '2. DETECTOR-FIRST ARCHITECTURE', fontsize=14.5, fontweight='bold', color=INDIGO)
    stages = [
        (CYAN, '15-Frame Input + MegaDetectorV6', 'MDV6-yolov10-c localization'),
        (INDIGO, 'Temporal Gate + Adaptive SAHI (512px)', 'Static-box FP suppression + empty fast-exit'),
        (AMBER, 'ByteTrack + Track Merger + IR CLAHE', 'Laplacian top-K sharpest crops per track'),
        (VIOLET, 'Label-Free ViewpointRouter', 'Camera-Trap: SpeciesNet | Aerial: BioCLIP'),
    ]
    for idx, (col, title, sub) in enumerate(stages):
        y0 = 225 + idx * 96
        box(580, y0, 440, 78, fc=BG, ec=col, lw=1.8)
        ax.text(800, y0 + 33, title, fontsize=12.5, fontweight='bold', color=col, ha='center')
        ax.text(800, y0 + 58, sub, fontsize=10.5, color=MUTED, ha='center')

    box(580, 620, 440, 220, fc='#06281E', ec=EMERALD, lw=2)
    ax.text(605, 656, 'HEADLINE RESULTS (218 TEST CLIPS)', fontsize=12.5, fontweight='bold', color=EMERALD)
    for idx, metric in enumerate([
        '• Exact Accuracy: 18.6% → 37.2% (+18.6 pp)',
        '• Strict Species: 19.4% → 43.3% (+23.9 pp)',
        '• Stress Variants: 13.9% → 40.3% (+26.4 pp)',
        '• Runtime Speed: 24.74s → 2.32s (10.7x faster)',
        '• Paired 95% CI (strict): +9.7 to +38.2 pp',
    ]):
        ax.text(600, 695 + idx * 30, metric, fontsize=10.4, fontweight='bold', color=TEXT)

    # Column 3
    box(1080, 152, 492, 718)
    ax.text(1108, 195, '3. FINDINGS, TRADE-OFFS & STATUS', fontsize=14.5, fontweight='bold', color=EMERALD)
    cards = [
        (EMERALD, 'Specialist Beats Generalist on Traps',
         ['BioCLIP (17.5%) & Context Qwen (14.2%) trailed;',
          'SpeciesNet excels on tight camera-trap crops.']),
        (AMBER, 'Open Domain Boundaries',
         ['• Aerial: SpeciesNet 33.3% vs BioCLIP 73.3%',
          '• Small/Camouflaged strict: 0/5 for both',
          '• Empty F1 capped at 36.4% at 0.40 gate']),
        (VIOLET, 'Verified Code & MoLab GPU Queue',
         ['• 32 pytest tests passing; Gradio demo ready',
          '• MoLab RTX Pro 6000 queued: test p1/p2,',
          '  A0–A7 ablations & fresh confirmatory split']),
        (CYAN, 'Repository & Reproducibility',
         ['Saif1Shahzad/wildlife-recognition-stress-test',
          'Report PDF • Presentation • Demo • Marimo GPU']),
    ]
    y_cur = 225
    for col, title, lines in cards:
        h = 100 + (len(lines) - 2) * 26
        box(1108, y_cur, 436, h, fc=BG, ec=col, lw=1.6)
        ax.text(1128, y_cur + 32, title, fontsize=12, fontweight='bold', color=col)
        for j, l in enumerate(lines):
            ax.text(1128, y_cur + 60 + j * 25, l, fontsize=10.5, color='#E2E8F0')
        y_cur += h + 18

    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(OUT.parent / 'project_poster.png', facecolor=BG)
    plt.close(fig)


def chart_confirmatory_dark():
    summary_path = Path(__file__).resolve().parent.parent / 'results' / 'summary' / 'public_confirmatory_summary.json'
    if not summary_path.is_file():
        return
    data = read_json(summary_path)['summary']
    keep_ids = [
        ('A0_qwen_baseline', 'A0 Plain'),
        ('A0_qwen_p2', 'A0 p2'),
        ('A2_bioclip', 'A2 BioCLIP'),
        ('A3_speciesnet', 'A3 SNet'),
        ('A3b_speciesnet_temporal', 'A3b SNet+TG'),
        ('A4_hybrid_router', 'A4 Hybrid'),
        ('A6_sahi_ir', 'A6 +SAHI/IR'),
        ('A7_full_system', 'A7 Full'),
    ]
    by_id = {r['id']: r for r in data}
    labels = [lbl for rid, lbl in keep_ids if rid in by_id]
    acc = [by_id[rid]['accuracy'] * 100 for rid, _ in keep_ids if rid in by_id]
    ef1 = [(by_id[rid]['empty_f1'] or 0) * 100 for rid, _ in keep_ids if rid in by_id]

    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    b1 = ax.bar(x - w / 2, acc, w, label='Species Acc (%)', color=CYAN)
    b2 = ax.bar(x + w / 2, ef1, w, label='Empty F1 (%)', color=EMERALD)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, color=TEXT, fontsize=8.5)
    ax.set_ylim(0, 64)
    ax.set_ylabel('Score (%)')
    ax.set_title('Confirmatory A0–A7 Ablations (RTX PRO 6000, n=130)', fontsize=12, fontweight='bold')
    ax.legend(loc='upper right', facecolor=BG, edgecolor=GRID)
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f'{b.get_height():.0f}%',
                ha='center', fontsize=7.5, color=TEXT)
    fig.tight_layout()
    fig.savefig(OUT / 'dark_confirmatory.png')
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    setup_dark()
    chart_dataset_dark()
    chart_failure_dark()
    chart_comparative_dark()
    chart_pareto_dark()
    chart_confirmatory_dark()
    render_poster_png()
    print(f'Generated slide charts and project_poster.png in {OUT.parent}')


if __name__ == '__main__':
    main()

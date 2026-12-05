"""Generate publication-quality 300-DPI figures from manifest data and verified audit results."""
from collections import Counter
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from config import DATA, DOCS, read_json

OUT_DIR = DOCS / 'report_assets' / 'figures'


def setup_style():
    plt.rcParams.update({
        'figure.facecolor': '#FFFFFF',
        'axes.facecolor': '#F8FAFC',
        'axes.edgecolor': '#CBD5E1',
        'axes.grid': True,
        'grid.color': '#E2E8F0',
        'grid.linestyle': '--',
        'grid.linewidth': 0.7,
        'font.family': 'sans-serif',
        'font.size': 10,
        'axes.titlesize': 12,
        'axes.titleweight': 'bold',
        'axes.labelsize': 10,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'legend.fontsize': 9,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
    })


def fig1_pipeline_comparison():
    """Plot exact manifest-label accuracy, empty F1, and count MAE across recorded test pipelines."""
    systems = ['Qwen 7B\nPlain', 'Detector +\nContext Qwen', 'Detector +\nBioCLIP', 'Detector +\nSpeciesNet']
    acc = [18.6, 14.2, 17.5, 37.2]
    empty_f1 = [0.0, 36.4, 36.4, 36.4]
    mae = [1.22, 0.99, 0.99, 0.99]

    x = np.arange(len(systems))
    width = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={'width_ratios': [2, 1]})
    bars1 = ax1.bar(x - width / 2, acc, width, label='Species Accuracy (183 non-empty, %)', color='#2563EB')
    bars2 = ax1.bar(x + width / 2, empty_f1, width, label='Empty-Rejection F1 (35 empty, %)', color='#059669')
    ax1.set_xticks(x)
    ax1.set_xticklabels(systems)
    ax1.set_ylim(0, 50)
    ax1.set_ylabel('Score (%)')
    ax1.set_title('Test Recognition Accuracy & Empty Rejection (n=218)')
    ax1.legend(loc='upper left', frameon=True)
    for b in list(bars1) + list(bars2):
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 1.0, f'{h:.1f}%', ha='center', va='bottom', fontsize=8.5)

    bars3 = ax2.bar(systems, mae, width=0.52, color=['#DC2626', '#475569', '#475569', '#475569'])
    ax2.set_ylim(0, 1.55)
    ax2.set_ylabel('Mean Absolute Error (animals/clip)')
    ax2.set_title('Counting MAE (Lower is Better)')
    ax2.tick_params(axis='x', labelsize=8)
    for b in bars3:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 0.04, f'{h:.2f}', ha='center', va='bottom', fontsize=8.5)

    fig.tight_layout()
    fig.savefig(OUT_DIR / 'fig1_pipeline_comparison.png')
    plt.close(fig)


def fig2_clean_vs_stress_ci():
    """Plot strict species-level accuracy across clean, stress, and combined test subsets with paired 95% CIs."""
    cohorts = ['Clean Sources\n(n=62)', 'Stress Variants\n(n=72)', 'Combined Strict\n(n=134)', 'Aerial Subset\n(n=15)']
    qwen = [25.8, 13.9, 19.4, 60.0]
    speciesnet = [46.8, 40.3, 43.3, 33.3]
    gains = ['+21.0 pp\n[0.0, +41.8]', '+26.4 pp\n[+9.7, +44.4]', '+23.9 pp\n[+9.7, +38.2]', '-26.7 pp\n(Regression)']

    x = np.arange(len(cohorts))
    width = 0.34
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    b1 = ax.bar(x - width / 2, qwen, width, label='Qwen 7B Plain Baseline', color='#F43F5E')
    b2 = ax.bar(x + width / 2, speciesnet, width, label='MegaDetector + SpeciesNet', color='#10B981')
    ax.set_xticks(x)
    ax.set_xticklabels(cohorts)
    ax.set_ylim(0, 76)
    ax.set_ylabel('Exact Species Accuracy (%)')
    ax.set_title('Strict Species-Level Accuracy: Clean vs. Stress & Aerial Domain Shift')
    ax.legend(loc='upper left', frameon=True)

    for b in b1:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f'{b.get_height():.1f}%', ha='center', fontsize=8.5)
    for idx, b in enumerate(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f'{b.get_height():.1f}%', ha='center', fontsize=8.5)
        top = max(qwen[idx], speciesnet[idx]) + 7.5
        color = '#047857' if idx < 3 else '#B91C1C'
        ax.text(x[idx], top, gains[idx], ha='center', va='bottom', fontsize=8, fontweight='bold', color=color)

    fig.tight_layout()
    fig.savefig(OUT_DIR / 'fig2_clean_vs_stress_ci.png')
    plt.close(fig)


def fig3_latency_accuracy_pareto():
    """Plot latency (log scale) vs. exact manifest-label accuracy on the 218-clip test set."""
    points = [
        ('Qwen 7B Plain', 24.74, 18.6, '#E11D48', (0, 10)),
        ('Detector + Context Qwen', 5.06, 14.2, '#F59E0B', (8, -14)),
        ('Detector + BioCLIP', 1.84, 17.5, '#6366F1', (8, -12)),
        ('Detector + SpeciesNet', 2.32, 37.2, '#059669', (8, -4)),
    ]
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    for name, lat, acc, color, offset in points:
        ax.scatter([lat], [acc], s=180, color=color, edgecolors='#0F172A', linewidth=1.2, zorder=4)
        ax.annotate(f'{name}\n({lat:.2f}s, {acc:.1f}%)', (lat, acc),
                    xytext=offset, textcoords='offset points', fontsize=8.5, fontweight='bold', color='#1E293B')

    ax.plot([1.84, 2.32], [17.5, 37.2], linestyle='--', color='#059669', alpha=0.7, label='Pareto frontier')
    ax.set_xscale('log')
    ax.set_xlim(1.2, 40)
    ax.set_ylim(8, 46)
    ax.set_xlabel('Mean End-to-End Latency (seconds / clip, log scale)')
    ax.set_ylabel('Exact Manifest-Label Accuracy (183 non-empty, %)')
    ax.set_title('Speed–Accuracy Trade-off on Held-Out Evaluation Split')
    ax.annotate('10.7x faster\n& 2.0x accuracy', xy=(2.32, 37.2), xytext=(6.5, 34.0),
                arrowprops=dict(arrowstyle='->', color='#059669', lw=1.5),
                fontsize=9, fontweight='bold', color='#047857')
    fig.tight_layout()
    fig.savefig(OUT_DIR / 'fig3_latency_accuracy_pareto.png')
    plt.close(fig)


def fig4_dataset_distribution():
    """Plot category split counts and species long-tail split mismatch directly from manifests."""
    gt = read_json(DATA / 'ground_truth.json')
    splits = read_json(DATA / 'splits.json')
    dev_set, test_set = set(splits['dev']), set(splits['test'])
    row_map = {r['clip_id']: r for r in gt}

    cats = sorted({r['category'] for r in gt})
    dev_counts = [sum(1 for c in dev_set if row_map[c]['category'] == cat) for cat in cats]
    test_counts = [sum(1 for c in test_set if row_map[c]['category'] == cat) for cat in cats]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={'width_ratios': [1.35, 1]})
    y = np.arange(len(cats))
    ax1.barh(y, dev_counts, label='Dev (94 clips, 30.1%)', color='#3B82F6')
    ax1.barh(y, test_counts, left=dev_counts, label='Test (218 clips, 69.9%)', color='#0F172A', alpha=0.82)
    ax1.set_yticks(y)
    ax1.set_yticklabels(cats)
    ax1.set_xlabel('Clip Count')
    ax1.set_title('Manifest Category Breakdown (312 Clips Total)')
    ax1.legend(loc='lower right', frameon=True)
    for idx, (d, t) in enumerate(zip(dev_counts, test_counts)):
        ax1.text(d + t + 1.5, idx, f'{d + t} ({d}/{t})', va='center', fontsize=8.5)
    ax1.set_xlim(0, 145)

    dev_sp = {row_map[c]['species'] for c in dev_set if not row_map[c]['is_empty']}
    test_sp = {row_map[c]['species'] for c in test_set if not row_map[c]['is_empty']}
    overlap_counts = [
        len(dev_sp & test_sp),
        len(test_sp - dev_sp),
        len(dev_sp - test_sp),
    ]
    labels = ['Shared Dev & Test\n(17 species)', 'Test-Only\n(30 species)', 'Dev-Only\n(4 species)']
    colors = ['#10B981', '#F59E0B', '#EF4444']
    bars = ax2.bar(labels, overlap_counts, color=colors, width=0.55)
    ax2.set_ylim(0, 36)
    ax2.set_ylabel('Unique Species Labels (51 Total)')
    ax2.set_title('Species Split Coverage (Category-Stratified)')
    for b in bars:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f'{int(b.get_height())}', ha='center', fontweight='bold')

    fig.tight_layout()
    fig.savefig(OUT_DIR / 'fig4_dataset_distribution.png')
    plt.close(fig)


def fig5_baseline_failure_taxonomy():
    """Plot dev prompt trade-offs (baseline vs p1 vs p2) and test category accuracy."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2))
    prompts = ['Plain Baseline', 'p1 (Rejection)', 'p2 (Morphology)']
    acc = [30.4, 17.7, 21.5]
    empty_f1 = [0.0, 31.8, 37.3]
    false_rej = [0.0, 59 / 79 * 100, 46 / 79 * 100]

    x = np.arange(len(prompts))
    w = 0.26
    b1 = ax1.bar(x - w, acc, w, label='Species Accuracy (%)', color='#2563EB')
    b2 = ax1.bar(x, empty_f1, w, label='Empty F1 (%)', color='#059669')
    b3 = ax1.bar(x + w, false_rej, w, label='Animal False-Rejected (%)', color='#E11D48')
    ax1.set_xticks(x)
    ax1.set_xticklabels(prompts)
    ax1.set_ylim(0, 88)
    ax1.set_ylabel('Rate (%)')
    ax1.set_title('Dev Prompt Trade-off: Non-Empty Bias vs. Over-Rejection')
    ax1.legend(loc='upper left', fontsize=8, frameon=True)
    for b in list(b1) + list(b2) + list(b3):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f'{b.get_height():.1f}%', ha='center', fontsize=7.5)

    test_cats = ['aerial\n(15)', 'occlusion_multi\n(21)', 'small_camo\n(21)', 'stress\n(84)', 'night\n(21)', 'standard_day\n(21)']
    test_acc = [60.0, 28.6, 28.6, 11.9, 9.5, 4.8]
    bars = ax2.barh(test_cats[::-1], test_acc[::-1], color='#F43F5E', alpha=0.88)
    ax2.set_xlim(0, 72)
    ax2.set_xlabel('Plain Qwen Test Accuracy (%)')
    ax2.set_title('Test Baseline Species Accuracy by Category')
    for b in bars:
        ax2.text(b.get_width() + 1.2, b.get_y() + b.get_height() / 2, f'{b.get_width():.1f}%', va='center', fontsize=8.5)

    fig.tight_layout()
    fig.savefig(OUT_DIR / 'fig5_baseline_failure_taxonomy.png')
    plt.close(fig)


def fig6_public_confirmatory_ablation():
    """Plot the 130-clip RTX PRO 6000 public confirmatory A0-A7 ablation ladder directly from summary JSON."""
    summary_path = Path(__file__).resolve().parent.parent / 'results' / 'summary' / 'public_confirmatory_summary.json'
    data = read_json(summary_path)['summary']
    short_names = {
        'A0_qwen_baseline': 'A0 Qwen\nPlain',
        'A0_qwen_p1': 'A0 Qwen\np1',
        'A0_qwen_p2': 'A0 Qwen\np2',
        'A2_bioclip': 'A2\nBioCLIP',
        'A3_speciesnet': 'A3\nSpeciesNet',
        'A3b_speciesnet_temporal': 'A3b SNet+\nTempGate',
        'A4_hybrid_router': 'A4 Hybrid\nRouter',
        'A5_temporal_gate': 'A5 +Temp\nGate',
        'A6_sahi_ir': 'A6 +SAHI\n+IR CLAHE',
        'A7_full_system': 'A7 Full\nSystem',
    }
    labels = [short_names.get(r['id'], r['id']) for r in data]
    acc = [r['accuracy'] * 100 for r in data]
    ef1 = [(r['empty_f1'] or 0) * 100 for r in data]
    mae = [r['counting_mae'] for r in data]

    x = np.arange(len(labels))
    w = 0.36
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), gridspec_kw={'width_ratios': [2.2, 1]})
    b1 = ax1.bar(x - w / 2, acc, w, label='Species Accuracy (%)', color='#2563EB')
    b2 = ax1.bar(x + w / 2, ef1, w, label='Empty-Rejection F1 (%)', color='#059669')
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8)
    ax1.set_ylim(0, 64)
    ax1.set_ylabel('Score (%)')
    ax1.set_title('Public Confirmatory Ablation Ladder (RTX PRO 6000, n=130)')
    ax1.legend(loc='upper right', frameon=True)
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 1.0, f'{h:.0f}%', ha='center', fontsize=7)

    colors_mae = ['#DC2626' if 'qwen' in r['id'] else ('#059669' if r['id'] == 'A3b_speciesnet_temporal' else '#475569') for r in data]
    b3 = ax2.barh(labels[::-1], mae[::-1], color=colors_mae[::-1])
    ax2.set_xlim(0, 1.45)
    ax2.set_xlabel('Counting MAE (Lower is Better)')
    ax2.set_title('Counting Error Across Ablations')
    ax2.tick_params(axis='y', labelsize=7.5)
    for b in b3:
        ax2.text(b.get_width() + 0.03, b.get_y() + b.get_height() / 2, f'{b.get_width():.2f}', va='center', fontsize=7.5)

    fig.tight_layout()
    fig.savefig(OUT_DIR / 'fig6_public_confirmatory_ablation.png')
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    setup_style()
    fig1_pipeline_comparison()
    fig2_clean_vs_stress_ci()
    fig3_latency_accuracy_pareto()
    fig4_dataset_distribution()
    fig5_baseline_failure_taxonomy()
    if (Path(__file__).resolve().parent.parent / 'results' / 'summary' / 'public_confirmatory_summary.json').is_file():
        fig6_public_confirmatory_ablation()
    print(f'Generated figures in {OUT_DIR}')


if __name__ == '__main__':
    main()

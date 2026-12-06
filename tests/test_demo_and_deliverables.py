from pathlib import Path

from demo.app import build_demo, inspect_curated_clip

ROOT = Path(__file__).resolve().parent.parent


def test_demo_builds_and_inspects_offline(monkeypatch, tmp_path):
    monkeypatch.setattr('demo.app.CLIPS', tmp_path)
    app = build_demo()
    assert app is not None
    info, video, sheet = inspect_curated_clip('stress', 'sa_fari_000542_low_light.mp4')
    assert 'ninebanded armadillo' in info
    assert video is None
    assert sheet is not None and Path(sheet).is_file()


def test_final_deliverables_exist():
    assert (ROOT / 'report' / 'final_report.md').is_file()
    pdf = ROOT / 'report' / 'final_report.pdf'
    assert pdf.is_file() and pdf.stat().st_size > 100_000
    pptx = ROOT / 'presentation' / 'wildlife_stress_test_presentation.pptx'
    assert pptx.is_file() and pptx.stat().st_size > 500_000
    assert (ROOT / 'notebooks' / 'molab_gpu_experiments.py').is_file()
    for name in (
        'fig1_pipeline_comparison.png',
        'fig2_clean_vs_stress_ci.png',
        'fig3_latency_accuracy_pareto.png',
        'fig4_dataset_distribution.png',
        'fig5_baseline_failure_taxonomy.png',
    ):
        assert (ROOT / 'docs' / 'report_assets' / 'figures' / name).is_file()

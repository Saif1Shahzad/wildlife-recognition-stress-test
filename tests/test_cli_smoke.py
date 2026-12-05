import subprocess
import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parent.parent

CLI_MODULES = [
    'baseline.run_baseline',
    'improved.run_improved',
    'improved.vlm_fallback',
    'improved.context_qwen',
    'eval.evaluate',
    'eval.failure_analysis',
    'eval.tune_thresholds',
    'eval.run_ablations',
    'eval.make_visuals',
    'eval.run_public_confirmatory',
    'eval.recognition_replay',
    'eval.temporal_rejection',
    'eval.crop_fallback',
    'scripts.download_models',
    'scripts.fetch_aerial_dataset',
    'scripts.fetch_empty_clips',
    'scripts.fetch_public_confirmatory',
    'scripts.make_species_names',
    'scripts.make_splits',
    'scripts.make_stress_variants',
    'scripts.run_dev',
    'scripts.run_submission',
]


@pytest.mark.parametrize('module', CLI_MODULES)
def test_cli_help(module):
    proc = subprocess.run([sys.executable, '-m', module, '--help'], cwd=str(ROOT),
                          capture_output=True, text=True)
    assert proc.returncode == 0, f'{module} failed: {proc.stderr}'

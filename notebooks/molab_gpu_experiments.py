import marimo

__generated_with = "0.11.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import os
    import shutil
    import subprocess
    from pathlib import Path
    import marimo as mo
    import torch

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU-only"
    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        if torch.cuda.is_available()
        else 0.0
    )
    disk_free_gb = shutil.disk_usage(".").free / (1024 ** 3)
    mo.md(
        f"""
        # Wildlife Recognition Stress Test — MoLab GPU Execution Notebook
        - **Torch:** `{torch.__version__}` | **CUDA available:** `{torch.cuda.is_available()}`
        - **Device:** `{gpu_name}` ({vram_gb:.1f} GB VRAM) | **Free Disk:** `{disk_free_gb:.1f} GB`
        """
    )
    return Path, mo, os, shutil, subprocess, torch


@app.cell
def _(mo):
    run_setup = mo.ui.run_button(label="1. Install CUDA Dependencies & Verify Models")
    run_dataset = mo.ui.run_button(label="2. Fetch Public Data & Verify Manifest")
    run_gpu_queue = mo.ui.run_button(label="3. Run Prioritized GPU Experiments (Baseline + Ablations)")
    export_summaries = mo.ui.run_button(label="4. Export Tracked Summaries to results/summary/")
    mo.hstack([run_setup, run_dataset, run_gpu_queue, export_summaries])
    return export_summaries, run_dataset, run_gpu_queue, run_setup


@app.cell
def _(mo, run_setup, subprocess):
    setup_log = "Click button 1 to install CUDA dependencies and verify model caches."
    if run_setup.value:
        _cmds = [
            ["pip", "install", "-q", "-r", "requirements-cuda.txt"],
            ["pip", "install", "-q", "--no-deps", "PytorchWildlife==1.3.1"],
            ["python", "-m", "scripts.download_models", "detector", "qwen", "bioclip"],
        ]
        _outputs = []
        for _cmd in _cmds:
            _proc = subprocess.run(_cmd, capture_output=True, text=True)
            _outputs.append(f"$ {' '.join(_cmd)} (rc={_proc.returncode})\n{_proc.stdout[-800:]}\n{_proc.stderr[-400:]}")
            if _proc.returncode != 0:
                break
        setup_log = "\n\n".join(_outputs)
    mo.code(setup_log)
    return (setup_log,)


@app.cell
def _(Path, mo, run_dataset, subprocess):
    dataset_status = "Click button 2 to fetch public Caltech/KABR clips and verify SA-FARI availability."
    if run_dataset.value:
        _clips_dir = Path("data/clips")
        _clips_dir.mkdir(parents=True, exist_ok=True)
        _safari_count = len(list(_clips_dir.glob("sa_fari_*.mp4")))
        _logs = [f"Local SA-FARI clips found: {_safari_count}/120"]
        for _mod in ["scripts.fetch_aerial_dataset", "scripts.fetch_empty_clips"]:
            _proc = subprocess.run(["python", "-m", _mod], capture_output=True, text=True)
            _logs.append(f"$ python -m {_mod} -> rc={_proc.returncode}\n{_proc.stdout[-500:]}")
        if _safari_count == 120:
            for _mod in ["scripts.make_stress_variants", "scripts.make_splits", "scripts.make_species_names"]:
                _proc = subprocess.run(["python", "-m", _mod], capture_output=True, text=True)
                _logs.append(f"$ python -m {_mod} -> rc={_proc.returncode}\n{_proc.stdout[-400:]}")
        else:
            _logs.append(
                "NOTE: Upload or mount the 120 SA-FARI clips into data/clips/ before running stress-variant "
                "generation and full-manifest evaluation."
            )
        dataset_status = "\n\n".join(_logs)
    mo.code(dataset_status)
    return (dataset_status,)


@app.cell
def _(mo, run_gpu_queue, subprocess):
    queue_log = "Click button 3 to execute prioritized resumable GPU experiments."
    if run_gpu_queue.value:
        _queue = [
            # P0: Fair empty-rejection baseline on test split
            ["python", "-m", "baseline.run_baseline", "--model", "qwen", "--prompt", "p1", "--split", "test", "--limit", "5"],
            ["python", "-m", "baseline.run_baseline", "--model", "qwen", "--prompt", "p1", "--split", "test"],
            ["python", "-m", "baseline.run_baseline", "--model", "qwen", "--prompt", "p2", "--split", "test"],
            ["python", "-m", "eval.failure_analysis", "--model", "qwen", "--split", "test", "--prompts", "baseline", "p1", "p2", "--visuals", "--output", "docs/failure_analysis_test.md"],
            # P1: Expanded dev threshold tuning (including >0.40) and full A0-A7 ablations
            ["python", "-m", "eval.tune_thresholds"],
            ["python", "-m", "eval.run_ablations", "--split", "test", "--execute"],
            # P2: Visual before/after grids
            ["python", "-m", "eval.make_visuals", "--split", "test"],
        ]
        _logs = []
        for _cmd in _queue:
            _proc = subprocess.run(_cmd, capture_output=True, text=True)
            _logs.append(f"$ {' '.join(_cmd)} -> rc={_proc.returncode}\n{_proc.stdout[-600:]}\n{_proc.stderr[-400:]}")
            if _proc.returncode != 0:
                break
        queue_log = "\n\n".join(_logs)
    mo.code(queue_log)
    return (queue_log,)


@app.cell
def _(Path, export_summaries, mo, shutil):
    export_log = "Click button 4 to copy compact JSON/CSV summaries into results/summary/ for GitHub sync."
    if export_summaries.value:
        src = Path("results")
        dst = Path("results/summary")
        dst.mkdir(parents=True, exist_ok=True)
        copied = []
        for name in [
            "paired_test.json",
            "paired_test.csv",
            "ablation_summary.csv",
            "ablation_summary_test.json",
            "speciesnet_strict_audit.json",
            "speciesnet_taxonomy_mapping.csv",
            "submission_baseline_audit.json",
            "tuning_dev.json",
        ]:
            if (src / name).is_file():
                shutil.copy2(src / name, dst / name)
                copied.append(name)
        export_log = f"Copied {len(copied)} summary files into results/summary/: {copied}"
    mo.md(f"```\n{export_log}\n```")
    return (export_log,)


if __name__ == "__main__":
    app.run()

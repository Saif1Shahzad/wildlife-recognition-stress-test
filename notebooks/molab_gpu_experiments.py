import marimo

__generated_with = "0.11.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    import os
    import shutil
    import subprocess
    import sys
    import zipfile
    from pathlib import Path
    import marimo as mo

    _repo_url = "https://github.com/Saif1Shahzad/wildlife-recognition-stress-test.git"
    _cwd = Path.cwd()
    if not ((_cwd / "config.py").is_file() and (_cwd / "data" / "ground_truth.json").is_file()):
        _target = _cwd / "wildlife-recognition-stress-test"
        if not _target.exists():
            subprocess.run(["git", "clone", _repo_url, str(_target)], check=True)
        else:
            subprocess.run(["git", "-C", str(_target), "pull", "--ff-only"], check=False)
        os.chdir(_target)

    try:
        import torch

        _torch_ver = torch.__version__
        _cuda_ok = torch.cuda.is_available()
        _gpu_name = torch.cuda.get_device_name(0) if _cuda_ok else "CPU-only"
        _vram_gb = (
            torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            if _cuda_ok
            else 0.0
        )
    except Exception:
        _torch_ver, _cuda_ok, _gpu_name, _vram_gb = "not installed yet", False, "CPU / pending setup", 0.0

    _disk_free_gb = shutil.disk_usage(".").free / (1024 ** 3)
    mo.md(
        f"""
        # Wildlife Recognition Stress Test — Standalone MoLab GPU Notebook
        - **Workspace:** `{Path.cwd()}`
        - **Torch:** `{_torch_ver}` | **CUDA available:** `{_cuda_ok}`
        - **Device:** `{_gpu_name}` ({_vram_gb:.1f} GB VRAM) | **Free Disk:** `{_disk_free_gb:.1f} GB`
        """
    )
    return Path, json, mo, os, shutil, subprocess, sys, zipfile


@app.cell
def _(mo):
    safari_zip_upload = mo.ui.file(
        filetypes=[".zip"],
        multiple=False,
        label="Optional: Upload SA-FARI clips (.zip containing sa_fari_*.mp4)",
    )
    safari_source_input = mo.ui.text(
        value="",
        placeholder="Optional: local folder path or direct https:// URL to sa_fari_clips.zip",
        label="Or SA-FARI local path / URL",
        full_width=True,
    )
    run_setup = mo.ui.run_button(label="1. Install CUDA Deps & Verify Models (+ SpeciesNet)")
    run_public_confirmatory = mo.ui.run_button(label="1B. Run Public Confirmatory + A0–A7 Ablations (No SA-FARI Needed)")
    run_dataset = mo.ui.run_button(label="2. Load SA-FARI + Fetch Public Data + Build Stress/Splits")
    run_gpu_queue = mo.ui.run_button(label="3. Run Prioritized GPU Experiments (Baseline + Ablations)")
    export_summaries = mo.ui.run_button(label="4. Export Tracked Summaries to results/summary/")
    mo.vstack([
        safari_zip_upload,
        safari_source_input,
        mo.hstack([run_setup, run_public_confirmatory]),
        mo.hstack([run_dataset, run_gpu_queue, export_summaries]),
    ])
    return (
        export_summaries,
        run_dataset,
        run_gpu_queue,
        run_public_confirmatory,
        run_setup,
        safari_source_input,
        safari_zip_upload,
    )


@app.cell
def _(Path, json, mo, run_setup, shutil, subprocess, sys):
    setup_log = "Click Button 1 to install CUDA dependencies, cache Qwen/MegaDetector/BioCLIP, and fetch SpeciesNet v4.0.3a."
    if run_setup.value:
        _py = sys.executable
        _installer = ["uv", "pip", "install", "--python", _py, "-q"] if shutil.which("uv") else [_py, "-m", "pip", "install", "-q"]
        _cmds = [
            [*_installer, "-r", "requirements-cuda.txt"],
            [*_installer, "--no-deps", "PytorchWildlife==1.3.1"],
            [*_installer, "kagglehub"],
            [_py, "-m", "scripts.download_models", "detector", "qwen", "bioclip"],
        ]
        _outputs = []
        _ok = True
        for _cmd in _cmds:
            _proc = subprocess.run(_cmd, capture_output=True, text=True)
            _outputs.append(f"$ {' '.join(_cmd)} (rc={_proc.returncode})\n{_proc.stdout[-800:]}\n{_proc.stderr[-400:]}")
            if _proc.returncode != 0:
                _ok = False
                break

        if _ok:
            _snet_dir = Path("models_cache/speciesnet-v4.0.3a")
            if not _snet_dir.is_dir():
                try:
                    import kagglehub

                    _dl = Path(kagglehub.model_download("google/speciesnet/pyTorch/v4.0.3a/1"))
                    shutil.copytree(_dl, _snet_dir, dirs_exist_ok=True)
                    _outputs.append(f"Downloaded SpeciesNet bundle into {_snet_dir}")
                except Exception as _err:
                    _outputs.append(f"SpeciesNet download skipped/failed ({type(_err).__name__}: {_err})")

            _info_file = _snet_dir / "info.json"
            if _info_file.is_file():
                _info = json.loads(_info_file.read_text(encoding="utf-8"))
                _info["detector"] = str(Path("models_cache/torch/hub/checkpoints/MDV6-yolov10-c.pt").resolve())
                _info_file.write_text(json.dumps(_info, indent=2) + "\n", encoding="utf-8")
                _v = subprocess.run([_py, "-m", "scripts.download_models", "detector", "qwen", "bioclip", "speciesnet"],
                                    capture_output=True, text=True)
                _outputs.append(f"$ verify speciesnet -> rc={_v.returncode}\n{_v.stdout[-500:]}\n{_v.stderr[-300:]}")
        setup_log = "\n\n".join(_outputs)
    mo.md(f"```\n{setup_log}\n```")
    return (setup_log,)


@app.cell
def _(Path, mo, run_public_confirmatory, subprocess, sys):
    public_log = "Click Button 1B (after Button 1) to run the 100% public Caltech + KABR + Stress confirmatory A0-A7 benchmark."
    _summary_md = ""
    if run_public_confirmatory.value:
        _py = sys.executable
        _cmds = [
            [_py, "-m", "scripts.fetch_public_confirmatory"],
            [_py, "-m", "eval.run_public_confirmatory"],
        ]
        _logs = []
        for _cmd in _cmds:
            _proc = subprocess.run(_cmd, capture_output=True, text=True)
            _logs.append(f"$ {' '.join(_cmd)} -> rc={_proc.returncode}\n{_proc.stdout[-800:]}\n{_proc.stderr[-400:]}")
            if _proc.returncode != 0:
                break
        public_log = "\n\n".join(_logs)
        _md_file = Path("docs/report_assets/public_confirmatory_ablation.md")
        if _md_file.is_file():
            _summary_md = "\n\n" + _md_file.read_text(encoding="utf-8")
    mo.vstack([mo.md(f"```\n{public_log}\n```"), mo.md(_summary_md)])
    return (public_log,)


@app.cell
def _(
    Path,
    mo,
    run_dataset,
    safari_source_input,
    safari_zip_upload,
    shutil,
    subprocess,
    sys,
    zipfile,
):
    dataset_status = "Upload/link SA-FARI clips (if available) and click Button 2."
    if run_dataset.value:
        _py = sys.executable
        _clips_dir = Path("data/clips")
        _clips_dir.mkdir(parents=True, exist_ok=True)
        _logs = []

        if safari_zip_upload.value is not None:
            _zip_tmp = Path("data/acquisition/uploaded_safari.zip")
            _zip_tmp.parent.mkdir(parents=True, exist_ok=True)
            _zip_tmp.write_bytes(safari_zip_upload.value.contents)
            with zipfile.ZipFile(_zip_tmp) as _zf:
                _extracted = 0
                for _member in _zf.infolist():
                    _fname = Path(_member.filename).name
                    if _fname.startswith("sa_fari_") and _fname.endswith(".mp4"):
                        (_clips_dir / _fname).write_bytes(_zf.read(_member))
                        _extracted += 1
            _logs.append(f"Extracted {_extracted} SA-FARI clips from uploaded zip.")

        _src_val = safari_source_input.value.strip()
        if _src_val:
            if _src_val.startswith("http://") or _src_val.startswith("https://"):
                from urllib.request import urlretrieve

                _dl_zip = Path("data/acquisition/remote_safari.zip")
                _dl_zip.parent.mkdir(parents=True, exist_ok=True)
                urlretrieve(_src_val, _dl_zip)
                with zipfile.ZipFile(_dl_zip) as _zf:
                    _extracted = 0
                    for _member in _zf.infolist():
                        _fname = Path(_member.filename).name
                        if _fname.startswith("sa_fari_") and _fname.endswith(".mp4"):
                            (_clips_dir / _fname).write_bytes(_zf.read(_member))
                            _extracted += 1
                _logs.append(f"Extracted {_extracted} SA-FARI clips from URL.")
            elif Path(_src_val).is_dir():
                _copied = 0
                for _mp4 in Path(_src_val).rglob("sa_fari_*.mp4"):
                    shutil.copy2(_mp4, _clips_dir / _mp4.name)
                    _copied += 1
                _logs.append(f"Copied {_copied} SA-FARI clips from {_src_val}.")

        _safari_count = len([p for p in _clips_dir.glob("sa_fari_*.mp4") if "_" not in p.stem.removeprefix("sa_fari_")])
        _logs.append(f"Base SA-FARI clips present: {_safari_count}/120")

        for _mod in ["scripts.fetch_aerial_dataset", "scripts.fetch_empty_clips"]:
            _proc = subprocess.run([_py, "-m", _mod], capture_output=True, text=True)
            _logs.append(f"$ python -m {_mod} -> rc={_proc.returncode}\n{_proc.stdout[-500:]}")

        if _safari_count >= 120:
            for _mod in ["scripts.make_stress_variants", "scripts.make_splits", "scripts.make_species_names"]:
                _proc = subprocess.run([_py, "-m", _mod], capture_output=True, text=True)
                _logs.append(f"$ python -m {_mod} -> rc={_proc.returncode}\n{_proc.stdout[-400:]}")
        else:
            _logs.append(
                "NOTE: Provide all 120 base sa_fari_*.mp4 clips above before running stress-variant "
                "generation and full-manifest evaluation."
            )
        dataset_status = "\n\n".join(_logs)
    mo.md(f"```\n{dataset_status}\n```")
    return (dataset_status,)


@app.cell
def _(mo, run_gpu_queue, subprocess, sys):
    queue_log = "Click Button 3 to execute prioritized resumable GPU experiments on the 312-clip SA-FARI manifest."
    if run_gpu_queue.value:
        _py = sys.executable
        _queue = [
            [_py, "-m", "baseline.run_baseline", "--model", "qwen", "--prompt", "p1", "--split", "test", "--limit", "5"],
            [_py, "-m", "baseline.run_baseline", "--model", "qwen", "--prompt", "p1", "--split", "test"],
            [_py, "-m", "baseline.run_baseline", "--model", "qwen", "--prompt", "p2", "--split", "test"],
            [_py, "-m", "eval.failure_analysis", "--model", "qwen", "--split", "test", "--prompts", "baseline", "p1", "p2", "--visuals", "--output", "docs/failure_analysis_test.md"],
            [_py, "-m", "eval.tune_thresholds"],
            [_py, "-m", "eval.run_ablations", "--split", "test", "--execute"],
            [_py, "-m", "eval.make_visuals", "--split", "test"],
        ]
        _logs = []
        for _cmd in _queue:
            _proc = subprocess.run(_cmd, capture_output=True, text=True)
            _logs.append(f"$ {' '.join(_cmd)} -> rc={_proc.returncode}\n{_proc.stdout[-600:]}\n{_proc.stderr[-400:]}")
            if _proc.returncode != 0:
                break
        queue_log = "\n\n".join(_logs)
    mo.md(f"```\n{queue_log}\n```")
    return (queue_log,)


@app.cell
def _(Path, export_summaries, mo, shutil):
    export_log = "Click Button 4 to copy compact JSON/CSV summaries into results/summary/ for GitHub sync."
    if export_summaries.value:
        _src = Path("results")
        _dst = Path("results/summary")
        _dst.mkdir(parents=True, exist_ok=True)
        _copied = []
        for _name in [
            "paired_test.json",
            "paired_test.csv",
            "ablation_summary.csv",
            "ablation_summary_test.json",
            "speciesnet_strict_audit.json",
            "speciesnet_taxonomy_mapping.csv",
            "submission_baseline_audit.json",
            "tuning_dev.json",
            "public_confirmatory_summary.csv",
            "public_confirmatory_summary.json",
        ]:
            if (_src / _name).is_file():
                shutil.copy2(_src / _name, _dst / _name)
                _copied.append(_name)
        export_log = f"Copied {len(_copied)} summary files into results/summary/: {_copied}"
    mo.md(f"```\n{export_log}\n```")
    return (export_log,)


if __name__ == "__main__":
    app.run()

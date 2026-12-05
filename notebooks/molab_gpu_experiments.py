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
        placeholder="Local folder path or direct HTTPS URL to a ZIP",
        label="Optional SA-FARI source override",
        full_width=True,
    )
    run_setup = mo.ui.run_button(label="1. Install CUDA Deps & Verify Models (+ SpeciesNet)")
    run_public_confirmatory = mo.ui.run_button(label="1B. Run Public Confirmatory + A0–A7 Ablations (No SA-FARI Needed)")
    run_dataset = mo.ui.run_button(label="2. Download SA-FARI + Generate Stress Clips")
    run_gpu_queue = mo.ui.run_button(label="3. Run Prioritized GPU Experiments (Baseline + Ablations)")
    export_summaries = mo.ui.run_button(label="4. Export Tracked Summaries to results/summary/")
    mo.vstack([
        mo.md("**No upload needed.** Step 2 downloads the 120 source clips (about 1.35 GB), "
              "then generates the 120 stress variants in MoLab. Allow about 4 GB for both sets."),
        mo.accordion({"Optional local or ZIP source": mo.vstack([safari_zip_upload, safari_source_input])}),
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
def _():
    def fetch_safari_clips(clips_dir, names, progress=None):
        """Download the official test videos listed in the project's manifest."""
        import base64
        import hashlib
        import json
        import re
        from concurrent.futures import ThreadPoolExecutor, as_completed
        from http.client import HTTPException
        from pathlib import Path
        from tempfile import NamedTemporaryFile
        from time import sleep
        from urllib.parse import quote, urlencode
        from urllib.request import urlopen

        if not names or any(not re.fullmatch(r"sa_fari_[0-9]{6}\.mp4", name) for name in names):
            raise ValueError("Expected base SA-FARI clip IDs from data/ground_truth.json.")
        clips_dir.mkdir(parents=True, exist_ok=True)
        missing = [name for name in sorted(set(names))
                   if not (clips_dir / name).is_file() or not (clips_dir / name).stat().st_size]
        if not missing:
            return 0

        host = "https://storage.googleapis.com"
        bucket = "cxl-public-camera-trap"
        prefix = "sa_fari/sa_fari_test/videos/"
        catalog = {}
        options = {"prefix": prefix, "maxResults": 1000, "fields": "items(name,size,md5Hash),nextPageToken"}
        while True:
            with urlopen(f"{host}/storage/v1/b/{bucket}/o?{urlencode(options)}", timeout=45) as response:
                page = json.load(response)
            catalog.update((item["name"], item) for item in page.get("items", []))
            if not page.get("nextPageToken"):
                break
            options["pageToken"] = page["nextPageToken"]
        objects = {name: f"{prefix}{name.removesuffix('.mp4')}" for name in missing}
        unavailable = [name for name, key in objects.items() if key not in catalog]
        if unavailable:
            raise ValueError(f"Official SA-FARI storage is missing {len(unavailable)} manifest clips: "
                             + ", ".join(unavailable[:5]))

        def download(name, key):
            target = clips_dir / name
            metadata = catalog[key]
            for attempt in range(3):
                with NamedTemporaryFile(dir=clips_dir, prefix=f".{name}.", suffix=".part", delete=False) as stream:
                    temporary = Path(stream.name)
                    try:
                        digest = hashlib.md5(usedforsecurity=False)
                        length = 0
                        with urlopen(f"{host}/{bucket}/{quote(key, safe='/')}", timeout=90) as response:
                            while chunk := response.read(1024 * 1024):
                                stream.write(chunk)
                                digest.update(chunk)
                                length += len(chunk)
                        checksum = base64.b64encode(digest.digest()).decode("ascii")
                        if length != int(metadata["size"]) or (metadata.get("md5Hash") and
                                                                 checksum != metadata["md5Hash"]):
                            raise OSError("Downloaded file did not match the official size or checksum.")
                        stream.close()
                        temporary.replace(target)
                        return
                    except (OSError, HTTPException) as error:
                        if attempt == 2:
                            raise RuntimeError(f"{name}: {error}") from error
                    finally:
                        stream.close()
                        temporary.unlink(missing_ok=True)
                sleep(2 ** attempt)

        failures = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(download, name, key) for name, key in objects.items()]
            completed = as_completed(futures)
            for future in progress(completed, len(futures)) if progress else completed:
                try:
                    future.result()
                except RuntimeError as error:
                    failures.append(str(error))
        if failures:
            raise RuntimeError(f"{len(failures)} SA-FARI downloads failed. Click Step 2 to retry the missing clips. "
                               + " ".join(failures[:3]))
        return len(missing)

    return (fetch_safari_clips,)


@app.cell
def _(
    Path,
    fetch_safari_clips,
    json,
    mo,
    run_dataset,
    safari_source_input,
    safari_zip_upload,
    shutil,
    subprocess,
    sys,
    zipfile,
):
    dataset_status = "Click Step 2 to fetch the official SA-FARI source clips and build the stress variants."
    if run_dataset.value:
        from tempfile import NamedTemporaryFile as _tempfile
        from urllib.request import urlopen as _urlopen

        _clips_dir = Path("data/clips")
        _clips_dir.mkdir(parents=True, exist_ok=True)
        _manifest_path = Path("data/ground_truth.json")
        _rows = json.loads(_manifest_path.read_text(encoding="utf-8"))
        _base_ids = {row["clip_id"] for row in _rows if row["source"] == "safari" and row["category"] != "stress"}
        _logs = []

        def _extract_safari(archive):
            with zipfile.ZipFile(archive) as source:
                for member in source.infolist():
                    name = Path(member.filename).name
                    if name in _base_ids and not (_clips_dir / name).is_file():
                        with source.open(member) as incoming, _tempfile(dir=_clips_dir, delete=False) as output:
                            temporary = Path(output.name)
                            try:
                                shutil.copyfileobj(incoming, output)
                                output.close()
                                temporary.replace(_clips_dir / name)
                            finally:
                                output.close()
                                temporary.unlink(missing_ok=True)

        try:
            _url_or_path = safari_source_input.value.strip()
            if safari_zip_upload.value:
                from io import BytesIO as _bytes_io

                _extract_safari(_bytes_io(safari_zip_upload.value[0].contents))
            if _url_or_path.startswith(("https://", "http://")):
                with _tempfile() as _zip, _urlopen(_url_or_path, timeout=90) as _response:
                    shutil.copyfileobj(_response, _zip)
                    _zip.seek(0)
                    _extract_safari(_zip)
            elif _url_or_path:
                if not Path(_url_or_path).is_dir():
                    raise ValueError("The optional SA-FARI folder does not exist.")
                for _mp4 in Path(_url_or_path).rglob("sa_fari_*.mp4"):
                    if _mp4.name in _base_ids and not (_clips_dir / _mp4.name).is_file():
                        shutil.copy2(_mp4, _clips_dir / _mp4.name)

            _downloaded = fetch_safari_clips(
                _clips_dir,
                _base_ids,
                progress=lambda steps, total: mo.status.progress_bar(steps, total=total, title="Downloading SA-FARI"),
            )
            _logs.append(f"SA-FARI source clips ready: {len(_base_ids)}/{len(_base_ids)} ({_downloaded} downloaded).")
            # Generate the requested data before fetching any independent public subsets.
            for _module in ("scripts.make_stress_variants", "scripts.fetch_aerial_dataset", "scripts.fetch_empty_clips",
                            "scripts.make_splits", "scripts.make_species_names"):
                with mo.status.spinner(title=f"Running {_module}"):
                    _proc = subprocess.run([sys.executable, "-m", _module], capture_output=True, text=True)
                _logs.append(f"$ python -m {_module} -> rc={_proc.returncode}\n"
                             f"{_proc.stdout[-600:]}\n{_proc.stderr[-500:]}")
                if _proc.returncode != 0:
                    break
        except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as _err:
            _logs.append(str(_err))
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

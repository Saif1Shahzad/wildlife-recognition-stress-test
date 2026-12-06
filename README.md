# Wildlife Recognition Stress Test

This project evaluates a local Real-Wild-VLM-style Qwen2.5-VL-7B baseline paired with MegaDetectorV6 + ByteTrack counting against detector-first specialist wildlife recognition pipelines across camera-trap, infrared night, occlusion, camouflaged, empty, aerial drone, and controlled synthetic stress videos.

## Key Deliverables in This Repository

- **Final Research Report (LaTeX, 32 pp.):** [report/latex/main.pdf](report/latex/main.pdf) — full source in [report/latex/](report/latex/), rebuilt with `py -3.12 report/latex/make_figures.py && latexmk -pdf main.tex` (see [report/latex/README.md](report/latex/README.md))
- **Earlier Markdown Report:** [report/final_report.md](report/final_report.md) and compiled PDF [report/final_report.pdf](report/final_report.pdf)
- **Production-Grade Presentation:** [presentation/wildlife_stress_test_presentation.pptx](presentation/wildlife_stress_test_presentation.pptx), vector SVG assets in `presentation/assets/`, and [presentation/DESIGN_SYSTEM_AND_STORYBOARD.md](presentation/DESIGN_SYSTEM_AND_STORYBOARD.md)
- **Interactive Gradio Demo (Offline + Live):** [demo/app.py](demo/app.py)
- **MoLab GPU Experiment Notebook (Marimo):** [notebooks/molab_gpu_experiments.py](notebooks/molab_gpu_experiments.py)
- **Audit & Failure Reports:** [docs/submission_audit.md](docs/submission_audit.md), [docs/failure_analysis.md](docs/failure_analysis.md), [docs/failure_analysis_test.md](docs/failure_analysis_test.md), [docs/dataset_card.md](docs/dataset_card.md), [docs/baseline_deviations.md](docs/baseline_deviations.md), [docs/WORKLOG.md](docs/WORKLOG.md)
- **Automated Verification Suite:** `tests/` (32 unit and CLI smoke tests)

## Environment Setup

### Option A — Apple Silicon (macOS, MLX 4-bit VLMs + MPS)
```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps PytorchWildlife==1.3.1
```

### Option B — NVIDIA CUDA / MoLab RTX Pro 6000 / Linux / Windows
`dataset.py` uses cross-platform advisory locking (`fcntl` on POSIX, `msvcrt` on Windows), and `models.py` automatically selects `cuda` or `mps` for PyTorch and `mlx_vlm` or Hugging Face `transformers` (`bfloat16`) for Qwen2.5-VL-7B:
```sh
python -m pip install -r requirements-cuda.txt
python -m pip install --no-deps PytorchWildlife==1.3.1
```

### Verify Local Tests (No Media or Weights Required)
```sh
python -m pytest -v
```

## Model & Dataset Acquisition

1. Cache and verify models (`models_cache/` is gitignored):
```sh
python -m scripts.download_models detector qwen bioclip
```
   For SpeciesNet v4.0.3a, install `speciesnet==5.0.6`, cache `kaggle:google/speciesnet/pyTorch/v4.0.3a/1` into `models_cache/speciesnet-v4.0.3a/`, and point `detector` in its `info.json` to a local path. Verify with `python -m scripts.download_models speciesnet`.

2. Dataset clips (`data/clips/` is gitignored):
   - Public subsets are fetched automatically:
     ```sh
     python -m scripts.fetch_aerial_dataset
     python -m scripts.fetch_empty_clips
     ```
   - Place the 120 base SA-FARI clips (`sa_fari_*.mp4` listed in `data/ground_truth.json`) into `data/clips/` (sourced under CC BY-NC 4.0 from `facebook/SA-FARI`).
   - Build controlled degradations, grouped splits, and taxonomy files:
     ```sh
     python -m scripts.make_stress_variants
     python -m scripts.make_splits
     python -m scripts.make_species_names
     ```

## Running Baseline, Improved, Ablation, and Visual Workflows

### Baseline (`baseline/`)
```sh
python -m baseline.run_baseline --model qwen --prompt baseline --split dev --limit 5
python -m baseline.run_baseline --model qwen --prompt baseline --split dev
python -m baseline.run_baseline --model qwen --prompt p1 --split dev
python -m baseline.run_baseline --model qwen --prompt p2 --split dev
python -m eval.failure_analysis --split dev --prompts baseline p1 p2 --visuals
```
Run the frozen baseline prompts on the held-out `test` split:
```sh
python -m baseline.run_baseline --model qwen --prompt baseline --split test
python -m baseline.run_baseline --model qwen --prompt p1 --split test
python -m baseline.run_baseline --model qwen --prompt p2 --split test
```

### Development Threshold Tuning & Improved Pipelines (`improved/`)
```sh
python -m eval.tune_thresholds
python -m improved.run_improved --split test --classifier bioclip
python -m improved.run_improved --split test --classifier speciesnet
python -m improved.run_improved --split test --classifier hybrid --use-temporal-gate --use-sahi --use-ir-enhance --use-track-merge
```
Pipeline stages implemented in `improved/`:
- `detector_stage.py`: MegaDetectorV6 candidate tracking
- `temporal_gate.py`: Multi-frame support and static-box false-positive suppression
- `adaptive_sahi.py`: Adaptive `512x512` tiled detection for missed small/aerial targets
- `ir_enhance.py`: Automatic infrared/low-light detection and luminance CLAHE
- `track_merger.py`: Short-tracklet pruning and occlusion gap stitching
- `viewpoint_router.py`: Label-free BioCLIP overhead vs. camera-trap routing (`hybrid` mode)
- `bioclip_classifier.py`, `speciesnet_classifier.py`, `vlm_fallback.py`, `context_qwen.py`

### Ablation Ladder & Side-by-Side Visuals (`eval/`)
```sh
python -m eval.evaluate results/improved_speciesnet.json --reference results/baseline_qwen_baseline.json --split test --output results/paired_test.json
python -m eval.run_ablations --split test --execute
python -m eval.make_visuals --split test --baseline results/baseline_qwen_baseline.json --improved results/improved_speciesnet.json
```

### Live Applications & CLI Inference
- **Wildlife Analyzer (5-Tab Gradio App — `app/main.py`):**
  ```sh
  bash run_app.sh          # or: python app/main.py
  python scripts/infer_cli.py --input /path/to/clip.mp4 --classifier speciesnet --out results/cli/
  ```
  Supports Analyze, Compare, Batch CSV evaluation, Results Explorer, and About tabs (see [docs/APP_GUIDE.md](docs/APP_GUIDE.md), [docs/APP_TEST_LOG.md](docs/APP_TEST_LOG.md), and [THIRD_PARTY.md](THIRD_PARTY.md)).
- **Lightweight Offline Failure & Hybrid Demo (`demo/app.py`):**
  ```sh
  python -m demo.app --port 7860
  ```
  Provides an offline Curated Failure Explorer (backed by `data/ground_truth.json` and `docs/report_assets/failure_analysis/`) plus a Live Video Inference tab with `hybrid` viewpoint routing and benchmark figures.

### MoLab GPU Execution (`notebooks/molab_gpu_experiments.py`)
Open the notebook on [MoLab](https://molab.marimo.io/) or run `marimo edit notebooks/molab_gpu_experiments.py` locally. After setup, click **2. Download SA-FARI + Generate Stress Clips**. Leave the optional source fields empty. The notebook downloads the exact 120 base clips from the [official SA-FARI bucket](https://console.cloud.google.com/storage/browser/cxl-public-camera-trap/sa_fari/sa_fari_test/videos), using about 1.35 GB for the originals, and generates the 120 stress variants locally. The two sets use about 4 GB together, before the other public subsets and model weights. Completed downloads are reused if you retry. Step 2 then fetches the other public subsets and prepares the splits. Use Step 3 for the queued experiments and Step 4 to export summary metrics into `results/summary/`.

## Recorded Test-Split Findings (218 Clips: 183 Non-Empty, 35 Empty)

| Pipeline | Exact Label Acc (183) | Strict Species Acc (134) | Empty F1 (35) | Count MAE | Mean Latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen 7B plain (baseline) | 18.6% | 19.4% | 0.0% | 1.22 | 24.74 s/clip |
| Detector + Context Qwen | 14.2% | — | 36.4% | 0.99 | 5.06 s/clip |
| Detector + BioCLIP | 17.5% | 22.4% | 36.4% | 0.99 | 1.84 s/clip |
| Detector + SpeciesNet | **37.2%** | **43.3%** | 36.4% | **0.99** | 2.32 s/clip |

See [docs/submission_audit.md](docs/submission_audit.md) and [report/final_report.md](report/final_report.md) for strict species-level vs. coarse-label breakdowns, paired 95% confidence intervals, exploratory holdout caveats, and failure root-cause analyses.

## Public Confirmatory & A0–A7 Ablation Results (MoLab RTX PRO 6000, n=130 Disjoint Clips)

Executed end-to-end on an NVIDIA RTX PRO 6000 Blackwell GPU over `data/public_confirmatory_manifest.json` (`39` Caltech animal bursts, `30` empty bursts, `1` KABR aerial clip, `60` synthetic stress variants) with verified summaries tracked in [results/summary/public_confirmatory_summary.csv](results/summary/public_confirmatory_summary.csv) and [docs/report_assets/public_confirmatory_ablation.md](docs/report_assets/public_confirmatory_ablation.md):

| ID | Configuration | Species Acc | Macro Acc | Empty F1 | Count MAE | Latency |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `A0_qwen_baseline` | Qwen 7B plain prompt (full frames) | 47.0% | 40.9% | 0.0% | 1.18 | 1.04 s |
| `A0_qwen_p1` | Qwen 7B p1 rejection prompt | 26.0% | 19.2% | 47.2% | 1.18 | 1.01 s |
| `A0_qwen_p2` | Qwen 7B p2 morphology prompt | 31.0% | 29.1% | 50.0% | 1.18 | 1.02 s |
| `A2_bioclip` | MegaDetector + sharp crops + BioCLIP | 20.0% | 22.7% | 32.1% | 0.71 | 0.24 s |
| `A3_speciesnet` | MegaDetector + tight crops + SpeciesNet | 52.0% | 46.9% | 32.1% | 0.71 | 0.26 s |
| `A3b_speciesnet_temporal` | **A3 + temporal & static-box empty gate** | **52.0%** | **46.9%** | **43.1%** | **0.59** | **0.28 s** |
| `A4_hybrid_router` | A3 + label-free ViewpointRouter | 44.0% | 39.1% | 32.1% | 0.71 | 0.26 s |
| `A5_temporal_gate` | A4 + temporal & static-box empty gate | 44.0% | 39.1% | 43.1% | 0.59 | 0.25 s |
| `A6_sahi_ir` | A5 + adaptive SAHI + IR CLAHE | 42.0% | 38.3% | 45.6% | 0.66 | 0.68 s |
| `A7_full_system` | A6 + track merging | 40.0% | 37.3% | 45.6% | 0.66 | 0.66 s |

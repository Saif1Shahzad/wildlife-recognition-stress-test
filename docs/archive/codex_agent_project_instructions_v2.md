# Autonomous Build Instructions (v2): Wildlife Recognition in Camera-Trap & Aerial Video

## 0. Read First: Rules That Override Everything Else

1. **Academic integrity (course rule, failing it means an F).** Never hardcode, mock, fabricate, or cherry-pick results. Every number in `results/` and `docs/` must come from running the code on the data. Failure cases and improvements must be reported honestly, including cases where the improved system is worse.
2. **The paper is the baseline.** The course requires the selected paper(s) to be the core baseline methodology. The baseline here is the **Real-Wild-VLM prompting protocol** (plus the SA-FARI detector-tracker for counting). The improved system is our own contribution and must live in separate code.
3. **Honest claim.** We do NOT claim to beat the paper's published numbers (different dataset, different species). The claim is: *"our improved pipeline beats a faithful re-implementation of the paper's baseline on our stress-test set."* Put this exact framing in the README and report assets.
4. **No test-set tuning.** Every threshold, prompt tweak, and hyperparameter is chosen on the `dev` split only. Final numbers are reported on the `test` split only.
5. **Time-box.** Submission deadlines are very tight. Follow the priority order in Section 11 and ship a working MVP first. Do not start optional items until all MVP items are complete and verified.

## 1. Project Objective

Build an end-to-end, reproducible CV system that processes camera-trap and aerial videos to **detect empty clips, classify species, and count animals** under hard conditions (IR/night, motion blur, camouflage, occlusion, aerial domain shift), running **100% locally on a MacBook M1 Pro (32 GB)** with no paid APIs.

Pipeline stages required by the course: data acquisition → preprocessing → inference → evaluation → live demo.

### Course requirement → where it lives

| Course requirement | Repo location |
|---|---|
| Reproducible baseline of the paper | `baseline/` |
| End-to-end pipeline | `improved/run_improved.py`, `demo/app.py` |
| Documented dataset with stress-test subset | `data/`, `docs/dataset_card.md` |
| Systematic failure exploration | `eval/failure_analysis.py`, `docs/failure_analysis.md` |
| Technical solution to the failures | `improved/` |
| Baseline vs. improved, standard + hard cases, ablations | `eval/`, `results/` |
| Live demo with before/after on failing cases | `demo/app.py` |
| Reproducibility + README | `README.md`, `requirements.txt`, `configs/` |

## 2. Hardware & Local Model Caching (Critical)

* Hardware: M1 Pro, 32 GB unified memory.
* Detector and classifier: PyTorch with `device="mps"`, with an automatic **CPU fallback** if an op is unsupported (set `PYTORCH_ENABLE_MPS_FALLBACK=1`). Log which device was used.
* VLMs: Apple MLX (`mlx-vlm`), 4-bit weights, **one VLM loaded at a time**. After each run: `del model, processor; gc.collect(); mx.clear_cache()`.

### Caching policy

Never re-download models. Create `config.py` that sets these **before** importing torch, transformers, huggingface_hub, open_clip, or mlx_vlm:

```python
import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models_cache")
os.makedirs(MODELS_DIR, exist_ok=True)
os.environ["HF_HOME"] = os.path.join(MODELS_DIR, "huggingface")
os.environ["HUGGINGFACE_HUB_CACHE"] = os.path.join(MODELS_DIR, "huggingface", "hub")
os.environ["TORCH_HOME"] = os.path.join(MODELS_DIR, "torch")
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
```

`scripts/download_models.py` checks `models_cache/` and downloads only what is missing. It must **verify each model actually loads and runs one dummy inference**, then print a table of `model -> OK / FAILED (reason)`.

### Model registry (verify availability before relying on any of them)

| Role | Model | Priority |
|---|---|---|
| Detector | MegaDetectorV6 `MDV6-yolov10-c` via `PytorchWildlife` | MVP |
| Species classifier | **BioCLIP** (`hf-hub:imageomics/bioclip` via `open_clip`) | MVP |
| VLM (baseline + fallback) | `mlx-community/Qwen2.5-VL-7B-Instruct-4bit` | MVP |
| VLM 2 | InternVL2.5-8B MLX 4-bit build | Optional, skip if it does not load in `mlx-vlm` |
| VLM 3 | LLaVA-OneVision-7B MLX 4-bit build | Optional, skip if it does not load in `mlx-vlm` |
| Classifier alt. | BioCLIP 2 or SpeciesNet | Optional (SpeciesNet is a heavy install; do not block on it) |

If an optional model fails to load after one reasonable attempt, log it in `docs/model_availability.md` and move on. Do not spend time debugging converters.

## 3. Repository Structure

```text
wildlife_project/
├── config.py
├── configs/
│   ├── pipeline.yaml            # thresholds, frame counts, seeds (all tunables live here)
│   └── species_names.json       # label -> {common, scientific} for BioCLIP text prompts
├── requirements.txt
├── README.md
├── models_cache/                # gitignored
├── data/
│   ├── clips/                   # SA-FARI 120 + aerial 20-25 + empty clips + stress variants
│   ├── ground_truth.json        # unified manifest (schema in Section 4)
│   └── splits.json              # {"dev": [...clip_ids], "test": [...clip_ids]}
├── scripts/
│   ├── download_models.py
│   ├── fetch_aerial_dataset.py
│   ├── fetch_empty_clips.py
│   ├── make_stress_variants.py
│   ├── make_splits.py
│   └── append_dataset.py
├── baseline/                    # paper reproduction ONLY. Do not import from improved/
│   ├── prompts.py
│   ├── frame_sampling.py
│   ├── detector_tracker.py
│   ├── parse_output.py
│   └── run_baseline.py
├── improved/                    # our contribution
│   ├── detector_stage.py
│   ├── bioclip_classifier.py
│   ├── track_aggregation.py
│   ├── vlm_fallback.py
│   ├── adaptive_sahi.py
│   ├── ir_enhance.py
│   ├── track_merger.py
│   └── run_improved.py
├── eval/
│   ├── metrics.py
│   ├── evaluate.py
│   ├── failure_analysis.py
│   ├── tune_thresholds.py       # dev split only
│   ├── run_ablations.py
│   └── make_visuals.py
├── demo/
│   └── app.py                   # Gradio local demo
├── docs/
│   ├── dataset_card.md
│   ├── failure_analysis.md      # generated + hand-edited root-cause notes
│   ├── model_availability.md
│   └── report_assets/           # tables and figures ready for the report/slides
└── results/
```

## 4. Dataset, Ground Truth & Splits

### 4.1 Manifest schema (`data/ground_truth.json`)

```json
{"clip_id": "sa_fari_000001.mp4", "source": "safari", "category": "night",
 "is_empty": false, "species": "ocelot", "animal_count": 1}
```

Categories: `standard_day`, `night`, `small_camouflaged`, `occlusion_multi`, `aerial`, `empty`, `stress`. All scripts read this file dynamically.

### 4.2 Existing data

`data/clips/` already holds 120 SA-FARI clips (30 each: night, small_camouflaged, occlusion_multi, standard_day).

### 4.3 Aerial subset (`scripts/fetch_aerial_dataset.py`)

* Primary: `imageomics/KABR-raw-videos` on Hugging Face. List files with `HfApi().list_repo_files(..., repo_type="dataset")` and selectively download 20-25 small `.mp4` files (prefix `kabr_`). Trim clips longer than 15 s to 10-15 s and downscale to at most 1080p width.
* Species/count labels: from metadata if available. Otherwise write `data/aerial_labels_todo.csv` and **stop and ask the human to fill labels**. Never guess aerial labels.
* Fallback: BIRDSAI test set from LILA BC, converted to 10 FPS `.mp4`, with labels from the CSV annotations (prefix `birdsai_`).
* Add each to the manifest with `category: "aerial"`; skip duplicates by `clip_id`.

### 4.4 Empty clips (`scripts/fetch_empty_clips.py`) is required

SA-FARI test clips and aerial clips contain no empties, so empty-rejection F1 is undefined without this step.

* Acquire **40-60 empty camera-trap events** from a public LILA BC dataset (e.g., Snapshot Serengeti or Caltech Camera Traps, using their public metadata to select images labeled empty). Use multi-frame event sequences where available and encode them as short `.mp4` clips.
* If only single images are available, repeat the frame to build a short clip **and disclose this in `docs/dataset_card.md`**.
* Include some hard negatives (vegetation motion, strong shadows, night-IR noise) where available.
* Manifest entry: `category: "empty", is_empty: true, species: "none", animal_count: 0`.

### 4.5 Controlled stress variants (`scripts/make_stress_variants.py`)

From a fixed random sample of 30 `standard_day` clips, generate degraded copies with seeded OpenCV transforms: low-light (gamma + noise), motion blur, 4x downscale-then-upscale, and partial occlusion (random black rectangles). Label them `category: "stress"` with `stress_type` recorded. These give controlled evidence of which condition breaks which method.

### 4.6 Splits (`scripts/make_splits.py`)

Seeded, stratified by `category`: **30% dev / 70% test**. Dev is for threshold tuning and prompt-cue derivation only. Save to `data/splits.json`; every evaluation script takes `--split {dev,test}`.

### 4.7 Dataset card (`docs/dataset_card.md`)

Auto-generate counts per category and split, then the agent writes the narrative sections the course requires: data sources, size and format, preprocessing steps, curated edge cases and stress variants, and ethical/legal notes (dataset licenses: SA-FARI, KABR, BIRDSAI, LILA BC; camera-trap human-presence privacy).

### 4.8 Label vocabulary

Build the closed-set `classes_str` from the unique non-empty `species` values in the manifest. Build `configs/species_names.json` (common + scientific name per label). Flag any label the agent is unsure about for human review.

## 5. Phase 1: Faithful Baseline (`baseline/`)

Reproduce the Real-Wild-VLM protocol as closely as the paper's text allows.

1. **Frame sampling** (`frame_sampling.py`): segment-uniform, `f_i = floor(i*T/N + 0.5*T/N)`, `i=0..N-1`, with **N = 10**. Resize so the **longer side is 768 px**, preserving aspect ratio.
2. **Prompts** (`prompts.py`): three prompts with the paper's structure.
   * `baseline`: "Classify the animal in the images. The images are sampled frames from the same video. Choose ONLY ONE label from this list: {classes_str}. Output format: Label|High or Label|Low. No other text."
   * `p1` (rejection-enabled): strict EMPTY rule (if not certain an animal body part appears in at least one frame, output `EMPTY|High`), then the classification rule, valid labels, and output `Label|High`, `Label|Low`, or `EMPTY|High`.
   * `p2` (morphology-guided): p1 plus a DISAMBIGUATION section focused on body proportions and silhouette, ignoring color under IR, and cross-frame consistency.
   * The paper elides parts of its prompts with "...". Fill them with reasonable wording and **document every such choice in `docs/baseline_deviations.md`**.
   * The paper's p2 confusion pairs are for Northeast Asian species. For our species, derive the confusion pairs from the **baseline's own errors on the dev split** (as the paper did) and write the cues from domain knowledge. Record the process in the same doc.
3. **Output parsing** (`parse_output.py`): parse `Label|High/Low` and `EMPTY|High`. Normalize the label (case, whitespace, synonyms from `species_names.json`). On failure, record `parse_error: true` and treat as no-prediction. Never silently drop the clip.
4. **Detector + tracker** (`detector_tracker.py`): SA-FARI-style MegaDetectorV6 + `supervision.ByteTrack`, 15 uniformly sampled frames, confidence >= 0.25, cached to `results/baseline_det_cache.json`. Output `det_track_count`, `det_max_per_frame`, `det_is_empty`. This is the baseline's **counting method**.
5. **Runner** (`run_baseline.py`): `--model {qwen,internvl,llava} --prompt {baseline,p1,p2} --split {dev,test,all} --limit N`. Save after every clip with resume support to `results/baseline_{model}_{prompt}.json`. Record per-clip wall-clock latency and peak memory if available.

MVP scope: **Qwen2.5-VL-7B x {baseline, p1, p2}**. Add other VLMs only if they load without effort.

## 6. Phase 2: Failure Analysis (`eval/failure_analysis.py`) is a graded item

Run the baseline on the full manifest (dev + test) and produce `docs/failure_analysis.md` containing:

* Per-category table: species accuracy, empty rate, empty-F1, count MAE.
* Confusion matrix and top confused species pairs.
* Empty-clip false-positive rate under `baseline` vs `p1` vs `p2` (verifies the paper's "non-empty bias").
* Counting error vs. condition (occlusion, aerial, night).
* Stress-variant sensitivity: accuracy per `stress_type` vs. its clean source clips.
* Detector miss analysis: fraction of non-empty clips where MegaDetector finds nothing, by category.
* A **failure taxonomy** with counts (e.g., forced-classification on empty, IR misclassification, small animal missed, double count after occlusion, parse errors).
* Visual examples: save a **random** sample of failures per taxonomy bucket (seeded, selection rule written in the doc), not hand-picked ones.
* Root-cause notes per bucket. The agent drafts them from the evidence, and the human edits them.

The improved design must target the buckets found here. If a planned module addresses a failure that does not show up, mark it "not supported by evidence" and drop it from the main pipeline.

## 7. Phase 3: Improved Pipeline (`improved/`)

**Core idea:** do not ask a general 7B VLM to do fine-grained species ID on full frames. Use detector-first, specialist-classifier-second, VLM-as-tie-breaker. Counting comes from tracking, not from the VLM.

Pipeline (`run_improved.py`, every stage toggleable via flags and `configs/pipeline.yaml`):

1. **Detector stage + empty rejection** (`--use-cascade`): MegaDetectorV6 on sampled frames. If no detection exceeds the empty threshold, output `empty` and skip all later stages. The threshold is **tuned on dev** (`eval/tune_thresholds.py`; candidates 0.10 to 0.40), not fixed. Report the chosen value and the dev curve.
2. **Adaptive SAHI** (`--use-sahi`): trigger only when the full-frame pass finds nothing or only low-confidence detections (threshold tuned on dev, default 0.35). Slices 512x512, overlap 0.2. Mainly for aerial and tiny animals.
3. **IR enhancement** (`--use-ir-enhance`): auto-detect night/IR (mean HSV saturation < 15 or mean value < 55, thresholds checked on dev) and apply CLAHE (`clipLimit=2.5, tileGridSize=(8,8)`) to the crop before classification.
4. **Crop selection:** crop boxes with 15% padding, score by Laplacian variance, keep the sharpest K per track (K tuned on dev from {1,3,5}). Also keep a **context-padded** variant (e.g., 40% padding) since very tight crops can lose useful context. Ablate tight vs. padded.
5. **BioCLIP species classification** (`bioclip_classifier.py`): zero-shot over the manifest label set using text prompts built from `species_names.json` (try common name, scientific name, and "a photo of {scientific} ({common})", then choose the best template on dev). Output class probabilities per crop.
6. **Per-track aggregation** (`track_aggregation.py`): average probabilities (optionally sharpness-weighted) over a track's crops. Track species = argmax; track confidence = max prob.
7. **VLM fallback** (`vlm_fallback.py`, `--use-vlm-fallback`): only for tracks whose confidence is below a dev-tuned threshold. Qwen2.5-VL-7B gets the best crops and the BioCLIP top-3 candidate labels with a p2-style morphology prompt (side-profile cues for camera traps; top-down dorsal/herd/shadow cues for `aerial`). Report how often the fallback fires and its latency cost.
8. **Track merging** (`--use-track-merge`): drop tracklets shorter than 2 frames; merge a tracklet that ends with one that begins within 15 frames and a normalized centroid distance < 0.15 of the frame diagonal. Thresholds are validated on dev.
9. **Clip-level output:** `is_empty`, `species` (the dominant track's species; for multi-species clips take the majority by track count), `animal_count` = number of merged tracks (or max simultaneous detections if that is better on dev; choose on dev, report both), plus per-stage timings.

## 8. Phase 4: Evaluation & Ablations (`eval/`)

### Metrics (`metrics.py`, `evaluate.py`), reported per category and overall, on `--split test`

* **Empty-rejection F1** (also precision and recall; "empty" is the positive class)
* **Species accuracy** on non-empty clips (normalized match + synonyms), plus macro accuracy
* **Counting MAE**
* **Latency** (sec/clip, mean and median)
* **Paper-style metrics for comparison with the paper's table:** Acc (non-empty), M-Acc, Empty rate, H-Acc, H-Cov
* **95% bootstrap confidence intervals** (1000 resamples) for the headline metrics. With small categories, differences inside the CI must not be described as improvements.

### Ablations (`run_ablations.py`), written to `results/ablation_summary.csv`

| ID | Configuration |
|---|---|
| A0 | Baseline: Qwen x {baseline, p1, p2} (+ other VLMs if available) |
| A1 | Detector cascade + VLM on crops (no BioCLIP) |
| A2 | A1 + BioCLIP classification |
| A3 | A2 + per-track aggregation + sharp-crop selection |
| A4 | A3 + VLM fallback |
| A5 | A4 + adaptive SAHI |
| A6 | A5 + IR CLAHE |
| A7 | A6 + track merging (full system) |

If time permits, add leave-one-out rows from the full system (A7 minus one module) to make the ablation cleaner.

### Visuals (`make_visuals.py`), selection must be transparent

Export to `results/visuals/` and `docs/report_assets/`:

* Side-by-side annotated PNG grids and short MP4s, baseline vs. improved.
* **Three groups, each with a stated selection rule:** (a) the 6-8 largest improvements, (b) **the 4-6 largest regressions where improved is worse**, (c) 6 random clips with seed. Write `results/visuals/SELECTION.md` describing the rules. Showing only favorable cases counts as cherry-picking.

## 9. Demo (`demo/app.py`)

A local Gradio app:

* Input: choose a pre-loaded clip (include a "known baseline failures" dropdown generated from the failure analysis) or upload a clip.
* Output: side-by-side baseline (Qwen p2 + detector-tracker count) vs. improved (species, count, empty flag, annotated video with tracks, latency per stage).
* Must run fully offline on the M1 using cached models. Precompute and cache outputs for the dropdown clips so the live demo does not stall; uploaded clips run live.
* Document the launch command in the README.

## 10. Documentation Deliverables

* `README.md`: installation, model download, dataset acquisition, how to run baseline, improved, ablations, evaluation, and demo; expected outputs; `caffeinate -dimsu <command>` for long runs; note on hardware and approximate runtimes actually measured.
* `docs/dataset_card.md`, `docs/failure_analysis.md`, `docs/baseline_deviations.md`, `docs/model_availability.md`.
* `docs/report_assets/`: CSV/Markdown tables and PNG figures named by report section (failure analysis, ablation, per-category results, qualitative grids), so the human can drop them into the report and slides.
* `requirements.txt` with pinned versions that were verified working; `configs/pipeline.yaml` containing every tuned value and the seed.

## 11. Execution Order & Guardrails

**Priority tiers. Do not start a tier until the previous one is verified.**

**Tier 1 (MVP, must finish):**
1. Environment check: `torch.backends.mps.is_available()`, `mx.default_device()`, then `download_models.py` with load verification.
2. Dataset: aerial subset, empty clips, stress variants, splits (Section 4). Pause and ask the human if aerial labels need manual input.
3. Baseline Qwen x {baseline, p1, p2} + detector-tracker cache, with `--limit 5` first.
4. `evaluate.py` and `failure_analysis.py` on the baseline.
5. Improved pipeline stages 1, 4, 5, 6, 9 (detector, crops, BioCLIP, aggregation, output) and `tune_thresholds.py` on dev.
6. Test-split evaluation of baseline vs. improved; README; dataset card.

**Tier 2:** VLM fallback, SAHI, CLAHE, track merging; full ablation table; visuals with SELECTION.md; demo app.

**Tier 3 (optional):** InternVL/LLaVA baselines, BioCLIP 2/SpeciesNet, leave-one-out ablations.

**Guardrails:**
* Always run `--limit 5` first; inspect JSON for `parse_error`, crashes, and memory spikes before a full run.
* Estimate runtime from the `--limit 5` run and print it before launching any long job. Run long jobs in the background-safe way the environment allows, and keep results resumable.
* One VLM in memory at a time; clear caches between runs.
* Never modify `data/ground_truth.json` labels to improve a score. Label corrections require human approval and must be logged in `docs/label_changes.md`.
* The `baseline/` package must never import from `improved/`.
* If something is unavailable (model, dataset, network), report it clearly and proceed with the next item. Do not fabricate a substitute result.
* Keep a running `docs/WORKLOG.md` of what was run, with what flags, and when, so the report's implementation section can be written from facts.

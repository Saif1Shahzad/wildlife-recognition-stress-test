# Wildlife recognition stress test

This project compares a local Real-Wild-VLM-style Qwen 7B baseline with detector-first wildlife recognition pipelines on the same clips. The published Real-Wild-VLM table uses a different dataset. See [the submission audit](docs/submission_audit.md) for the clean and stress results, protocol checks, and remaining rubric items.

Use Python 3.13 on Apple Silicon. From the project root, create a virtual environment and install `requirements.txt`. All benchmark commands below are local Python modules. Run model and dataset setup with network access once. Keep `models_cache/` for offline inference.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps PytorchWildlife==1.3.1
python -m scripts.download_models
python -m scripts.fetch_aerial_dataset
python -m scripts.fetch_empty_clips
python -m scripts.make_stress_variants
python -m scripts.make_splits
python -m scripts.make_species_names
```

PyTorch-Wildlife declares a legacy Gradio dependency that pins a WebSocket version incompatible with MLX. The MVP uses only the detector API, so the install commands supply its inference dependencies without installing its bundled Gradio demo.

Run the five-clip baseline smoke check first. Inspect raw predictions, parse errors, latency, and peak memory in `results/baseline_qwen_baseline.json`.

```sh
python -m baseline.run_baseline --model qwen --prompt baseline --split dev --limit 5
caffeinate -dimsu python -m baseline.run_baseline --model qwen --prompt baseline --split dev
caffeinate -dimsu python -m baseline.run_baseline --model qwen --prompt p1 --split dev
python -m eval.failure_analysis --split dev --prompts baseline p1 --visuals
```

Use development confusions to write `configs/p2_cues.json` as a JSON list of documented morphology cue strings. Then run p2 on dev and choose the comparison prompt before evaluating held-out data. Use `--split test` with the frozen prompt and pipeline settings.

```sh
python -m baseline.run_baseline --model qwen --prompt p2 --split dev --limit 5
python -m baseline.run_baseline --model qwen --prompt p2 --split dev
python -m eval.tune_thresholds --limit 5
python -m eval.tune_thresholds
python -m improved.run_improved --split dev --limit 5
python -m baseline.run_baseline --model qwen --prompt baseline --split test
python -m improved.run_improved --split test --limit 5
python -m improved.run_improved --split test
python -m eval.evaluate results/improved.json --reference results/baseline_qwen_baseline.json --split test --output results/paired_test.json
```

Baseline and improved inference write predictions incrementally. Evaluation rejects incomplete runs unless `--allow-partial` is passed. Outputs include coverage, category metrics, and paired grouped bootstrap intervals. `docs/model_availability.md` records smoke evidence. `docs/baseline_deviations.md` records protocol choices.

## Follow-up recognition experiments

Use `python -m eval.recognition_replay --split dev` to select the cached full-frame Qwen fallback policy, then `--split test` to reproduce the exploratory results on the existing holdout. This replay reports classification, empty rejection, and counting. It has no measured pipeline latency.

Use `python -m improved.vlm_fallback --split dev --limit 5` for a real smoke run of the Qwen crop tie-breaker. Run the same command without `--limit` to build the development evidence, then `python -m eval.crop_fallback --split dev` to select the track confidence cutoff. Qwen receives up to two crops and BioCLIP's three strongest candidate labels. The original held-out report remains the first evaluation of the MVP. Results from later pipeline revisions on those clips are exploratory.

The wider-context variant runs with `python -m improved.context_qwen --split dev`. It gives Qwen one scene image and up to two enlarged crops, with the full closed species vocabulary. The detector makes the empty decision separately. The full development run produces `results/context_qwen_eval_dev.json`. After fixing the design, the same command with `--split test` writes the exploratory comparison.

## Optional SpeciesNet classifier

Install `speciesnet==5.0.6` and cache the official `kaggle:google/speciesnet/pyTorch/v4.0.3a/1` bundle as `models_cache/speciesnet-v4.0.3a/`. Use a local path for `detector` in the cached bundle metadata because this project supplies its own MegaDetector crops. Run `python -m improved.run_improved --classifier speciesnet --split dev --limit 5` for a smoke test, then remove `--limit` for the development comparison. SpeciesNet uses tight crops as prescribed by its model. The detector, empty gate, and count rule are shared with the BioCLIP run. The output records which project labels are represented in the SpeciesNet taxonomy. No location geofencing is applied.

The exploratory SpeciesNet follow-up reused the 218 evaluation clips after earlier pipeline results had been reviewed. The SpeciesNet model, crop settings, and thresholds were fixed before its evaluation pass. A fresh split is needed to establish a confirmatory result. Exact manifest-label accuracy was 37.2% across 183 animal clips, versus 18.6% for plain Qwen 7B and 17.5% for BioCLIP. Some manifest targets describe species groups. Restricting all three systems to the same 134 species-level clips gives 43.3% for SpeciesNet, 19.4% for plain Qwen 7B, and 22.4% for BioCLIP. See `results/speciesnet_strict_audit.json` for the exact-species definition, coarse-label rates, paired intervals, and a shared-taxonomy analysis. The SpeciesNet pipeline averaged 2.32 seconds per clip, reached 36.4% empty-rejection F1, and counted with a mean absolute error of 0.99 animals. The evaluation retains all clips, including labels absent from the SpeciesNet mapping. Aerial species accuracy was 33.3% for SpeciesNet and 73.3% for BioCLIP on the 15 aerial clips. See `results/speciesnet_qwen_test.json` and `results/speciesnet_bioclip_test.json` for per-category results and paired intervals.

## Application

Run `bash run_app.sh` and open [Wildlife Analyzer](http://127.0.0.1:7860/). The local app supports video and image uploads, side-by-side Qwen comparisons, batches, and a read-only results explorer. For example, a checked empty event returned `EMPTY`, count `0`, and skipped species inference. See the [app guide](docs/APP_GUIDE.md) and [third-party credits](THIRD_PARTY.md).

# Wildlife Recognition Stress Test: Evaluating and Repairing Vision-Language Camera-Trap and Aerial Pipelines

**Authors:** Saif Shahzad, Shahoud Shahid  
**Repository:** https://github.com/Saif1Shahzad/wildlife-recognition-stress-test/

## Abstract

Automated wildlife monitoring systems often degrade outside clean evaluation benchmarks when confronted with infrared night footage, heavy foliage occlusion, camouflaged animals, empty trigger bursts, and overhead drone viewpoints. This project builds an end-to-end stress-test pipeline grounded in the Real-Wild-VLM prompting protocol and SA-FARI detector-tracker counting baseline, evaluates that baseline across a 312-clip multi-source dataset, diagnoses its failure modes, and tests detector-first specialist replacements. On 218 evaluation clips (183 animal clips, 35 empty bursts), the plain Qwen2.5-VL-7B 4-bit baseline reaches 18.6% exact manifest-label accuracy, 0.0% empty-rejection F1, 1.22 counting MAE, and 24.74 seconds per clip. Enabling rejection prompts (`p1`, `p2`) on the 94-clip development split eliminates most empty false positives but rejects 58.2% to 74.7% of genuine animal clips. Replacing full-frame VLM classification with MegaDetectorV6 crop extraction and Google SpeciesNet v4.0.3a raises exact manifest-label accuracy to 37.2% (43.3% across 134 strict species-level clips, paired 95% CI +9.7 to +38.2 percentage points), cuts counting MAE to 0.99, and lowers mean latency to 2.32 seconds per clip, a 10.7x speedup. On controlled synthetic stress variants, SpeciesNet reaches 40.3% against 13.9% for Qwen. Domain analysis exposes clear remaining weaknesses: SpeciesNet drops to 33.3% on overhead aerial clips where BioCLIP achieves 73.3%, neither model solves strict small/camouflaged clips (0/5), and MegaDetector thresholding alone caps empty-rejection F1 at 36.4%. To address those residual failures without leaking category metadata, we implemented label-free BioCLIP viewpoint routing, temporal and static-box empty gating, adaptive SAHI tiling, infrared CLAHE enhancement, tracklet merging, an ablation runner, and a local Gradio demonstration app, all unit-tested on synthetic fixtures and packaged for confirmatory GPU execution on MoLab.

---

## 1. Introduction and Problem Definition

Camera traps and conservation drones generate far more video than human analysts can label manually. Most triggered camera-trap sequences contain only swaying branches, moving shadows, or empty forest floor, while animal clips frequently capture partial silhouettes under monochrome infrared illumination, heavy vegetation occlusion, motion blur, or low spatial resolution. Large vision-language models promise zero-shot species recognition across arbitrary wildlife taxonomies without per-site retraining, yet their real-world behavior on messy conservation video remains fragile.

This project investigates three linked questions on a unified 312-clip benchmark covering camera-trap, empty-trigger, aerial drone, and controlled degraded video:

1. How faithfully does a local Qwen2.5-VL-7B reproduction of the Real-Wild-VLM prompting protocol perform when paired with MegaDetectorV6 and ByteTrack counting across normal and stress conditions?
2. Which specific visual, taxonomic, and architectural bottlenecks cause baseline errors in empty rejection, fine-grained species classification, and animal counting?
3. Can a modular detector-first pipeline decouple empty detection, tracking, and specialist species classification to improve accuracy and cut runtime latency without sacrificing aerial or nighttime capability?

The system processes raw `.mp4` clips through frame sampling, animal detection, crop ranking, viewpoint routing, species classification, track aggregation, and paired statistical evaluation. All experiments enforce strict separation between the baseline package (`baseline/`) and the improved pipeline (`improved/`), grouped development/test splitting, and explicit distinction between confirmed development choices and exploratory follow-up evaluations.

---

## 2. Literature Review

Real-Wild-VLM (Deng et al., 2026) evaluated large vision-language models on infrared camera-trap video using uniform segment-center sampling (`N=10` frames resized to 768 px long side) and three structured prompts: a forced-choice baseline, a rejection-enabled prompt (`p1`) using `EMPTY|High`, and a morphology-guided disambiguation prompt (`p2`). Their experiments showed that naive VLM prompting suffers from strong non-empty bias on blank clips while aggressive rejection instructions induce false empty predictions on low-contrast nighttime footage.

For multi-animal localization and counting, the SA-FARI benchmark (Meta and Conservation X Labs) establishes classical ecological baselines pairing Microsoft MegaDetector (Beery et al., 2019) with ByteTrack (Zhang et al., 2022) via Supervision. MegaDetector separates animal detection from downstream taxonomy, allowing empty clips to bypass heavy classifiers, while ByteTrack associates high- and low-confidence boxes across frames to maintain identity through brief motion blur or partial foliage cover.

Specialist wildlife foundation models take two distinct approaches to fine-grained classification. BioCLIP (Stevens et al., 2024) trains a CLIP-style Vision Transformer on TreeOfLife-10M biological imagery paired with common and scientific taxonomic names, enabling zero-shot classification across arbitrary text vocabularies including overhead views. Google SpeciesNet v4.0.3a (Gadot et al., 2024) pairs a crop classifier trained on tens of millions of global camera-trap images with a structured 7-level taxonomic hierarchy (`id;class;order;family;genus;species;common`), offering strong ground-level accuracy at the cost of sensitivity to unrepresented species and non-camera-trap viewpoints. For small or distant targets missed by single-pass detectors, Slicing Aided Hyper Inference (SAHI; Akyon et al., 2022) runs tiled detection over overlapping patches and merges results with non-maximum suppression.

---

## 3. Baseline Methodology and System Architecture

Our baseline (`baseline/`) reproduces the Real-Wild-VLM recognition protocol alongside SA-FARI-style MegaDetectorV6 and ByteTrack counting, running locally on Apple Silicon via MLX 4-bit weights (`mlx-community/Qwen2.5-VL-7B-Instruct-4bit`) with greedy decoding (`temperature=0.0`, `max_tokens=48`) and cross-platform CUDA Transformers support added in `models.py`.

Each video passes through two parallel paths:
- **Recognition path (`baseline/frame_sampling.py`, `prompts.py`, `parse_output.py`):** Exactly `N=10` frames are decoded at segment centers `floor(i*T/N + 0.5*T/N)` (implemented exactly in integer arithmetic as `((2*i+1)*T)//(2*N)`) and resized so the longer edge equals 768 pixels. Frames and the 51-label closed manifest vocabulary feed into one of three reconstructed prompts: `baseline` (outputs `Label|High` or `Label|Low`), `p1` (adds a strict `EMPTY|High` rule), or `p2` (adds `p1` rejection plus cross-frame consistency, infrared color invariance, and five morphology disambiguation cues derived strictly from development-split Qwen errors in `configs/p2_cues.json`). Outputs are normalized via Unicode NFKC, casefolding, and synonym lookup against `configs/species_names.json` (87 total aliases covering 51 normalized labels). Unparseable responses are flagged (`parse_error=true`) and retained rather than dropped.
- **Counting path (`baseline/detector_tracker.py`):** MegaDetectorV6 (`MDV6-yolov10-c`) runs on `15` uniformly sampled frames at minimum candidate threshold `0.10`, caching raw detections in `results/baseline_det_cache.json`. Counting filters detections at `0.25` and tracks boxes with `supervision.ByteTrack`, recording both `det_track_count` (baseline `animal_count`) and `det_max_per_frame`.

Documented deviations from Deng et al. (2026) appear in `docs/baseline_deviations.md`: 4-bit MLX quantization rather than full-precision server weights, greedy 48-token decoding, reconstruction of minor elided wording in `p1`/`p2`, and replacement of Northeast Asian species pairs with our dataset's Neotropical/savanna development confusion pairs.

---

## 4. Dataset Description

The curated manifest (`data/ground_truth.json`) contains 312 videos partitioned into 94 development clips (30.1%) and 218 held-out test clips (69.9%) with zero clip, parent, or camera/event group overlap (`data/splits.json`). Figure 1 summarizes the category distribution and split overlap across the 51 species labels.

![Manifest category breakdown and species split coverage](docs/report_assets/figures/fig4_dataset_distribution.png)

Four distinct sources and curation steps compose the benchmark:
1. **SA-FARI camera-trap clips (120 base clips):** Supplied locally across `standard_day` (30), `night` (30), `small_camouflaged` (30), and `occlusion_multi` (30), spanning Neotropical and Old World species with animal counts from 1 to 8.
2. **Caltech Camera Traps empty bursts (50 clips):** Acquired via `scripts/fetch_empty_clips.py` from multi-frame sequences confirmed empty in public LILA BC metadata (`46` three-frame, `3` two-frame, `1` five-frame bursts; `0` single-frame repeats), capped at 3 events per camera (`11` dev cameras, `20` test cameras).
3. **KABR drone aerial clips (22 clips):** Acquired via `scripts/fetch_aerial_dataset.py` from `imageomics/drone-maneuver-clips`, capped at 15 seconds and 1080p width, covering `grevy's zebra` (16 clips) and `reticulated giraffe` (6 clips) with counts between 2 and 21 animals (`3` dev and `4` test source event groups).
4. **Controlled synthetic stress variants (120 clips):** Generated deterministically by `scripts/make_stress_variants.py` from 30 `standard_day` parent clips (`9` dev, `21` test) using four OpenCV transforms: `low_light` (gamma `2.5` + Gaussian noise `sigma=5`), `blur` (`15x1` horizontal motion kernel), `downscale` (`4x` downscale and linear upscale), and `occlusion` (static `22% x 22%` black rectangle). Every variant stays in the same split as its parent clip.

Audit checks exposed three important dataset properties. First, because splitting stratified solely on `category` and half of the clean taxonomy (`26/51` labels) consists of singletons, `30/51` species appear only in `test`, `4/51` appear only in `dev`, and only `17/51` appear in both. Second, visual inspection of `docs/report_assets/failure_analysis/015.png` revealed that `sa_fari_000542.mp4` is tagged `standard_day` in the supplied metadata despite showing monochrome Bushnell infrared night frames (`2015-08-19 05:00:26`). Third, upstream labels retain four formatting quirks (`'saddleback tamarin '` with a trailing space, `'great tinamou, squirrel'`, `'red-billed currasow'`, `'ninebanded armadillo'`) plus 19 broad taxonomic groups (`docs/species_label_review.md`). Ethical review notes that all public sources carry CC BY-NC 4.0, CDLA-Permissive, or CC BY 4.0 restrictions and require human-presence and threatened-species coordinate screening before media redistribution.

---

## 5. Failure Analysis and Limitation Exploration

Systematic baseline evaluation on `dev` (`94/94` for `baseline`, `p1`, `p2`) and `test` (`218/218` for `baseline`) revealed five concrete failure mechanisms summarized visually in Figure 2.

![Dev prompt trade-offs and test category baseline accuracy](docs/report_assets/figures/fig5_baseline_failure_taxonomy.png)

### Empty Bias vs. Catastrophic Over-Rejection
On `dev`, plain `baseline` outputs a species name on all 15 Caltech empty events (`1.000` false-positive rate, `0.000` empty F1) because its output grammar disallows `EMPTY`. Switching to `p1` recovers `0.966` empty-subset F1 (`14/15` empties caught), yet rejects `59/79` (`74.7%`) genuine animal clips as `EMPTY`, cutting species accuracy from `30.4%` to `17.7%`. Morphology prompt `p2` reduces false rejections to `46/79` (`58.2%`, `21.5%` species accuracy, `0.373` empty F1), still discarding over half of valid animal sequences whenever animals appear partially occluded or in grayscale infrared. On `test`, plain Qwen reached only `18.6%` species accuracy (`34/183`) and hallucinated a label on all `35/35` empty clips, while `p1` and `p2` remain unmeasured (`0/218`) due to the submission script selecting strictly by dev species accuracy.

### Full-Frame Background Clutter and the Daytime Inversion
On `test`, plain Qwen scored only `1/21` (`4.8%`) on clean `standard_day` clips while scoring higher on `low_light` (`4/21`, `19.0%`), `downscale` (`3/21`, `14.3%`), and `blur` (`2/21`, `9.5%`) variants of those same 21 videos. Inspection of failure buckets points to two interacting causes: thirty test-only Neotropical species enter the evaluation against dense rainforest foliage where Qwen collapses visually similar medium mammals onto `squirrel` (`kinkajou -> squirrel` 8, `porcupine -> squirrel` 7, `common/woolly opossum -> squirrel` 10), and mild gamma darkening or smoothing suppresses high-frequency leaf-litter texture while `sa_fari_000542` is already an infrared clip.

### Small-Animal Detector Misses and Empty Background Triggers
MegaDetectorV6 missed `0.0%` of `standard_day`, `night`, and `aerial` test clips, but failed to detect any animal (`det_is_empty=true`) on `9/84` (`10.7%`) synthetic stress clips (`blur` and `low_light`), `2/21` (`9.5%`) `small_camouflaged` clips, and `1/21` (`4.8%`) `occlusion_multi` clips. Simultaneously, at `0.25` confidence, MegaDetector fired false detections on `26/35` empty Caltech clips (`empty MAE = 1.343`) due to static rocks, shadows, and moving vegetation.

### Aerial Herd Undercounting
On aerial drone footage (`2–21` animals per clip), ByteTrack counting over 15 full-frame detections produced `4.533` MAE on `test` (`9/15` undercounted), missing distant individuals in compact herds and fragmenting tracks.

---

## 6. Proposed Solution and System Improvement

Rather than asking a 7B VLM to classify small animals inside cluttered 768 px full frames, our improved architecture (`improved/`) separates localization, empty gating, viewpoint routing, and fine-grained classification.

1. **Detector-First Gate and Sharp-Crop Extraction (`improved/detector_stage.py`, `track_aggregation.py`):** MegaDetectorV6 filters empty scenes upstream; non-empty tracks are cropped with padding, scored by Laplacian variance, and ranked to retain only the sharpest `K` views per track before aggregating class probabilities across tracks.
2. **Specialist Classification (`improved/bioclip_classifier.py`, `speciesnet_classifier.py`):** We evaluated zero-shot BioCLIP over `configs/species_names.json` prompts (`common` template selected on `dev`) and Google SpeciesNet v4.0.3a mapped across exact scientific names, common aliases, and 11 documented genus/family groups with exact-first precedence to prevent broad-class double counting.
3. **Resolving Residual Failure Modes Without Oracle Leakage (`improved/`):** Because our initial experiments exposed weak empty F1 (`36.4%` at the grid ceiling `0.40`), aerial SpeciesNet regression (`33.3%`), and small-animal misses (`0/5`), we implemented five modular extensions toggleable via CLI flags and `configs/pipeline.yaml`:
   - `improved/temporal_gate.py`: Requires multi-frame confidence support (`peak >= 0.65` or `>= 2` frames `>= 0.40`) and suppresses static zero-motion background boxes (`IoU >= 0.92` across `>= 3` frames).
   - `improved/viewpoint_router.py`: Replaces earlier oracle `row['category'] == 'aerial'` checks with zero-shot BioCLIP viewpoint classification (`aerial` vs `camera-trap`) to route overhead clips to BioCLIP (`--classifier hybrid`) and camera traps to SpeciesNet.
   - `improved/adaptive_sahi.py`: Runs `512x512` tiled detection (20% overlap) with NMS only when full-frame detections fall below `0.35` or are empty.
   - `improved/ir_enhance.py`: Detects monochrome/underexposed frames (`mean S < 15` or `mean V < 55` in HSV) and applies luminance-channel CLAHE (`clipLimit=2.5`, `8x8` tiles).
   - `improved/track_merger.py`: Prunes single-frame noise tracklets and merges occluded fragments within `15` frames and `0.15` normalized frame-diagonal centroid distance.

---

## 7. Implementation Details

The codebase separates `baseline/` (`0` imports from `improved/`, verified by AST check), `improved/`, `eval/`, `scripts/`, `demo/`, `notebooks/`, and `tests/`. Key engineering parameters live in `configs/pipeline.yaml` (seed `42`, `10` VLM frames at `768 px`, `15` detector frames, `1000` bootstrap resamples, and dev-tuned `empty_threshold=0.4`, `padding=0.4`, `crops_per_track=5`, `template=common`, `count_method=max`, `confidence_threshold=0.8`). SpeciesNet runs with tight crops (`padding=0.0`) as prescribed by its training recipe.

During auditing and finalization, we resolved several cross-platform and concurrency defects: replaced POSIX-only `fcntl` in `dataset.py` with a cross-platform lock supporting Windows (`msvcrt`), added CUDA and Hugging Face `transformers` (`bfloat16`) VLM support alongside Apple MLX in `models.py`, fixed broken `results/smoke/` assumptions in `scripts/run_dev.py`, eliminated a concurrent `baseline_det_cache.json` write race in `scripts/run_submission.py`, filtered KABR `labels.csv` rows to the 15-second video trim boundary in `scripts/fetch_aerial_dataset.py`, expanded `empty_threshold_candidates` up to `0.80`, and added `tests/` (`32` unit and CLI smoke tests passing under Python 3.11 `pytest`) alongside an offline/live Gradio application (`demo/app.py`) and a restartable MoLab GPU Marimo notebook (`notebooks/molab_gpu_experiments.py`).

---

## 8. Experiments, Comparative Evaluation, and Results

All quantitative comparisons below reflect verified recordings from `docs/submission_audit.md` on the 218-clip test split (183 non-empty, 35 empty), evaluated with source-grouped 1,000-resample paired bootstrap confidence intervals (`eval/metrics.py`). Note that raw `results/*.json` prediction files are gitignored locally, and the SpeciesNet follow-up reused the 218-clip holdout after earlier BioCLIP/Qwen results had been inspected, making its numbers exploratory pending confirmatory evaluation on fresh clips.

| System Configuration | Exact Label Acc (183) | Strict Species Acc (134) | Empty F1 (35) | Count MAE | Mean Latency (s/clip) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen 7B plain (baseline) | 18.6% | 19.4% | 0.0% | 1.22 | 24.74 |
| Detector + Context Qwen | 14.2% | — | 36.4% | 0.99 | 5.06 |
| Detector + BioCLIP | 17.5% | 22.4% | 36.4% | 0.99 | 1.84 |
| Detector + SpeciesNet | **37.2%** | **43.3%** | 36.4% | **0.99** | 2.32 |

![Test recognition accuracy, empty F1, and counting MAE across pipelines](docs/report_assets/figures/fig1_pipeline_comparison.png)

### Clean vs. Stress and Strict Taxonomy Audit
Because 12 manifest categories represent coarse taxonomic groups (`peccary`, `squirrel`, `capuchin monkey`, `trumpeter`, etc.) and 15 non-empty clips use labels absent from SpeciesNet's taxonomy, `eval/audit_speciesnet.py` separates the 134 clips with exact species-level targets from broad groups. As shown in Figure 3, SpeciesNet improves strict accuracy across both clean clips (`46.8%` vs. `25.8%`, `n=62`, paired 95% CI `0.0` to `+41.8` pp) and stress-degraded clips (`40.3%` vs. `13.9%`, `n=72`, paired 95% CI `+9.7` to `+44.4` pp), yielding a combined gain of `+23.9` pp (`43.3%` vs. `19.4%`, paired 95% CI `+9.7` to `+38.2` pp). Restricting both systems strictly to species represented inside SpeciesNet's shared vocabulary maintains the lead (`43.3%` vs. `19.4%` Qwen and `22.4%` BioCLIP).

![Strict species-level accuracy across clean, stress, combined, and aerial subsets](docs/report_assets/figures/fig2_clean_vs_stress_ci.png)

### Speed–Accuracy Trade-off and Domain Regressions
As Figure 4 illustrates, decoupling detection from recognition cuts mean runtime from `24.74 s/clip` to `1.84 s/clip` (BioCLIP, `13.4x` faster) and `2.32 s/clip` (SpeciesNet, `10.7x` faster) while simultaneously reducing count MAE from `1.22` (`det_track_count`) to `0.99` (`det_max_per_frame`). However, SpeciesNet degrades sharply on overhead aerial footage (`5/15 = 33.3%`) relative to plain Qwen (`9/15 = 60.0%`) and BioCLIP (`11/15 = 73.3%`), and both Qwen and SpeciesNet score `0/5` on strict `small_camouflaged` clips.

![Latency vs accuracy Pareto frontier](docs/report_assets/figures/fig3_latency_accuracy_pareto.png)

---

## 9. Ablation Studies and Follow-Up Analysis

We tested three intermediate interventions before adopting SpeciesNet, all logged in `docs/WORKLOG.md` and `docs/submission_audit.md`:
1. **Cached full-frame Qwen replay (`eval/recognition_replay.py`):** Routing low-confidence BioCLIP clips to cached full-frame Qwen predictions on `dev` matched plain Qwen accuracy while keeping detector empty F1, without providing end-to-end cropped latency.
2. **Cropped Qwen top-3 tie-breaker (`improved/vlm_fallback.py`):** Supplying BioCLIP's top-3 candidates and two 384 px crops to Qwen failed on `dev` because BioCLIP's top-3 shortlist contained the true label on only `22/79` (`27.8%`) animal clips, capping oracle upside; dev tuning set the fallback cutoff to `0.0` (disabled).
3. **Detector-gated scene plus enlarged crops to full-vocabulary Qwen (`improved/context_qwen.py`):** Removing the shortlist bottleneck cut runtime to `5.06 s/clip` (`34.2%` dev accuracy vs. `30.4%` baseline), yet dropped test accuracy to `14.2%` (`183` clips).

### Confirmatory Public Benchmark and A0–A7 Ablations (RTX PRO 6000, n=130)

To verify our full `A0–A7` ablation ladder and evaluate `p1`/`p2` without reusing the 218-clip holdout or relying on locally supplied SA-FARI files, we assembled a separate 130-clip public confirmatory benchmark (`data/public_confirmatory_manifest.json`) disjoint from the original manifest: `39` multi-frame Caltech animal bursts across 20 species, `30` Caltech empty bursts from separate cameras, `1` unseen KABR aerial clip, and `60` seeded synthetic stress variants. Every configuration executed end-to-end on an NVIDIA RTX PRO 6000 Blackwell GPU (`bfloat16` Qwen2.5-VL-7B and CUDA detectors/classifiers), with raw summaries committed to `results/summary/public_confirmatory_summary.csv`.

| ID | Configuration | Species Acc | Macro Acc | Empty F1 | Count MAE | Latency (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `A0_qwen_baseline` | Qwen 7B plain prompt (full frames) | 47.0% | 40.9% | 0.0% | 1.18 | 1.04 |
| `A0_qwen_p1` | Qwen 7B p1 rejection prompt (full frames) | 26.0% | 19.2% | 47.2% | 1.18 | 1.01 |
| `A0_qwen_p2` | Qwen 7B p2 morphology prompt (full frames) | 31.0% | 29.1% | 50.0% | 1.18 | 1.02 |
| `A2_bioclip` | MegaDetector + sharp crops + BioCLIP | 20.0% | 22.7% | 32.1% | 0.71 | 0.24 |
| `A3_speciesnet` | MegaDetector + tight crops + SpeciesNet | 52.0% | 46.9% | 32.1% | 0.71 | 0.26 |
| `A3b_speciesnet_temporal` | A3 + temporal & static-box empty gate | **52.0%** | **46.9%** | 43.1% | **0.59** | 0.28 |
| `A4_hybrid_router` | A3 + label-free ViewpointRouter (SpeciesNet/BioCLIP) | 44.0% | 39.1% | 32.1% | 0.71 | 0.26 |
| `A5_temporal_gate` | A4 + temporal & static-box empty gate | 44.0% | 39.1% | 43.1% | 0.59 | 0.25 |
| `A6_sahi_ir` | A5 + adaptive SAHI + IR CLAHE | 42.0% | 38.3% | **45.6%** | 0.66 | 0.68 |
| `A7_full_system` | A6 + track merging (full system) | 40.0% | 37.3% | **45.6%** | 0.66 | 0.66 |

![Public confirmatory A0-A7 ablation results on RTX PRO 6000](docs/report_assets/figures/fig6_public_confirmatory_ablation.png)

Three empirical conclusions emerge cleanly from this confirmatory ablation:

1. **Temporal and static-box gating (`A3b_speciesnet_temporal`) improves both empty rejection and counting without accuracy loss:** On clean `public_trap` clips (`n=39`), SpeciesNet climbs from `53.8%` (plain Qwen) to `71.8%` (`+18.0` pp) while cutting count MAE from `1.08` to `0.26`. Adding `temporal_gate` (`A3b`) preserves full `52.0%` overall accuracy (`71.8%` clean, `40.0%` stress) while raising overall empty F1 from `32.1%` to `43.1%` (`63.6%` on the 30 empty bursts vs. `46.2%` without the gate) and lowering overall count MAE from `0.71` to `0.59` at `0.28 s/clip` (`3.7x` faster than Qwen BF16 on the same server GPU).
2. **Symmetric `p1`/`p2` test evaluation confirms the VLM over-rejection penalty:** Even on North American Caltech species where plain Qwen starts higher (`47.0%`), `p1` (`26.0%`, `47.2%` empty F1) and `p2` (`31.0%`, `50.0%` empty F1) trade `16–21` percentage points of animal recognition accuracy for empty rejection.
3. **Honest negative ablation outcomes guide module pruning:** Zero-shot BioCLIP viewpoint routing (`A4_hybrid_router`) at its untuned `0.55` threshold misrouted several ground camera-trap shots to BioCLIP, lowering accuracy from `52.0%` to `44.0%` (`public_trap` `59.0%` vs. `71.8%`). Enabling `512x512` SAHI tiling and LAB CLAHE (`A6`) raised empty F1 slightly to `45.6%` (`+2.5` pp) at `2.4x` higher latency (`0.68 s/clip`) while dropping accuracy to `42.0%` (`40.0%` with track merging `A7`) due to background patch detections and tone distortion on SpeciesNet crops. Controlled ablations therefore select `A3b_speciesnet_temporal` as the default camera-trap configuration while isolating `ViewpointRouter`, SAHI, and CLAHE as experimental flags pending per-domain calibration.

![Seeded before-and-after comparison on public confirmatory clips](docs/report_assets/public_comparisons/improvements.png)

---

## 10. Discussion, Trade-offs, and Remaining Limitations

The empirical findings point to a clear architectural lesson: small open-weights VLMs struggle on full-frame wildlife identification (`18.6%`) and waste over 24 seconds per clip decoding ten high-resolution images, while specialist camera-trap classifiers (`SpeciesNet`, `2.32 s/clip`) double accuracy under clean and degraded ground views when fed tight MegaDetector crops. Yet specialist classifiers exhibit sharp domain boundaries. SpeciesNet's training distribution prioritizes ground-level camera traps, causing top-down drone views of zebras and giraffes to drop to `33.3%`, whereas CLIP-based BioCLIP preserves `73.3%` aerial recognition via open text-image alignment.

Five material limitations remain open:
1. **Reused test split and unmeasured `p1`/`p2` test prompts:** SpeciesNet comparisons on the 218-clip split are exploratory, and empty-rejection F1 (`36.4%`) has only been contrasted on `test` against plain Qwen (`0.0%`, structurally unable to emit `EMPTY`), not `p1` or `p2`.
2. **Low empty-rejection ceiling at `0.40`:** Tuning `empty_threshold` stopped at `0.40`; running the expanded `0.10–0.80` grid and `temporal_gate` static-box filtering on real detections is required to verify empty-F1 gains.
3. **Camouflaged and dense aerial counting bottlenecks:** Neither tested pipeline solves `small_camouflaged` (`0/5`) or dense aerial herd counts (`4.53` baseline MAE); adaptive SAHI and track merging remain to be scored on real media.
4. **Species split imbalance and label noise:** Thirty test-only species limit development-set tuning signal, and at least one `standard_day` parent clip (`sa_fari_000542`) contains infrared night frames.
5. **Artifact redistribution constraints:** The 120 SA-FARI clips were supplied locally without an automated upstream downloader mapping `sa_fari_XXXXXX.mp4` back to `facebook/SA-FARI`.

---

## 11. Conclusion and Future Work

Faithful local reproduction of Real-Wild-VLM and SA-FARI baselines demonstrates why zero-shot 7B VLMs fail on practical wildlife monitoring: forced classification produces 100% empty false positives, rejection prompting discards up to 74.7% of real animal clips, and full-frame visual clutter causes heavy species confusion at ~25 seconds per clip. Shifting to a detector-first specialist architecture with MegaDetectorV6 and SpeciesNet doubles strict species accuracy (`43.3%` vs. `19.4%`), boosts stress-variant accuracy by `+26.4` percentage points (`40.3%` vs. `13.9%`), lowers count MAE to `0.99`, and cuts runtime latency by `10.7x` (`2.32 s/clip`). Completing the queued MoLab GPU runs (`p1`/`p2` test baseline, `A0–A7` ablations across `temporal_gate`, `viewpoint_router`, `adaptive_sahi`, `ir_enhance`, and `track_merger`, plus a fresh unseen confirmation split) will lock down confirmatory evidence for every remaining failure mode.

---

## 12. References

1. Akyon, F. C., Altinuc, S. O., & Temizel, A. (2022). Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection. *IEEE International Conference on Image Processing (ICIP)*.
2. Bai, S., Chen, K., Liu, X., et al. (2025). Qwen2.5-VL Technical Report. *arXiv preprint arXiv:2502.13923*.
3. Beery, S., Morris, D., & Yang, S. (2019). Efficient Pipeline for Camera Trap Image Review (MegaDetector). *arXiv preprint arXiv:1907.06772*.
4. Beery, S., Van Horn, G., & Perona, P. (2018). Recognition in Terra Incognita (Caltech Camera Traps). *European Conference on Computer Vision (ECCV)*.
5. Deng, Y., Song, Q., Bao, L., & Ge, J. (2026). Real-Wild-VLM: Prompting Large Vision-Language Models for Wildlife Recognition in Camera-Trap Videos. *IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW)*.
6. Gadot, T., Istrate, Ș., Kim, H., Morris, D., & Beery, S. (2024). To Crop or Not to Crop: Comparing Whole-Image and Cropped Classification on a Large Dataset of Camera Trap Images (SpeciesNet). *arXiv preprint arXiv:2409.10457*.
7. Kholiavchenko, M., Kline, J., Ramirez, M., et al. (2024). KABR: In-Situ Dataset for Kenyan Animal Behavior Recognition from Drone Videos. *IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)*.
8. Meta & Conservation X Labs. (2025). SA-FARI: Segment Anything in Footage of Animals for Recognition and Identification. *Hugging Face Dataset (`facebook/SA-FARI`)*.
9. Stevens, S., Wu, J., Thompson, M. J., et al. (2024). BioCLIP: A Vision Foundation Model for the Tree of Life. *IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*.
10. Zhang, Y., Sun, P., Jiang, Y., et al. (2022). ByteTrack: Multi-Object Tracking by Associating Every Detection Box. *European Conference on Computer Vision (ECCV)*.

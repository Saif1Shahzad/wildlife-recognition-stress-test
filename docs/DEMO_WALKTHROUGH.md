# Wildlife Recognition Stress Test — demo and code walkthrough

This guide covers the 287 files tracked when it was written, with the live SpeciesNet walkthrough updated to include the full model vocabulary. The last section explains local media, dependencies, caches, and temporary files. Use the demo sequence first, then open the linked functions if you are asked to explain the implementation.

- [Demo sequence](#demo-sequence)
- [Trace an upload through the code](#trace-an-upload-through-the-code)
- [How the research results were produced](#how-the-research-results-were-produced)
- [Questions you may get](#questions-you-may-get)
- [File-by-file reference](#file-by-file-reference)

## Demo sequence

1. From the repository root, run `bash run_app.sh` and open `http://127.0.0.1:7860/`. The launcher can choose another port via `--port 7861`. Watch the launch output for the active address.
2. Start on **Overview**. Say “We stress-tested wildlife recognition on camera-trap and drone footage. The baseline identifies the species from full video frames using Qwen. The detector-first pipeline finds animals before classifying tight crops with SpeciesNet.”
3. Open **Playground → Analyze → Try a recorded example**. Show **Badger · Occlusion Fix**, then **Empty Burst · Hallucination Fix**. Explain that these are recorded examples and that the latter illustrates the public research temporal gate. The showcase builds illustrative previews and timing breakdowns from embedded case values. Use live results or the benchmark summary when quoting measured timing.
4. Show **Zebra Herd · Aerial Regression**. The recorded example has a correct Qwen species label and a wrong SpeciesNet label. Both counts are below the reference of 18. This is a good place to explain that recognizing the species and counting individuals are separate tasks.
5. For live inference, check **Model status** and preload the models. Use **Dataset species** and SpeciesNet to align the label set more closely with the original benchmark. Upload `data/clips/sa_fari_000106.mp4` if available and click **Analyze media**. Show the annotated preview, track candidates, stage timings, and JSON. The saved benchmark labeled this clip ocelot correctly with SpeciesNet and overcounted it by one. The live app uses its own sampling and uncertainty rules, so read the live output on screen.
6. If time allows, open **Compare** with the same clip and the plain Qwen prompt. If a live model or media is unavailable, return to the recorded Analyze and Compare cases, which can display benchmark results without loading weights.

### Which result should I quote?

| Recorded comparison | Plain Qwen | Detector + SpeciesNet | How to present it |
| --- | ---: | ---: | --- |
| Study 1 exact manifest-label accuracy | 18.6% | 37.2% | 183 non-empty clips. Includes broad labels in the manifest. |
| Study 1 strict species accuracy | 19.4% | 43.3% | 134 non-empty clips with species-level labels. Gain was 23.9 percentage points, with a paired 95% interval of +9.7 to +38.2 points. |
| Study 1 empty F1 | 0.0% | 36.4% | Treats empty clips as the positive class. There were 35 genuinely empty clips among the 218 test clips. |
| Study 1 count MAE | 1.22 | 0.99 | Average absolute counting error in animals per clip. |
| Study 1 recorded mean latency | 24.74 s | 2.32 s | Benchmark timing for these runs. Live timing depends on hardware, media, and whether weights are warm. |
| Study 2 exact label accuracy | 47.0% | 52.0% | 100 non-empty clips among 130 public clips. The paired interval on the gain spans zero. |
| Study 2 empty F1 with and without the temporal gate | 0.0% | 32.1% without the gate, 43.1% with it | Adding the temporal gate to SpeciesNet preserved 52.0% label accuracy and lowered count MAE from 0.71 to 0.59. |

Sources and denominators are available in the [Study 1 audit](submission_audit.md), [public results summary](../results/summary/public_confirmatory_summary.csv), and [public ablation write-up](report_assets/public_confirmatory_ablation.md). Study 1 informed follow-up model comparisons. Study 2 provides disjoint public evidence and has a different category mix. Its runtimes were measured on an RTX PRO 6000.

## Trace an upload through the code

```text
run_app.sh → app/main.py → app/tabs/analyze.py
scripts/infer_cli.py ──────┐
                          ▼
                   common/inference.py
                          │
             media validation + shared model lock
                          │
             ┌────────────┴────────────┐
             ▼                         ▼
     baseline/infer.py          improved/infer.py
     Full frames → Qwen         Detection → tracks → sharp crops
     Detector → count           → SpeciesNet/BioCLIP → votes
             └────────────┬────────────┘
                          ▼
           ClipResult → annotation, tables, and JSON
```

### 1. Launch and request dispatch

[`run_app.sh`](../run_app.sh) changes into the repo, enables offline Hugging Face behavior, adds the local dependency folders, and picks an interpreter. [`build_app()`](../app/main.py#L93) creates Gradio components. Calls such as `run.click(...)` bind UI inputs to Python callbacks and bind callback return values to output components. `main()` starts a local loopback server. The overview and saved examples can render before the models load.

[`run_analysis()`](../app/tabs/analyze.py#L21) builds a `Vocabulary`, turns the controls into an `Options` object, and calls the shared inference entry point for each upload. Custom labels automatically select BioCLIP in Analyze. For multiple files, all predictions go in JSON and the first file supplies the preview. Expected-species and expected-count inputs are used for display comparisons.

[`analyze()`](../common/inference.py#L10) checks option ranges, creates a `Media` object, and holds the model manager's lock while it dispatches. In Compare mode it runs Qwen and improved inference in sequence. Each currently runs a detector pass. [`ModelManager`](../common/model_manager.py#L8) loads weights lazily and reuses live model instances. BioCLIP text embeddings are also cached for up to four vocabulary/template combinations.

### 2. Media, detection, and tracking

[`Media`](../common/video_io.py#L9) validates supported image and video formats. It caps analysis at 60 seconds and resizes frames wider than 1920 pixels. `sample()` picks indices at the centers of evenly spaced segments and caches decoded frames. For example, with 100 source frames and five samples, it chooses indices 10, 30, 50, 70, and 90. Live detection requests about six samples per second, capped by the number of source frames. The app setting `max_frames: 30` is used as a ceiling on the Qwen sample count, whose default is ten.

[`scan()`](../common/detection.py#L5) sends each sampled frame to MegaDetector. The detector returns box coordinates, category IDs, and scores. The live scan collects animal boxes as `[x1, y1, x2, y2, score]`, records sampled frames with person detections, and flags low saturation or brightness as a night/IR heuristic. Optional SAHI scans overlapping 512-pixel tiles when a full-frame finding is weak, translates tile coordinates back to the original frame, and removes duplicate overlaps with non-maximum suppression.

[`track_frames()`](../baseline/detector_tracker.py#L9) discards detections below the chosen threshold and calls ByteTrack on each sample. It returns a mapping from track ID to frame/box observations and the largest number of kept detections in any sampled frame. A detection answers “where is an animal in this frame?” A track links observations across frames and gets an ID.

### 3. Qwen baseline

[`analyze_clip_baseline()`](../baseline/infer.py#L13) runs detection and tracking at the 0.25 baseline threshold, then prepares ten full RGB frames with a 768-pixel long side under the default configuration. For a video, the baseline count is the number of ByteTrack IDs across the clip. For an image it uses the number of kept detections. The count comes from the detector branch, so Qwen can name a species while the count is zero.

[`build_prompt()`](../baseline/prompts.py#L6) constrains Qwen to the active labels. Plain requires a species choice, p1 adds a strict empty rule, and p2 adds morphology cues such as silhouette and body proportions. [`parse_output()`](../baseline/parse_output.py#L22) requires a single `Label|High` or `Label|Low` response with an allowed label or alias. The rejection prompts also accept `EMPTY|High`. Extra prose, malformed text, or an unknown label sets `parse_error`.

### 4. Detector-first specialist path

[`analyze_clip_improved()`](../improved/infer.py#L64) applies the live empty gate at the default detection threshold of 0.40. With the gate enabled, zero qualifying detections returns `is_empty=True`, `species='none'`, and count zero before classifier loading. With the gate disabled, that case uses a full-frame crop and reports a warning. Qualifying evidence with weak classification can instead produce `species='uncertain'`. An empty decision describes detection evidence and an uncertain decision describes recognition evidence.

[`ranked_crops()`](../improved/track_aggregation.py#L5) extracts each track observation, clamps the slice to frame boundaries, and ranks the usable crops by the variance of the grayscale Laplacian. It selects up to five by default. SpeciesNet receives tight crops with zero padding. BioCLIP uses the configured padding of 0.40 per side. Optional live IR enhancement applies CLAHE, or contrast-limited adaptive histogram equalization, to the crops when the scan flags the clip as night.

- [`SpeciesNet.probabilities()`](../improved/speciesnet_classifier.py#L103) classifies the crops. Analyze defaults to all classes from the cached SpeciesNet label file. Each class keeps its own score, and duplicate common names get a taxonomic qualifier. When you choose a dataset vocabulary, `label_mapping()` assigns native classes to project labels and sums their scores. Named species take priority over overlapping broad deer groups in the extended vocabulary. Compare and Batch offer the full vocabulary as an option for SpeciesNet while Qwen uses dataset labels.
- [`Classifier`](../improved/bioclip_classifier.py#L8) builds text features for label names. [`BioCLIP.probabilities()`](../models.py#L133) compares normalized image and text embeddings, then applies softmax over the supplied label set. This is why a user can supply a custom set of species without training a new model.
- The live engine averages each track's crop scores, keeps the three strongest candidates, and uses 0.20 as the default uncertainty cutoff. Optional Qwen fallback sees up to two crops and the candidate names, and accepts a valid letter tagged `HIGH`. The Qwen response selects a candidate and its displayed score stays the specialist's score.
- [`aggregate_votes()`](../improved/track_aggregation.py#L51) selects the label with the most accepted track votes, breaks ties by summed score and then label name, and reports the mean score for the winning label. For example, two ocelot votes of 0.82 and 0.64 beat one puma vote of 0.91. The winning mean score is 0.73.
- The default improved count is the maximum simultaneous kept detections. If the sampled frames contain 1, 3, and 2 kept boxes, count is 3. The live merge option stitches nearby track fragments and switches the video count to the number of resulting tracks. Peak-per-frame counting limits repeated counts from fragmented IDs and can miss animals visible only at different times.

### 5. Results and video overlay

[`ClipResult`](../common/schema.py#L19) carries the label, count, empty status, per-track results, flags, timings, options snapshot, and warnings. A track carries temporal bounds, candidate labels, and normalized box coordinates. `to_json()` recursively converts these dataclasses into dictionaries. Example shape with fields abbreviated:

```json
{
  "pipeline": "improved",
  "clip_name": "example.mp4",
  "is_empty": false,
  "species": "ocelot",
  "animal_count": 1,
  "confidence": 0.73,
  "tracks": [{"track_id": 1, "species": "ocelot", "source": "speciesnet"}]
}
```

[`app/rendering.py`](../app/rendering.py) builds the verdict card and track table. Video export decodes intervening frames at source speed and uses nearby or interpolated boxes around detector samples. The live preview is silent. A sampled person detection suppresses the still/crop views and hides video by default. Analyze has an explicit video preview override. [`app/session.py`](../app/session.py) manages local temporary uploads and previews and cleans them on unload when session identity is available, with an expiry sweep as a backstop.

## How the research results were produced

1. **Prepare the data.** Study 1 used 312 clips, split into 94 dev and 218 test. SA-FARI supplied camera-trap clips, KABR supplied aerial clips, and Caltech supplied empty events. The stress builder creates low-light, blur, downscale, and occlusion variants. The split builder keeps variants and their source events together. Study 2 uses a disjoint public manifest with 130 items and its own label vocabulary.
2. **Run the baseline.** [`baseline/run_baseline.py`](../baseline/run_baseline.py) selects manifest rows, fingerprints prompt settings, resumes saved predictions, and reuses `DetectorCache`. The research detector samples 15 frames by default and the research baseline counts ByteTrack tracks. The stored rows include raw Qwen output and detector diagnostics.
3. **Choose settings on dev.** [`eval/tune_thresholds.py`](../eval/tune_thresholds.py) tests detection cutoffs, crop padding/count, BioCLIP prompt templates, and confidence operating points. Failure analysis groups errors and records confusing label pairs. Those dev patterns inform p2 morphology cues. Some recorded test follow-ups are exploratory, so use Study 2 as the separate public check.
4. **Run the specialist and ablations.** [`improved/run_improved.py`](../improved/run_improved.py) uses the saved detector evidence unless the research SAHI pass is enabled. The research temporal gate accepts one high-confidence frame or enough supporting frames after suppressing repeated low-confidence static boxes. Hybrid routes overhead views to BioCLIP and ground views to SpeciesNet using the image. The public ladder adds modules in stages to measure their trade-offs. The live app has a simpler empty gate and its own merge and IR behaviors.
5. **Measure.** [`eval/metrics.py`](../eval/metrics.py) computes exact label accuracy over non-empty truth clips, averages per-label accuracies for macro accuracy, treats empty as positive for empty F1, and averages absolute count errors. The evaluator checks prediction coverage and bootstraps source groups. In a paired comparison it resamples the same groups for both models and calculates the difference each time. Grouping preserves the relationship between a source clip and its synthetic variants.

## Questions you may get

| Question | Short answer |
| --- | --- |
| Did you train these models? | The pipeline uses pretrained MegaDetector, Qwen, SpeciesNet, and BioCLIP. Our implementation combines them, adapts taxonomy and post-processing, and evaluates their behavior under stress. |
| Why classify crops? | Tight crops reduce background distraction and emphasize the animal. Detection misses and bad crops then become important sources of error. |
| Why can Qwen say “ocelot, count 0”? | Full-frame recognition and detector tracking are independent. The plain prompt requires a label, while the count follows detection evidence. |
| Why can an animal clip be empty? | When the detector misses small, blurred, or occluded animals, the empty gate can exit before classification. |
| Why show confidence and a separate uncertainty label? | The specialist score is useful for choosing when to abstain. Its numerical value is an uncalibrated model score. |
| Why does the strongest public configuration skip some optional modules? | A3 and A3b both reached 52% exact label accuracy, while A7 reached 40%. Extra stages can suppress useful detections or route clips to a less suitable classifier. |
| Is “capuchin monkey” species-level ground truth? | It is a broad manifest label covering multiple species. The strict audit filters to records with species-level resolution. |
| Which code do I open if time is short? | Open `common/inference.py` for dispatch, `improved/infer.py` for the live decision flow, `track_aggregation.py` for crop ranking and voting, and `eval/metrics.py` for scoring. |

## File-by-file reference

Click a filename to open its source or artifact. Python entries name the functions or methods that carry the main logic.

### Project root, configuration, and data

| File | Purpose and code |
| --- | --- |
| [`.gitignore`](../.gitignore) | Keeps weights, clip downloads, local dependencies, logs, and common generated files out of source control. |
| [`README.md`](../README.md) | Project entry point. Describes setup, experiments, deliverables, and recorded results. |
| [`THIRD_PARTY.md`](../THIRD_PARTY.md) | Lists third-party model, software, and data credits and links to their licenses. |
| [`config.py`](../config.py) | Defines the repo paths, model identifiers, and cache environment variables. `settings()` loads YAML. `write_json()` writes to a temporary neighbor and replaces the destination atomically so an interrupted write leaves a complete file. |
| [`dataset.py`](../dataset.py) | Holds dataset paths and manifest helpers. `add_rows()` locks, deduplicates by clip ID, and writes. `select_rows()` filters by split. `vocabulary()` collects labels on non-empty events. |
| [`models.py`](../models.py) | `Detector` wraps MegaDetector with CPU retry. `VLM` builds a multimodal chat input and uses MLX or Transformers generation. `BioCLIP` encodes and compares normalized image/text vectors. `default_torch_device()` prefers CUDA, then MPS, then CPU. |
| [`requirements.txt`](../requirements.txt) | Pinned Apple Silicon dependencies for the local MVP and its Gradio/H.264 app stack. |
| [`requirements-cuda.txt`](../requirements-cuda.txt) | CUDA/CPU and MoLab dependencies, including the SpeciesNet runtime and tools for notebooks, plots, tests, and reports. |
| [`run_app.sh`](../run_app.sh) | Locates the repo and selects an interpreter from the environment variable, local venv, sibling environment, or system Python. Adds local dependencies to the search path and launches Gradio. |
| [`configs/p2_cues.json`](../configs/p2_cues.json) | Five development-derived descriptions of visual differences between frequently confused animals, inserted into p2 prompts when available. |
| [`configs/pipeline.yaml`](../configs/pipeline.yaml) | Central defaults and grid-search values. Holds frame settings, tuned thresholds, crop parameters, research optional-stage settings, and live app limits. |
| [`configs/public_species_names.json`](../configs/public_species_names.json) | 20 labels with name/taxonomy metadata for the public confirmatory benchmark. |
| [`configs/species_names.json`](../configs/species_names.json) | 51 Study 1 label entries with common/scientific names, synonyms, or taxonomic ambiguity. Used for aliasing, text prompts, and mapping. |
| [`data/ground_truth.json`](../data/ground_truth.json) | 312 Study 1 reference rows with clip IDs, provenance, category, species, counts, and empty flags. Variant rows also carry source/stress metadata. |
| [`data/public_confirmatory_manifest.json`](../data/public_confirmatory_manifest.json) | 130 Study 2 reference rows with public source metadata, grouping, event frame or clip information, and stress lineage. |
| [`data/splits.json`](../data/splits.json) | The dev/test clip ID lists selected by the source-group-aware splitter. |

### App, shared engine, and secondary demo

| File | Purpose and code |
| --- | --- |
| [`app/main.py`](../app/main.py) | `build_app()` wires Overview and Playground, status, model preload, and callbacks. `main()` configures loopback launch and allowed asset locations. |
| [`app/style.css`](../app/style.css) | Defines the dark green visual theme, hero layout, responsive navigation, benchmark cards, verdict styles, and component spacing. |
| [`app/rendering.py`](../app/rendering.py) | `verdict()` escapes and formats the prediction and checks. `track_table()` formats candidates. `write_preview()` decodes and annotates source frames, and `media_files()` applies the person-preview rule. |
| [`app/session.py`](../app/session.py) | `workspace()` creates temporary job folders. `register()` associates uploaded files with a session. `clear()` removes session output and unshared uploads. `expire()` periodically sweeps stale data. |
| [`app/showcase.py`](../app/showcase.py) | Lists curated cases, reads Study 2 summary rows, builds KPI/verdict panels, and supplies prerecorded Analyze, Compare, and Batch payloads. It can build illustrative preview media from existing assets. |
| [`app/tabs/about.py`](../app/tabs/about.py) | `attach()` renders explanations of models, benchmark scope, and known failure modes inside the Overview accordion. |
| [`app/tabs/analyze.py`](../app/tabs/analyze.py) | `run_analysis()` translates UI choices into engine options, iterates uploads, and returns verdict, media, tables, crops, JSON, and status. `attach()` binds upload, reset, vocabulary, and recorded-case events. |
| [`app/tabs/batch.py`](../app/tabs/batch.py) | `read_truth()` validates the CSV. `batch_process()` runs each file with separate error reporting. `batch_metrics()` translates result dictionaries into evaluator inputs for filenames that have references. |
| [`app/tabs/compare.py`](../app/tabs/compare.py) | `run_compare()` calls the engine's sequential compare mode and prepares each panel with its own JSON download. `attach()` wires the live and recorded comparison controls. |
| [`app/tabs/results_explorer.py`](../app/tabs/results_explorer.py) | `benchmark()` formats stored score tables, `candidates()` selects manifest clips, `cached()` displays saved predictions, and `rerun()` calls live inference on an available local clip. |
| [`common/detection.py`](../common/detection.py) | `scan()` records sampled animal/person evidence, night flags, and timing. `sliced_detections()` and `merge_boxes()` implement live tiled detection and NMS. `track_boxes()` normalizes coordinates for overlays. |
| [`common/inference.py`](../common/inference.py) | `analyze()` validates request options, constructs media, takes the model lock, dispatches pipelines, and propagates person detection in Compare. |
| [`common/labels.py`](../common/labels.py) | `active_vocabulary()` builds the dataset set, extends it with deer labels, or parses custom lines. `Vocabulary.aliases()` makes recognized spellings and scientific names resolve to canonical labels. |
| [`common/model_manager.py`](../common/model_manager.py) | `get_detector()`, `get_vlm()`, and `get_classifier()` initialize or reuse weights. Changes in the SpeciesNet label list rebuild its mapping with the same model. `status()` and `cache_report()` describe residency or availability. |
| [`common/schema.py`](../common/schema.py) | `TrackResult` and `ClipResult` define shared output. The latter serializes nested records using `asdict()`. |
| [`common/video_io.py`](../common/video_io.py) | `Media` validates input, caps duration/width, chooses segment-center samples, and caches decoded frames. `rgb_image()` converts OpenCV BGR frames to PIL RGB. |
| [`demo/app.py`](../demo/app.py) | Alternative lightweight Gradio demo. `inspect_curated_clip()` looks up saved failure examples. `run_live_inference()` offers a research-style live hybrid demonstration where weights are available. |

### Baseline and specialist Python modules

| File | Purpose and code |
| --- | --- |
| [`baseline/detector_tracker.py`](../baseline/detector_tracker.py) | `track_frames()` filters detections and calls ByteTrack. `DetectorCache.get()` fingerprints clip size/time and detector settings, then reads or computes reusable benchmark evidence. |
| [`baseline/frame_sampling.py`](../baseline/frame_sampling.py) | `sample_frames()` reads segment-center frames from a clip. `paper_images()` converts and resizes them for research Qwen inference. |
| [`baseline/infer.py`](../baseline/infer.py) | `analyze_clip_baseline()` couples full-frame Qwen recognition with detector-only counting for the live app/CLI and returns structured timings, flags, and tracks. |
| [`baseline/parse_output.py`](../baseline/parse_output.py) | `normalize()` folds Unicode, case, and whitespace. `alias_map()` reads aliases. `parse_output()` validates the complete response and sets recognized label, empty status, confidence, or a parse error. |
| [`baseline/prompts.py`](../baseline/prompts.py) | `build_prompt()` constructs the plain label-choice format, p1 empty rejection, or p2 rejection with visual disambiguation cues. |
| [`baseline/run_baseline.py`](../baseline/run_baseline.py) | `main()` parses model/prompt/split options, builds a run signature, skips completed IDs, calls cached detection and Qwen, and saves after each clip. |
| [`improved/adaptive_sahi.py`](../improved/adaptive_sahi.py) | `generate_tiles()` creates overlapping image slices. `detect_with_sahi()` runs full-frame detection first, conditionally scans tiles, offsets their boxes, and calls `nms_boxes()` to remove overlaps. |
| [`improved/bioclip_classifier.py`](../improved/bioclip_classifier.py) | `Classifier` encodes text using common, scientific, or photo templates and delegates crop scoring against those embeddings to the BioCLIP adapter. |
| [`improved/context_qwen.py`](../improved/context_qwen.py) | `predict()` separates detector-based empty handling from Qwen classification. A non-empty event gets animal crops and a contextual view, with `view_prompt()` assembling the recognition request. |
| [`improved/detector_stage.py`](../improved/detector_stage.py) | `candidate_tracks()` wraps shared ByteTrack association and fills in a track from a qualifying box if detections exist and ByteTrack returned no confirmed tracks. |
| [`improved/infer.py`](../improved/infer.py) | `Options.from_config()` combines defaults and UI/CLI overrides. `analyze_clip_improved()` runs the live gate, crop scoring, uncertainty handling, optional fallback, voting, and result assembly. `merge_close_tracks()` and `enhance()` are live helpers. |
| [`improved/ir_enhance.py`](../improved/ir_enhance.py) | `is_ir_or_low_light()` uses brightness and saturation. `enhance_ir_crop()` applies CLAHE to luminance. `maybe_enhance_crop()` conditionally applies those steps in the research path. |
| [`improved/run_improved.py`](../improved/run_improved.py) | `predict()` runs configurable research detection, gating, crops, routing, and recognition on one clip. `main()` chooses classifier/settings, handles cached runs, and persists predictions clip by clip. |
| [`improved/speciesnet_classifier.py`](../improved/speciesnet_classifier.py) | `native_label_mapping()` gives every model class its own display label. `label_mapping()` maps native classes onto project labels when a benchmark vocabulary is selected. `SpeciesNet.probabilities()` aligns model scores with the selected vocabulary. |
| [`improved/temporal_gate.py`](../improved/temporal_gate.py) | `box_iou()` computes intersection over union. `suppress_static_boxes()` filters weak recurring overlaps with a high-score exemption. `has_temporal_support()` measures peak confidence and supporting frames. |
| [`improved/track_aggregation.py`](../improved/track_aggregation.py) | `ranked_crops()` clips padded boxes and ranks crops by sharpness. `aggregate_probabilities()` averages each track's crop scores. `aggregate_votes()` selects a clip label by vote count and strength. |
| [`improved/track_merger.py`](../improved/track_merger.py) | `merge_tracks()` filters short research tracklets and tries to join compatible tracks across a bounded frame and centroid gap. |
| [`improved/viewpoint_router.py`](../improved/viewpoint_router.py) | `ViewpointRouter` uses BioCLIP scene prompts to score overhead versus ground views, with a texture heuristic fallback. `is_aerial()` tests that score against the routing cutoff. |
| [`improved/vlm_fallback.py`](../improved/vlm_fallback.py) | `prompt_for()` offers letter choices and matching morphology cues. `inspect_clip()` saves specialist scores and Qwen tie-break evidence. `predict_from_evidence()` replays a confidence cutoff. |

### Evaluation and analysis code

| File | Purpose and code |
| --- | --- |
| [`eval/audit_speciesnet.py`](../eval/audit_speciesnet.py) | `audit()` checks paired scores against exact and broad taxonomic targets, reporting coverage and distinct species-level metrics from saved predictions. |
| [`eval/audit_submission.py`](../eval/audit_submission.py) | `main()` documents baseline prompt coverage, label normalization, frame checks, and strict clean/stress comparisons, and exports taxonomy mapping evidence. |
| [`eval/crop_fallback.py`](../eval/crop_fallback.py) | `main()` replays the crop tie-break on a cutoff grid, picks the most accurate dev setting with fewer calls as a tie-break, and reads the frozen choice for test. |
| [`eval/evaluate.py`](../eval/evaluate.py) | `evaluate()` checks completeness, buckets clips by condition, computes metrics and confidence intervals, and optionally compares against a reference run. The CLI writes JSON and a flat CSV. |
| [`eval/failure_analysis.py`](../eval/failure_analysis.py) | `failures()` counts confusions and buckets detector, classification, parse, and count failures. `save_examples()` makes numbered contact sheets. `main()` also writes Markdown, JSON, and CSV evidence. |
| [`eval/generate_report_figures.py`](../eval/generate_report_figures.py) | `fig1_...` through `fig6_...` turn manifests and saved audits into report PNGs for pipeline comparison, stress, latency, dataset, error taxonomy, and public ablations. |
| [`eval/make_visuals.py`](../eval/make_visuals.py) | `score_clip()` weights correct labels and count error. `select_cases()` picks gains, regressions, and seeded random cases. `render_grid()` and `write_selection_doc()` publish the images and selection evidence. |
| [`eval/metrics.py`](../eval/metrics.py) | `measure()` computes recognition, emptiness, count, coverage, and latency metrics. `confidence_intervals()` resamples source groups and uses the same draw for paired methods. |
| [`eval/recognition_replay.py`](../eval/recognition_replay.py) | `route()` uses cached full-frame Qwen when specialist confidence is low and detection passes. `main()` selects dev settings subject to an empty-F1 floor and scores the frozen rule. Replay output removes latency. |
| [`eval/run_ablations.py`](../eval/run_ablations.py) | `main()` defines experiment configurations, optionally invokes their commands, and calls `summarize_runs()` to evaluate available results. |
| [`eval/run_public_confirmatory.py`](../eval/run_public_confirmatory.py) | `main()` loads the public manifest/taxonomy and compares Qwen prompts with specialist ablations. Helpers cache detector evidence and run model variants before the summary is exported. |
| [`eval/temporal_rejection.py`](../eval/temporal_rejection.py) | `detect_support()` checks peak or repeated detection evidence. `temporal_route()` layers that rule over cached full-frame fallback. `main()` chooses on dev and applies the saved setting on test. |
| [`eval/tune_thresholds.py`](../eval/tune_thresholds.py) | `main()` searches detector, counting, crop, template, and confidence settings on dev. It records the grid and selected settings. |

### Data preparation, launch scripts, and tests

| File | Purpose and code |
| --- | --- |
| [`scripts/download_models.py`](../scripts/download_models.py) | `verify()` exercises the selected detector/VLM/classifier on example input to validate cache/runtime. `main()` chooses which assets to prepare. |
| [`scripts/fetch_aerial_dataset.py`](../scripts/fetch_aerial_dataset.py) | Fetches KABR files and annotations. `materialize_video()` builds usable clips, `filter_trimmed_annotations()` aligns labels to trimmed video, and `index_clip()` records visible tracks and expected counts. |
| [`scripts/fetch_empty_clips.py`](../scripts/fetch_empty_clips.py) | `main()` selects eligible Caltech events labeled empty, assembles short clips from event imagery, and adds references to the manifest. |
| [`scripts/fetch_public_confirmatory.py`](../scripts/fetch_public_confirmatory.py) | Builds the public benchmark from Caltech event bursts, KABR clips, and deterministic synthetic variants. Writes the separate manifest and vocabulary. |
| [`scripts/infer_cli.py`](../scripts/infer_cli.py) | `main()` translates command-line flags into the same `Vocabulary` and `Options` as the app, walks an input file/folder, and exports inference JSON. |
| [`scripts/make_species_names.py`](../scripts/make_species_names.py) | `main()` turns manifest labels into common/scientific names with alias and resolution metadata. Broad labels remain explicit. |
| [`scripts/make_splits.py`](../scripts/make_splits.py) | `main()` uses seeded, category-aware assignment of source groups to dev/test, keeping variants with their parent, then writes split metadata and dataset documentation. |
| [`scripts/make_stress_variants.py`](../scripts/make_stress_variants.py) | `main()` generates deterministic low-light, blur, downscale, and occlusion video variants and records parent links in the manifest. |
| [`scripts/run_dev.py`](../scripts/run_dev.py) | Orchestrates dataset validation, split preparation, baseline smoke runs, development prompts, and failure analysis. Uses checked subprocess calls and writes a work log. |
| [`scripts/run_submission.py`](../scripts/run_submission.py) | Coordinates dev selection of the held-out Qwen comparator, threshold tuning, and submission-oriented evaluation through subprocess commands. |
| [`notebooks/molab_gpu_experiments.py`](../notebooks/molab_gpu_experiments.py) | Marimo notebook whose decorated cells hold setup, model and dataset preparation, run controls, and export widgets for the MoLab workflow. |
| [`tests/test_app_smoke.py`](../tests/test_app_smoke.py) | `LocalSmoke` exercises app construction, invalid media, previews/person policy, taxonomy, metric parity, and saved evidence. `LiveSmoke` covers real app API calls when explicitly enabled. |
| [`tests/test_baseline_pipeline.py`](../tests/test_baseline_pipeline.py) | Uses synthetic video frames and controlled text to check Qwen prompt formats, strict output parsing, frame sampling, and resize. |
| [`tests/test_cli_smoke.py`](../tests/test_cli_smoke.py) | Parametrizes CLI modules and runs each with `--help` in a subprocess to catch import and argument parser breakage. |
| [`tests/test_dataset_and_splits.py`](../tests/test_dataset_and_splits.py) | Checks manifest integrity and source-group leakage, exercises split selection and vocabulary, and tests deduplication in temporary files. |
| [`tests/test_demo_and_deliverables.py`](../tests/test_demo_and_deliverables.py) | Builds the alternate demo, reads an offline example, and checks for shipped report and presentation deliverables. |
| [`tests/test_eval_metrics.py`](../tests/test_eval_metrics.py) | Checks metric arithmetic, paired scoring and visual selection/rendering using controlled inputs. |
| [`tests/test_improved_modules.py`](../tests/test_improved_modules.py) | Covers crop aggregation, temporal/static gating, SAHI and NMS, IR enhancement, track merging, taxonomy mapping, and viewpoint routing. |

### Documentation and research build code

| File | Purpose and code |
| --- | --- |
| [`docs/APP_GUIDE.md`](../docs/APP_GUIDE.md) | User-facing launch, live workflows, vocabulary/options, privacy behavior, and CLI guide. |
| [`docs/APP_TEST_LOG.md`](../docs/APP_TEST_LOG.md) | Historical app verification record for concrete clips, API cases, preview behavior, and cache handling. |
| [`docs/WORKLOG.md`](../docs/WORKLOG.md) | Project development log with experiment decisions and verification work. |
| [`docs/archive/codex_agent_project_instructions_v2.md`](../docs/archive/codex_agent_project_instructions_v2.md) | Archived project brief and historical implementation requirements. |
| [`docs/baseline_deviations.md`](../docs/baseline_deviations.md) | Explains differences between the paper-style local Qwen/ByteTrack reconstruction and the original published setup. |
| [`docs/dataset_card.md`](../docs/dataset_card.md) | Records Study 1 composition, category/split counts, preprocessing, taxonomy noise, and provenance. |
| [`docs/failure_analysis.md`](../docs/failure_analysis.md) | Development prompt diagnostics, failure buckets, sampled clip IDs, and root-cause observations. |
| [`docs/failure_analysis_test.md`](../docs/failure_analysis_test.md) | Held-out plain-Qwen diagnostics with unresolved cases and root-cause notes. |
| [`docs/model_availability.md`](../docs/model_availability.md) | Notes on upstream model availability, local runtimes, cached artifacts, and model choices. |
| [`docs/species_label_review.md`](../docs/species_label_review.md) | Reviews ambiguous labels and taxonomy resolution used by evaluation. |
| [`docs/submission_audit.md`](../docs/submission_audit.md) | Records strict versus broad label interpretation, clean/stress paired results, qwen prompt coverage, and key Study 1 metrics. |
| [`docs/report_assets/public_confirmatory_ablation.md`](../docs/report_assets/public_confirmatory_ablation.md) | Narrative and results for the disjoint public benchmark and its staged ablations. |
| [`docs/report_assets/public_comparisons/SELECTION.md`](../docs/report_assets/public_comparisons/SELECTION.md) | Explains scoring and seeded selection for public comparison grids and lists each chosen clip with truth and predictions. |
| [`presentation/DESIGN_SYSTEM_AND_STORYBOARD.md`](../presentation/DESIGN_SYSTEM_AND_STORYBOARD.md) | Deck visual system, layout choices, slide order, and presentation narrative. |
| [`presentation/build_deck_v2.py`](../presentation/build_deck_v2.py) | Creates the canonical editable 10-slide PowerPoint. Layout helpers author shapes, text, notes, flow graphics, and transitions. The `slide_...` functions build the cover, hazards, baseline, failures, pipeline, results, stress, confirmation, demo, and close. |
| [`presentation/build_presentation.py`](../presentation/build_presentation.py) | Builds the earlier extended PowerPoint. Helpers construct cards, diagrams, notes, and fade/entrance animation XML. `build()` assembles slides. |
| [`presentation/generate_slide_assets.py`](../presentation/generate_slide_assets.py) | Turns benchmark data into dark-theme dataset, failure, accuracy, latency, and public-ablation charts and renders the poster. |
| [`presentation/qa_check.py`](../presentation/qa_check.py) | Checks the older 15-slide deck for 16:9 dimensions, speaker notes, word counts, slide transitions, and valid slide XML. Reports embedded media counts. |
| [`report/build_pdf.py`](../report/build_pdf.py) | Earlier report builder. `format_inline()` handles inline markup, `build_pdf()` translates Markdown sections and tables to ReportLab objects, and `add_page_number()` labels pages. |
| [`report/final_report.md`](../report/final_report.md) | Earlier full research report in Markdown, including methods, experiments, and limitations. |
| [`report/final_report.pdf`](../report/final_report.pdf) | Compiled PDF export of the earlier Markdown report. |
| [`report/latex/.gitignore`](../report/latex/.gitignore) | Ignores local LaTeX-generated files under the report tree. |
| [`report/latex/README.md`](../report/latex/README.md) | Explains LaTeX build commands and figure generation. |
| [`report/latex/main.tex`](../report/latex/main.tex) | Top-level LaTeX document. Includes the preamble, title, abstract, sections, bibliography, and appendix in order. |
| [`report/latex/main.pdf`](../report/latex/main.pdf) | Canonical compiled research report. |
| [`report/latex/preamble.tex`](../report/latex/preamble.tex) | Loads LaTeX packages and sets page layout, typography, colors, figure/table conventions, and reusable macros. |
| [`report/latex/references.bib`](../report/latex/references.bib) | BibTeX records cited in the LaTeX report. |
| [`report/latex/make_figures.py`](../report/latex/make_figures.py) | Builds vector graphs and cropped raster examples for the LaTeX report. Figure functions read saved benchmarks and raster helpers crop or stack image excerpts. |
| [`report/latex/sections/00_abstract.tex`](../report/latex/sections/00_abstract.tex) | Summarizes the problem, methods, main results, and limitations. |
| [`report/latex/sections/00_titlepage.tex`](../report/latex/sections/00_titlepage.tex) | Builds the report cover with project and course information. |
| [`report/latex/sections/01_introduction.tex`](../report/latex/sections/01_introduction.tex) | Defines the recognition and counting problem under wildlife video stress. |
| [`report/latex/sections/02_literature.tex`](../report/latex/sections/02_literature.tex) | Reviews related wildlife datasets and vision, tracking, and VLM methods. |
| [`report/latex/sections/03_baseline.tex`](../report/latex/sections/03_baseline.tex) | Explains the Qwen prompts, frame sampling, and parallel detection/counting baseline. |
| [`report/latex/sections/04_dataset.tex`](../report/latex/sections/04_dataset.tex) | Documents the datasets, categories, splits, and controlled degradations. |
| [`report/latex/sections/05_failure.tex`](../report/latex/sections/05_failure.tex) | Analyzes empty bias, small animals, background clutter, and count errors. |
| [`report/latex/sections/06_proposed.tex`](../report/latex/sections/06_proposed.tex) | Describes the detector-first architecture and optional enhancement stages. |
| [`report/latex/sections/07_implementation.tex`](../report/latex/sections/07_implementation.tex) | Explains models, thresholds, crop handling, and implementation/reproduction details. |
| [`report/latex/sections/08_experiments.tex`](../report/latex/sections/08_experiments.tex) | Presents controlled comparisons, public ablations, and score summaries. |
| [`report/latex/sections/09_discussion.tex`](../report/latex/sections/09_discussion.tex) | Discusses trade-offs, qualitative errors, generalization, and limitations. |
| [`report/latex/sections/10_conclusion.tex`](../report/latex/sections/10_conclusion.tex) | Summarizes findings and future work. |
| [`report/latex/sections/11_appendix.tex`](../report/latex/sections/11_appendix.tex) | Supplies supporting implementation and reproduction details. |

### Report figures and presentation assets

| File | Purpose and code |
| --- | --- |
| [`docs/report_assets/app_screenshots/.gitkeep`](../docs/report_assets/app_screenshots/.gitkeep) | Empty placeholder that keeps the screenshot directory in Git. |
| [`docs/report_assets/figures/fig1_pipeline_comparison.png`](../docs/report_assets/figures/fig1_pipeline_comparison.png) | Research diagram comparing the full-frame baseline and detector-first architecture. |
| [`docs/report_assets/figures/fig2_clean_vs_stress_ci.png`](../docs/report_assets/figures/fig2_clean_vs_stress_ci.png) | Strict species accuracy for clean and degraded clips with bootstrap uncertainty. |
| [`docs/report_assets/figures/fig3_latency_accuracy_pareto.png`](../docs/report_assets/figures/fig3_latency_accuracy_pareto.png) | Plots recorded accuracy against mean latency to show trade-offs. |
| [`docs/report_assets/figures/fig4_dataset_distribution.png`](../docs/report_assets/figures/fig4_dataset_distribution.png) | Displays dataset composition and split/category distributions. |
| [`docs/report_assets/figures/fig5_baseline_failure_taxonomy.png`](../docs/report_assets/figures/fig5_baseline_failure_taxonomy.png) | Visualizes baseline failure modes with category breakdowns. |
| [`docs/report_assets/figures/fig6_public_confirmatory_ablation.png`](../docs/report_assets/figures/fig6_public_confirmatory_ablation.png) | Plots Study 2 metrics across prompt and module configurations. |
| [`docs/report_assets/ocelot_camera_trap.jpg`](../docs/report_assets/ocelot_camera_trap.jpg) | SA-FARI ocelot still used as the Overview hero. |
| [`docs/report_assets/public_comparisons/improvements.png`](../docs/report_assets/public_comparisons/improvements.png) | Contact sheet of selected public cases with the largest positive score gains. |
| [`docs/report_assets/public_comparisons/random.png`](../docs/report_assets/public_comparisons/random.png) | Contact sheet of uniformly sampled public paired cases. |
| [`docs/report_assets/public_comparisons/regressions.png`](../docs/report_assets/public_comparisons/regressions.png) | Contact sheet of selected public cases where the specialist system lost ground. |
| [`presentation/assets/architecture_baseline.svg`](../presentation/assets/architecture_baseline.svg) | Vector diagram of the full-frame Qwen recognition branch and detector/tracker count branch. |
| [`presentation/assets/architecture_improved.svg`](../presentation/assets/architecture_improved.svg) | Vector diagram of the detector-first specialist path and optional stages. |
| [`presentation/assets/charts/dark_comparative.png`](../presentation/assets/charts/dark_comparative.png) | Dark-theme chart comparing pipeline results for the deck. |
| [`presentation/assets/charts/dark_confirmatory.png`](../presentation/assets/charts/dark_confirmatory.png) | Dark-theme Study 2 ablation chart for the deck. |
| [`presentation/assets/charts/dark_dataset.png`](../presentation/assets/charts/dark_dataset.png) | Dark-theme chart of the benchmark composition. |
| [`presentation/assets/charts/dark_failures.png`](../presentation/assets/charts/dark_failures.png) | Dark-theme chart of baseline failure rates. |
| [`presentation/assets/charts/dark_pareto.png`](../presentation/assets/charts/dark_pareto.png) | Dark-theme latency versus accuracy plot. |
| [`presentation/assets/deck_v2/fa_blur_miss.png`](../presentation/assets/deck_v2/fa_blur_miss.png) | Failure example illustrating missed evidence under motion blur. |
| [`presentation/assets/deck_v2/fa_ir_mislabel.png`](../presentation/assets/deck_v2/fa_ir_mislabel.png) | Failure example illustrating a wrong label in infrared footage. |
| [`presentation/assets/deck_v2/imp_badger.png`](../presentation/assets/deck_v2/imp_badger.png) | Public occluded badger case in which the specialist recovers species and count. |
| [`presentation/assets/deck_v2/imp_coyote.png`](../presentation/assets/deck_v2/imp_coyote.png) | Public night coyote case with improved species and a smaller remaining count error. |
| [`presentation/assets/deck_v2/imp_empty_blob.png`](../presentation/assets/deck_v2/imp_empty_blob.png) | Public empty event where the specialist pipeline avoids a spurious animal prediction. |
| [`presentation/assets/deck_v2/imp_ghost.png`](../presentation/assets/deck_v2/imp_ghost.png) | Public night empty event illustrating suppression of a static false trigger. |
| [`presentation/assets/deck_v2/reg_skunk.png`](../presentation/assets/deck_v2/reg_skunk.png) | Public infrared skunk example showing a skunk-to-badger regression. |
| [`presentation/assets/deck_v2/reg_zebra.png`](../presentation/assets/deck_v2/reg_zebra.png) | Public aerial zebra herd example showing species and counting regression. |
| [`presentation/assets/pipeline_comparison_flow.svg`](../presentation/assets/pipeline_comparison_flow.svg) | Side-by-side workflow diagram for baseline versus improved inference. |
| [`presentation/assets/project_poster.png`](../presentation/assets/project_poster.png) | Raster rendering of the research poster. |
| [`presentation/assets/project_poster.svg`](../presentation/assets/project_poster.svg) | Vector source for the research poster. |
| [`presentation/wildlife_recognition_stress_test_deck.pptx`](../presentation/wildlife_recognition_stress_test_deck.pptx) | Canonical editable 10-slide demo deck with notes and visual examples. |
| [`presentation/wildlife_stress_test_presentation.pptx`](../presentation/wildlife_stress_test_presentation.pptx) | Earlier extended editable deck with 15 slides. |
| [`report/latex/figures/fig_ablation.pdf`](../report/latex/figures/fig_ablation.pdf) | Vector figure comparing public ablation stages. |
| [`report/latex/figures/fig_curation.png`](../report/latex/figures/fig_curation.png) | Raster example illustrating a data curation issue. |
| [`report/latex/figures/fig_dataset.pdf`](../report/latex/figures/fig_dataset.pdf) | Vector visualization of dataset composition. |
| [`report/latex/figures/fig_decision_ci.pdf`](../report/latex/figures/fig_decision_ci.pdf) | Vector chart of decision accuracy and confidence intervals. |
| [`report/latex/figures/fig_detector_miss.pdf`](../report/latex/figures/fig_detector_miss.pdf) | Vector chart of detector misses under evaluated conditions. |
| [`report/latex/figures/fig_operating_points.pdf`](../report/latex/figures/fig_operating_points.pdf) | Vector plot of pipeline operating points. |
| [`report/latex/figures/fig_pareto.pdf`](../report/latex/figures/fig_pareto.pdf) | Vector chart of the speed/accuracy trade-off. |
| [`report/latex/figures/fig_prompt_tradeoff.pdf`](../report/latex/figures/fig_prompt_tradeoff.pdf) | Vector chart of prompt-dependent recognition and empty-event trade-offs. |
| [`report/latex/figures/fig_qual_improve.png`](../report/latex/figures/fig_qual_improve.png) | Raster panel of qualitative improvements. |
| [`report/latex/figures/fig_qual_regress.png`](../report/latex/figures/fig_qual_regress.png) | Raster panel of qualitative regressions. |
| [`report/latex/figures/fig_strict_ci.pdf`](../report/latex/figures/fig_strict_ci.pdf) | Vector confidence-interval chart for strict species comparisons. |
| [`report/latex/figures/fig_subset_matrix.pdf`](../report/latex/figures/fig_subset_matrix.pdf) | Vector matrix of pipeline performance across subsets. |
| [`report/latex/figures/fig_test_pipelines.pdf`](../report/latex/figures/fig_test_pipelines.pdf) | Vector chart comparing pipeline metrics on the test split. |

### Saved predictions, summaries, and workflow logs

| File | Purpose and code |
| --- | --- |
| [`results/baseline_det_cache.json`](../results/baseline_det_cache.json) | Reusable MegaDetector boxes per sampled frame, clip/cache signatures, track and maximum-frame counts, device, and stage timings. |
| [`results/baseline_qwen_baseline.json`](../results/baseline_qwen_baseline.json) | Plain-Qwen run signature, prompt text, and per-clip recognition/count evidence. Primary recorded comparator for Study 1. |
| [`results/baseline_qwen_p1.json`](../results/baseline_qwen_p1.json) | Recognition/count predictions and full prompt text for the rejection prompt p1. |
| [`results/baseline_qwen_p2.json`](../results/baseline_qwen_p2.json) | Recognition/count predictions and full prompt text for p2 with morphology cues. |
| [`results/confusions_qwen_dev.csv`](../results/confusions_qwen_dev.csv) | Development confusion counts keyed by prompt, actual label, and predicted label. |
| [`results/confusions_qwen_test.csv`](../results/confusions_qwen_test.csv) | Held-out confusion counts keyed by prompt, actual label, and predicted label. |
| [`results/context_qwen_dev.json`](../results/context_qwen_dev.json) | Development predictions from detector-gated Qwen with crops and scene context. |
| [`results/context_qwen_eval_dev.json`](../results/context_qwen_eval_dev.json) | Overall and category-level dev metrics for detector-gated Context Qwen. |
| [`results/context_qwen_eval_test.json`](../results/context_qwen_eval_test.json) | Overall and category-level held-out metrics for detector-gated Context Qwen. |
| [`results/context_qwen_test.json`](../results/context_qwen_test.json) | Held-out predictions from detector-gated Qwen with crops and scene context. |
| [`results/context_qwen_workflow.log`](../results/context_qwen_workflow.log) | Console transcript of Context Qwen smoke and benchmark runs. |
| [`results/crop_fallback_dev.json`](../results/crop_fallback_dev.json) | Development evaluation of the selected crop-based Qwen tie-break cutoff, including Qwen call totals. |
| [`results/crop_fallback_dev_selection.json`](../results/crop_fallback_dev_selection.json) | Grid of dev cutoffs for cropped fallback, winning setting, and comparison to dev baseline. |
| [`results/crop_fallback_evidence_dev.json`](../results/crop_fallback_evidence_dev.json) | Captured recognition evidence for replaying cropped fallback on dev under different cutoffs. |
| [`results/crop_fallback_workflow.log`](../results/crop_fallback_workflow.log) | Console transcript of development crop tie-break inference. |
| [`results/dev_workflow.log`](../results/dev_workflow.log) | Console transcript of split preparation, baseline runs, and development workflow. |
| [`results/failure_evidence_qwen_dev.json`](../results/failure_evidence_qwen_dev.json) | Dev confusion pairs, counts by failure type, and detector miss rates for plain/p1/p2. |
| [`results/failure_evidence_qwen_test.json`](../results/failure_evidence_qwen_test.json) | Held-out confusion pairs, failure counts, and detector miss rates for the recorded plain baseline. |
| [`results/improved.json`](../results/improved.json) | Per-clip detector-plus-BioCLIP run, with settings and scores. |
| [`results/improved_speciesnet.json`](../results/improved_speciesnet.json) | Per-clip detector-plus-SpeciesNet run, with taxonomy coverage and device metadata. |
| [`results/interim_paired_test.json`](../results/interim_paired_test.json) | Earlier partial paired evaluation. Records 74 of 218 held-out clips, category coverage, and the latency omission. |
| [`results/interim_paired_test.log`](../results/interim_paired_test.log) | Console evidence and summary from the partial paired check. |
| [`results/paired_test.csv`](../results/paired_test.csv) | Flat test metric table for the earlier detector-plus-BioCLIP comparison against plain Qwen. |
| [`results/paired_test.json`](../results/paired_test.json) | Earlier detector-plus-BioCLIP versus plain-Qwen test evaluation with category scores, intervals, and reference deltas. |
| [`results/recognition_replay_dev.json`](../results/recognition_replay_dev.json) | Dev metrics and Qwen use count for the cached full-frame fallback rule. |
| [`results/recognition_replay_dev_selection.json`](../results/recognition_replay_dev_selection.json) | Gate/cutoff search and required dev empty-F1 floor for the full-frame replay. |
| [`results/recognition_replay_test.json`](../results/recognition_replay_test.json) | Held-out scores and Qwen-use count using the frozen full-frame replay settings. |
| [`results/smoke/baseline_qwen_baseline.json`](../results/smoke/baseline_qwen_baseline.json) | Small verification run for the plain Qwen prompt with raw output and tracking evidence. |
| [`results/smoke/baseline_qwen_p1.json`](../results/smoke/baseline_qwen_p1.json) | Small verification run for p1 with its empty-rejection output format. |
| [`results/smoke/baseline_qwen_p2.json`](../results/smoke/baseline_qwen_p2.json) | Small verification run for p2 with its morphology instructions. |
| [`results/smoke/improved.json`](../results/smoke/improved.json) | Small earlier specialist smoke run with parameters and per-clip predictions. |
| [`results/smoke/improved_empty_event.json`](../results/smoke/improved_empty_event.json) | Single saved empty-event smoke check for the improved pipeline. |
| [`results/speciesnet_bioclip_dev.csv`](../results/speciesnet_bioclip_dev.csv) | Flat dev metric table for SpeciesNet compared with BioCLIP. |
| [`results/speciesnet_bioclip_dev.json`](../results/speciesnet_bioclip_dev.json) | Detailed dev SpeciesNet-versus-BioCLIP evaluator output with reference metrics and paired intervals. |
| [`results/speciesnet_bioclip_test.csv`](../results/speciesnet_bioclip_test.csv) | Flat held-out metric table for SpeciesNet compared with BioCLIP. |
| [`results/speciesnet_bioclip_test.json`](../results/speciesnet_bioclip_test.json) | Detailed held-out SpeciesNet-versus-BioCLIP paired evaluator output. |
| [`results/speciesnet_qwen_dev.csv`](../results/speciesnet_qwen_dev.csv) | Flat dev metric table for SpeciesNet compared with Qwen. |
| [`results/speciesnet_qwen_dev.json`](../results/speciesnet_qwen_dev.json) | Detailed dev SpeciesNet-versus-Qwen paired evaluator output. |
| [`results/speciesnet_qwen_test.csv`](../results/speciesnet_qwen_test.csv) | Flat held-out metric table for SpeciesNet compared with Qwen. |
| [`results/speciesnet_qwen_test.json`](../results/speciesnet_qwen_test.json) | Detailed held-out SpeciesNet-versus-Qwen paired evaluator output. |
| [`results/speciesnet_strict_audit.json`](../results/speciesnet_strict_audit.json) | Taxonomy audit with species-level coverage, unmapped target counts, and exact/broad scoring. |
| [`results/speciesnet_taxonomy_mapping.csv`](../results/speciesnet_taxonomy_mapping.csv) | Rows linking manifest labels and match rules to native SpeciesNet taxonomy and model class IDs. |
| [`results/speciesnet_workflow.log`](../results/speciesnet_workflow.log) | Console transcript of smoke, model inference, and evaluator steps for SpeciesNet. |
| [`results/submission_baseline_audit.json`](../results/submission_baseline_audit.json) | Baseline prompt coverage and frame/normalization checks, plus strict clean/stress results. |
| [`results/submission_dev_selection.json`](../results/submission_dev_selection.json) | Saved dev comparison scores and rule used to pick the held-out Qwen prompt. |
| [`results/submission_tuning.log`](../results/submission_tuning.log) | Console progress for the dev threshold/crop search. |
| [`results/submission_workflow.log`](../results/submission_workflow.log) | Console transcript of the submission-oriented orchestration. |
| [`results/summary/public_confirmatory_summary.csv`](../results/summary/public_confirmatory_summary.csv) | One row per public configuration with accuracy, empty F1, count error, latency, and paired accuracy interval. |
| [`results/summary/public_confirmatory_summary.json`](../results/summary/public_confirmatory_summary.json) | Public configuration summaries with additional per-category results. |
| [`results/temporal_rejection_dev.json`](../results/temporal_rejection_dev.json) | Development scores and Qwen-call count from the temporal fallback replay. |
| [`results/temporal_rejection_dev_selection.json`](../results/temporal_rejection_dev_selection.json) | Development grid and chosen detection gate, supporting-frame count, and confidence cutoff. |
| [`results/temporal_rejection_test.json`](../results/temporal_rejection_test.json) | Held-out scores and Qwen-call count after applying the frozen temporal replay rule. |
| [`results/tuning_dev.json`](../results/tuning_dev.json) | Full dev tuning evidence for detection, crops/templates, counting, confidence, and selected settings. |
| [`results/tuning_smoke.json`](../results/tuning_smoke.json) | Small dev subset tuning output used to verify the parameter-search workflow. |

### Numbered development failure sheets

Each PNG is a contact sheet for one prompt and error bucket, with sampled frames from the listed clip IDs. The file numbers follow the order of the buckets in the [development failure report](failure_analysis.md) and are assigned by [`save_examples()`](../eval/failure_analysis.py#L48).

| File | Prompt and failure examples |
| --- | --- |
| [`docs/report_assets/failure_analysis/001.png`](../docs/report_assets/failure_analysis/001.png) | **baseline** · Detector miss (stress) · `sa_fari_000160_blur.mp4` |
| [`docs/report_assets/failure_analysis/002.png`](../docs/report_assets/failure_analysis/002.png) | **baseline** · Overcount (aerial) · `kabr_12_01_23-DJI_0002_002545.mp4` |
| [`docs/report_assets/failure_analysis/003.png`](../docs/report_assets/failure_analysis/003.png) | **baseline** · Overcount (empty) · `caltech_6f186859-5567-11e8-b2a7-dca9047ef277.mp4`, `caltech_6f17279c-5567-11e8-ab40-dca9047ef277.mp4` |
| [`docs/report_assets/failure_analysis/004.png`](../docs/report_assets/failure_analysis/004.png) | **baseline** · Overcount (night) · `sa_fari_000005.mp4`, `sa_fari_000467.mp4` |
| [`docs/report_assets/failure_analysis/005.png`](../docs/report_assets/failure_analysis/005.png) | **baseline** · Overcount (occlusion_multi) · `sa_fari_000790.mp4`, `sa_fari_000258.mp4` |
| [`docs/report_assets/failure_analysis/006.png`](../docs/report_assets/failure_analysis/006.png) | **baseline** · Overcount (small_camouflaged) · `sa_fari_000369.mp4`, `sa_fari_000046.mp4` |
| [`docs/report_assets/failure_analysis/007.png`](../docs/report_assets/failure_analysis/007.png) | **baseline** · Overcount (standard_day) · `sa_fari_000805.mp4`, `sa_fari_000480.mp4` |
| [`docs/report_assets/failure_analysis/008.png`](../docs/report_assets/failure_analysis/008.png) | **baseline** · Overcount (stress) · `sa_fari_000252_downscale.mp4`, `sa_fari_000235_occlusion.mp4` |
| [`docs/report_assets/failure_analysis/009.png`](../docs/report_assets/failure_analysis/009.png) | **baseline** · Parse error · `sa_fari_000620_blur.mp4`, `sa_fari_000805_blur.mp4` |
| [`docs/report_assets/failure_analysis/010.png`](../docs/report_assets/failure_analysis/010.png) | **baseline** · Species mismatch (aerial) · `kabr_18_01_2023_session_7-DJI_0070_000360.mp4`, `kabr_18_01_2023_session_7-DJI_0070_002160.mp4` |
| [`docs/report_assets/failure_analysis/011.png`](../docs/report_assets/failure_analysis/011.png) | **baseline** · Species mismatch (night) · `sa_fari_000402.mp4`, `sa_fari_000536.mp4` |
| [`docs/report_assets/failure_analysis/012.png`](../docs/report_assets/failure_analysis/012.png) | **baseline** · Species mismatch (occlusion_multi) · `sa_fari_000618.mp4`, `sa_fari_000790.mp4` |
| [`docs/report_assets/failure_analysis/013.png`](../docs/report_assets/failure_analysis/013.png) | **baseline** · Species mismatch (small_camouflaged) · `sa_fari_000611.mp4`, `sa_fari_000369.mp4` |
| [`docs/report_assets/failure_analysis/014.png`](../docs/report_assets/failure_analysis/014.png) | **baseline** · Species mismatch (standard_day) · `sa_fari_000235.mp4`, `sa_fari_000285.mp4` |
| [`docs/report_assets/failure_analysis/015.png`](../docs/report_assets/failure_analysis/015.png) | **baseline** · Species mismatch (stress) · `sa_fari_000542_low_light.mp4`, `sa_fari_000252_blur.mp4` |
| [`docs/report_assets/failure_analysis/016.png`](../docs/report_assets/failure_analysis/016.png) | **baseline** · Species predicted on a confirmed empty event · `caltech_701ae4cf-5567-11e8-ba31-dca9047ef277.mp4`, `caltech_701b2d59-5567-11e8-8958-dca9047ef277.mp4` |
| [`docs/report_assets/failure_analysis/017.png`](../docs/report_assets/failure_analysis/017.png) | **baseline** · Undercount (aerial) · `kabr_12_01_23-DJI_0001_005040.mp4`, `kabr_18_01_2023_session_7-DJI_0070_000360.mp4` |
| [`docs/report_assets/failure_analysis/018.png`](../docs/report_assets/failure_analysis/018.png) | **baseline** · Undercount (night) · `sa_fari_000640.mp4` |
| [`docs/report_assets/failure_analysis/019.png`](../docs/report_assets/failure_analysis/019.png) | **baseline** · Undercount (occlusion_multi) · `sa_fari_000468.mp4` |
| [`docs/report_assets/failure_analysis/020.png`](../docs/report_assets/failure_analysis/020.png) | **baseline** · Undercount (small_camouflaged) · `sa_fari_000611.mp4` |
| [`docs/report_assets/failure_analysis/021.png`](../docs/report_assets/failure_analysis/021.png) | **baseline** · Undercount (standard_day) · `sa_fari_000160.mp4`, `sa_fari_000620.mp4` |
| [`docs/report_assets/failure_analysis/022.png`](../docs/report_assets/failure_analysis/022.png) | **baseline** · Undercount (stress) · `sa_fari_000160_low_light.mp4`, `sa_fari_000160_blur.mp4` |
| [`docs/report_assets/failure_analysis/023.png`](../docs/report_assets/failure_analysis/023.png) | **p1** · Animal clip rejected as empty · `sa_fari_000005.mp4`, `sa_fari_000252_occlusion.mp4` |
| [`docs/report_assets/failure_analysis/024.png`](../docs/report_assets/failure_analysis/024.png) | **p1** · Detector miss (stress) · `sa_fari_000160_blur.mp4` |
| [`docs/report_assets/failure_analysis/025.png`](../docs/report_assets/failure_analysis/025.png) | **p1** · Overcount (aerial) · `kabr_12_01_23-DJI_0002_002545.mp4` |
| [`docs/report_assets/failure_analysis/026.png`](../docs/report_assets/failure_analysis/026.png) | **p1** · Overcount (empty) · `caltech_6f1b9085-5567-11e8-bad6-dca9047ef277.mp4`, `caltech_6f186859-5567-11e8-b2a7-dca9047ef277.mp4` |
| [`docs/report_assets/failure_analysis/027.png`](../docs/report_assets/failure_analysis/027.png) | **p1** · Overcount (night) · `sa_fari_000005.mp4`, `sa_fari_000171.mp4` |
| [`docs/report_assets/failure_analysis/028.png`](../docs/report_assets/failure_analysis/028.png) | **p1** · Overcount (occlusion_multi) · `sa_fari_000790.mp4`, `sa_fari_000258.mp4` |
| [`docs/report_assets/failure_analysis/029.png`](../docs/report_assets/failure_analysis/029.png) | **p1** · Overcount (small_camouflaged) · `sa_fari_000296.mp4`, `sa_fari_000046.mp4` |
| [`docs/report_assets/failure_analysis/030.png`](../docs/report_assets/failure_analysis/030.png) | **p1** · Overcount (standard_day) · `sa_fari_000805.mp4`, `sa_fari_000480.mp4` |
| [`docs/report_assets/failure_analysis/031.png`](../docs/report_assets/failure_analysis/031.png) | **p1** · Overcount (stress) · `sa_fari_000620_blur.mp4`, `sa_fari_000447_low_light.mp4` |
| [`docs/report_assets/failure_analysis/032.png`](../docs/report_assets/failure_analysis/032.png) | **p1** · Species mismatch (aerial) · `kabr_18_01_2023_session_7-DJI_0070_000360.mp4` |
| [`docs/report_assets/failure_analysis/033.png`](../docs/report_assets/failure_analysis/033.png) | **p1** · Species mismatch (night) · `sa_fari_000402.mp4`, `sa_fari_000536.mp4` |
| [`docs/report_assets/failure_analysis/034.png`](../docs/report_assets/failure_analysis/034.png) | **p1** · Species mismatch (occlusion_multi) · `sa_fari_000258.mp4` |
| [`docs/report_assets/failure_analysis/035.png`](../docs/report_assets/failure_analysis/035.png) | **p1** · Species mismatch (small_camouflaged) · `sa_fari_000079.mp4` |
| [`docs/report_assets/failure_analysis/036.png`](../docs/report_assets/failure_analysis/036.png) | **p1** · Species mismatch (stress) · `sa_fari_000252_downscale.mp4` |
| [`docs/report_assets/failure_analysis/037.png`](../docs/report_assets/failure_analysis/037.png) | **p1** · Species predicted on a confirmed empty event · `caltech_6efed34a-5567-11e8-8d30-dca9047ef277.mp4` |
| [`docs/report_assets/failure_analysis/038.png`](../docs/report_assets/failure_analysis/038.png) | **p1** · Undercount (aerial) · `kabr_18_01_2023_session_7-DJI_0070_003060.mp4`, `kabr_18_01_2023_session_7-DJI_0070_002160.mp4` |
| [`docs/report_assets/failure_analysis/039.png`](../docs/report_assets/failure_analysis/039.png) | **p1** · Undercount (night) · `sa_fari_000640.mp4` |
| [`docs/report_assets/failure_analysis/040.png`](../docs/report_assets/failure_analysis/040.png) | **p1** · Undercount (occlusion_multi) · `sa_fari_000468.mp4` |
| [`docs/report_assets/failure_analysis/041.png`](../docs/report_assets/failure_analysis/041.png) | **p1** · Undercount (small_camouflaged) · `sa_fari_000611.mp4` |
| [`docs/report_assets/failure_analysis/042.png`](../docs/report_assets/failure_analysis/042.png) | **p1** · Undercount (standard_day) · `sa_fari_000620.mp4`, `sa_fari_000160.mp4` |
| [`docs/report_assets/failure_analysis/043.png`](../docs/report_assets/failure_analysis/043.png) | **p1** · Undercount (stress) · `sa_fari_000160_downscale.mp4`, `sa_fari_000160_low_light.mp4` |
| [`docs/report_assets/failure_analysis/044.png`](../docs/report_assets/failure_analysis/044.png) | **p2** · Animal clip rejected as empty · `sa_fari_000805_low_light.mp4`, `sa_fari_000805_downscale.mp4` |
| [`docs/report_assets/failure_analysis/045.png`](../docs/report_assets/failure_analysis/045.png) | **p2** · Detector miss (stress) · `sa_fari_000160_blur.mp4` |
| [`docs/report_assets/failure_analysis/046.png`](../docs/report_assets/failure_analysis/046.png) | **p2** · Overcount (aerial) · `kabr_12_01_23-DJI_0002_002545.mp4` |
| [`docs/report_assets/failure_analysis/047.png`](../docs/report_assets/failure_analysis/047.png) | **p2** · Overcount (empty) · `caltech_701989fa-5567-11e8-8c63-dca9047ef277.mp4`, `caltech_6f17279c-5567-11e8-ab40-dca9047ef277.mp4` |
| [`docs/report_assets/failure_analysis/048.png`](../docs/report_assets/failure_analysis/048.png) | **p2** · Overcount (night) · `sa_fari_000005.mp4`, `sa_fari_000171.mp4` |
| [`docs/report_assets/failure_analysis/049.png`](../docs/report_assets/failure_analysis/049.png) | **p2** · Overcount (occlusion_multi) · `sa_fari_000618.mp4`, `sa_fari_000790.mp4` |
| [`docs/report_assets/failure_analysis/050.png`](../docs/report_assets/failure_analysis/050.png) | **p2** · Overcount (small_camouflaged) · `sa_fari_000369.mp4`, `sa_fari_000079.mp4` |
| [`docs/report_assets/failure_analysis/051.png`](../docs/report_assets/failure_analysis/051.png) | **p2** · Overcount (standard_day) · `sa_fari_000805.mp4`, `sa_fari_000480.mp4` |
| [`docs/report_assets/failure_analysis/052.png`](../docs/report_assets/failure_analysis/052.png) | **p2** · Overcount (stress) · `sa_fari_000252_downscale.mp4`, `sa_fari_000480_downscale.mp4` |
| [`docs/report_assets/failure_analysis/053.png`](../docs/report_assets/failure_analysis/053.png) | **p2** · Species mismatch (aerial) · `kabr_18_01_2023_session_7-DJI_0070_000360.mp4` |
| [`docs/report_assets/failure_analysis/054.png`](../docs/report_assets/failure_analysis/054.png) | **p2** · Species mismatch (night) · `sa_fari_000536.mp4`, `sa_fari_000402.mp4` |
| [`docs/report_assets/failure_analysis/055.png`](../docs/report_assets/failure_analysis/055.png) | **p2** · Species mismatch (occlusion_multi) · `sa_fari_000258.mp4`, `sa_fari_000024.mp4` |
| [`docs/report_assets/failure_analysis/056.png`](../docs/report_assets/failure_analysis/056.png) | **p2** · Species mismatch (small_camouflaged) · `sa_fari_000079.mp4` |
| [`docs/report_assets/failure_analysis/057.png`](../docs/report_assets/failure_analysis/057.png) | **p2** · Species mismatch (standard_day) · `sa_fari_000620.mp4`, `sa_fari_000252.mp4` |
| [`docs/report_assets/failure_analysis/058.png`](../docs/report_assets/failure_analysis/058.png) | **p2** · Species mismatch (stress) · `sa_fari_000620_occlusion.mp4`, `sa_fari_000252_occlusion.mp4` |
| [`docs/report_assets/failure_analysis/059.png`](../docs/report_assets/failure_analysis/059.png) | **p2** · Species predicted on a confirmed empty event · `caltech_6efed34a-5567-11e8-8d30-dca9047ef277.mp4` |
| [`docs/report_assets/failure_analysis/060.png`](../docs/report_assets/failure_analysis/060.png) | **p2** · Undercount (aerial) · `kabr_18_01_2023_session_7-DJI_0070_000360.mp4`, `kabr_18_01_2023_session_7-DJI_0070_002160.mp4` |
| [`docs/report_assets/failure_analysis/061.png`](../docs/report_assets/failure_analysis/061.png) | **p2** · Undercount (night) · `sa_fari_000640.mp4` |
| [`docs/report_assets/failure_analysis/062.png`](../docs/report_assets/failure_analysis/062.png) | **p2** · Undercount (occlusion_multi) · `sa_fari_000468.mp4` |
| [`docs/report_assets/failure_analysis/063.png`](../docs/report_assets/failure_analysis/063.png) | **p2** · Undercount (small_camouflaged) · `sa_fari_000611.mp4` |
| [`docs/report_assets/failure_analysis/064.png`](../docs/report_assets/failure_analysis/064.png) | **p2** · Undercount (standard_day) · `sa_fari_000620.mp4`, `sa_fari_000160.mp4` |
| [`docs/report_assets/failure_analysis/065.png`](../docs/report_assets/failure_analysis/065.png) | **p2** · Undercount (stress) · `sa_fari_000160_low_light.mp4`, `sa_fari_000160_downscale.mp4` |

### Local files created by downloads, runs, and editors

| File or location | Purpose |
| --- | --- |
| `data/clips/` | Downloaded and generated Study 1 videos. The individual clip names and labels are in the ground-truth manifest, and parent/stress fields identify derived clips. |
| `data/public_clips/` | Destination for Study 2 videos when fetched. Their filenames, sources, and lineage are in the separate public manifest. |
| `data/acquisition/` | Intermediate source downloads and annotations, including KABR videos and CSVs, the KABR clip index, and the Caltech annotation archive. |
| `data/.manifest.lock` | Lock file used when manifest updates may happen concurrently. |
| `models_cache/` | Local checkpoints and files for MegaDetector, Qwen, SpeciesNet, and model libraries. The local app checks for these before first use. |
| `.app-deps/`, `.deps/`, `.uv-cache/` | Local package overlays and package-manager cache. The launcher prepends the two overlay paths for imports. |
| `__pycache__/`, `.pytest_cache/`, `.DS_Store` | Python bytecode, pytest state, and macOS Finder metadata. |
| `logs/app.log` | Local diagnostic log read by the app's Details panel. |
| `results/Results.zip` | Local ZIP bundle in the results folder. |
| `presentation/~$wildlife_recognition_stress_test_deck.pptx` | Temporary PowerPoint lock file that may appear while the canonical deck is open. |
| `.git/` | Git's internal history, references, and checkout metadata. |

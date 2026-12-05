# Work log

## 2026-12-05 (Asia/Karachi)

- Inspected v2 and the supplied SA-FARI data. Reused a neighboring project's Python 3.13 inference environment read-only. Installed additional BioCLIP packages into this workspace's `.deps/` folder. The system interpreter lacked the required inference packages.
- Confirmed MPS and MLX GPU access outside the sandbox. In the sandbox PyTorch reported no MPS and MLX could not load Metal. Cloned complete cached Qwen and MegaDetector weights into this workspace and verified both without downloading duplicate weights. BioCLIP weights were downloaded and tested. See `docs/model_availability.md`.
- Started public Caltech empty-sequence acquisition and KABR annotated aerial acquisition, plus seeded stress variant generation. Aerial acquisition uses the KABR-derived Drone Maneuver Test-Clip Library because it aligns per-track labels to the distributed clips. Unresolved generic zebra labels are excluded.
- Started `baseline.run_baseline --model qwen --prompt baseline --split all --limit 5` as a runtime and format check on the original manifest. It is a smoke test and is excluded from final reporting.
- Completed the Qwen baseline five-clip smoke check with zero parse errors. On the five clips, the mean Qwen-stage time was 25.65 seconds and peak reported memory was 6.92 GB. The five raw records are in `results/smoke/baseline_qwen_baseline.json`.
- Indexed 50 Caltech empty events. The initial split of the then-complete 170 entries was provisional because aerial and stress acquisition were still running.
- Verified real detector-to-BioCLIP output on the same five clips using provisional smoke settings. Verified parser strictness, empty F1, and paired bootstrap code with small deterministic assertions. These checks do not enter final benchmark results.
- Completed the generic p2 and p1 baseline smoke runs. All five outputs for each prompt parsed. Each marked four of the five non-empty night clips as EMPTY. This is smoke behavior on the supplied first clips and is not an estimate of benchmark rejection rate.
- Generated and indexed all 120 stress variants. Verified each one shares a split with its clean parent. Verified that the core dependency pins resolve with the PyTorch-Wildlife detector package installed separately, since its bundled legacy demo has incompatible WebSocket constraints.
- Started `scripts.run_dev --wait-minutes 30` under `caffeinate` with model downloads disabled. It waits for a complete manifest, validates all video files, regenerates splits and the label map, and runs the Qwen baseline and p1 on development data. See `results/dev_workflow.log`.
- Exercised the improved pipeline on one labeled Caltech empty event from the provisional development split. It predicted an animal at the provisional 0.25 detector threshold. The raw record is in `results/smoke/improved_empty_event.json`. This outcome is a smoke observation and no threshold was changed from it.

- 2026-12-05T03:31:57+05:00 Dataset readiness, video decoding, and grouped splits verified for 312 entries.

- 2026-12-05T03:31:57+05:00 Started the Qwen baseline and p1 development runs on 94 clips with resume enabled.

- 2026-12-05T04:10:23+05:00 Completed the Qwen baseline development run.

- 2026-12-05T04:46:46+05:00 Completed the Qwen p1 development run.

- 2026-12-05T04:47:05+05:00 Generated dev-only confusion evidence for p2 prompt design.

- 2026-12-05T04:49:54+05:00 Started submission MVP. Select one held-out Qwen comparator by dev species accuracy, breaking ties by empty F1.

- 2026-12-05T05:28:48+05:00 Completed dev tuning and selected Qwen baseline for the held-out submission comparison.

- 2026-12-05T05:47:17+05:00 Stopped the submission workflow at the user's request. Saved checkpoints contain 40/218 held-out Qwen predictions and 94/94 improved development predictions.

- 2026-12-05T12:15:02+05:00 Resumed the held-out submission workflow with 40/218 Qwen predictions saved.

- 2026-12-05T12:31:58+05:00 Ran the frozen improved pipeline on the first 74 held-out clips with completed Qwen predictions. Wrote an interim paired comparison without latency metrics because inference overlapped the ongoing full Qwen run.

- 2026-12-05T13:30:37+05:00 Completed the held-out MVP comparison and wrote results/paired_test.json and CSV.

- 2026-12-05T13:37:22+05:00 Verified Qwen crop fallback smoke and started development-only threshold selection.

- Investigated the recognition shortfall using development evidence. On the 79 animal clips, Qwen p1 rejected 59 and p2 rejected 46. The detector-first MVP rejected four, but BioCLIP's species accuracy was below the plain Qwen prompt.
- Fit the full-frame Qwen fallback gate on development clips using fixed candidate thresholds and required at least the development empty F1 of Qwen p2. Replayed the frozen policy with cached predictions on the previously reported 218 clips. It matched plain Qwen species accuracy and improved rejection. This is a follow-up on an already evaluated split. The cached replay has no measured end-to-end latency.
- Added a separate Qwen 7B crop tie-breaker for BioCLIP's top three labels. Its first smoke prompt elicited a literal `Label` token, so the candidate response format was changed to A/B/C and the smoke was restarted. Crop activation thresholds are evaluated only on development clips.

- 2026-12-05T13:41:48+05:00 Cropped fallback did not beat the plain Qwen development species accuracy; did not advance it to the published holdout.
- Completed the 94-clip crop shortlist experiment. BioCLIP's top three included the true species on at least one track in 22 of the 79 animal clips. No tested Qwen cutoff improved the MVP's development species accuracy, so the dev-selected cutoff disabled the tie-breaker. Started a Qwen crop-plus-context experiment with the full species vocabulary to remove this ceiling.

- 2026-12-05T13:42:43+05:00 Started dev run for detector-gated context and crop Qwen recognition with full label vocabulary.
- Completed the crop-plus-context development comparison on all 94 clips. Species accuracy was 34.2% vs. 30.4% for plain Qwen, with a paired interval spanning zero. Empty-rejection F1 was 48.0%, and mean per-clip latency was 5.78 s vs. 24.55 s. The frozen variant advanced to an exploratory repeat of the 218-clip holdout.

- 2026-12-05T14:03:22+05:00 Completed exploratory context and crop Qwen recognition evaluation on the existing holdout.

- 2026-12-05T14:10:09+05:00 SpeciesNet v4.0.3a reached 55.7% development species accuracy using tight crops and existing detector and count settings. Started exploratory evaluation on the already evaluated 218 clips.

- 2026-12-05T14:14:14+05:00 Completed both SpeciesNet evaluations on the 218 previously evaluated clips.
- Audited SpeciesNet scoring with no inference changes. The earlier 37.2% measures exact manifest-label matches across 183 animal clips. The strict species audit uses the same 134 species-level targets for all models and reports broad-label matches and unavailable taxa separately. It retains the reused-test designation for the SpeciesNet follow-up. See `results/speciesnet_strict_audit.json`.

- Built the localhost Wildlife Analyzer with Analyze, Compare, Batch, Results Explorer, and About. Added shared application/CLI inference, bounded media sampling, detector person flags, temporary file expiry, and real JSON/CSV exports. The measured day/night/aerial/empty shared-inference smoke ran before UI testing. The live Gradio suite passed 10 tests after correcting BioCLIP cache initialization. See `docs/APP_GUIDE.md` and `docs/APP_TEST_LOG.md`.

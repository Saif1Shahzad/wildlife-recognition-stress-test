# Wildlife Analyzer

From the project root, run `bash run_app.sh` and open [Wildlife Analyzer](http://127.0.0.1:7860/). The launcher uses the local virtual environment, the existing sibling inference environment if available, or the interpreter set in `WILDLIFE_PYTHON`. Use `python app/main.py` from an activated environment where the pinned packages are installed. Cache the weights described in the README first. SpeciesNet is optional, so install its pinned runtime separately to show that classifier option.

The app listens on the Mac's loopback address. It sets Hugging Face and Transformers offline switches and disables Gradio analytics. It loads models on demand. The optional preload button can warm both the improved stack and the Qwen 7B model. The measured first SpeciesNet run, including startup and weight loading, took 12.87 s on the checked day clip. Warm examples took 3.22 s on a night clip and 3.37 s on an aerial clip. A checked empty clip took 0.96 s and skipped classification. Times vary with media and hardware.

## Use the tabs

- **Analyze** accepts video and images. Upload your own clip, choose a classifier, then run. The first preview shows sampled-frame boxes and track labels. Scanned frames form the downloadable annotated preview. Tracks and timings show stage times and classifier candidates. Results can be exported as JSON.
- **Compare** runs the paper-style Qwen and improved pipelines sequentially. Choose the Qwen prompt and enter the expected species or count to see checks against your own labels.
- **Batch** accepts uploaded files or a local folder. A `ground_truth.csv` next to the files or uploaded separately enables the same metrics code used by the benchmark. Use the columns `clip_id,species,animal_count,is_empty`. Clip IDs must match filenames. Each failed clip gets its own status row.
- **Results explorer** displays recorded benchmarks, filterable dataset labels, timestamped cached predictions, and both corrected and unresolved failure examples. Re-run an available dataset clip through the live engine from this tab.
- **About** describes the models, dataset, and known limitations.

## Vocabulary and options

SpeciesNet uses the mapped dataset vocabulary. Choose **Custom** to enter one common or scientific name pair per line, such as `Okapi | Okapia johnstoni`. The app uses BioCLIP for custom vocabularies and reuses embeddings when you repeat a vocabulary. A score below the uncertainty threshold triggers the uncertain label unless optional Qwen fallback agrees with high confidence. The default 0.20 threshold was checked on development SpeciesNet clip scores. Of the 79 animal clips, 34 passed that cutoff and 31 of those predicted the correct label. The setting is an app abstention heuristic. The benchmark used full prediction coverage, and the scores are not calibrated probabilities.

The default SpeciesNet path uses the benchmark's 0.40 detector cutoff, zero crop padding, and up to five crops. The optional SAHI, CLAHE, Qwen fallback, and track merging controls are live experiments. They do not change the saved benchmark files or imply a measured accuracy gain. For clips over 60 seconds the app analyzes the first 60 seconds. For a single image the count is the number of detections in that frame.

## Privacy and troubleshooting

Uploads and previews use a private local temporary directory. Input copies are removed when the session disconnects when Gradio supplies the session identity, with a one-hour expiry sweep as a backstop. If the detector flags a person on any scanned frame, annotated previews and crops are withheld. The preview is a short video of the scanned frames. It does not play the original timeline or audio, and person detection remains fallible. You can still download the result JSON.

If a model is missing, preload to check the cache and see the local log under **Details**. PyTorch attempts an MPS fallback for unsupported operations. Qwen requires the compatible MLX runtime and available Metal. When the H.264 encoder is unavailable, use the MP4 download or the annotated still frame. Start another local port with `bash run_app.sh --port 7861` if port 7860 is busy.

## CLI

```bash
python scripts/infer_cli.py --input /path/to/clip.mp4 --classifier speciesnet --out results/cli/
python scripts/infer_cli.py --input /path/to/folder --pipeline baseline --prompt p2
```

# Wildlife Analyzer

From the project root, run `bash run_app.sh` and open [Wildlife Analyzer](http://127.0.0.1:7860/). The launcher uses the local virtual environment, the existing sibling inference environment if available, or the interpreter set in `WILDLIFE_PYTHON`. Use `python app/main.py` from an activated environment where the pinned packages are installed. Cache the weights described in the README first. SpeciesNet is optional, so install its pinned runtime separately to show that classifier option.

The app listens on the Mac's loopback address. It sets Hugging Face and Transformers offline switches and disables Gradio analytics. It loads models on demand. The optional preload button can warm both the improved stack and the Qwen 7B model. The measured first SpeciesNet run, including startup and weight loading, took 12.87 s on the checked day clip. Warm examples took 3.22 s on a night clip and 3.37 s on an aerial clip. A checked empty clip took 0.96 s and skipped classification. Times vary with media and hardware.

## Overview and Playground

The app opens on **Overview** with the benchmark results. Select **Open playground** to analyze uploads, compare models, or run a batch.

Live detection samples six frames per second, up to 360 frames for a 60-second clip. On lower-frame-rate videos it can use every source frame. Result JSON reports the number of frames the detector scanned.

Analyze defaults to **Full SpeciesNet vocabulary** when the SpeciesNet classifier labels are cached. SpeciesNet v4.0.3a supplies 2,498 classes in this cache, including broad taxa and special labels such as `blank` and `vehicle`. The display uses the native common name when available, adds a taxonomic qualifier for duplicate names, and uses the scientific name when the common name is missing. Class names come from the installed model's label file.

- **Analyze** accepts video and images. Upload your clip, choose a classifier, and click **Analyze media**. Play or download the **Annotated video preview** directly below the prediction. Live previews play at the source speed and add boxes and track labels near the sampled detections. For image uploads, use **Annotated frame**. When you upload several files, the app previews the first file and the JSON includes every result.
- **Compare** runs the paper-style Qwen and improved pipelines sequentially. Choose the Qwen prompt and enter the expected species or count to see checks against your own labels.
- **Batch** accepts uploaded files or a local folder. A `ground_truth.csv` next to the files or uploaded separately enables the same metrics code used by the benchmark. Use the columns `clip_id,species,animal_count,is_empty`. Clip IDs must match filenames. Each failed clip gets its own status row.
- **Explore benchmark results by clip and category** on Overview displays recorded benchmarks, filterable dataset labels, timestamped cached predictions, and both corrected and unresolved failure examples. Re-run an available dataset clip through the live engine from this tab.
- **About the models and datasets** on Overview describes the models, dataset, and known limitations.

## Vocabulary and options

Choose **Dataset species** for the benchmark label set or **Extended wildlife** for the dataset labels plus extra deer group and species labels. In **Compare** and **Batch**, enable **Full SpeciesNet vocabulary** to classify with native labels. Qwen keeps the dataset vocabulary in that mode. Batch species metrics match reference labels exactly, so use native display names in the truth CSV when scoring that mode.

Choose **Custom** to enter one common or scientific name pair per line, such as `Okapi | Okapia johnstoni`. The app uses BioCLIP for custom vocabularies and reuses embeddings when you repeat a vocabulary. A score below the uncertainty threshold triggers the uncertain label unless optional Qwen fallback agrees with high confidence. The default 0.20 threshold was checked on development scores using the benchmark vocabulary. The setting is an app abstention heuristic, and the scores are uncalibrated. The detector still controls the animal count and the empty decision in native mode.

The default SpeciesNet path uses the benchmark's 0.40 detector cutoff, zero crop padding, and up to five crops. The optional SAHI, CLAHE, Qwen fallback, and track merging controls are live experiments. They do not change the saved benchmark files or imply a measured accuracy gain. For clips over 60 seconds the app analyzes the first 60 seconds. For a single image the count is the number of detections in that frame.

## Privacy and troubleshooting

Uploads and previews use a private local temporary directory. Input copies are removed when the session disconnects when Gradio supplies the session identity, with a one-hour expiry sweep as a backstop. The live preview includes the first 60 seconds at most and is silent. When a sampled frame triggers person detection, Analyze hides the video by default. Enable **Show preview if a person is detected** before running Analyze to play and download that video. The preview includes the frames between checks. Result JSON is available even when the app hides the video.

If a model is missing, preload to check the cache and see the local log under **Details**. PyTorch attempts an MPS fallback for unsupported operations. Qwen requires the compatible MLX runtime and available Metal. When the H.264 encoder is unavailable, use the MP4 download or the annotated still frame. Start another local port with `bash run_app.sh --port 7861` if port 7860 is busy.

## CLI

```bash
python scripts/infer_cli.py --input /path/to/clip.mp4 --classifier speciesnet --out results/cli/
python scripts/infer_cli.py --input /path/to/clip.mp4 --speciesnet-full
python scripts/infer_cli.py --input /path/to/folder --pipeline baseline --prompt p2
```

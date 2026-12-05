# Wildlife Analyzer smoke checks

Verified locally on 2026-12-05 using Python 3.13, Gradio 6.33.0, and the Mac's MPS and MLX devices. The app was bound to `127.0.0.1:7860` with offline model flags and analytics disabled. The final suite passed **10 tests** in **88.4 seconds**.

| Check | Result |
| --- | --- |
| Local HTTP and all five main tabs | Passed. The Analyze view and the recorded Results Explorer table were also inspected in the browser. |
| Day, night, aerial, and empty clips | Passed on four real dataset clips. The tested empty event returned `EMPTY`, count 0, and zero classifier and VLM time. |
| Corrupt video and the 60-second cap | Passed through the app API. Invalid media returned a friendly message, and the longer test video included a trimming notice. |
| Threshold and crop controls | Passed. Changed values appeared in the exported configuration snapshot. |
| CLI parity on an unlisted image | Passed. App and CLI agreed on species, count, empty status, and settings for an image outside the manifest. |
| Custom vocabulary | Passed. BioCLIP loaded from the offline cache and returned the custom `okapi` label in the candidate list. |
| Batch CSV and metrics | Passed. Batch metrics matched a direct call to the benchmark evaluator for the same input and reference. |
| Qwen fallback and comparison | Passed. Switching modes used one resident Qwen 7B model. The full-frame comparison used ten frames. |
| Person-flagged rendering | Passed the suppression check with a flagged record. This check verifies the rendering guard. |

Re-run the suite while the app is active:

```bash
WILDLIFE_LIVE_TESTS=1 python -m unittest discover -s tests -p test_app_smoke.py -v
```

The first live suite exposed a BioCLIP cache lookup failure for custom vocabularies. The final suite passed after initializing the local cache before importing Gradio and passing the cache directory to OpenCLIP explicitly.

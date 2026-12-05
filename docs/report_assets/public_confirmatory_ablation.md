# Public Confirmatory & Ablation Summary (n=130 Clips)

| ID | Configuration | Species Acc | Macro Acc | Empty F1 | Count MAE | Latency (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `A0_qwen_baseline` | Qwen 7B plain prompt (full frames) | 47.0% | 40.9% | 0.0% | 1.18 | 1.04 |
| `A0_qwen_p1` | Qwen 7B p1 rejection prompt (full frames) | 26.0% | 19.2% | 47.2% | 1.18 | 1.01 |
| `A0_qwen_p2` | Qwen 7B p2 morphology prompt (full frames) | 31.0% | 29.1% | 50.0% | 1.18 | 1.02 |
| `A2_bioclip` | MegaDetector + sharp crops + BioCLIP | 20.0% | 22.7% | 32.1% | 0.71 | 0.24 |
| `A3_speciesnet` | MegaDetector + tight crops + SpeciesNet | 52.0% | 46.9% | 32.1% | 0.71 | 0.26 |
| `A3b_speciesnet_temporal` | A3 + temporal & static-box empty gate (best accuracy/F1) | 52.0% | 46.9% | 43.1% | 0.59 | 0.28 |
| `A4_hybrid_router` | A3 + label-free ViewpointRouter (SpeciesNet/BioCLIP) | 44.0% | 39.1% | 32.1% | 0.71 | 0.26 |
| `A5_temporal_gate` | A4 + temporal & static-box empty gate | 44.0% | 39.1% | 43.1% | 0.59 | 0.25 |
| `A6_sahi_ir` | A5 + adaptive SAHI + IR CLAHE | 42.0% | 38.3% | 45.6% | 0.66 | 0.68 |
| `A7_full_system` | A6 + track merging (full system) | 40.0% | 37.3% | 45.6% | 0.66 | 0.66 |

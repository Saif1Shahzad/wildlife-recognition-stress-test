# Submission results and audit

This is a paired comparison on the project's reused evaluation split. Qwen's plain prompt was selected on development data before its evaluation pass. SpeciesNet's crop model, taxonomy mapping policy, zero padding, five-crop setting, detector cutoff, and counting rule were fixed before the SpeciesNet pass. Earlier results from other configurations on this split were already available. The strict-species and clean/stress breakdowns are retrospective. A fresh independent split is needed for confirmation.

## Clean clips and stress variants

| Strict non-empty subset | Qwen 7B | SpeciesNet pipeline | Paired 95% CI for gain |
| --- | ---: | ---: | ---: |
| Clean source clips | 16/62 (25.8%) | 29/62 (46.8%) | 0.0 to +41.8 pp |
| Stress variants of 18 evaluation source clips | 10/72 (13.9%) | 29/72 (40.3%) | +9.7 to +44.4 pp |
| Combined | 26/134 (19.4%) | 58/134 (43.3%) | +9.7 to +38.2 pp |

The clean point estimate favors SpeciesNet and its interval reaches zero. The bootstrap uses 1,000 paired draws grouped by available source identifiers. Across all categories there are 84 evaluation stress variants from 21 clean source clips. Restricting to species-level targets leaves 72 variants from 18 sources. Both models scored 0/5 on the strict small/camouflaged subset. On 15 aerial clips, Qwen scored 9/15 and SpeciesNet 5/15, with a wide paired interval. No category-specific routing was selected on these results.

## Qwen baseline check

All 18 strict standard-day clips reproduced 10 RGB segment-center frames with a 768 px long side at the sampler output. This check is upstream of Qwen's processor. The saved outputs all reproduced their saved parsed values under the current normalizer and synonym map. There are 51 unique normalized labels and 87 entries including aliases. The plain Qwen baseline returned one parse error across 218 evaluation clips. It was an out-of-vocabulary species on an occlusion clip whose true label was crested guan. The 1/18 daytime score had zero parse errors.

| Qwen prompt | Development accuracy on 79 non-empty clips | Dev empty F1 | Dev parse errors | Evaluation coverage |
| --- | ---: | ---: | ---: | ---: |
| Plain | 30.4% | 0.0% | 2 | 218/218 |
| p1 | 17.7% | 31.8% | 0 | 0/218 |
| p2 | 21.5% | 37.3% | 0 | 0/218 |

The comparison uses the plain prompt because it led development recognition accuracy. The complete Qwen p1 and p2 evaluation passes remain unmeasured. The paper used a different test distribution, and the local implementation uses 4-bit MLX weights and reconstructed prompt wording. See [baseline deviations](baseline_deviations.md) and `results/submission_baseline_audit.json`.

## Measured pipeline comparisons

| Configuration | Exact manifest-label accuracy on 183 non-empty clips | Empty F1 | Count MAE | Mean sec/clip |
| --- | ---: | ---: | ---: | ---: |
| Qwen 7B plain on full frames | 18.6% | 0.0% | 1.22 | 24.74 |
| Detector and Qwen with crops plus scene context | 14.2% | 36.4% | 0.99 | 5.06 |
| Detector and BioCLIP with padded crops | 17.5% | 36.4% | 0.99 | 1.84 |
| Detector and SpeciesNet with tight crops | 37.2% | 36.4% | 0.99 | 2.32 |

The Qwen context row changes both the input and the prompt. It does not isolate the v2 A1 crop-only effect. These are measured configurations rather than the complete v2 A0–A7 sequence. The full ablation sequence, matched tight-crop Qwen row, p1 and p2 full evaluation, live app, and confirmation on fresh clips remain open. Baseline failure analyses are available for [development](failure_analysis.md) and [evaluation](failure_analysis_test.md). The evaluation report covers the plain prompt.

## Taxonomy and reproduction

`results/speciesnet_taxonomy_mapping.csv` lists the native class IDs and the rule for every project label, including unmapped labels. Strict species scores and coarse-label matches are in `results/speciesnet_strict_audit.json`. Generic group outputs earn zero species-level credit. The unmapped exact-species targets remain in the full strict denominator and are excluded from both models only in the shared-taxonomy sensitivity analysis.

The code archive contains code, configuration, manifests, split IDs, and recorded metrics. The source video files and pretrained weights are separate inputs. The [dataset card](dataset_card.md) links the upstream sources. The original 120 SA-FARI clips were supplied locally under project filenames, so the source landing page alone does not restore the exact local filenames. `data/ground_truth.json` and `data/splits.json` define the clip IDs expected by the runners.

### Third-party credits

- Baseline method. [Deng et al., Real-Wild-VLM, CVPR Workshops 2026](https://openaccess.thecvf.com/content/CVPR2026W/DataCV/html/Deng_Real-Wild-VLM_Prompting_Large_Vision-Language_Models_for_Wildlife_Recognition_in_Camera-Trap_CVPRW_2026_paper.html)
- Detector and tracker. [Microsoft MegaDetector](https://github.com/microsoft/MegaDetector), [ByteTrack](https://github.com/ifzhang/ByteTrack), and [Supervision](https://github.com/roboflow/supervision)
- Classifiers. [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct), [BioCLIP](https://huggingface.co/imageomics/bioclip), and [Google SpeciesNet](https://github.com/google/cameratrapai)
- Footage and source annotations. [SA-FARI](https://huggingface.co/datasets/facebook/SA-FARI), [Caltech Camera Traps](https://lila.science/datasets/caltech-camera-traps), and the [KABR-derived Drone Maneuver Test-Clip Library](https://huggingface.co/datasets/imageomics/drone-maneuver-clips)

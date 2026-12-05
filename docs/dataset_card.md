# Dataset card

| Category | Dev | Test |
| --- | ---: | ---: |
| aerial | 7 | 15 |
| empty | 15 | 35 |
| night | 9 | 21 |
| occlusion_multi | 9 | 21 |
| small_camouflaged | 9 | 21 |
| standard_day | 9 | 21 |
| stress | 36 | 84 |

SA-FARI clips and existing labels were supplied with the workspace. Controlled stress clips inherit the labels and split of their clean source. Aerial counts refer to distinct visible annotated tracks per clip. Caltech negatives are camera-triggered image bursts encoded as videos. Single-image events use a repeated frame when included. Caltech events from the same camera and aerial cuts from the same source video stay in the same split. SA-FARI camera identifiers were unavailable in the supplied manifest.

Review image content for incidental human presence before redistribution. Use the restrictions attached to each source.

- SA-FARI uses CC BY-NC 4.0. [Dataset card](https://huggingface.co/datasets/facebook/SA-FARI)
- Caltech Camera Traps uses CDLA-Permissive. [Dataset page](https://lila.science/datasets/caltech-camera-traps)
- The KABR-derived Drone Maneuver Test-Clip Library uses CC BY 4.0. [Dataset card](https://huggingface.co/datasets/imageomics/drone-maneuver-clips)

Empty events encoded from a single image: 0.

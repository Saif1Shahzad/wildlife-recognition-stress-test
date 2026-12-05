# Baseline failure analysis — test

Example IDs are drawn without replacement from each sorted bucket with the configured seed. Diagnostic categories describe observed outcomes. Counting errors require clip review to identify their cause.

## baseline

| Subset | Coverage | Species accuracy | Empty rate | Empty F1 | Empty false positives | Count MAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Overall | 218/218 | 0.186 | 0.000 | 0.000 | 1.000 | 1.220 |
| aerial | 15/15 | 0.600 | 0.000 | — | — | 4.533 |
| empty | 35/35 | — | 0.000 | 0.000 | 1.000 | 1.343 |
| night | 21/21 | 0.095 | 0.000 | — | — | 0.476 |
| occlusion_multi | 21/21 | 0.286 | 0.000 | — | — | 1.286 |
| small_camouflaged | 21/21 | 0.286 | 0.000 | — | — | 0.952 |
| standard_day | 21/21 | 0.048 | 0.000 | — | — | 0.952 |
| stress | 84/84 | 0.119 | 0.000 | — | — | 0.881 |
| blur | 21/21 | 0.095 | 0.000 | — | — | 0.857 |
| blur clean sources | 21/21 | 0.048 | 0.000 | — | — | 0.952 |
| downscale | 21/21 | 0.143 | 0.000 | — | — | 0.524 |
| downscale clean sources | 21/21 | 0.048 | 0.000 | — | — | 0.952 |
| low_light | 21/21 | 0.190 | 0.000 | — | — | 1.048 |
| low_light clean sources | 21/21 | 0.048 | 0.000 | — | — | 0.952 |
| occlusion | 21/21 | 0.048 | 0.000 | — | — | 1.095 |
| occlusion clean sources | 21/21 | 0.048 | 0.000 | — | — | 0.952 |

### Most frequent species confusions

- kinkajou → squirrel (8)
- porcupine → squirrel (7)
- baird's tapir → peccary (6)
- white-lipped peccary → peccary (5)
- saddleback tamarin  → squirrel monkey (5)
- common opossum → squirrel (5)
- woolly opossum → squirrel (5)
- collared peccary → peccary (5)
- ninebanded armadillo → giant armadillo (4)
- night monkey → squirrel (4)

### Detector miss rate on observed animal clips

- aerial 0.0%
- night 0.0%
- occlusion_multi 4.8%
- small_camouflaged 9.5%
- standard_day 0.0%
- stress 10.7%

### Failure groups and sampled clip IDs

- Detector miss (occlusion_multi) (1): sa_fari_000051.mp4
- Detector miss (small_camouflaged) (2): sa_fari_000465.mp4, sa_fari_000728.mp4
- Detector miss (stress) (9): sa_fari_000340_low_light.mp4, sa_fari_000424_blur.mp4
- Overcount (aerial) (2): kabr_20_01_2023_session_3-DJI_0145_000360.mp4, kabr_21_01_2023_session_5-DJI_0208_001980.mp4
- Overcount (empty) (26): caltech_7018709c-5567-11e8-9660-dca9047ef277.mp4, caltech_701dcaa6-5567-11e8-a064-dca9047ef277.mp4
- Overcount (night) (5): sa_fari_000675.mp4, sa_fari_000113.mp4
- Overcount (occlusion_multi) (8): sa_fari_000657.mp4, sa_fari_000036.mp4
- Overcount (small_camouflaged) (6): sa_fari_000291.mp4, sa_fari_000814.mp4
- Overcount (standard_day) (9): sa_fari_000299.mp4, sa_fari_000807.mp4
- Overcount (stress) (24): sa_fari_000742_blur.mp4, sa_fari_000769_low_light.mp4
- Parse error (1): sa_fari_000535.mp4
- Species mismatch (aerial) (6): kabr_21_01_2023_session_5-DJI_0208_001080.mp4, kabr_21_01_2023_session_5-DJI_0206_002700.mp4
- Species mismatch (night) (19): sa_fari_000783.mp4, sa_fari_000598.mp4
- Species mismatch (occlusion_multi) (14): sa_fari_000065.mp4, sa_fari_000289.mp4
- Species mismatch (small_camouflaged) (15): sa_fari_000514.mp4, sa_fari_000282.mp4
- Species mismatch (standard_day) (20): sa_fari_000016.mp4, sa_fari_000156.mp4
- Species mismatch (stress) (74): sa_fari_000605_low_light.mp4, sa_fari_000401_occlusion.mp4
- Species predicted on a confirmed empty event (35): caltech_6f12e023-5567-11e8-bfc7-dca9047ef277.mp4, caltech_6f0b4f3a-5567-11e8-ab80-dca9047ef277.mp4
- Undercount (aerial) (9): kabr_20_01_2023_session_3-DJI_0145_001980.mp4, kabr_21_01_2023_session_5-DJI_0208_000000.mp4
- Undercount (night) (4): sa_fari_000153.mp4, sa_fari_000398.mp4
- Undercount (occlusion_multi) (10): sa_fari_000421.mp4, sa_fari_000051.mp4
- Undercount (small_camouflaged) (8): sa_fari_000521.mp4, sa_fari_000728.mp4
- Undercount (standard_day) (4): sa_fari_000340.mp4, sa_fari_000605.mp4
- Undercount (stress) (26): sa_fari_000156_blur.mp4, sa_fari_000807_blur.mp4

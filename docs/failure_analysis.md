# Baseline failure analysis — dev

Example IDs are drawn without replacement from each sorted bucket with the configured seed. Diagnostic categories describe observed outcomes. Counting errors require clip review to identify their cause.

## baseline

| Subset | Coverage | Species accuracy | Empty rate | Empty F1 | Empty false positives | Count MAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Overall | 94/94 | 0.304 | 0.000 | 0.000 | 1.000 | 0.904 |
| aerial | 7/7 | 0.571 | 0.000 | — | — | 1.571 |
| empty | 15/15 | — | 0.000 | 0.000 | 1.000 | 1.067 |
| night | 9/9 | 0.556 | 0.000 | — | — | 0.444 |
| occlusion_multi | 9/9 | 0.222 | 0.000 | — | — | 0.667 |
| small_camouflaged | 9/9 | 0.333 | 0.000 | — | — | 0.889 |
| standard_day | 9/9 | 0.222 | 0.000 | — | — | 0.778 |
| stress | 36/36 | 0.222 | 0.000 | — | — | 0.917 |
| blur | 9/9 | 0.222 | 0.000 | — | — | 0.667 |
| blur clean sources | 9/9 | 0.222 | 0.000 | — | — | 0.778 |
| downscale | 9/9 | 0.222 | 0.000 | — | — | 0.778 |
| downscale clean sources | 9/9 | 0.222 | 0.000 | — | — | 0.778 |
| low_light | 9/9 | 0.222 | 0.000 | — | — | 1.000 |
| low_light clean sources | 9/9 | 0.222 | 0.000 | — | — | 0.778 |
| occlusion | 9/9 | 0.222 | 0.000 | — | — | 1.222 |
| occlusion clean sources | 9/9 | 0.222 | 0.000 | — | — | 0.778 |

### Most frequent species confusions

- white-nosed coati → squirrel (9)
- white-nosed coati → squirrel monkey (5)
- trumpeter → spix's guan (5)
- pacarana → squirrel (5)
- ninebanded armadillo → squirrel (3)
- puma → ocelot (3)
- woolly opossum → squirrel (2)
- iberian lynx → peccary (2)
- grevy's zebra → african elephant (2)
- jaguarundi → squirrel monkey (1)

### Detector miss rate on observed animal clips

- aerial 0.0%
- night 0.0%
- occlusion_multi 0.0%
- small_camouflaged 0.0%
- standard_day 0.0%
- stress 2.8%

### Failure groups and sampled clip IDs

- Detector miss (stress) (1): sa_fari_000160_blur.mp4
- Overcount (aerial) (1): kabr_12_01_23-DJI_0002_002545.mp4
- Overcount (empty) (10): caltech_6f186859-5567-11e8-b2a7-dca9047ef277.mp4, caltech_6f17279c-5567-11e8-ab40-dca9047ef277.mp4
- Overcount (night) (3): sa_fari_000005.mp4, sa_fari_000467.mp4
- Overcount (occlusion_multi) (3): sa_fari_000790.mp4, sa_fari_000258.mp4
- Overcount (small_camouflaged) (5): sa_fari_000369.mp4, sa_fari_000046.mp4
- Overcount (standard_day) (3): sa_fari_000805.mp4, sa_fari_000480.mp4
- Overcount (stress) (17): sa_fari_000252_downscale.mp4, sa_fari_000235_occlusion.mp4
- Parse error (2): sa_fari_000620_blur.mp4, sa_fari_000805_blur.mp4
- Species mismatch (aerial) (3): kabr_18_01_2023_session_7-DJI_0070_000360.mp4, kabr_18_01_2023_session_7-DJI_0070_002160.mp4
- Species mismatch (night) (4): sa_fari_000402.mp4, sa_fari_000536.mp4
- Species mismatch (occlusion_multi) (7): sa_fari_000618.mp4, sa_fari_000790.mp4
- Species mismatch (small_camouflaged) (6): sa_fari_000611.mp4, sa_fari_000369.mp4
- Species mismatch (standard_day) (7): sa_fari_000235.mp4, sa_fari_000285.mp4
- Species mismatch (stress) (26): sa_fari_000542_low_light.mp4, sa_fari_000252_blur.mp4
- Species predicted on a confirmed empty event (15): caltech_701ae4cf-5567-11e8-ba31-dca9047ef277.mp4, caltech_701b2d59-5567-11e8-8958-dca9047ef277.mp4
- Undercount (aerial) (5): kabr_12_01_23-DJI_0001_005040.mp4, kabr_18_01_2023_session_7-DJI_0070_000360.mp4
- Undercount (night) (1): sa_fari_000640.mp4
- Undercount (occlusion_multi) (1): sa_fari_000468.mp4
- Undercount (small_camouflaged) (1): sa_fari_000611.mp4
- Undercount (standard_day) (2): sa_fari_000160.mp4, sa_fari_000620.mp4
- Undercount (stress) (6): sa_fari_000160_low_light.mp4, sa_fari_000160_blur.mp4

## p1

| Subset | Coverage | Species accuracy | Empty rate | Empty F1 | Empty false positives | Count MAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Overall | 94/94 | 0.177 | 0.777 | 0.318 | 0.067 | 0.904 |
| aerial | 7/7 | 0.143 | 0.714 | — | — | 1.571 |
| empty | 15/15 | — | 0.933 | 0.966 | 0.067 | 1.067 |
| night | 9/9 | 0.222 | 0.556 | — | — | 0.444 |
| occlusion_multi | 9/9 | 0.111 | 0.778 | — | — | 0.667 |
| small_camouflaged | 9/9 | 0.000 | 0.889 | — | — | 0.889 |
| standard_day | 9/9 | 0.222 | 0.778 | — | — | 0.778 |
| stress | 36/36 | 0.222 | 0.750 | — | — | 0.917 |
| blur | 9/9 | 0.222 | 0.778 | — | — | 0.667 |
| blur clean sources | 9/9 | 0.222 | 0.778 | — | — | 0.778 |
| downscale | 9/9 | 0.222 | 0.667 | — | — | 0.778 |
| downscale clean sources | 9/9 | 0.222 | 0.778 | — | — | 0.778 |
| low_light | 9/9 | 0.222 | 0.778 | — | — | 1.000 |
| low_light clean sources | 9/9 | 0.222 | 0.778 | — | — | 0.778 |
| occlusion | 9/9 | 0.222 | 0.778 | — | — | 1.222 |
| occlusion clean sources | 9/9 | 0.222 | 0.778 | — | — | 0.778 |

### Most frequent species confusions

- trumpeter → spix's guan (2)
- red-billed currasow → spix's guan (1)
- white-nosed coati → squirrel monkey (1)
- white-nosed coati → squirrel (1)
- grevy's zebra → african elephant (1)

### Detector miss rate on observed animal clips

- aerial 0.0%
- night 0.0%
- occlusion_multi 0.0%
- small_camouflaged 0.0%
- standard_day 0.0%
- stress 2.8%

### Failure groups and sampled clip IDs

- Animal clip rejected as empty (59): sa_fari_000005.mp4, sa_fari_000252_occlusion.mp4
- Detector miss (stress) (1): sa_fari_000160_blur.mp4
- Overcount (aerial) (1): kabr_12_01_23-DJI_0002_002545.mp4
- Overcount (empty) (10): caltech_6f1b9085-5567-11e8-bad6-dca9047ef277.mp4, caltech_6f186859-5567-11e8-b2a7-dca9047ef277.mp4
- Overcount (night) (3): sa_fari_000005.mp4, sa_fari_000171.mp4
- Overcount (occlusion_multi) (3): sa_fari_000790.mp4, sa_fari_000258.mp4
- Overcount (small_camouflaged) (5): sa_fari_000296.mp4, sa_fari_000046.mp4
- Overcount (standard_day) (3): sa_fari_000805.mp4, sa_fari_000480.mp4
- Overcount (stress) (17): sa_fari_000620_blur.mp4, sa_fari_000447_low_light.mp4
- Species mismatch (aerial) (1): kabr_18_01_2023_session_7-DJI_0070_000360.mp4
- Species mismatch (night) (2): sa_fari_000402.mp4, sa_fari_000536.mp4
- Species mismatch (occlusion_multi) (1): sa_fari_000258.mp4
- Species mismatch (small_camouflaged) (1): sa_fari_000079.mp4
- Species mismatch (stress) (1): sa_fari_000252_downscale.mp4
- Species predicted on a confirmed empty event (1): caltech_6efed34a-5567-11e8-8d30-dca9047ef277.mp4
- Undercount (aerial) (5): kabr_18_01_2023_session_7-DJI_0070_003060.mp4, kabr_18_01_2023_session_7-DJI_0070_002160.mp4
- Undercount (night) (1): sa_fari_000640.mp4
- Undercount (occlusion_multi) (1): sa_fari_000468.mp4
- Undercount (small_camouflaged) (1): sa_fari_000611.mp4
- Undercount (standard_day) (2): sa_fari_000620.mp4, sa_fari_000160.mp4
- Undercount (stress) (6): sa_fari_000160_downscale.mp4, sa_fari_000160_low_light.mp4

## p2

| Subset | Coverage | Species accuracy | Empty rate | Empty F1 | Empty false positives | Count MAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Overall | 94/94 | 0.215 | 0.638 | 0.373 | 0.067 | 0.904 |
| aerial | 7/7 | 0.143 | 0.714 | — | — | 1.571 |
| empty | 15/15 | — | 0.933 | 0.966 | 0.067 | 1.067 |
| night | 9/9 | 0.222 | 0.556 | — | — | 0.444 |
| occlusion_multi | 9/9 | 0.333 | 0.444 | — | — | 0.667 |
| small_camouflaged | 9/9 | 0.111 | 0.778 | — | — | 0.889 |
| standard_day | 9/9 | 0.222 | 0.556 | — | — | 0.778 |
| stress | 36/36 | 0.222 | 0.556 | — | — | 0.917 |
| blur | 9/9 | 0.222 | 0.556 | — | — | 0.667 |
| blur clean sources | 9/9 | 0.222 | 0.556 | — | — | 0.778 |
| downscale | 9/9 | 0.222 | 0.556 | — | — | 0.778 |
| downscale clean sources | 9/9 | 0.222 | 0.556 | — | — | 0.778 |
| low_light | 9/9 | 0.222 | 0.556 | — | — | 1.000 |
| low_light clean sources | 9/9 | 0.222 | 0.556 | — | — | 0.778 |
| occlusion | 9/9 | 0.222 | 0.556 | — | — | 1.222 |
| occlusion clean sources | 9/9 | 0.222 | 0.556 | — | — | 0.778 |

### Most frequent species confusions

- trumpeter → spix's guan (7)
- white-nosed coati → squirrel (3)
- white-nosed coati → paca (3)
- red-billed currasow → spix's guan (1)
- blue duiker → paca (1)
- grevy's zebra → african elephant (1)

### Detector miss rate on observed animal clips

- aerial 0.0%
- night 0.0%
- occlusion_multi 0.0%
- small_camouflaged 0.0%
- standard_day 0.0%
- stress 2.8%

### Failure groups and sampled clip IDs

- Animal clip rejected as empty (46): sa_fari_000805_low_light.mp4, sa_fari_000805_downscale.mp4
- Detector miss (stress) (1): sa_fari_000160_blur.mp4
- Overcount (aerial) (1): kabr_12_01_23-DJI_0002_002545.mp4
- Overcount (empty) (10): caltech_701989fa-5567-11e8-8c63-dca9047ef277.mp4, caltech_6f17279c-5567-11e8-ab40-dca9047ef277.mp4
- Overcount (night) (3): sa_fari_000005.mp4, sa_fari_000171.mp4
- Overcount (occlusion_multi) (3): sa_fari_000618.mp4, sa_fari_000790.mp4
- Overcount (small_camouflaged) (5): sa_fari_000369.mp4, sa_fari_000079.mp4
- Overcount (standard_day) (3): sa_fari_000805.mp4, sa_fari_000480.mp4
- Overcount (stress) (17): sa_fari_000252_downscale.mp4, sa_fari_000480_downscale.mp4
- Species mismatch (aerial) (1): kabr_18_01_2023_session_7-DJI_0070_000360.mp4
- Species mismatch (night) (2): sa_fari_000536.mp4, sa_fari_000402.mp4
- Species mismatch (occlusion_multi) (2): sa_fari_000258.mp4, sa_fari_000024.mp4
- Species mismatch (small_camouflaged) (1): sa_fari_000079.mp4
- Species mismatch (standard_day) (2): sa_fari_000620.mp4, sa_fari_000252.mp4
- Species mismatch (stress) (8): sa_fari_000620_occlusion.mp4, sa_fari_000252_occlusion.mp4
- Species predicted on a confirmed empty event (1): caltech_6efed34a-5567-11e8-8d30-dca9047ef277.mp4
- Undercount (aerial) (5): kabr_18_01_2023_session_7-DJI_0070_000360.mp4, kabr_18_01_2023_session_7-DJI_0070_002160.mp4
- Undercount (night) (1): sa_fari_000640.mp4
- Undercount (occlusion_multi) (1): sa_fari_000468.mp4
- Undercount (small_camouflaged) (1): sa_fari_000611.mp4
- Undercount (standard_day) (2): sa_fari_000620.mp4, sa_fari_000160.mp4
- Undercount (stress) (6): sa_fari_000160_low_light.mp4, sa_fari_000160_downscale.mp4

# Dataset card

| Category | Dev | Test | Total |
| --- | ---: | ---: | ---: |
| aerial | 7 | 15 | 22 |
| empty | 15 | 35 | 50 |
| night | 9 | 21 | 30 |
| occlusion_multi | 9 | 21 | 30 |
| small_camouflaged | 9 | 21 | 30 |
| standard_day | 9 | 21 | 30 |
| stress | 36 | 84 | 120 |
| **Total** | **94** | **218** | **312** |

## Sources, composition, and splits

SA-FARI clips and existing labels were supplied locally (`240` clips total: `120` base clips across `standard_day`, `night`, `small_camouflaged`, and `occlusion_multi`, plus `120` derived `stress` clips). Controlled stress clips inherit the species label, animal count, and split assignment of their `30` clean `standard_day` parents across four equal seeded degradations (`low_light`, `blur`, `downscale`, `occlusion`). Aerial clips (`22` total, `16` Grevy's zebra and `6` reticulated giraffe, animal counts `2` to `21`) come from the KABR-derived Drone Maneuver Test-Clip Library and group by `fair2_video_eventID` / `video_id` (`3` dev source events, `4` test source events). Empty negatives (`50` total) come from Caltech Camera Traps multi-frame bursts (`46` three-frame, `3` two-frame, `1` five-frame; `0` single-image repeats), capped at three events per camera (`11` dev cameras, `20` test cameras).

## Class distribution, taxonomy noise, and curation findings

The manifest spans `51` unique non-empty species labels (`configs/species_names.json`, `87` normalized aliases). Stratifying solely by `category` creates a steep species shift between splits: only `17` labels appear in both `dev` and `test`, `30` appear only in `test`, and `4` appear only in `dev`. Half of the clean taxonomy (`26/51` labels) consists of single-clip classes, while the top classes are `white-nosed coati` (`21` total clips), `baird's tapir` (`17`), and `grevy's zebra` (`16`). Several raw manifest strings contain upstream formatting artifacts retained verbatim to avoid silent ground-truth edits: `'saddleback tamarin '` (trailing space), `'great tinamou, squirrel'` (composite multi-species label), `'red-billed currasow'` (orthographic variant), and `'ninebanded armadillo'` (unhyphenated), alongside `19` broad taxonomic labels flagged in `docs/species_label_review.md`.

Visual inspection of `docs/report_assets/failure_analysis/015.png` revealed one curation defect in the supplied SA-FARI metadata: `sa_fari_000542.mp4` is labeled `standard_day`, yet its frames show monochrome infrared Bushnell footage (`2015-08-19 05:00:26`). Applying synthetic `low_light` gamma darkening to an already-infrared clip degrades signal quality in a different regime than daytime color footage.

## Ethical, legal, and privacy considerations

Review image content for incidental human presence before redistribution, and redact sensitive coordinates for threatened species such as Iberian lynx, jaguar, and Baird's tapir. Source licenses apply per clip origin:
- SA-FARI uses CC BY-NC 4.0 ([dataset card](https://huggingface.co/datasets/facebook/SA-FARI)).
- Caltech Camera Traps uses CDLA-Permissive ([dataset page](https://lila.science/datasets/caltech-camera-traps)).
- KABR-derived Drone Maneuver Test-Clip Library uses CC BY 4.0 ([dataset card](https://huggingface.co/datasets/imageomics/drone-maneuver-clips)).

Empty events encoded from a single image: 0.

# Visual Comparison Selection Rules

Seed: `42`.
- **Improvements**: top clips ranked by `(improved_correct - baseline_correct)*10 + (baseline_count_err - improved_count_err)`.
- **Regressions**: worst clips with negative gain score (where improved performed worse than baseline).
- **Random**: uniform seeded sample without replacement over all paired clips.

## Improvements (6)
- `pub_caltech_6f12786e-5567-11e8-9c43-dca9047ef277_occlusion.mp4` (stress): GT=`badger` (n=1) | Baseline=`fox` (n=4) | Improved=`badger` (n=1) | gain=13
- `pub_caltech_6f12786e-5567-11e8-9c43-dca9047ef277.mp4` (public_trap): GT=`badger` (n=1) | Baseline=`fox` (n=3) | Improved=`badger` (n=1) | gain=12
- `pub_caltech_6f1a1e0a-5567-11e8-996a-dca9047ef277.mp4` (empty): GT=`none` (n=0) | Baseline=`rodent` (n=2) | Improved=`none` (n=0) | gain=12
- `pub_caltech_6f1ccfc5-5567-11e8-b679-dca9047ef277.mp4` (empty): GT=`none` (n=0) | Baseline=`cat` (n=2) | Improved=`none` (n=0) | gain=12
- `pub_caltech_701dafd1-5567-11e8-a24c-dca9047ef277.mp4` (public_trap): GT=`coyote` (n=1) | Baseline=`deer` (n=5) | Improved=`coyote` (n=3) | gain=12
- `pub_caltech_6f064c7d-5567-11e8-9557-dca9047ef277.mp4` (empty): GT=`none` (n=0) | Baseline=`raccoon` (n=1) | Improved=`none` (n=0) | gain=11

## Regressions (6)
- `pub_kabr_21_01_2023_session_5-DJI_0208_000900.mp4` (aerial): GT=`grevy's zebra` (n=18) | Baseline=`grevy's zebra` (n=10) | Improved=`squirrel` (n=6) | gain=-14
- `pub_caltech_6f0594d1-5567-11e8-b052-dca9047ef277.mp4` (public_trap): GT=`lizard` (n=1) | Baseline=`lizard` (n=1) | Improved=`squirrel` (n=1) | gain=-10
- `pub_caltech_70112ed4-5567-11e8-8365-dca9047ef277.mp4` (public_trap): GT=`skunk` (n=1) | Baseline=`skunk` (n=1) | Improved=`badger` (n=1) | gain=-10
- `pub_caltech_7011dd05-5567-11e8-85d3-dca9047ef277_blur.mp4` (stress): GT=`deer` (n=1) | Baseline=`deer` (n=1) | Improved=`dog` (n=1) | gain=-10
- `pub_caltech_7016843a-5567-11e8-b47c-dca9047ef277.mp4` (public_trap): GT=`fox` (n=1) | Baseline=`fox` (n=2) | Improved=`badger` (n=2) | gain=-10
- `pub_caltech_7016843a-5567-11e8-b47c-dca9047ef277_occlusion.mp4` (stress): GT=`fox` (n=1) | Baseline=`fox` (n=2) | Improved=`cat` (n=2) | gain=-10

## Random (6)
- `pub_caltech_6f0f3e9c-5567-11e8-b71e-dca9047ef277.mp4` (empty): GT=`none` (n=0) | Baseline=`rodent` (n=0) | Improved=`none` (n=0) | gain=10
- `pub_caltech_6f01b30a-5567-11e8-ae23-dca9047ef277_blur.mp4` (stress): GT=`rabbit` (n=1) | Baseline=`rodent` (n=0) | Improved=`cow` (n=1) | gain=1
- `pub_caltech_6f1e30dc-5567-11e8-876a-dca9047ef277_low_light.mp4` (stress): GT=`raccoon` (n=1) | Baseline=`fox` (n=3) | Improved=`raccoon` (n=2) | gain=11
- `pub_caltech_6f1c3680-5567-11e8-a5c4-dca9047ef277.mp4` (empty): GT=`none` (n=0) | Baseline=`rodent` (n=2) | Improved=`squirrel` (n=2) | gain=0
- `pub_caltech_6f195bca-5567-11e8-bb75-dca9047ef277.mp4` (empty): GT=`none` (n=0) | Baseline=`rodent` (n=1) | Improved=`none` (n=0) | gain=11
- `pub_caltech_6f12786e-5567-11e8-9c43-dca9047ef277_low_light.mp4` (stress): GT=`badger` (n=1) | Baseline=`bat` (n=0) | Improved=`none` (n=0) | gain=0

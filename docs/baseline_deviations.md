# Baseline deviations

The Real-Wild-VLM recognition baseline uses the paper’s ten segment-center frames, 768-pixel longer side, closed label list, and label/confidence schema. We use local MLX 4-bit weights, greedy decoding, and a 48-token output limit. The paper describes unified decoding but does not provide all decoding values. The local closed label list comes from the stress-test manifest.

The paper elides some wording in p1 and p2. In p1, we reconstruct the omitted text as an introduction to one camera-trap video and an instruction to choose exactly one valid label when an animal is clearly present. In p2, we use that rejection rule plus an instruction to check consistency across frames and prioritize silhouette and proportions under infrared. The p2 runner reports when it uses this generic reconstruction without dev-derived pair cues. Pair cues must come from development set baseline errors and be frozen before test runs.

MegaDetector and ByteTrack produce the independent counting baseline. The detector cache scores at the lowest configured development threshold so the same evidence can also support threshold tuning. Counting still filters that evidence at 0.25. Cached detections include original detector latency in comparisons.

BioCLIP confidence is reported using its closed-set softmax and a threshold selected on development data for high-confidence accuracy and coverage. Qwen uses its own High/Low tag. Their high-confidence metrics therefore describe each system’s operating point and should be interpreted together with coverage.

The local p2 cues use frequent mistakes in the plain Qwen baseline on all 94 development clips. We combined the coati–squirrel and coati–squirrel monkey errors into one cue. The remaining prompts target trumpeter–guan, pacarana–squirrel, armadillo–squirrel, and puma–ocelot. The cues focus on visible anatomy. The coati snout and tail cues are documented by the [Smithsonian's National Zoo](https://www.nationalzoo.si.edu/animals/white-nosed-coati). No held-out predictions informed cue selection.

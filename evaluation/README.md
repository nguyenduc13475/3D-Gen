# Evaluation and reproducibility

## Internal ReplicaCAD benchmark

Install the main application dependencies and provide the baked ReplicaCAD dataset and a Bullet-enabled Habitat environment named `replica-test`. Run commands from the repository root. The internal benchmark does not require external baselines or a running web server. Stop other GPU jobs.

```bash
bash evaluation/benchmark.sh all
```

This prepares the frozen 40-layout RGB-D manifest, checks inputs, runs and evaluates the first scene (four methods) as a fail-fast smoke test, then resumes through the entire selection. The first scene is counted once. A successful full run generates assets 40 times, runs both MASt3R passes 40 times, and runs assembly 80 times. Completed checkpoints are immutable. Rerun the same command to resume. Failed phase attempts are preserved; the first failure on scene 1 or three consecutive failures stops inference to limit wasted GPU time. Incomplete results are reported, never replaced. Logs are stored under each run stage. Monitor disk space because checkpoint copies may occupy significant space if the filesystem does not support reflinks.

Separate commands:

```bash
bash evaluation/benchmark.sh prepare
bash evaluation/benchmark.sh audit
bash evaluation/benchmark.sh infer all --limit 1
bash evaluation/benchmark.sh infer all
bash evaluation/benchmark.sh eval
bash evaluation/benchmark.sh compare
bash evaluation/benchmark.sh status
```

`REPLICA_PYTHON=/absolute/path/to/replica-test/bin/python` overrides `conda run -n replica-test`. `BENCHMARK_PYTHON` overrides `/venv/scene-web/bin/python`. For custom paths use the separate commands (`prepare --output INPUTS`, `infer/eval/compare --inputs INPUTS --output RESULTS`). `smoke` prepares all 40 inputs but only infers/evaluates the first one.

### Segmentation configuration

The current frontend defaults to native plus supplementary open-set RAM++ tagging. To run native-only tagging, prefix the inference command with `SCENE_RAM_OPENSET=0`. This disables the supplementary vocabulary but does not restore other historical implementation differences. The supplementary vocabulary has not been evaluated on the submitted benchmark. Keep separate result directories for different vocabulary configurations; completed cached stages are not regenerated automatically.

### Frozen protocol

One seeded 960×720, 85° HFOV view per distinct baked layout. Round-robin macro layout groups with seed 42, excluding development layout `Baked_sc1_staging_00`. Camera is 1.5 m above a sampled navigable point, random yaw; first of 64 deterministic candidates satisfying >=95% positive finite depth, p10>=0.2 m, median>=0.8 m, p90-p10>=0.8 m. This is a deliberately predeclared camera-quality filter, not filtering based on reconstruction. All 40 layout IDs and per-view camera metadata/hashes are saved. No dynamics steps. All are variations of the same apartment, not 40 independent buildings. Existing selection/input mismatch fails rather than silently regenerating. RGB alone enters inference; GT depth and camera are evaluation-only. No ICP or GT scale alignment.

The baked release merges most static furniture into stage geometry and lacks separate amodal furniture labels. This benchmark uses native simulator depth as GT and shared predicted masks for object-level observations. It does NOT claim GT instance mask IoU, full amodal mesh CD, B-IoU, or dynamic stability. The interactive ReplicaCAD release with independently placed assets would require a separate mesh/instance adapter. `audit` checks RGB/depth hashes, resolution, depth plausibility, and camera metadata, not independent mesh self-rendering. Depth sensor axial z and pinhole K follow Habitat conventions.

### Outputs

`data/benchmark/replicacad/inputs/manifest.json`, `results/runs/<stage>/<layout>/`, `results/metrics/per_scene.json`, `results/metrics/per_scene.csv`, `results/comparison/comparison.{md,csv,json}`. JSON includes paired scene-level Ours wins/ties/losses and mean signed differences for directional metrics. Full and common-set tables are separate. Results use the intersection of complete quadruplets, then paired non-null values for each metric, with N explicitly reported.

`SAM 3D + MASt3R` uses retained first-pass pose, although runtime includes both passes. `Ours w/o Reference Alignment` uses identity local reference, same remaining optimizer. Full outputs include rejected-object counts and retention; mask/depth missing penalties are explicit. Geometry contact only evaluates existing solids. Common set intersects retained solid IDs across all four methods, uses the same structures, then additionally intersects valid sign coverage for paired conditional CR/MPD. No guaranteed positive result.

See [Metric protocol](#metric-protocol) for definitions. Use the ReplicaCAD manifest for this benchmark.

Run the first-scene smoke test on the target GPU host before committing resources to a full benchmark.

## Metric protocol

Protocol `replicacad-baked-depth-v1`. Four methods, identical predicted frontend, no GT in inference. The full scene is rendered by independent Open3D CPU first-hit rays, with predicted intrinsics resized to the input image pixel-centre convention. All predicted solids and structural meshes occlude. GT depth is Habitat axial metric depth; no mesh matching or GT alignment. Opaque triangle geometry is used for raycasting, so alpha-masked/transparent surfaces may differ from RGB rendering.

### Full outputs

- GT capped AbsRel: mean over all valid GT depth pixels of min(|predicted depth - GT|/GT, 1); no predicted hit receives 1. GT depth coverage is valid GT pixels with a predicted first hit divided by all valid GT pixels. GT depth inlier @5cm uses the same denominator with absolute axial error <=5 cm. GT front spill is the fraction of valid GT pixels with predicted first hit more than 5% nearer than GT; missing hits are not spill, so interpret with coverage.
- Visible-surface CD: unproject native GT depth with GT K and predicted first-hit depth with predicted K to GL camera coordinates, sample at most 50,000 valid pixels per side (seeded uniformly without replacement), sum squared nearest-neighbour means. Visible-surface F-score, precision and recall use 5 cm Euclidean threshold. These are observed-surface point-cloud measures, not amodal mesh metrics. Empty prediction: CD undefined, F-score/precision/recall zero.
- Observed mask IoU/recall: shared predicted segmentation targets, original solid IDs, independently rendered labels, average over original masks. A missing object scores zero when target nonempty. Not GT mask IoU. Object GT capped AbsRel: same capped depth error as above, evaluated only within each shared predicted mask; pixels where its own reconstructed object is not the first hit receive 1. Average per object with valid GT pixels. Object depth coverage: matching first-hit object pixels divided by the sum of valid GT pixels in target masks. Object front spill: first-hit solid pixels outside its target mask and more than 5% nearer than GT, divided by number of valid GT image pixels (fixed denominator). Structures occlude but are not solid instance IDs. Shared target masks are not fed back into inference by evaluator.
- Retention: accepted solid count divided by original SAM 3D solid count. Runtime: cumulative inference subprocess wall time; excludes checkpoint copying and evaluation. MASt3R time includes both passes.

### Contact measures (full and common)

4,096 area-weighted surface samples per mesh; independent Open3D point-to-triangle signed queries in both directions, not optimizer SDF. After merging identical vertices, only watertight consistently wound targets are signed; self-intersections may still invalidate sign. AABB-separated pairs have known zero penetration. Per solid, maximum detected penetration across neighbours, CR threshold >5 mm, MPD mean of maximum penetration including zero. Conditional CR/MPD only on solids with fully known sampled sign coverage. CR lower counts confirmed penetrations, upper includes all incomplete sign cases. MPD lower averages observed depths. Bounds address sampled sign information, not exact physical intersection. Report coverage. `with structures` uses the same reconstructed structures in all methods. Gap metric omitted to reduce CPU work, since it cannot distinguish floating from unrelated proximity. No stability rate.

Full-set collision can improve by exclusion. Common retained set re-renders and re-evaluates exactly the solid IDs retained in all four methods, plus identical structures. Its target masks and GT-depth pixels are fixed across methods; full-scene GT depth/CD is not compared on truncated cohorts. Additional paired-valid CR and MPD intersect the known-sign object sets across all methods within each scene, so the same objects contribute. Zero common objects or zero paired sign-valid objects produce undefined contact scores. Report common fraction and sign coverage.

### Aggregation

Mean and sample SD across common complete scenes per metric; undefined values excluded only in paired fashion and N reported. Failed/incomplete scenes are disclosed; no replacement. Wins/ties/losses use per-scene paired values and tolerances 1e-7 relative, 1e-9 absolute. No claims of statistically independent buildings or guaranteed improvement. No GT B-IoU or GT instance IoU because the baked dataset has no separate GT furniture meshes for most objects.

## External baselines and qualitative evaluation

The internal `with-structures` mode compares four methods with identical structural geometry. The `solids-only` mode can additionally include MIDI. REST3D independently segments its input and is used for qualitative comparison, not shared-ID quantitative evaluation. Its qualitative alignment uses one global SIM(3) with its own masks and shared predicted MoGe points; no ground truth or individual object pose adjustment is used.

### MIDI

Use a clean checkout and a pinned MIDI revision with matching checkpoint snapshot (`benchmark-weights.json`). Replace the revision placeholder before running.

```bash
OUT=data/benchmark/replicacad/results-reproduction
MIDI_OUT=data/benchmark/replicacad/results-midi-reproduction
bash evaluation/benchmark.sh infer all --output "$OUT"
bash evaluation/benchmark.sh eval --mode with-structures --output "$OUT"
MIDI_PROFILE=original MIDI_REVISION=REPLACE_WITH_ACTUAL_COMMIT bash evaluation/install-baseline.sh midi
bash evaluation/benchmark.sh external midi --midi-profile original --inputs data/benchmark/replicacad/inputs --internal "$OUT" --output "$MIDI_OUT"
bash evaluation/benchmark.sh eval --mode solids-only --output "$OUT" --midi-root "$MIDI_OUT"
```

The internal results root must be populated first using `infer all`. Without a recorded weight snapshot, the downloader resolves and records a model revision; this does not establish exact reproduction of prior experiments. MIDI may have low signed-distance coverage; conditional zero penetration is not proof of zero collision.

### Qualitative evaluation

Supply the normalized RGB inputs and manifest locally in `evaluation/qualitative-inputs/`. Verify image rights before redistribution. Run each GPU command sequentially.

```bash
Q=/workspace/qualitative-reproduction
bash evaluation/benchmark.sh qualitative-prepare --source evaluation/qualitative-inputs --output "$Q/inputs"
bash evaluation/benchmark.sh infer all --inputs "$Q/inputs" --output "$Q/internal"
bash evaluation/benchmark.sh external midi --midi-profile original --room bookshelf --inputs "$Q/inputs" --internal "$Q/internal" --output "$Q/midi"
```

For Office, Dining and Complex, the recorded experiment used MIDI's memory-efficient attention/decoding/extraction profile. Use a separate clean checkout configured for that profile using the pinned revision and baseline scripts; do not mix incompatible source profiles in one checkout. Apply the memory/extraction changes to the clean pinned checkout using the baseline patch utility. Use the same qualitative input and output directories for those rooms.

```bash
python evaluation/patch_baselines.py midi --repo baseline/MIDI-3D
bash evaluation/benchmark.sh external midi --room office --room dining --room complex --inputs "$Q/inputs" --internal "$Q/internal" --output "$Q/midi"
```

For REST3D, prepare the compatible environment and Isaac Gym archive as required by the installer. Explicitly select the intended Gemini model through `REST3D_GEMINI_MODEL`. REST3D requires a paid API opt-in; the request cap is not a monetary cap.

```bash
bash setup/install-rest3d.sh
read -rsp 'Gemini API key: ' GEMINI_API_KEY; echo; export GEMINI_API_KEY
bash evaluation/benchmark.sh external rest3d --allow-api --inputs "$Q/inputs" --internal "$Q/internal" --output "$Q/rest3d"
unset GEMINI_API_KEY
bash evaluation/benchmark.sh qualitative-final --root "$Q"
```

The qualitative runner produces comparison panels, individual renderings, aligned predictions and diagnostics under `final/`. REST3D selects nonempty `global_scene_w_walls/obj_files` when available, otherwise `global_scene/obj_files`. Missing meshes are counted as missing. Preserve failures; do not mark incomplete runs as successful.

## Reproducibility limitations

The December 2026 experiments used an A100-SXM4 40 GB GPU. Exact historical reproduction requires the original input manifests, code revisions, environment freezes, checkpoint revisions, and external API model ID. Some external environment records are not present in this repository. Recorded configurations include driver 620.70.10; MIDI Python 3.10, torch 2.5.1 cu121, diffusers 0.32.2, transformers 4.49.0, peft 0.14.0; REST3D Python 3.11 reconstruction and Python 3.8 Isaac Gym Preview 4 (torch 2.2.2 cu121), REST3D revision `9d683303d9163b50a09145929de2274023cf3449`. The exact Gemini model ID must be recovered from the actual runtime record. REST3D used different floor/verdict configurations across the four qualitative inputs; the comparisons are illustrative, not a controlled quantitative benchmark. MIDI used the original profile for the 40-scene quantitative experiment and Bookshelf, and the memory-efficient profile for Office, Dining and Complex. Numerical equality across profiles is not guaranteed.

The current source and defaults should not be assumed to reproduce every number in the submitted report. Use distinct output roots for changed code or options; never bypass checkpoint source/hash validation. The REST3D installation route and external environment reconstruction still require validation on the target host. The dataset contains variations of a single apartment, not independent buildings.

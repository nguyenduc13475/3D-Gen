# 3DGEN — Single-Image 3D Scene Reconstruction

A research prototype for reconstructing multi-object 3D scenes from a single RGB image using pretrained vision models and test-time geometric optimization.

The system reconstructs separately editable object assets, structural surfaces, object transformations and camera intrinsics. Textured canonical meshes are retained; the downloadable scene GLBs use lightweight vertex-colored proxies. Its sequential assembly algorithm aims to reduce interpenetration and unwanted contact gaps while preserving the observed scene layout. Reconstruction runs locally on the GPU without a remote inference API.

## Getting started

### Requirements

- Linux with an NVIDIA CUDA-capable GPU and compatible driver.
- An x86 CPU exposing AVX, AVX2 and FMA instructions (checked by the bootstrap script).
- Conda, administrative permissions for installing system packages, and sufficient disk space for model environments and checkpoints.
- Internet access during installation and a Hugging Face account with access to the required gated models.

The setup scripts create separate model and application environments under `/venv`. They restore pinned source revisions and package dependencies where specified in `setup/`.

### Installation

From the repository root, create a `.env` file containing your Hugging Face token:

```dotenv
HF_TOKEN=your_hugging_face_token
```

Run the bootstrap script:

```bash
bash setup/bootstrap-auto.sh
```

This installs system dependencies, retrieves model source code, creates environments, downloads checkpoints, precomputes the supplementary RAM++ text embeddings and installs the assembly and web runtimes. Installation output is recorded in `logs/bootstrap.log`.

### Run the application

```bash
bash setup/run-scene-web.sh
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) and sign in with username `scene` and the password printed by the startup script.

Upload an RGB image (up to 32 MiB and 20 megapixels), configure the reconstruction options if necessary, and start the reconstruction. The workspace provides live previews, phase progress, assembly timelapse, diagnostic images, 3D visualization and downloadable results. The browser-based 3D viewer requires access to its Three.js CDN; exported GLB files can also be opened in Blender.

The server binds to localhost by default. `SCENE_WEB_HOST` and `SCENE_WEB_PORT` can override the binding. For remote GPU machines, prefer SSH port forwarding over exposing the HTTP server publicly.

Keep `.env` and `.scene_web/access-token` private. To rerun a phase, use **Chạy lại từ bước** and choose the earliest affected phase. Completed upstream phases can be reused; each rerun creates a separate run without overwriting its inputs. Reused stage timings describe the cached execution, not newly measured runtime.

## Reconstruction pipeline

| Stage | Method | Purpose |
| --- | --- | --- |
| 1. Depth estimation | MoGe-2 | Estimate camera intrinsics, depth and a dense point map. |
| 2. Segmentation | RAM++ (native + open-set), SAM 3 | Identify objects and structural surfaces, refine coverage using local image crops and residual point prompts, and infer pairwise contact evidence. |
| 3. Asset generation | SAM 3D | Reconstruct textured object meshes and initial similarity transformations; construct structural plane meshes. |
| 4. Geometry preparation | Voxel SDFs, mesh sampling, rendering | Normalize geometry, prepare collision queries and render object-level matching inputs. |
| 5. Initial alignment | MASt3R, RANSAC, weighted Umeyama | Run two independent matching passes against the original observation; cache pass-two inliers and similarity. |
| 6. Initialization | Bottom-height ordering | Determine a fixed insertion order from the lowest transformed mesh vertex along the scene's up direction. |
| 7. Sequential assembly | Support-based local reference, GD | Refine and commit one object at a time while keeping previously committed objects and structural planes fixed. |
| 8. Export | GLB, geometric and image metrics | Export the initial and final layouts, evaluate results and package diagnostics. |

### Supplementary RAM++ vocabulary

The segmentation frontend uses native RAM++ tags together with image-conditioned tags from a small supplementary vocabulary. Edit the `EXTRA_CONCEPTS` list in `scene_web/segmentation/ram_vocabulary.py` to add or remove noun phrases. Build the embeddings once after changing this list:

```bash
bash setup/build-ram-embeddings.sh
```

The setup helper installs the pinned OpenAI CLIP implementation if needed and runs the embedding builder. If CLIP is already installed in the RAM++ environment, the Python module can also be run directly:

```bash
/venv/scene-ram/bin/python -m scene_web.segmentation.ram_vocabulary
```

CLIP ViT-B/16 encodes a fixed set of text descriptions for each concept. The normalized description vectors are retained individually so RAM++ can combine them using image-dependent weights. The cache at `checkpoints/ram/openset-embeddings.pt` is tied to the vocabulary and encoder configuration. An absent or stale cache prevents open-set inference until it is rebuilt. CLIP is not loaded during scene reconstruction.

For the full image and each feedback crop, RAM++ first predicts native tags with its pretrained class thresholds, then predicts supplementary tags using the same pretrained model and an open-set threshold of 0.5. The union of these tags is passed to SAM 3 through the existing concept filtering and mask selection pipeline. Supplementary phrases are not unconditional SAM 3 prompts. No model is fine-tuned.

For native-only segmentation, set `SCENE_RAM_OPENSET=0` when starting the application or benchmark. The supplementary vocabulary can increase coverage but may also add false positives, and the second tagging pass increases inference cost.

### Sequential assembly

Both MASt3R passes run before sequential assembly. Pass one refines rotation and translation with the normalized SAM 3D scale fixed throughout RANSAC and weighted refitting. Pass two fades the rendered RGB toward white outside the observed mask using a Gaussian of distance to the mask (sigma = max(1 pixel, 2% of target bbox diagonal)), before cropping in camera pixel coordinates. It uses this view and unchanged original RGB/mask/depth to establish fixed correspondences and a free-scale weighted Umeyama solution. The Gaussian fade modifies only the RGB matching input; rendered XYZ, hit masks and coverage checks use the original geometry. No MASt3R inference is performed during insertion.

For each object in the insertion order:

1. Build Manhattan AABBs from normalized mesh vertices transformed by the retained pass-one pose (SAM 3D fallback if pass one failed). In the fixed bottom-height order, each solid tests all later solids: the child base is the lowest 15% of its transformed mesh height. Its median horizontal point must be inside the parent footprint expanded by 15% per side, or at least 25% of its base vertices must be inside. Its bottom must lie 0.5–1.5 parent heights above the parent bottom. The unexpanded parent XZ AABB footprint area must be strictly larger than the child XZ AABB footprint area. Earlier eligible parents are ranked by decreasing bottom height in Manhattan coordinates, breaking ties by later insertion order. Contact evidence is not used for reference selection. Rejected parents fall back to the next committed eligible parent. Pair diagnostics include later candidates and all failed tests. Structural planes are excluded.
2. For a committed parent $j$, compute $F_i=T_j^{final}(T_j^{(2)})^{-1}$, using its original pass-two pose (or retained first-pass pose if pass two failed). Use identity if no parent was selected or the parent was rejected.
3. Compose the cached pass-two solution with the reference and transform original observation points before projection. Original correspondences remain immutable. Failed second-pass matching uses the mapped retained pose as the pose prior.
4. Optimize six independent parameters (translation and rotation) with one clipped gradient descent (GD) trajectory of 300 updates. Uniform scale is coupled to axial camera depth relative to the composed initial pose, bounded to ±15%.
5. Compare the final visible bounding box against projected valid observation-depth samples (original mask for identity reference). Commit if the existing size gate passes, otherwise exclude the object while retaining its canonical mesh.

The reference is a local correction in camera coordinates, not a new camera or a physical stability guarantee. A single parent may not capture multiple supports, and erroneous placements may propagate. The AABB heuristic does not certify contact or equilibrium.

There is no support graph or global pose optimization. Previously committed objects are not moved again.

### Geometric optimization

The optimizer refines the pose of one moving object against fixed, previously committed objects and structural planes. With the default weights, the reported objective is

$$
L = 20L_{\mathrm{collision}} + L_{\mathrm{correspondence}}.
$$

For a successful second-pass match, the correspondence loss is

$$
p_k = sRx_k+t,
$$

$$
L_{\mathrm{correspondence}} =
\sum_k w_k
\left(
\frac{\|\pi_K(p_k)-u_k\|_2^2}{D^2}
+
0.5\frac{(p_{k,z}-y_{k,z})^2}{r^2}
\right).
$$

Here, the correspondence weights sum to one. The target bounding-box diagonal in pixels is $D$; $r$ is the composed initial reference radius; $x_k$ is a normalized local mesh point; $u_k$ is its matched pixel; and $y_k$ is the mapped target 3D point. Projection converts OpenGL camera coordinates to OpenCV coordinates. The axial-depth residual is equivalent in the two conventions after squaring.

**Pose and scale.** Only translation and rotation are independent optimization variables. The uniform scale follows the depth ratio:

$$
s=s_0\,\mathrm{clip}\left(\frac{t_z}{t_{0,z}},0.85,1.15\right).
$$

Here, clip clamps the ratio to the stated interval, and the subscript 0 denotes the reference-composed initial pose. The implementation protects the initial OpenGL camera Z denominator from zero. Reprojection and axial depth differentiate through scale. Collision and contact evaluate the same current scale with its derivative detached, so they can still change scale indirectly through translation. Collision normalization and contact capture radius retain the initial reference size.

**Collision.** The raw voxel SDF is used without occupancy repair. Each moving/fixed pair contributes a one-way clearance-band penalty averaged over moving interior samples and divided by the reference radius. If no interior samples are available, surface samples are used instead. For a signed distance $d$, the per-sample penalty is

$$
h(d)=\max(0,-d)
+0.5\left[\max(0,0.03r-d)-\max(0,-d)\right].
$$

Small positive distances within the clearance band repel; this is a soft margin. AABB broad-phase filtering includes separated boxes within the margin, while structural planes use analytic finite-plane distances. Maximum penetration uses both surface and interior samples and is a sampled diagnostic, rather than an optimization term. Collision gradients affect both translation and rotation.

**Contact and gravity guidance.** Contact guidance attracts nearby surface samples supported by pairwise contact evidence. Gravity is permitted only if a floor/ground plane exists or a lower solid has overlapping horizontal AABB projections in the retained pass-one layout. At each GD update, gravity adds a downward translation update only if this permission holds, the unweighted forward collision loss is exactly zero (including the positive clearance band), and no bidirectional violation is detected. These are geometric heuristics, not a simulation of physical dynamics.

**Conditional bidirectional escape guidance.** The fallback push operates on solid pairs within the forward collision broad phase whose forward loss is below 0.01 or whose forward descent points inward. If that descent points inward and the moving tight Manhattan AABB is fully contained in the fixed tight AABB (including coincident boundaries), the pair is skipped to avoid forcing an object out of a possible cavity.

For other checked pairs, fixed surface samples are queried against the moving SDF and previously computed moving surface distances against the fixed SDF are reused. Distances below 0.01 times the moving reference radius violate clearance. The maximum deficit pooled over both directions determines the strength for that pair. Only the strongest violating pair supplies a translation-only pseudo-gradient, along the Manhattan axis with the largest projected overlap fraction, toward the nearest fixed AABB face to the moving AABB centre. Its magnitude is the maximum clearance deficit divided by the reference radius, multiplied by the collision weight.

Equal overlap ratios (relative tolerance 1e-6, absolute tolerance 1e-8) prefer Y, X, then Z in the internal Y-up Manhattan frame. Equal face distances prefer the positive direction. Degenerate moving projections receive zero score. This guidance leaves the forward gradient unchanged and also disables gravity when a violation is detected.

**Update rule.** Contact energy contributes an additional gradient; gravity and the fallback push contribute separate translation-only guidance. The final update applies the negative combined weighted gradient with the learning rate, independently clipping the Euclidean norm of the three-component translation and rotation-vector steps. Translation parameters are normalized by the reference radius. No momentum or adaptive coordinate scaling is used.

| Parameter | Default |
| --- | ---: |
| GD updates | 300 |
| Learning rate | 0.005 |
| Translation step cap | 0.01 × reference radius |
| Rotation-vector step cap | 1 degree |
| Collision weight | 20 |
| Correspondence weight | 1 |
| Axial depth weight | 0.5 |
| Collision clearance margin | 0.03 × reference radius |
| Positive-band weight | 0.5 |
| Auto-scale limit | ±15% |
| Contact guidance strength | 0.25 |
| Contact capture radius | 0.25 × object reference radius |
| Gravity guidance strength | 0.25 |
| Interior volume samples | 1,024 |
| Final bounding-box ratio limit | 3.0 |
| Preview interval | 20 updates |
| Random seed | 42 |

Under normal completion, the optimizer uses the terminal iterate rather than ranking intermediate solutions. Failed first-pass matching retains the SAM 3D pose; failed second-pass matching starts GD from the retained first-pass pose (SAM 3D if pass one also failed), with the available local reference and a pose prior replacing the correspondence loss. The same correspondence weight is reused for the sum of squared normalized translation, rotation-vector radians and relative scale deviation. Detected nonfinite loss or gradient retains the composed initial pose with a warning. Unobservable bounding boxes pass with a warning. Rendering provides matching inputs, previews and evaluation data; gradients are not propagated through the renderer or MASt3R.

## Results and diagnostics

Each reconstruction run is stored under `static/<scene-id>/assembly/runs/<job-id>/`.

| Output | Description |
| --- | --- |
| `scene.glb` | Final layout using normalized collision proxies and vertex colors. |
| `layout.glb` | First-pass MASt3R layout, restricted to the same retained assets. |
| `sam3d.glb` | Original SAM 3D poses, restricted to the same retained assets. |
| `proxy-export.json` | World-space node matrices for the three layouts and proxy triangle counts. |
| `preview.png`, `layout.png` | Camera-view renders of the final and initial layouts. |
| `report.json` | Object transformations, exclusions, warnings and evaluation metrics. |
| `segmentation.json`, `instances.png` | Segmentation results and visualization. |
| `ram-tags.json` | Per-crop native and supplementary tags, merged tags and vocabulary identity. |
| `matched.json`, `second-matched.json`, `initialization.json` | Both independent matching results and insertion order. |
| `sequential-debug.json`, `physics-debug.json` | Per-object refinement records and optimization diagnostics. |
| `trace-index.json`, `trace-*.jpg` | Assembly timelapse. |
| `timing.json`, `run.log` | Phase timings and execution log. |
| `assets.zip` | Packaged run artifacts. |
| Debug bundle | Bounded archive of selected diagnostic artifacts, available from the web interface. |

The viewer loads the final proxy GLB once and switches layouts by updating node matrices. All three downloadable scene GLBs use the same proxy geometry (target 15,000 triangles per object); original textured per-object GLBs remain in assets.zip and are used for rendering and evaluation.

Per-object artifacts include canonical GLBs, reference-frame mappings, projected target masks, matching-input renders, second-pass matches, immutable 3D/2D correspondences and mapped optimizer correspondences where matching succeeds.

Evaluation includes visible-mask IoU, recall, front spill, relative depth error and maximum sampled penetration. Dense visible-mask and depth metrics are evaluation-only; matched pixel reprojection and axial depth are used during optimization. The initial/final layout comparison uses the same retained asset set and does not measure the effect of rejected objects.

## Evaluation and reproducibility

The `evaluation/` directory contains the ReplicaCAD benchmark tools, including an identity-reference ablation. See [`evaluation/README.md`](evaluation/README.md) for benchmark commands, metric definitions and external baseline protocols. The submitted CO4029 report records preliminary results on 40 ReplicaCAD scenes. The current source snapshot may differ from the version used to produce those results; The supplementary vocabulary has not been evaluated on the reported benchmark. Use the corresponding code revision, inputs and options to reproduce reported results; native-only tagging is available through `SCENE_RAM_OPENSET=0`. Use a separate results directory for new vocabulary configurations.

## Repository structure

```text
scene_web/
├── assembly/         # Sequential placement, SDF queries, optimization and export
├── reconstruction/   # MoGe-2, SAM 3D, structural geometry and MASt3R
├── segmentation/     # RAM++, SAM 3, residual prompting and contact evidence
├── geometry/         # Mesh processing, transforms, SDF construction and rendering
├── common/           # Shared constants, image utilities and JSON I/O
├── web/              # Job queue, API, storage and debug archives
├── ui/               # HTML, CSS and JavaScript workspace
├── app.py            # FastAPI application
└── worker_auto.py    # Reconstruction phase entry point
setup/                # Installation scripts, dependency locks and model revisions
evaluation/           # ReplicaCAD benchmark and ablation tools
```

The backend runs one GPU job at a time. Model-specific phases execute in separate Python environments. Both matching passes reuse one MASt3R model; a short assembly-environment subprocess renders the intermediate views. MASt3R exits before sequential assembly. Cancellation operates on the worker process group. Model inference is configured for offline operation after checkpoint installation.

## Limitations

- Single-view reconstruction is ambiguous and depends on the quality of segmentation, estimated depth, camera parameters and generated meshes.
- Voxel SDFs and finite point samples approximate collision geometry and can miss small intersections. The raw triangle-query SDF is preserved without occupancy repair; interior samples use its negative nodes. Non-watertight meshes may have unreliable signs. Conditional bidirectional surface queries can miss enclosed or sparsely sampled intersections. A soft clearance margin may introduce small gaps.
- Sequential insertion is order-dependent and cannot correct earlier committed poses globally.
- Contact and gravity guidance are geometric heuristics, not a certificate of force balance or dynamic stability. The current pipeline does not run a physics simulation to validate stability.
- Optimization weights are experimental defaults; generalization, runtime and peak GPU memory require empirical evaluation.

## Acknowledgements

The system builds upon [RAM++](https://github.com/xinyu1205/recognize-anything), [SAM 3](https://github.com/facebookresearch/sam3), [MoGe](https://github.com/microsoft/MoGe), SAM 3D, [OpenAI CLIP](https://github.com/openai/CLIP), [MASt3R](https://github.com/naver/mast3r), PyTorch, nvdiffrast, FastAPI and Three.js.

Developed as a specialized project (CO4029), Faculty of Computer Science and Engineering, Ho Chi Minh City University of Technology, VNU-HCM.

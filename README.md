# Scoliosis Assessment Pipeline (with Person Segmentation)

End-to-end pipeline that takes a short close-up video of a subject's back in
the **Adam's Forward Bend** posture and produces a clinically-oriented
**Scoliosis Severity Index (SSI)** along with detailed Hip / Spine / Hump
asymmetry metrics. The pipeline performs AI-based 3D reconstruction (VGGT),
SAM3 person segmentation, denoising, Poisson meshing, automatic ground / X-axis
alignment, a one-time manual reference alignment, and three independent AIX
(Asymmetry IndeX) analyses.

The whole flow is driven by a single Gradio app: [run_pipeline_gui.py](run_pipeline_gui.py).

---

## Table of Contents

1. [Pipeline Overview](#pipeline-overview)
2. [Repository Layout](#repository-layout)
3. [Prerequisites](#prerequisites)
4. [Conda Environment Setup](#conda-environment-setup)
5. [External Model Assets](#external-model-assets)
6. [One-Time Reference Mesh Setup](#one-time-reference-mesh-setup)
7. [Running the Pipeline (GUI)](#running-the-pipeline-gui)
8. [Output Layout](#output-layout)
9. [Running Stages Individually](#running-stages-individually)
10. [Configuration Knobs](#configuration-knobs)
11. [Troubleshooting](#troubleshooting)

---

## Pipeline Overview

| # | Stage | Script(s) | Conda Env |
|---|-------|-----------|-----------|
| 1 | Video → Frames (NEAR) | [prepro/vid_to_frame_cli.py](prepro/vid_to_frame_cli.py) | `vv_vggt` |
| 2 | AI-based 3D reconstruction (VGGT) | [prepro/vggt/](prepro/vggt/) | `vv_vggt` |
| 2b | Person segmentation (SAM3, prompt="person") | [prepro/person_segmentation_cli.py](prepro/person_segmentation_cli.py) | `vv_sam3` |
| 3 | GLB → PLY conversion | [prepro/glb_to_ply_cli.py](prepro/glb_to_ply_cli.py) | `vv_vggt` |
| 4 | Point-cloud denoising (SOR + ROR, adaptive) | [mesh/denoising_cli.py](mesh/denoising_cli.py) | `vv_denoise` |
| 5 | Mesh reconstruction (Poisson via PyMeshLab) | [mesh/mesh_algo_cli.py](mesh/mesh_algo_cli.py) | `vv_meshlab` |
| 5.5 | NEAR-mesh post-processing (Poisson artifact removal) | inline in [run_pipeline_gui.py](run_pipeline_gui.py) | `vv_meshlab` |
| 6 | Ground plane estimation & alignment | [alignment/gnd_estimate/auto_gnd_estimate.py](alignment/gnd_estimate/auto_gnd_estimate.py) | `vv_gnd_estimate` |
| 7 | X-axis alignment (foot-seeding skeleton PCA) | [alignment/X_axis/foot_seeding/main_focus/skeleton_pca.py](alignment/X_axis/foot_seeding/main_focus/skeleton_pca.py) | `vv_aix` |
| 8 | Manual reference alignment (4 landmarks) | [alignment/manual_alignment/manual_alignment_v2.py](alignment/manual_alignment/manual_alignment_v2.py) | `vv_mesh_alignment` |
| 9 | Hip AIX (bend posture Δx) | [aix/Hip_aix/hip_aix_bend.py](aix/Hip_aix/hip_aix_bend.py) | `vv_aix` |
| 10 | Spine AIX (mid-sagittal plane) | [aix/Spine_aix/spine_aix.py](aix/Spine_aix/spine_aix.py) | `vv_aix` |
| 11 | Hump AIX (rib hump asymmetry) | [aix/Hump_aix/hump_aix.py](aix/Hump_aix/hump_aix.py) | `vv_aix` |
| 12 | Final SSI score aggregation | inline in [run_pipeline_gui.py](run_pipeline_gui.py) | `vv_aix` |

The GUI orchestrates each stage as a `subprocess` running inside the
corresponding Conda environment — no single env contains all dependencies.

---

## Repository Layout

```
scoliosis_pipeline_with_segmentation/
├── run_pipeline_gui.py              # Main Gradio app (entry point)
├── manual_alignment_automated.py    # Automated manual-alignment tab
├── mesh_viewer.py                   # Three.js mesh viewer helper
├── reference_adam_bend.ply          # Reference SMPL-X bend mesh
├── reference_adam_bend_landmarks.json
│
├── all_requirements/                # Conda env files (one per stage)
│   ├── vv_vggt/{environment.yml,requirements.txt}
│   ├── vv_sam3/environment.yml
│   ├── vv_sam2/environment.yml
│   ├── vv_denoise/{environment.yml,requirements.txt}
│   ├── vv_meshlab/{environment.yml,requirements.txt}
│   ├── vv_gnd_estimate/{environment.yml,requirements.txt}
│   ├── vv_aix/{environment.yml,requirements.txt}
│   └── vv_mesh_alignment/{environment.yml,requirements.txt}
│
├── prepro/                          # Stages 1–3
│   ├── vid_to_frame_cli.py
│   ├── glb_to_ply_cli.py
│   ├── person_segmentation_cli.py
│   ├── sam3/                        # vendored facebookresearch/sam3
│   └── vggt/                        # vendored VGGT
│
├── mesh/                            # Stages 4–5
│   ├── denoising_cli.py
│   └── mesh_algo_cli.py
│
├── alignment/                       # Stages 6–8
│   ├── gnd_estimate/
│   ├── X_axis/foot_seeding/main_focus/
│   ├── manual_alignment/
│   └── SMPLX_{NEUTRAL,MALE,FEMALE}.npz
│
├── aix/                             # Stages 9–11
│   ├── Hip_aix/hip_aix_bend.py
│   ├── Spine_aix/spine_aix.py
│   └── Hump_aix/hump_aix.py
│
├── models/smplx/                    # SMPL-X model files (user-provided)
├── tools/
│   ├── generate_reference_mesh.py   # Build reference Adam-bend mesh
│   └── select_reference_points.py   # Pick 4 landmarks on the reference
│
├── test_data/raw_video/             # Sample inputs
│   ├── p_env_close.mp4
│   └── p_env_far.mp4
│
└── working_directory/               # Per-run outputs (auto-created)
    └── run_YYYYMMDD_HHMMSS/
```

---

## Prerequisites

| Component | Version / Notes |
|-----------|-----------------|
| OS | Linux x86_64 (tested on Ubuntu 22.04, kernel 6.8) |
| GPU | NVIDIA GPU with CUDA 12.1+ (VGGT and SAM3 require it) |
| Python | Managed via Conda — different stages use 3.10 / 3.12 |
| Conda | Miniconda or Anaconda. The GUI looks under `~/miniconda3`, `~/anaconda3`, or `/opt/conda` |
| FFmpeg | Pulled in by `vv_vggt` / `vv_denoise` envs |
| Hugging Face account | Needed once for SAM3 checkpoint (`huggingface-cli login`) |
| SMPL-X model files | Required for one-time reference mesh generation |
| Disk | ~30 GB free for all envs + checkpoints |

---

## Conda Environment Setup

The pipeline uses **eight** Conda environments — one per stage. They are
intentionally separate because dependency sets conflict (different PyTorch /
NumPy / Python versions). All env files live in [all_requirements/](all_requirements/).

Create them in one go:

```bash
cd /home/shikhar/Shikhar/scoliosis_pipeline_with_segmentation

for env in vv_vggt vv_sam3 vv_denoise vv_meshlab vv_gnd_estimate vv_aix vv_mesh_alignment; do
    echo "=== Creating $env ==="
    conda env create -f all_requirements/$env/environment.yml
done
```

(`vv_sam2` is optional — only needed if you want to run the older SAM2-based
segmentation backend instead of SAM3.)

> The `environment.yml` files use explicit pinned builds. If `conda env create`
> fails on a hash mismatch on your platform, fall back to:
> ```bash
> conda create -n <env_name> python=<3.10 or 3.12> -y
> conda activate <env_name>
> pip install -r all_requirements/<env_name>/requirements.txt
> ```

### Post-install for `vv_vggt` (VGGT vendored code)

```bash
conda activate vv_vggt
cd prepro/vggt
pip install -r requirements.txt
pip install -r requirements_demo.txt   # gradio, trimesh, etc.
pip install -e .                       # install vggt package
```

### Post-install for `vv_sam3` (SAM3 vendored code)

```bash
conda activate vv_sam3
cd prepro/sam3
pip install -e .

# Authenticate (one-time) so the model can fetch facebook/sam3 weights
huggingface-cli login
```

If you have a local checkpoint, drop it at `prepro/sam3/checkpoints/sam3.pt`
and the loader will pick it up without hitting the network.

### Verify

```bash
conda env list | grep '^vv_'
# Expected: vv_aix, vv_denoise, vv_gnd_estimate, vv_mesh_alignment,
#           vv_meshlab, vv_sam3, vv_vggt  (+ vv_sam2 if installed)
```

---

## External Model Assets

1. **SMPL-X model files** (one-time, for reference mesh generation only):
   - Register at <https://smpl-x.is.tue.mpg.de/> and download the model bundle.
   - Place files such that the path `models/smplx/SMPLX_NEUTRAL.npz` resolves.
   - The repo already ships `alignment/SMPLX_{NEUTRAL,MALE,FEMALE}.npz`; if those
     work for you, no additional download is needed.

2. **VGGT checkpoint** — downloaded automatically from Hugging Face on first
   run (no auth required for VGGT).

3. **SAM3 checkpoint** — downloaded from `facebook/sam3` on Hugging Face.
   Requires `huggingface-cli login`.

---

## One-Time Reference Mesh Setup

The pipeline aligns each new scan to a fixed SMPL-X reference mesh in the
Adam's-bend pose with **4 pre-picked landmarks** (top of head, left shoulder,
right shoulder, pelvis center).

A reference mesh + landmarks file is already committed:
- [reference_adam_bend.ply](reference_adam_bend.ply)
- [reference_adam_bend_landmarks.json](reference_adam_bend_landmarks.json)

To regenerate them (only needed if you change the reference pose / posture):

```bash
conda activate vv_mesh_alignment

# 1. Generate the bent SMPL-X reference mesh
python tools/generate_reference_mesh.py \
    --model_folder ./models \
    --bend_angle 70

# 2. Pick the 4 landmarks interactively in a browser
python tools/select_reference_points.py --mesh reference_adam_bend.ply
```

The selector writes the landmarks JSON next to the mesh and updates the paths
in `Config.REFERENCE_MESH_PATH` / `Config.REFERENCE_LANDMARKS_PATH`.

---

## Running the Pipeline (GUI)

1. Activate any env that has Gradio + plotly + trimesh (e.g. `vv_vggt`):

   ```bash
   conda activate vv_vggt
   ```

2. Launch the app:

   ```bash
   cd /home/shikhar/Shikhar/scoliosis_pipeline_with_segmentation
   python run_pipeline_gui.py
   ```

3. Open <http://localhost:7860> in a browser. The GUI binds to `0.0.0.0:7860`
   so you can also reach it from another machine on the LAN.

4. In the **Pipeline** tab:
   - Upload a `.mp4` / `.mov` / `.avi` / `.mkv` close-up of the subject's back
     in the Adam's-bend pose (a sample exists at
     [test_data/raw_video/p_env_close.mp4](test_data/raw_video/p_env_close.mp4)).
   - Click **Start Pipeline**. Stages 1 → 6 run automatically; logs stream
     into the right-hand pane and the progress bar advances.
   - When the run pauses at the manual-alignment step, switch to the
     **Manual Alignment** tab, follow the 4-point selection flow against the
     reference mesh, and confirm.
   - Back on the Pipeline tab, click **Continue After Alignment**. Stages
     7 → 12 (X-axis, Hip / Spine / Hump AIX, SSI aggregation) run to
     completion.

5. Click **Open Results Folder** to jump to the run directory.

A short demo of the full GUI flow is in [final_pipeline_gui.webm](final_pipeline_gui.webm).

---

## Output Layout

Every run creates a timestamped directory:

```
working_directory/run_YYYYMMDD_HHMMSS/
├── 01_frames/                       # Extracted equispaced frames
├── 02_vggt/                         # VGGT .glb + predictions.npz
├── 02b_segmentation/                # SAM3 person masks + filtered predictions
├── 03_pointcloud/                   # GLB → PLY conversion
├── 04_denoised/                     # SOR / ROR cleaned point cloud
├── 05_mesh/                         # Poisson-reconstructed mesh
├── 06_ground_aligned/               # Ground-plane-aligned mesh
├── 07_manual_aligned/               # After 4-point manual alignment
├── 08_aix_results/
│   ├── Hip_aix/                     # hip_stats.json, neck_hip_view.png, ...
│   ├── Spine_aix/                   # mid_sagittal_*.json, *_2d.png, ...
│   ├── Hump_aix/                    # rib_hump_stats.json, hump_*.png, ...
│   └── *_final_scoliosis_score.json # Aggregated SSI score
├── logs/                            # Per-stage *_output.json + console logs
└── visualizations/                  # HTML / Plotly snapshots per stage
```

The final SSI JSON aggregates `S_T` (trunk-shift), `S_H` (hip rotation), and
`S_R` (rib-hump) into a single severity index. See
[aix/Hump_aix/Readme/MATHEMATICS.md](aix/Hump_aix/Readme/MATHEMATICS.md) and
[aix/Spine_aix/Readme/MATHEMATICS.md](aix/Spine_aix/Readme/MATHEMATICS.md) for
formulas.

---

## Running Stages Individually

Each stage has a standalone CLI — useful for debugging or scripting. All
commands assume you've activated the corresponding env.

```bash
# Stage 1 — Video → frames
conda activate vv_vggt
python prepro/vid_to_frame_cli.py \
    --input_folder test_data/raw_video \
    --output_folder out/frames --num_frames 5

# Stage 2 — VGGT 3D reconstruction
python prepro/vggt/demo_gradio.py    # interactive
# or invoke the API directly from inside run_pipeline_gui.py

# Stage 2b — SAM3 person segmentation
conda activate vv_sam3
python prepro/person_segmentation_cli.py \
    --frames_dir out/frames/p_env_close \
    --predictions_path out/vggt/predictions.npz \
    --output_dir out/segmented --label near --conf_thres 25.0

# Stage 3 — GLB → PLY
conda activate vv_vggt
python prepro/glb_to_ply_cli.py \
    --input_file out/vggt/near.glb --output_file out/near.ply

# Stage 4 — Denoising
conda activate vv_denoise
python mesh/denoising_cli.py --input out/near.ply --output out/near_clean.ply

# Stage 5 — Mesh reconstruction
conda activate vv_meshlab
python mesh/mesh_algo_cli.py --input out/near_clean.ply --output out/near_mesh.ply

# Stage 6 — Ground plane
conda activate vv_gnd_estimate
python alignment/gnd_estimate/auto_gnd_estimate.py out/near_mesh.ply

# Stage 7 — X-axis
conda activate vv_aix
python alignment/X_axis/foot_seeding/main_focus/skeleton_pca.py

# Stage 8 — Manual alignment (Open3D viewer)
conda activate vv_mesh_alignment
python alignment/manual_alignment/manual_alignment_v2.py

# Stages 9–11 — AIX
conda activate vv_aix
python aix/Hip_aix/hip_aix_bend.py --mesh out/aligned.ply
python aix/Spine_aix/spine_aix.py out/aligned.ply
python aix/Hump_aix/hump_aix.py out/aligned.ply out/aligned_mid_sagittal_symmetry_optimized.json
```

---

## Configuration Knobs

All tunable defaults live in the `Config` class at the top of
[run_pipeline_gui.py](run_pipeline_gui.py):

| Group | Knob | Default | Meaning |
|-------|------|---------|---------|
| Frames | `NUM_FRAMES` | `5` | Equispaced frames sampled from the input video |
| VGGT | `VGGT_CONF_THRESH_NEAR` | `25.0` | Confidence threshold (lower = denser, noisier) |
| VGGT | `VGGT_MASK_BLACK / WHITE / SKY` | `True/True/False` | Background masks before 3D fusion |
| SAM3 | `SAM3_ENABLED` | `True` | Toggle person segmentation |
| Denoise | `USE_SOR / USE_ROR / USE_DBSCAN` | `True/True/False` | Outlier removal stages |
| NEAR mesh | `NEAR_DENOISE_ENABLED` | `False` | Second-pass cleanup on the meshed surface |
| Mesh | `POISSON_DEPTH` | `8` | Poisson octree depth (↑ = more detail, slower) |
| Mesh | `NORMAL_NEIGHBORS / SMOOTH` | `500 / 5` | Normal estimation params |
| Mesh | `HC_ITERATIONS` | `2` | HC-Laplacian smoothing iterations |
| X-axis | `VOXEL_FRAC / GROUND_TOL_FRAC / GEODESIC_THRESH` | `0.01 / 0.02 / 0.5` | Scale-invariant fractions of object height |
| Hip AIX | `SLICE_FRAC` | `0.02` | Z-slice thickness as fraction of spine range |
| Envs | `ENVS` dict | — | Map stage → conda env name (rename if you used different names) |

The conda lookup paths in `run_command` (lines around
[run_pipeline_gui.py:762](run_pipeline_gui.py#L762)) cover `~/miniconda3`,
`~/anaconda3`, and `/opt/conda` — edit if your install is elsewhere.

---

## Troubleshooting

| Symptom | Likely cause / fix |
|---------|--------------------|
| `conda: command not found` inside the GUI | Conda profile not in any of the three checked paths. Edit `run_command` to source your `conda.sh`. |
| SAM3 fails to load weights | Run `huggingface-cli login` in the `vv_sam3` env. Alternatively place `sam3.pt` under `prepro/sam3/checkpoints/`. |
| VGGT OOM on GPU | Lower `NUM_FRAMES` (e.g. 3) or raise `VGGT_CONF_THRESH_NEAR` to drop more points. |
| `IndentationError` in `aix/Hip_aix/hip_aix_bend.py` | Older artifact in `text.txt`; the current `hip_aix_bend.py` no longer has this. If it reappears check for stray indentation around the `bbox=props` matplotlib call. |
| Manual alignment tab empty | Restart Gradio — `manual_alignment_automated.create_automated_alignment_interface()` only initializes on app launch. |
| `Cannot compute SSI_score: hip stats JSON not found` | Hip AIX stage failed — re-run that stage individually with `--no-vis` to surface the real error. |
| Port 7860 busy | Edit the `app.launch(... server_port=7860 ...)` line near the end of `run_pipeline_gui.py`. |
| Gradio refuses to serve files | The launcher whitelists `static/`, the repo root, and `working_directory/`. Add other paths via the `allowed_paths` arg. |

---

## License & Attribution

This pipeline vendors third-party code with separate licenses:
- [VGGT](prepro/vggt/LICENSE.txt) — see upstream repo
- [SAM3](prepro/sam3/LICENSE) — Meta AI Research
- SMPL-X model files — non-commercial research license from MPI

Use of SMPL-X and SAM3 requires accepting their respective terms.

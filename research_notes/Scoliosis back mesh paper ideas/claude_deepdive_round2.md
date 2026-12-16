# Round 2 (Claude): deep dives plus more solo/public-data ideas

16 December 2026. Written in parallel with two Codex runs:
- default model: `codex_deepdive_asymmetry_erasure.md`
- gpt-6.2-sol: `codex_sol_generator_and_ideas.md`

Novelty checks are targeted web searches; sources are at the end.

---

## Part 1: "Do 3D foundation models erase asymmetry?" More angles

### 1.1 Why this question is real
- Geometry transformers (VGGT, π3, MASt3R) are trained on scenes and objects where bilateral symmetry is very common (cars, furniture, people). Fus3D reports that the feature space of these geometry transformers encodes priors including **object-level symmetry**.
- In faces, a MICCAI 2025 paper reports that general reconstruction methods "struggle to reconstruct facial asymmetry". Smirk misses subtle palsy detail, and 2D landmarkers fail on asymmetric faces (ParFace, FG 2024). So the effect is plausible in the face domain, but **nobody has measured it for feed-forward multi-view 3D models or for backs**.

### 1.2 Paper variants (pick one as the main paper, use the others as sections)

| Variant | Question | Headline claim to aim for | Venue |
|---|---|---|---|
| V1 Diagnostic benchmark ("AsymBench") | How much injected asymmetry does each model recover, as a function of amplitude, width, frame count and baseline? | "At 5 mm a VGGT reconstruction keeps only X% of a one-sided hump; COLMAP keeps Y%." | MICCAI 2027 / CVPR workshop |
| V2 Symmetric vs antisymmetric gain | Is the loss *symmetry-specific* or just smoothing? Inject the same bump on both sides (++) or opposite signs (+−) and compare gains. A ratio < 1 means a symmetry prior. | Ratio with confidence intervals across 4–6 models | CVPR / 3DV |
| V3 Where does the prior live? (interpretability) | Probe VGGT/π3 tokens: do the feature maps of an image and its mirror image correspond? Do attention heads link homologous left and right patches? Which layer, when ablated, restores the asymmetry? | "Head L12.H5 implements mirror matching; ablating it recovers 40% of the lost asymmetry." | ICLR / NeurIPS interpretability workshops, or 3DV |
| V4 The fix | (a) LoRA fine-tune on synthetic asymmetric bodies; (b) test-time adaptation using photometric consistency only; (c) reconstruction as a symmetric base plus an asymmetry residual, using VGGT for initialisation and 2DGS for refinement. Must not hurt standard benchmarks (DTU, ETH3D). | "Asymmetry gain recovers from 0.6 to 0.95 with no loss on DTU." | MICCAI / CVPR |
| V5 Clinical consequence | Feed the reconstructions into the team's indices, or a scoliometer-like trunk-rotation measure. How many simulated "positive" backs flip to "negative"? | "Foundation-model reconstruction reduces simulated screening sensitivity at the 7° trunk-rotation threshold from A to B." | JBHI / MICCAI |
| V6 Beyond backs | Run the same protocol on faces (FLAME with palsy-like edits), breasts (post-surgery asymmetry), infant heads (plagiocephaly) and limbs. One finding, several clinical areas. | "Asymmetry erasure is general across medical surface tasks." | Medical Image Analysis or a journal extension |
| V7 Depth-only models too | Monocular depth models (Depth Anything 3, MoGe-2, Marigold) on single frames: do single-image priors erase more than multi-view ones? | Ranking of single-view versus multi-view models | Workshop paper / section of V1 |
| V8 Real-data check without ground truth | (a) Mirror-flip each real video; a faithful model should give a mirrored mesh, so measure the inconsistency. (b) Synthetic-hump "transplant": render a known bump onto real frames with a 2.5D warp, reconstruct, and check recovery. | Real-data evidence that the effect is not a simulation artefact | Inside V1 or V4 |

**Recommended combination:** V1 + V2 + V8 as the core (doable in 3 months), plus a light version of V4(a), the LoRA fix, if time allows. Save V3 and V6 as follow-ups.

### 1.3 Concrete protocol sketch
- **Bodies:** SMPL-X / SKEL in forward bend, with a range of body shapes. Skin textures from public SMPL-compatible sets (e.g. SMPLitex, BEDLAM assets; check licenses).
- **Edits:**
  1. a one-sided Gaussian bump on the paraspinal or rib region (amplitude 1–20 mm, width 30–120 mm);
  2. a rib-like ridge along a curve;
  3. a low-frequency twist (trunk rotation);
  4. lateral trunk shift;
  5. paired ++ / +− controls;
  6. a non-human procedural shell as a control.
- **Rendering:** Blender Cycles or nvdiffrast, with phone intrinsics, 5–30 frames on handheld-like orbits (jitter, motion blur, rolling exposure), and indoor lighting.
- **Models:** VGGT, π3, MASt3R, DUSt3R, CUT3R, MoGe-2 / Depth Anything 3 (single view), 3DGS/2DGS, COLMAP+OpenMVS. Check each license: some weights are non-commercial, which is fine for a research paper.
- **Alignment:** fit a similarity transform on **unedited** regions only, so the alignment can't absorb the edit.
- **Metrics:**
  - gain = recovered edit ÷ injected edit, projected onto the edit's own shape;
  - minimum detectable asymmetry at 95%;
  - the ++ / +− gain ratio;
  - downstream index error.

### 1.4 Risks
- Pose or scale fitting can absorb broad edits. Mitigation: fixed-camera and known-intrinsics controls.
- COLMAP may also lose the edit in textureless skin. Then the result is "all methods lose it", which is still publishable as a benchmark, but drop the claim about a learned prior.

---

## Part 2: Scoliosis generator. More angles and public building blocks

### 2.1 Building blocks found
- **OpenSim thoracolumbar models (Bruno 2015; Schmid 2019 paediatric, ages 6–18):** individual vertebrae, ribs and sternum. Already used for subject-specific adolescent idiopathic scoliosis loading (arXiv 1912.07893). This gives an anatomically articulated spine and ribcage with kinematics; the skin is missing.
- **Scientific Data 2024 virtual cohort:** 3D models from EOS biplanar images of 42 adult spinal deformity patients, plus a means to generate **16,807 thoracolumbar finite-element spine models**, stated as openly shared. These are real deformed spine shapes, usable to sample scoliotic spines. Verify the repository and license.
- **AASCE (MICCAI 2019 challenge):** 609 public frontal X-rays with 17 vertebrae × 4 corner landmarks. This gives 2D frontal curve shapes to drive the lateral spine curve in the generator.
- **SKEL / OSSO / BOSS / HIT:** skin-to-skeleton coupling for healthy bodies.
- **TotalSegmentator dataset (1,228 CTs, 117 structures, Zenodo):** vertebrae and ribs, with a separate body/skin model. Scoliotic cases are not catalogued, so they would have to be mined by computing Cobb-like angles from the vertebra masks.

### 2.2 Generator design (sketch)
1. **Spine:** start from the SKEL spine or the OpenSim vertebra chain. Lateral curve from AASCE (fit a spline to the vertebra centres, normalise by height). Axial vertebral rotation coupled to lateral deviation, using published coupling ratios (apex rotation of about 1–2° per degree of Cobb is a commonly cited rough figure; verify). Optionally sample full 3D spines from the Sci Data FE cohort.
2. **Ribcage:** ribs rigidly attached to rotated thoracic vertebrae (OpenSim costovertebral joints), so a convex-side posterior rib prominence emerges naturally. That prominence is the rib hump.
3. **Skin:**
   - (a) LBS-style skinning weights from SKEL/OSSO;
   - (b) a soft-tissue thickness field (skin offset from ribs, varying with BMI), so the hump is damped realistically;
   - (c) optionally a quasi-static elastic shell.
4. **Pose:** forward bend 60–90° of hip flexion, plus standing. Arms hanging.
5. **Render:** the same phone-orbit renderer as Part 1, so both projects share code.
6. **Release:** the generator code plus parameters. Only derived synthetic assets are released, so licensing is cleaner.

### 2.3 Papers from the generator
- **G1, ScolioGen dataset paper:** surface + spine + ribcage + Cobb + trunk rotation, standing and bent, rendered videos. Venue: MICCAI 2027 / NeurIPS D&B 2027 / Scientific Data.
- **G2, surface-to-spine with calibrated uncertainty:** a diffusion or flow model gives the posterior over the spine given the back. Main claim: what is and isn't identifiable. Forward bend should help with thoracic rotation; lumbar curves stay ambiguous.
- **G3, best-posture analysis:** which posture or combination (standing, half-bend, full bend, side bend) minimises the remaining spine uncertainty? This gives a clinical recommendation from simulation.
- **G4, fitting real backs:** fit the generator to your real meshes with an analysis-by-synthesis optimiser. The output is a plausible spine with uncertainty. Validate with fitting residuals and consistency across repeat scans; no Cobb claims.
- **G5, generator as training data:** train the asymmetry or landmark networks purely on synthetic data, test on your real meshes, and report the domain gap and sanity checks.
- **G6, X-ray-to-surface synthesis:** take AASCE curves and predict what the back would look like. This is a "virtual Adam's test" that shows clinicians or students how curve type maps to hump appearance (education plus data augmentation).

---

## Part 3: More fresh ideas doable solo or with public data

| # | Idea | Core twist | Data | N / F | Venue |
|---|---|---|---|---|---|
| P1 | **Forward-bend surface atlas** | Build the first statistical shape model (PCA plus a deep latent model) of forward-bent backs from your meshes; separate symmetric and antisymmetric modes. Asymmetry = energy in the antisymmetric modes. | Own meshes | 4 / 5 | ShapeMI / MICCAI |
| P2 | **Mirror-flip self-supervision** | Train a network to tell a back from its left-right mirror image. It can only succeed on asymmetric backs, so its confidence works as a label-free asymmetry score. Study what it attends to. | Own meshes + synthetic | 4 / 5 | MICCAI / ISBI |
| P3 | **Hump-preserving mesh processing** | Poisson meshing, denoising and decimation all smooth the surface. Measure how each step and its parameters remove asymmetry, and propose an asymmetry-preserving variant. | Synthetic + own meshes | 3 / 5 | Workshop / Sensors |
| P4 | **Point tracking during the bend** | Use 2D point trackers (CoTracker3 / TAPIR) on skin texture to get skin strain fields while bending; check whether the two sides stretch differently. | Own videos | 4 / 4 | MICCAI |
| P5 | **Gaussian-splat avatars of scoliotic backs** | Turn each real capture into a relightable splat avatar; a shared "asymmetry slider" edits the hump while keeping the identity. Use for data augmentation and teaching. | Own videos | 4 / 3 | Workshop / CG venue |
| P6 | **How few pixels do you need?** | Information budget: resolution, frame count and distance versus recovered asymmetry. Gives the minimum hardware and capture spec for low-resource settings. | Synthetic + own videos | 3 / 5 | Global-health / JBHI |
| P7 | **Privacy: can an asymmetry map re-identify someone?** | Strip texture and keep only the asymmetry field; run re-identification attacks on your own captures. | Own meshes | 4 / 4 | MICCAI / privacy workshop |
| P8 | **VLM screening explanations: do they hallucinate sides?** | Ask GPT/Claude/Gemini to describe rendered asymmetry maps, then mirror the map. Do the explanations flip correctly? A left-right consistency benchmark for vision-language models in medicine. | Synthetic renders | 4 / 5 | Workshop / ACL-BioNLP / MICCAI |
| P9 | **Body-shape confounds** | BMI, breasts, muscle and posture asymmetry (handedness) create false humps. Use SMPL-X shape space plus synthetic edits to map false-positive regions. | Synthetic + public body models | 4 / 4 | JBHI |
| P10 | **Cross-posture prediction** | Predict the forward-bent back from the standing back (or the reverse) via the generator; disagreement flags structural versus postural asymmetry. | Generator + own meshes | 4 / 3 | MICCAI |
| P11 | **Curve type from the surface, synthetic-only** | Train a curve-type classifier (thoracic / thoracolumbar / lumbar / double) purely on generator data; test on real meshes with a clinician-free consistency check (stable across repeat scans, mirror-flip flips the label). | Generator + own meshes | 3 / 4 | ISBI / workshop |
| P12 | **Frequency analysis of back asymmetry** | Spherical-harmonic or Laplace–Beltrami spectrum of the antisymmetric field: which frequency bands carry the hump and which are noise or reconstruction artefacts. This links to Part 1. | Own meshes + synthetic | 4 / 4 | ShapeMI |

## Claude ranking for solo/public, 3 months
1. Part 1 V1+V2+V8: foundation-model asymmetry benchmark (+V4a).
2. G1+G2: generator plus surface-to-spine uncertainty (if a smaller first version is acceptable).
3. P8: VLM left-right hallucination benchmark (cheap, timely, low risk).
4. P1: forward-bend atlas with symmetric/antisymmetric modes.
5. P2: mirror-flip self-supervision.

Natural pipeline: **Part 1 and G1 share the same renderer and body rig**, so build it once and get two papers.

## Sources
- Fus3D symmetry prior: https://arxiv.org/abs/2507.08448v1 ; VGGT: https://arxiv.org/html/2503.11651v1
- Facial palsy reconstruction difficulty, MICCAI 2025: https://papers.miccai.org/miccai-2025/paper/2771_paper.pdf ; ParFace: https://www.dfki.de/fileadmin/user_upload/import/14791_FG2024_ParFace.pdf ; palsy single-image 3D: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9687570/
- OpenSim thoracolumbar (Bruno 2015): https://pmc.ncbi.nlm.nih.gov/articles/pmid/25901907 ; paediatric full-body (Schmid 2019): https://export.arxiv.org/abs/1906.05820 ; AIS subject-specific use: https://web3.arxiv.org/pdf/1912.07893
- Sci Data 2024 EOS adult spinal deformity cohort plus 16,807 FE models: https://link.springer.com/article/10.1038/s41597-024-03351-8
- TotalSegmentator dataset: https://zenodo.org/records/10047292 ; skin segmentation comparison: https://arxiv.org/pdf/2506.11852
- 2025 scoliotic SMPL digital human: https://arxiv.org/html/2502.07844v1

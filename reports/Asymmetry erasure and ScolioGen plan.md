# Asymmetry erasure, scoliosis generator, and more solo/public-data ideas

16 December 2026. Three independent passes, then merged:
- Claude: `claude_deepdive_round2.md`
- Codex, default model: `codex_deepdive_asymmetry_erasure.md`
- Codex, gpt-6.2-sol: `codex_sol_generator_and_ideas.md`

All files are in `research_notes/Scoliosis back mesh paper ideas/`. All headline results are hypotheses; nothing has been run. Novelty claims come from targeted searches, not exhaustive reviews.

## Corrections from cross-checking
- **Symmetry-prior citation.** Earlier notes cited arXiv 2507.08448 for "geometry transformers encode a symmetry prior". Codex found that it is a review. The paper that discusses object symmetry in features is **Fus3D (arXiv 2603.25827)**. Cite that one.
- **Closest prior for asymmetry erasure:** *On Geometric Understanding and Learned Priors* (Bratulić et al., arXiv 2512.11508), which studies ambiguity and learned priors in feed-forward reconstruction. The paper has to position itself against this.
- **LoRA fixes already exist:** *AdaVGGT* (arXiv 2612.03732, Dec 2026) already adapts VGGT depth and pose heads with LoRA. A "fix" paper must be about **preserving left–right differences specifically**, not LoRA in general.
- **The generator has a strong new competitor:** *SKEL-X / AnaForge* (arXiv 2612.20355, Dec 2026) has editable C7–L5 vertebra transforms and 4,729 CT-registered skin–skeleton pairs. "A body model with an editable spine" alone is no longer novel. The novelty must come from **ribs coupled to vertebral rotation, forward-bend posture, the phone-capture layer, and ambiguity analysis**.

---

## Part 1: Do 3D foundation models erase asymmetry?

### Strongest version of the experiment (both Claude and Codex)
**Paired bilateral edits.** Put identical smooth bumps on mirror-image patches of a synthetic forward-bent back, in four patterns: ++, +−, −+, −−. Then do the key test: **change only the right patch while the left stays physically identical. Does the reconstructed left patch move toward the right one?** If yes, that is direct evidence of left–right coupling, a symmetry prior, and it can't be explained away as blur, pose error or meshing. Diagonal non-mirror patch pairs at the same distance are the control.

**First figure** (Codex): the same left patch under ++ and +−, its true zero difference versus the predicted difference, and the diagonal control; below it, gain versus amplitude curves.

### Paper variants (choose one main paper; others become sections)
| # | Variant | Prior to beat | Feasibility | Notes |
|---|---|---|---|---|
| 1 | **Bilateral-coupling benchmark** (main) | Bratulić 2025 | High | A tight "no coupling" result with a resolution map is still publishable |
| 2 | Where the signal disappears inside VGGT/π3 (layer-wise probes, swapping activations between ++ and +− runs) | Fus3D 2026, VGGT-Prime 2026 | Medium | Strong ICLR/NeurIPS angle if #1 is positive |
| 3 | Difference-preserving adaptation (rank-4 LoRA on depth head with paired-difference loss) | AdaVGGT 2026 | Medium | Only if #1 is positive |
| 4 | Symmetric-base + residual 2D Gaussian splatting | 2DGS 2024 | Medium-low | Claude's "AsymSplat" |
| 5 | Observability limit (lower bound on how precisely the hump can be estimated from a given camera arc; theory) | Bratulić 2025 | Medium | Good for NeurIPS |
| 6 | Effect on your own Hump/Hip indices (ranking reversals between true and reconstructed surfaces) | 2025 surface-topography review | High | Use as the **final figure** of #1 |
| 7 | Transfer to faces (palsy), skulls (plagiocephaly), limbs | MICCAI 2025 palsy paper; 2026 smartphone palsy 3D | Medium | Journal extension |
| 8 | Real-data checks: mirror-flipped videos must give mirrored meshes; render a synthetic hump into real frames | — | High | Required in #1 |
| 9 | Single-image depth models (MoGe-2, Depth Anything 3) versus multi-view models | — | High | One extra table |

### Protocol essentials
- **Bodies:** SMPL-X / SKEL in forward bend, plus **non-human procedural shells** as controls. Phone-style orbits of 5–30 frames, with jitter, blur and indoor light.
- **Edits:** amplitude 1–20 mm, width 30–120 mm, bump, ridge and twist families, at mirror and diagonal positions.
- **Models and licenses** (Codex snapshot; check before running):
  - VGGT: the original 1B weights are non-commercial; a commercial checkpoint has its own acceptable-use policy.
  - π3: BSD.
  - MASt3R / DUSt3R and CUT3R: CC BY-NC-SA.
  - MoGe-2: MIT code; the normal-estimation weights are CC BY-NC-SA.
  - Depth Anything 3: the BASE model is Apache 2.0.
  - 3DGS / 2DGS: non-commercial research licenses.
  - COLMAP: BSD.
- **Alignment:** fit the similarity transform on unedited regions only. Report native camera estimates and fixed known cameras separately.
- **Metrics:**
  - signed gain (recovered ÷ injected);
  - remote response (how much the opposite side moves);
  - the ++ / +− gain ratio;
  - minimum detectable asymmetry;
  - Hump AIX rank inversions.

### Venues (dates are forecasts; check weekly from January)
- **ICCV 2027** (Codex's preferred choice): registration around 22 Feb, paper around 1 Mar.
- **MICCAI 2027:** around late Feb. Choose it if the clinical-index audit is the strongest part.
- **NeurIPS 2027:** around early May. Choose it if variant 2 (where in the network) or variant 5 (theory) works.

---

## Part 2: Scoliosis generator

### Public building blocks
- **SKEL / BioAMASS, OSSO, BOSS, HIT:** healthy skin–skeleton coupling.
- **SKEL-X / AnaForge (Dec 2026):** editable vertebrae and CT-registered pairs. Use it as a base or baseline, and position against it.
- **OpenSim thoracolumbar models:** Bruno 2015 (individual vertebrae, ribs, sternum) and Schmid 2019 (paediatric, ages 6–18), already used for scoliosis loading. Good for coupling ribs to vertebrae.
- **SpineView** (Sci Data 2024, Zenodo 8108354): 42 EOS-derived adult deformity spines plus 16,807 virtual spine models. These give real deformed 3D spines to sample from.
- **AASCE 2019:** 609 AP X-rays with 17 vertebrae × 4 corners. Realistic frontal curve shapes by curve type.
- **CTSpine1K, VerSe, TotalSegmentator:** vertebrae and ribs from CT, plus skin where the scan covers the body.
- **Scoliosis1K (2024):** a public scoliosis video-screening dataset, available under a release agreement. Check its content and terms; it may give real scoliosis videos for testing.

### Generator design (merged)
1. **Spine:** per-vertebra centre plus rotation (C7–L5, sacrum as root). The lateral curve comes from AASCE spline fits, a low-rank distribution per curve type, with sagittal profiles and axial rotation coupled in. Optionally sample full 3D spines from SpineView.
2. **Ribs:** attach each rib in its vertebra's frame; move it with vertebral translation and twist; join the front ends through cartilage springs. The rib hump then emerges from the mechanics instead of being painted on. Include a "ribs decoupled" ablation.
3. **Skin:** start with linear blend skinning, then a dual-quaternion or elastic displacement field, with tunable soft-tissue thickness. Optionally learn a residual from CT skin.
4. **Pose:** hip hinge, pelvic tilt, per-segment flexion, arm hang. Structural deformity stays fixed while pose varies.
5. **Rendering:** shared with Part 1 (Blender, phone-capture effects). Run a subset through your real VGGT pipeline.
6. **Release:** about 1,000–3,000 mesh cases plus 50–100 rendered sequences, with held-out curve families and simulators. Release the code, the procedural assets and download adapters for gated data.

### Papers from the generator
| # | Paper | Comment |
|---|---|---|
| G1 | **Which spines can the forward bend distinguish?** Construct pairs of *different* spines that give the same visible back within tolerance; then estimate the posterior. (Codex's pick; Claude's F.) | Most novel; still novel after SKEL-X. Best first generator paper. |
| G2 | Counterfactual forward-bend dataset (paired spine, ribs, skin, phone reconstruction) | Dataset paper: NeurIPS D&B, Scientific Data |
| G3 | Surface-to-spine with a rib bottleneck (predict rib displacement first) | Learning paper |
| G4 | What bending adds to standing (and which posture is best) | Clinical-design insight from simulation |
| G5 | Sim-to-real via a learned "VGGT corruption" model from your real videos | Uses your own data well |
| G6 | Generator prior for fitting real incomplete backs (several plausible fits per back) | Your idea 1 on real data, without Cobb claims |
| G7 | X-ray-conditioned families of possible backs (a virtual Adam's test from AASCE curves) | Education and augmentation |

---

## Part 3: More fresh ideas, solo or with public data

| Idea | Source | N / F | Data |
|---|---|---|---|
| **Can a shoulder blade impersonate a rib hump?** Scapular-motion decoys versus true rib relief | Codex-sol #1 | 5 / 4 | SKEL scapula, BioAMASS poses, own meshes |
| **Tissue transfer function:** which rib-shape frequencies survive the soft tissue to reach the skin | Codex-sol #2 | 5 / 4 | Analytic layers, public CT thickness |
| **VLM left–right hallucination benchmark:** mirror the asymmetry map; do GPT/Claude/Gemini explanations flip sides correctly? | Claude P8 | 4 / 5 | Synthetic renders |
| **Geometry versus skin markings in frozen DINOv2 features** (renders where the skin marks suggest the opposite relief) | Codex-sol #4 | 4 / 5 | Procedural/BEDLAM-style renders |
| **Forward-bend shape atlas** with symmetric and antisymmetric modes | Claude P1 | 4 / 5 | Own meshes |
| **Mirror-flip self-supervision:** confidence at telling a back from its mirror image = label-free asymmetry score | Claude P2 | 4 / 5 | Own meshes |
| **Merge trees with anatomical coordinates** for multi-peak humps | Codex-sol #3 | 4 / 5 | Own meshes |
| **Boundary ambiguity:** how much of a missing back patch can be predicted from its edge | Codex-sol #6 | 4 / 5 | Own meshes |
| **Body-shape confounds** (BMI, breasts, muscle, handedness) mapped in SMPL-X shape space | Claude P9 | 4 / 4 | Public body models |
| **Mesh-processing erasure:** Poisson, denoising and decimation as asymmetry filters | Claude P3 | 3 / 5 | Synthetic + own |
| **Privacy:** can a texture-free asymmetry map re-identify a person? | Claude P7, Codex-sol #12 | 4 / 4 | Own meshes |
| **Printed reference pattern beside the back** as a reconstruction-error witness | Codex-sol #9 | 4 / 4 | Renders + own clips |
| **Skin point-tracking strain during the bend** (CoTracker3) | Claude P4 | 4 / 4 | Own videos |
| **Spectral analysis of asymmetry:** which frequencies are hump and which are artefact | Claude P12 | 4 / 4 | Own + synthetic |

## Recommendation
1. **Main paper (12 weeks): bilateral-coupling benchmark (Part 1 #1),** plus real-video consistency checks (#8) and your index audit (#6) as the final figure. ICCV 2027 or MICCAI 2027.
2. **Build the renderer and body rig once.** It feeds both Part 1 and the generator.
3. **Second paper, started in parallel at low intensity: G1, "Which spines can the bend distinguish?"** Target MICCAI 2027 or NeurIPS 2027.
4. **Quick side paper if someone has spare cycles:** the VLM left–right benchmark or the scapula-impostor study.

---

## Revisions after Codex (gpt-6.2-sol) peer review
Full review: `research_notes/Scoliosis back mesh paper ideas/codex_sol_review_of_plan.md`. Accepted changes:

1. **Novelty is narrower than first written.** The March 2026 revision of Bratulić et al. already covers DUSt3R, VGGT and Depth Anything 3, with synthetic perturbations, attention interventions and classical comparisons. Claim novelty only for **the mirror-specific counterfactual measure** (does editing one side move its mirror partner more than matched non-mirror controls?) **and its effect on clinical indices**. Drop "first to probe layers" claims.
2. **Scoliosis1K removed** from the reconstruction plan. It releases gait silhouettes and 2D poses under an agreement, not forward-bend RGB.
3. **SpineView** is adult sagittal-deformity geometry. Use it for shape examples only; adolescent axial rotation needs other sources.
4. **Killer baselines and controls to add to Part 1:**
   - Calibrated classical stereo and dense MVS on the same images. If they show the same mirror excess, there is no claim specific to learned models.
   - An explicitly symmetrised depth map (positive control) and an equally smoothed unsymmetrised one (negative control).
   - Keep the pixels of the unedited (receiver) patch identical across runs. Compare cameras estimated by the model with known cameras.
   - Don't use the ++/+− ratio when its denominator is near zero. Report signed leakage C, own gain G and mirror excess E (definitions under "Week-1 pilot").
5. **G1 reframed.** "Ambiguous spine pairs exist" can be manufactured by the generator. The publishable question is **how much a second posture (standing + bend) shrinks the feasible spine range**. This needs two rib-coupling models, no free per-vertex skin offsets, and patchwise tolerances. Compare against a rasterstereography midline/normal estimator, and cite Groisser et al. (surface + stereoradiography) and SIMSPINE. For a solo 3-month effort, G1 is the **second** paper, not run in parallel.

### Week-1 pilot: go/no-go (from the review)
- **Scenes:** two analytic matte back patches, 360 × 480 mm, one flat (S1) and one curved (S2). A 60 mm bump with peak ±5 or ±15 mm. The receiver patch sits at (−60, 0); the sender sits at the mirror position (+60, 0) or at matched diagonal positions (36, ±72), all 120 mm away. All four sign combinations, 2 textures, 9 views.
- **Methods:**
  - VGGT-1B and π3, each run two ways: with the cameras the model estimates itself, and with the true camera positions supplied;
  - calibrated block-matching stereo;
  - the true rendered depth, run through the same scoring as a sanity check;
  - two deliberately corrupted versions of that true depth: one only blurred, and one with 25% of its mirror image mixed in.
- **Numbers:**
  - signed leakage C: how much the receiver moves per unit of sender swing;
  - own gain G: how much the receiver recovers its own bump;
  - mirror excess E = C_mirror − mean(C_diagonal).
- **Go** if at least one learned model has C_mirror ≥ 0.15 (a 4.5 mm apparent swing for a 30 mm sender swing) **and** E ≥ 0.10, with true cameras supplied, in ≥ 3 of 4 setups at 15 mm. The sanity checks must pass first:
  - the true-depth check has |C| ≤ 0.02 and G between 0.95 and 1.05;
  - the stereo baseline has G ≥ 0.8 and |E| ≤ 0.05.

  These cutoffs are engineering choices, not established standards. Confirm on a torso before any torso claim.
- **No-go fallback:** a "pipeline measurement fidelity" paper. Locate whether the loss comes from pose, fusion, Poisson meshing or smoothing, and quantify its effect on Hump AIX.
- **G1 quick kill test (half a day):** a linearised cross-section model. Check whether a 10° twist contrast stays distinguishable after accounting for nuisance variation (lateral shift, scapula, tissue thickness), under both rib-coupling models.

### Final recommendation (after review)
1. **Week 1:** the pilot above.
2. **If go:** the bilateral-coupling benchmark, with 2 learned models plus a geometric baseline, torso transfer and a Hump AIX audit. ICCV or MICCAI 2027.
3. **If no-go:** the pipeline measurement-fidelity paper, using the same harness.
4. **Generator:** build only what the main paper needs (body rig, renderer) during the 12 weeks. Take G1 as the follow-up paper (MICCAI or NeurIPS 2027) once the posture-ambiguity kill test passes.
5. **Side ideas:** the VLM left–right benchmark or the scapula impostor, only if spare time remains.

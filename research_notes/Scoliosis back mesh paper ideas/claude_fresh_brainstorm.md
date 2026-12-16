# Fresh paper ideas from the forward-bend back-mesh pipeline (Claude's brainstorm)

Constraint recap: only bare-back meshes plus their phone videos; no X-ray, CT or Cobb angles; about 3 months; GPUs available. Public assets allowed: SMPL/SMPL-X, SKEL, OSSO, CTSpine1K/VerSe CT, AASCE X-ray landmark curves.

Novelty checks are from web searches on 16 Dec 2026 (sources at the end). "No prior found" means not found in those searches, not proven absent.

Scores: N = novelty, F = feasibility in 3 months, each 1–5.

---

## A. Do 3D foundation models erase scoliosis? (N5 F5)

**Insight.** VGGT, π3, MASt3R and Gaussian splatting all learn shape priors, and those priors include symmetry (Fus3D reports symmetry encoded in geometry-transformer features). Scoliosis screening depends on asymmetries of a few millimetres. If the reconstruction smooths a 5 mm rib hump down to 2 mm, every downstream screening method built on these models is biased toward "healthy".

**Method.**
- Take SMPL-X/SKEL backs in forward bend and add controlled one-sided humps (0–20 mm, at different levels and widths) plus lateral trunk shifts.
- Render realistic phone orbits (skin texture, lighting, motion blur, 5–30 frames).
- Reconstruct with VGGT, π3, MASt3R, DUSt3R, 3DGS/2DGS and COLMAP MVS.
- Measure an **asymmetry transfer function**: hump recovered versus hump injected, plus the smallest hump each method can detect.
- Repeat on real meshes: mirror the video frames (left-right flip) and check that the measured asymmetry flips sign.
- Optional fix: test-time fine-tuning or a symmetry-free decoding head, and show the transfer function recovers.

**Headline result.** "Feed-forward 3D foundation models attenuate subtle body asymmetry by X%; here is how to measure and correct it."

**Data.** Fully synthetic plus the existing real videos. No new capture is needed.

**Novelty.** No prior found evaluating subtle body asymmetry in these models. HART and Human3R use VGGT and CUT3R for humans but measure pose and shape error, not asymmetry.

**Venue.** CVPR 2027 workshops (around March) or MICCAI 2027 main (estimated late February). The finding matters outside scoliosis, wherever subtle 3D asymmetry is measured: facial palsy, breast reconstruction, plagiocephaly.

---

## B. Symmetric-plus-residual reconstruction ("AsymSplat") (N4 F3)

**Insight.** Reconstruct the back as a mirror-symmetric base surface plus a sparse asymmetry field, each optimised explicitly. The asymmetry field is then the measurement itself, and splitting the two keeps the reconstruction prior from absorbing the asymmetry.

**Method.**
- 2D Gaussian splatting or a neural SDF, with Gaussians shared across a learned mirror plane plus per-side residual offsets.
- An L1 sparsity penalty on the residual, with the reconstruction error on the input images as the check.
- Output: a signed asymmetry map on the surface with uncertainty.

**Data.** The existing videos plus synthetic data from A for ground truth.

**Novelty.** Symmetry priors are common in 3D vision, but an explicit "symmetric base plus clinical asymmetry residual" representation for medical surface measurement was not found.

**Venue.** MICCAI 2027 or a 3DV/ICCV workshop. A strong pairing with A: A diagnoses the problem, B fixes it.

---

## C. Seeing the hump through a T-shirt (N5 F4)

**Insight.** Every smartphone and depth-sensor screening protocol found requires a bare back or form-fitting clothing. That is a major barrier for adolescent girls, for some cultures and for school screening. Can the forward-bend asymmetry be recovered through ordinary clothing?

**Method.**
- **Paired capture (2–3 weeks):** the same people, bare back and then in a T-shirt, forward bend, about 20–30 adults.
- **Synthetic data:** cloth simulation (e.g. Blender or a differentiable cloth simulator) over the asymmetric bodies from A, to produce clothed/unclothed pairs.
- **Model:** a network from clothed point cloud or video to the underlying surface's asymmetry map, trained on synthetic pairs and tested on the real pairs.
- **Evaluation:** agreement between the asymmetry measured through clothing and from the bare back, with a breakdown by garment tightness.

**Novelty.** No study found that measures back asymmetry through loose clothing.

**Impact.** High. It is a privacy-preserving, consent-friendly screening story.

**Venue.** MICCAI 2027 main, or a journal (JBHI, CIBM).

---

## D. The bend itself as the signal: 4D forward-bend kinematics (N4 F4)

**Insight.** The clinical test looks at one bent pose, but the hump changes as the person flexes. Formetric 4D covers walking, and Kinect work covers a held bent pose. Nobody was found measuring the whole flexion sequence.

**Method.**
- Record video while the person bends slowly; the team already records video.
- Reconstruct each frame with a dynamic method (MonST3R, CUT3R or dynamic Gaussians) or from multiple phones.
- Compute an **asymmetry-versus-flexion curve**: hump height and its spinal level as a function of trunk angle.
- Features: the flexion angle where the hump peaks, and how the hump moves along the back with flexion.

**Data.** New 20–30 second videos from about 20–30 people; quick to collect.

**Headline result.** "The peak asymmetry occurs at subject-specific flexion angles, and a static bent capture misses up to X% of it." Reporting where the hump peaks along the back, not just its size, would also be new.

**Venue.** MICCAI 2027, or Medical Image Analysis or JBHI as a longer version.

---

## E. ScolioSKEL: a body model with a deformable scoliotic spine, plus a synthetic benchmark (N4 F3)

**Insight.** SKEL's spine is a biomechanical spline and OSSO models healthy anatomy. The Feb 2025 arXiv work fitted a CT-derived spine into a SMPL body for 6 patients but released no generator.

**Method.**
- Add per-vertebra lateral, axial-rotation and rib-coupling degrees of freedom.
- Sample scoliotic curves from AASCE X-ray landmarks (609 public images give realistic Lenke-like curve shapes).
- Carry the spine deformation through to the skin with a learned or physics-based soft-tissue layer (HIT/BOSS-style).
- Pose the body in forward bend.

**Output.** A synthetic dataset with paired ground truth (surface, spine, ribcage, Cobb), plus a baseline network from surface to spine.

**Real-data use.** Fit the model to your real meshes; report how plausible the fits are and what range of spine shapes fits each back (this links to F).

**Venue.** MICCAI 2027 main, or NeurIPS 2027 Datasets & Benchmarks (deadline around May–June, a stretch).

This is the strongest way to make your idea 1 (spine/ribcage from meshes) publishable.

---

## F. How much of the spine can the back reveal? (N5 F3)

**Insight.** Instead of claiming to predict the spine, quantify what the back surface **cannot** reveal.

**Method.**
- Using E's generator (or CT data where skin and spine are both visible), train a conditional diffusion model that samples possible spines given a back surface.
- Measure the spread of those samples: per vertebra, per curve type, standing versus forward bend.
- Main claim: "Forward bend reduces thoracic rotation uncertainty by X% versus standing; lumbar curves remain hard to identify from the surface."

**Real meshes.** Show the range of plausible spines for each real back as an uncertainty map.

**Venue.** MICCAI 2027 or IPMI 2027 (around December, too early). Novelty is high; the risk is how realistic the synthetic data is.

---

## G. Normative modeling: scoliosis as an anomaly without labels (N4 F4)

**Insight.** You have no labels, but healthy backs are far more common than scoliotic ones.

**Method.**
- Learn the distribution of mirror-difference maps (back minus its mirror image) from all your meshes plus synthetic healthy backs, using a VAE, flow or diffusion model.
- Score each new back by how unusual it is.
- Self-supervised pretraining: a mirror-consistency task in which the network predicts whether an image or mesh was left-right flipped. That is only possible when the back is asymmetric, so the confidence works as an asymmetry score.

**Validation.**
- Synthetic humps injected into real healthy meshes (detection AUC versus hump size).
- Agreement with scoliometer readings if any are collected.

**Novelty.** The 2025 fringe-projection mirror-difference work and a 2024 symmetric-feature network are both supervised. No normative or anomaly approach was found.

**Venue.** MICCAI 2027, or a workshop on unsupervised anomaly detection.

---

## H. Does one photo suffice? Distilling 3D asymmetry into a 2D model (N3 F5)

**Insight.** 3D reconstruction is a deployment barrier. Use the 3D pipeline as a teacher that produces pseudo-labels, such as the hump map and trunk-rotation profile, for frames of the same video. Then train a single-image student network.

**Experiment.** Plot how accuracy changes with the number of views (1, 2, 5 and 30 frames) and with camera elevation. Main claim: the best single-view angle and the accuracy lost relative to 3D.

**Venue.** ISBI workshops (26 Jan), JBHI, or a global-health venue. Easy to do, with moderate novelty.

---

## I. Anatomical landmarks without labels, via symmetry and foundation features (N3 F4)

Your idea 3, sharpened.

**Method.**
- Combine a geodesic symmetry curve (the spinal midline, taken where the mirror residual is smallest) with DINOv2/Diff3F feature matching of landmarks clicked once on the template.
- Add a curvature-based refinement step for C7 and the pelvic dimples.
- Add an uncertainty estimate for each landmark.

**Evaluation.** Agreement with 2–3 human raters, plus how much the downstream asymmetry indices move.

**Venue.** ShapeMI 2027 (around July) or ISBI workshops.

---

## J. Agentic one-shot pipeline with self-quality control (N2–3 F5)

Your idea 2.

**Method.** End-to-end automation that predicts a per-stage quality score and stops to ask for a rescan when it fails. Optionally a vision-language model writes a plain-language explanation of the asymmetry map.

**Assessment.** Novelty is weak on its own; it is better folded in as the systems contribution of A, C or D.

---

## K. Metric scale from body priors and phone sensors (N3 F4)

VGGT output has no real-world size.

**Method.**
- Recover scale from (a) the phone's IMU motion during capture, (b) fitted SMPL-X stature, or (c) a cheap reference object (an A4 sheet or a coin).
- Report hump heights in millimetres.

**Assessment.** A short paper or technical note; better as a component of A or D.

---

## L. Privacy-preserving screening (N3 F4)

**Method.**
- Remove texture and identity from the start: process on the phone and keep only the depth or asymmetry field.
- Show that identity cannot be recovered from the asymmetry field: re-identification experiments on your own meshes.

**Assessment.** Pairs well with C as an "ethical screening" paper.

---

## Ranking (Claude)

1. **A, foundation-model asymmetry bias.** Highest novelty × feasibility. Fully synthetic, so no ethics delay; the finding is general; the MICCAI or CVPR workshop timing fits. Extend with B if time allows.
2. **C, through clothing.** Strongest impact story. Needs 2–3 weeks of paired capture plus cloth simulation.
3. **D, 4D bend kinematics.** New clinical signal; cheap new capture with phones the team already uses.
4. **E+F, ScolioSKEL generator plus surface-to-spine limits.** The proper home for your idea 1; more engineering risk in 3 months.
5. **G, normative anomaly detection.** A solid machine-learning paper that uses unlabeled meshes directly.

Ideas 2 and 3 (one-shot automation and automatic landmarks) are best folded into these as components (J and I) rather than written as standalone papers.

## Sources
- Clothing requirement in phone and depth-sensor protocols: https://pmc.ncbi.nlm.nih.gov/articles/PMC6609683 ; https://link.springer.com/article/10.1007/s43390-025-01062-7 ; https://pmc.ncbi.nlm.nih.gov/articles/PMC11722016
- VGGT and human feed-forward reconstruction: https://arxiv.org/html/2503.11651v1 ; https://arxiv.org/html/2509.26621v1 ; symmetry prior in geometry-transformer features: https://arxiv.org/abs/2507.08448v1
- Dynamic surface topography (walking) and forward-bend surface studies: https://pmc.ncbi.nlm.nih.gov/articles/PMC4590960 ; https://pmc.ncbi.nlm.nih.gov/articles/PMC7487646 ; https://www.uvm.edu/~istokes/pdfs/fb.pdf
- SMPL-based scoliotic digital human (6 patients, no dataset): https://arxiv.org/html/2502.07844v1 ; SKEL: https://download.is.tue.mpg.de/skel/main_paper.pdf ; skin-to-skeleton: https://arxiv.org/pdf/2509.06607
- Supervised mirror and symmetry methods: https://link.springer.com/article/10.1007/s00586-025-09340-8 ; https://arxiv.org/pdf/2411.15799v1.pdf ; depth-sensor asymmetry index: https://link.springer.com/10.1038/s41598-018-36360-w

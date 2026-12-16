# What a back scan throws away
## Sixteen paper bets for a twelve-week team · 16 December 2026

**Start with #1.** Imagine two phone movies in which the same amount of geometry moves, under identical illumination. In one movie both sides rise together. In the other one side rises as the other falls. Does a 3D model see those changes equally well? That comparison can distinguish a preference for symmetry from ordinary loss of fine detail. It also gives this team a question that matters beyond backs.

The existing notes already cover automation, landmarks, repeatability, processing artifacts, protrusion recovery and plausible internal fits. Here the contributions are new prediction targets, interventions, algorithms or constructive limits. Each entry is an alternative paper. All proposed effects and headline targets are **hypotheses**, with no results implied. N and F are subjective scores out of five for novelty and feasibility within three months. Five means a distinctive question or a path with few dependencies, three means meaningful overlap or a major technical dependency, one means crowded or unlikely. Venue indicates audience.

### Experimental ground rules

- Assume only partial meshes and their source videos. Count independent people, confirm whether clips show motion, check image mirroring and inspect coverage before committing. Keep the current four-point alignment as a baseline. Lock the frame across paired edits, then separately rerun alignment. Use back width as the length unit, cubed width for volumes, and camera-relative side until orientation is known.
- Synthetic truth means the imposed change or simulated state. A reconstruction reused as a rendering base gives no truth about the original person. Split people and avatar identities before rendering. Hold out a deformation family and a renderer or lighting model. Bootstrap people or base shapes, never frames as independent people. With very few people, show each case and restrict generalization claims to the simulator.
- Real videos can test predictions against withheld pixels, tracks and views. A full-video mesh is a teacher with biases. No proposed experiment recovers clinical severity, verifies vertebral position in people or establishes screening utility. Keep raw data local. Check consent and model licenses before using derivatives. A procedural generator can be the entire public release.
- The linked 2023–26 work is a targeted web novelty check, strongest for the first five. Links identify nearby contributions, not priority guarantees. Later entries sometimes use a methodological comparator where the exact application remains unsearched.

## 1. Does VGGT prefer a symmetric world?
**N 5 · F 5 · CVPR**

**Hypothesis.** A model may reproduce bilateral relief while suppressing equally visible left–right differences. The interesting quantity is how response changes when only the correlation between two distant patches changes. A standard single-bump test cannot isolate this.

**Prior and gap.** [VGGT](https://arxiv.org/abs/2503.11651) predicts geometry and cameras jointly. [Bratulić et al.](https://arxiv.org/abs/2512.11508) already probe learned priors under ambiguity. Target the interaction between bilateral structure and signed geometric response, including whether the effect follows the object when rotated.

**Method and experiment.** Put identical smooth normal offsets on homologous patches with signs ++, +−, −+, −−. Subtract opposite-sign runs and project recovered changes onto the injected mode, divided by its squared norm. Compare same-sign and opposite-sign gains across widths, amplitudes and baselines. Match image-change energy and visibility. Use unrelated patch pairs at equal separation, scrambled bilateral context, inverted textures, known-camera stereo and raw point maps before meshing. Fit transforms outside edited regions. Start with VGGT and one of π³ or MASt3R. Add procedural shells with no human semantics and replay real camera paths. Test whether predicted weak modes vary more across real view subsets.

**Headline target.** Find a reproducible gain gap specific to bilateral context in two models, or bound it tightly enough to implicate generic smoothing. **Risk.** Pose fitting can absorb broad modes. Report fixed-camera controls and withhold any claim about a learned prior if classical stereo shows the same interaction.

## 2. Same score, different backs
**N 5 · F 5 · MICCAI**

**Hypothesis.** Two surfaces can agree on every recorded index yet disagree on where the dominant relief lies or whether there are two opposing lobes. Constructing such pairs lets us design the smallest additional measurement that separates them.

**Prior and gap.** [Fringe-projection multitask learning](https://link.springer.com/article/10.1007/s00586-025-09340-8) already uses mirrored depth differences. Ask which distinctions disappear when a dense map becomes a vector of indices, even with perfect input geometry.

**Method and experiment.** Parameterize a smooth displacement grid. Project edits into the numerical null space of the hip, plane, angle and volume measurements, then optimize lobe separation subject to per-index tolerances, fixed boundaries, bounded strain and no intersections. Recheck with the unchanged discrete pipeline. Compare random edits and scalar-score matching. Select one extra descriptor, such as vertical signed-volume moment, on training shapes. Attack the enlarged vector afresh on held-out meshes.

**Headline target.** Move a dominant lobe by a quarter of visible back length while preserving every index, then halve worst-case displacement with one extra number. **Risk.** Artificial spikes make collisions trivial. Bound curvature using observed patches and show the whole deformation path. This tests representation loss only.

## 3. The next frame that settles the sign
**N 4 · F 5 · ICCV**

**Hypothesis.** The best next view for distinguishing two plausible backs may cover very little new surface. Make the acquisition objective a decision about a local signed contrast.

**Prior and gap.** [FisherRF](https://arxiv.org/abs/2311.17874) uses information gain for radiance fields. Here the target is a low-dimensional surface functional after accounting for camera and illumination ambiguity.

**Method and experiment.** From three seed frames, fit competing local relief hypotheses. Render candidate views and project their pixel difference away from first-order exposure, pose and lighting changes. Rank by remaining energy per camera travel. Replay recorded orbits using low-resolution pose metadata only for unselected frames, charging that cost. Compare uniform spacing, maximum baseline, coverage, generic information gain and exhaustive small-subset oracles. Evaluate synthetic sign error and real withheld track prediction separately.

**Headline target.** Reach uniform twelve-frame synthetic accuracy with six frames at equal or lower total compute. **Risk.** Offline replay can leak future geometry. Repeat with simulator poses and sequential choices limited to reachable neighbors. Claim live guidance only after a live test.

## 4. A mirror that cannot erase the difference
**N 4 · F 4 · MICCAI**

**Hypothesis.** Flexible matching can explain away a hump by sliding correspondences. Learn which points belong together using features deliberately blind to the local relief that will be measured.

**Prior and gap.** [EchoMatch](https://openaccess.thecvf.com/content/CVPR2025/papers/Xie_EchoMatch_Partial-to-Partial_Shape_Matching_via_Correspondence_Reflection_CVPR_2025_paper.pdf) tackles partial matching. [Mirrored depth maps](https://link.springer.com/article/10.1007/s00586-025-09340-8) provide a fixed-plane baseline. The proposed supervision requires matches to stay put under known unilateral edits while the output field changes by the injected amount.

**Method and experiment.** Mask the queried patch and infer its partner from coarse surrounding geometry. Predict overlap and a near-involutive correspondence. Freeze that branch when computing signed height differences. Train with synthetic crops, known template pairs, edit invariance and sign reversal under side exchange. Compare rigid reflection, nonrigid ICP and an unmasked network. Score correspondence drift, recovered edit energy and false matches in missing regions. Transfer to real meshes with artificial holes.

**Headline target.** Preserve more signed relief than flexible matching at equal correspondence error. **Risk.** A fixed template can win by ignoring anatomy. Hold out twisted shapes and independently vary waist and shoulder proportions.

## 5. One photo, two opposite answers
**N 5 · F 4 · CVPR**

**Hypothesis.** A single view can admit opposite surface contrasts within phone noise. The contribution is an explicit pair of explanations and the shortest camera displacement that separates them.

**Prior and gap.** [Recent Trends in Inverse Rendering](https://onlinelibrary.wiley.com/doi/10.1111/cgf.70592) reviews coupled geometry and appearance ambiguity. Specialize this to a signed decision and quantify when an extra view breaks the ambiguity. Unlike #2, the bottleneck is the image itself.

**Method and experiment.** Optimize two smooth surfaces with opposite contrast under shared texture and bounded low-order light. Start with shared light, then relax one nuisance at a time. Keep silhouettes fixed. For simulated Gaussian image noise with covariance Σ, compute d² = ΔIᵀΣ⁻¹ΔI. For two equally likely fixed renders with common covariance, optimal error is Φ(−d/2), where Φ is the standard normal CDF. Sweep baseline and stack observations with their joint covariance. Use real footage to estimate plausible residuals and test predicted separating views. Compare a one-frame student and stereo.

**Headline target.** Exhibit plausible pairs near chance frontally but separable beyond a small measured arc. **Risk.** Free texture makes this vacuous. Report the shared-appearance subset first. The bound applies only to the stated pair and noise model. One successful pair gives a worst-case example, never population prevalence.

## 6. Adapt without flattening
**N 4 · F 3 · ECCV**

**Hypothesis.** Test-time refinement can improve reprojection by shrinking genuine relief. Regularize the derivative of the reconstruction with respect to controlled edits.

**Prior and gap.** [AdaVGGT](https://arxiv.org/abs/2612.03732) already offers self-supervised adaptation. The new objective is local response preservation.

**Method and experiment.** Render small paired edits around the initial mesh. Fit a tiny depth residual head using real multiview tracks and synthetic finite-difference response targets. Compare frozen inference, track-only refinement and weight anchoring on unseen edits and withheld real views. Include flat controls.

**Headline target.** Improve signed gain without increasing spurious relief on flat surfaces. **Risk.** The head could recognize the renderer. Hold out all test materials and use a second rasterizer.

## 7. Where did the hump go? Follow the splats
**N 4 · F 3 · SIGGRAPH Asia**

**Hypothesis.** View-dependent color can mimic parallax from subtle relief. Allocate appearance capacity according to which geometric modes the images actually constrain.

**Prior and gap.** [2D-SuGaR](https://arxiv.org/abs/2605.00569) targets accurate surface extraction. Here the output includes a map of where appearance can substitute for geometry.

**Method and experiment.** Initialize surface disks on the mesh. For each patch compare image Jacobians for normal displacement and color coefficients. Penalize only color updates parallel to the displacement response. Compare standard splats, diffuse-only disks and uniform regularization on relit synthetic backs and static phone arcs. Plot signed recovery versus held-out rendering error.

**Headline target.** Recover geometry at equal image quality where unrestricted color hides it. **Risk.** Real highlights need angular color. Reject poorly conditioned patches and test glossy simulations separately.

## 8. Bend as a load test
**N 5 · F 2 · MICCAI**

**Hypothesis.** The sequence in which surface regions become asymmetric during flexion contains information discarded by the final pose. Predict the response curve as a function of bend phase.

**Prior and gap.** [Image-guided shape from template](https://openaccess.thecvf.com/content/ICCV2025/papers/Tran_Image-Guided_Shape-from-Template_Using_Mesh_Inextensibility_Constraints_ICCV_2025_paper.pdf) constrains deformation. Target the onset and migration of signed relief.

**Method and experiment.** Requires actual bending footage. Track skin features and background separately, fit a low-rank deforming shell anchored at the final mesh and index time by torso inclination where visible. Simulate identical endpoints with different deformation schedules. Compare linear interpolation and per-frame fits on onset error and withheld tracks.

**Headline target.** Distinguish equal-endpoint motions from sparse intermediate frames. **Risk.** Camera orbit and bending may be inseparable. If footage is static, keep this simulation-only or drop it. Never interpret skin tracks as vertebral motion.

## 9. Can a second posture resolve the skeleton?
**N 4 · F 3 · MICCAI**

**Hypothesis.** Changing posture may separate a simulated internal rotation from soft-tissue thickness better than adding cameras at the same posture.

**Prior and gap.** [SKEL](https://skel.is.tue.mpg.de/) couples skin and skeleton. Extend the notes’ single-pose inverse question into experimental design over poses.

**Method and experiment.** Drive a coarse rib proxy and elastic skin shell with a few rotation and lateral-offset modes. Differentiate surface positions, project out tissue and alignment nuisance directions, then rank pose pairs by smallest remaining singular value. Compare standing plus bent, two bend depths and equal-budget extra views. Check local predictions with nonlinear multi-start fits under a different stiffness law. Real meshes supply masks and shape ranges only unless paired postures exist.

**Headline target.** Identify a mode recoverable only across postures and one that remains ambiguous. **Risk.** Sharing tissue parameters can manufacture certainty. Repeat with pose-specific slack and report model dependence.

## 10. A wind tunnel for asymmetric avatars
**N 4 · F 4 · 3DV**

**Hypothesis.** Algorithms trained on one deformation mechanism may learn its rendering signature. A benchmark should hide entire mechanisms at test time.

**Prior and gap.** [SMPL and SKEL](https://smpl.is.tue.mpg.de/) provide body parameterizations. The contribution is a factorial intervention suite with independent surface, appearance and camera controls.

**Method and experiment.** Generate bent procedural torsos with three edit engines including spline offsets, twisted cross-sections and an elastic cage. Cross side, texture, lighting, motion blur and orbit direction. Release seeds, masks, exact displacement fields and scoring scripts. Compare stereo, VGGT and a small depth network on random versus engine-held-out splits. Match crop distributions to private footage.

**Headline target.** Reveal a method ranking reversal on an unseen mechanism. **Risk.** Simulation may lack convincing anatomy. Publish as a geometry challenge. Skip diffusion unless pixel realism improves without changing known geometry.

## 11. Teach the photo when to ask for video
**N 3 · F 4 · WACV**

**Hypothesis.** A single frame may suffice for broad displacement while local torsion needs parallax. Predict which surface coefficients need a second view.

**Prior and gap.** [VGGT](https://arxiv.org/abs/2503.11651) supports variable view counts. Distill a conditional acquisition decision for each descriptor.

**Method and experiment.** Train a mobile encoder on rendered fields and confidence-weighted full-orbit pseudo-labels. Gate a two-frame branch using predicted error reduction. Compare one, two and always-many views at equal average cost. Test synthetic truth, real teacher agreement and transferred gates under relighting.

**Headline target.** Match fixed two-view performance at fewer average frames. **Risk.** Teacher shortcuts propagate. Reverse texture cues and evaluate on independent geometry.

## 12. Send the difference, keep the body
**N 4 · F 3 · PETS**

**Hypothesis.** A coarse signed field could retain localization while exposing less body shape than a textureless mesh. Asymmetry itself may still identify people.

**Prior and gap.** [Mirrored depth analysis](https://link.springer.com/article/10.1007/s00586-025-09340-8) motivates the representation. Optimize its disclosure cost explicitly.

**Method and experiment.** Encode only quantized bilateral coefficients and support masks locally. Compare with depth thumbnails, full geometry and scalar indices at equal localization error. On independent synthetic sessions vary posture and appearance, then measure identity linkage and symmetric-shape reconstruction. Use real cross-session testing only if separately authorized repeats exist.

**Headline target.** Lower linkage at fixed utility and expose which coefficients leak most. **Risk.** Weak attacks exaggerate protection. Include nearest-neighbor and trained decoders. No anonymity guarantee or real privacy claim from simulated sessions.

## 13. A back scan in a few kilobytes
**N 3 · F 4 · ACM Multimedia**

**Hypothesis.** Under limited bandwidth, a second low-resolution oblique silhouette may be worth more than additional frontal image detail.

**Prior and gap.** [FisherRF](https://arxiv.org/abs/2311.17874) prices view information. Jointly allocate transmitted bits across view, region and modality.

**Method and experiment.** Replay phone videos through a byte-limited encoder. Choose between contour chains, sparse track coordinates and compressed patches using expected reduction in signed-field error per byte. Compare JPEG keyframes and compressed video including metadata and local compute. Test packet loss, blur and synthetic ground truth.

**Headline target.** Match keyframe accuracy at one quarter the bytes on a specified device. **Risk.** Local tracking may dominate energy. Report timing and memory, and avoid deployment claims without device tests.

## 14. A report that changes sides correctly
**N 3 · F 5 · Findings of ACL**

**Hypothesis.** A description of a surface should change predictably after reflection, local edits or removal of evidence. Those operations supply automatic tests for grounded language.

**Prior and gap.** A deterministic template over [height-difference maps](https://link.springer.com/article/10.1007/s00586-025-09340-8) is the strongest simple comparator. Target interactive spatial questions with executable evidence for each clause.

**Method and experiment.** Give a local language model a small query language for patches, side, support and signed integrals. Execute queries and attach region IDs. Generate mirrored, cropped and conflicting examples from meshes. Compare free VLM answers, templates and verified programs on held-out question compositions, side flips, unsupported claims and abstention.

**Headline target.** Approach template factuality while answering unseen combinations. **Risk.** Synthetic questions can be trivial. Add independently written questions and keep all output descriptive, excluding diagnosis.

## 15. Swap the hump, keep the person
**N 4 · F 4 · Symposium on Geometry Processing**

**Hypothesis.** An asymmetry can be transported between differently proportioned backs if represented as a relative change in cross-sectional shape. This enables controlled experiments on whether an algorithm depends on who carries the deformation.

**Prior and gap.** [EchoMatch](https://openaccess.thecvf.com/content/CVPR2025/papers/Xie_EchoMatch_Partial-to-Partial_Shape_Matching_via_Correspondence_Reflection_CVPR_2025_paper.pdf) addresses correspondence. Transfer a signed deformation while preserving the recipient’s bilateral mean.

**Method and experiment.** Build longitudinal coordinates and normalize each section by local width. Transfer odd normal offsets with an elastic solve constraining mean shape and boundaries. Compare Cartesian copying and template warping on known synthetic transplants, round trips and real donor–recipient grids. Measure distortion and variance of model response by recipient.

**Headline target.** Preserve signed moment and location across extreme proportion changes. **Risk.** Correspondence lacks anatomical truth. Restrict claims to geometric transport and mask missing sections.

## 16. When two humps cancel
**N 4 · F 5 · 3DV**

**Hypothesis.** Opposing lobes can disappear in a global integral while remaining distinct across spatial scales. Their birth, merger and disappearance form a compact description of organization.

**Prior and gap.** [Mirrored height maps](https://link.springer.com/article/10.1007/s00586-025-09340-8) give the input. Construct a signed multiscale graph that records where opposite features coexist.

**Method and experiment.** Diffuse the signed field on the observed mesh with masked boundaries. Track positive and negative excursion components separately over thresholds and scales. Encode persistence, longitudinal order and overlap. Compare scalar indices, wavelets and dense-map retrieval on synthetic equal-volume arrangements and edited real meshes. Test whether nearest neighbors retain lobe order under cropping.

**Headline target.** Recover arrangements that global scores collapse while using fewer coefficients than dense retrieval. **Risk.** Holes create long-lived components. Censor boundary-touching features and report coverage.

## Final five and decision rule

| Rank | Paper | N / F | Why spend the quarter here |
|---|---|---|---|
| 1 | Does VGGT prefer a symmetric world? | 5 / 5 | A controlled interaction distinguishes two competing explanations. It travels to other object classes. |
| 2 | Same score, different backs | 5 / 5 | Strongest mesh-only choice. A constructive counterexample leads directly to a better descriptor. |
| 3 | The next frame that settles the sign | 4 / 5 | Clear algorithm, strong cheap baselines and a useful offline demo from existing clips. |
| 4 | A mirror that cannot erase the difference | 4 / 4 | Best learning contribution if partial overlap and registration dominate. Synthetic edits provide dense supervision. |
| 5 | One photo, two opposite answers | 5 / 4 | Strongest theory plus visual demonstration. Its impact depends on credible appearance constraints. |

**Weeks 1–2.** Pilot #1 on three base shapes, three widths, two baselines and the four sign patterns. Verify unit gain through an oracle depth path. Run the unrelated-patch control before scaling. In parallel, try one #2 collision with the exact index implementation. If the gain interaction disappears under controls and uncertainty is too large for a useful null result, switch to #2. If the bottleneck is limited angular coverage, prefer #3.

**Weeks 3–8.** Commit to one paper. Freeze splits and tolerances, finish the strongest baseline, then add the second model or adversarial re-optimization. Reserve the last two weeks of this block for held-out mechanisms and real footage.

**Weeks 9–12.** Reproduce figures from seeds, inspect failures by base shape, document excluded regions and prepare a procedural release. Lead with the paired visual intervention. Keep the scope narrow enough that a reader can tell exactly which conclusion survives without any clinical labels.

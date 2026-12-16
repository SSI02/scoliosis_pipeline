# Automatic Back Landmark Detection and One-Shot 3D Scoliosis Screening Pipelines

Research context: the team's pipeline is smartphone video -> VGGT reconstruction -> mesh -> manual 4-landmark alignment to an SMPL-X Adam's-forward-bend template -> asymmetry indices. They have only unlabeled bare-back meshes.

Method note: this session could search the web but could not fetch full texts, because arxiv.org, ncbi.nlm.nih.gov, link.springer.com and biorxiv.org were blocked by the network allowlist. The findings below come from search-result abstracts and snippets. Numbers should be checked against the full papers before being cited in a manuscript. Claims from background knowledge that this session did not verify are marked "(unverified)" and placed under Inferences or Gaps.

## Q1. Prior work on automatic back landmarks (C7/VP, sacral dimples/PSIS, scapulae, midline) from surface topography

### Takeaway
Classical rasterstereography (Drerup & Hierholzer 1987; DIERS formetric) finds the vertebra prominens (VP), the left and right lumbar dimples (over the PSIS) and the sacrum point automatically, using surface curvature. Commercial systems still use these methods. The learning-based work is thin: one depth-image CNN preprint (n=105), one geometric/Voronoi method (2012), and one thesis reporting about 5 mm landmark error. None of it uses smartphone photogrammetry meshes, and none uses forward-bend posture.

### Cited Findings
- **Drerup B, Hierholzer E (1987), J Biomech 20:961-970**, "Automatic localization of anatomical landmarks on the back surface and construction of a body-fixed coordinate system." The method locates the vertebra prominens, the PSIS dimples and the sacrum point from their characteristic surface curvature. It builds on Frobin & Hierholzer's 1982 paper "Analysis of human back shape using surface curvatures" (J Biomech). — [citation record](https://data.zhenzhi.com/details/1/993188203); [Frobin & Hierholzer 1982](https://doi.org/10.1016%2F0021-9290%2882%2990059-8)
- The rasterstereography literature reports landmark/surface accuracy of up to about ±1 mm. This figure comes from a citing review, not an independent benchmark. — [PMC3720906](https://pmc.ncbi.nlm.nih.gov/articles/PMC3720906)
- In the curvature method (Gaussian/mean curvature or Koenderink shape index), the dimples appear as concave "cup" regions and the VP as a convex region. A 2017 appraisal of the DIERS method shows automatically localized VP and dimples. In that study the technician *confirmed* that the VP lay within the convex region, so a human still checks the automatic landmarks in practice. — [Scoliosis & Spinal Disorders 2017, fig. 2](https://scoliosisjournal.biomedcentral.com/articles/10.1186/s13013-017-0134-y/figures/2)
- **Michoński et al. (2012), J Biomed Opt 17(5):056015**, "Automatic recognition of surface landmarks of anatomical structures of back." The method is non-learning: it combines surface curvature with a Voronoi diagram built over mean geometric relations between landmarks, so no palpation is needed. — [JBO](https://spiedigitallibrary.org/journals/journal-of-biomedical-optics/volume-17/issue-5/056015/Automatic-recognition-of-surface-landmarks-of-anatomical-structures-of-back/10.1117/1.JBO.17.5.056015.pdf)
- **Delgarmi et al. (2021, bioRxiv preprint)**, "Automatic Landmark Detection of Human Back Surface from Depth Images via Deep Learning." The CNN takes Kinect depth images and has two branches, one predicting landmark positions and one predicting affinity between paired landmarks (a part-affinity-field / OpenPose-style design). Landmarks include C7 and the PSIS. The dataset is 105 subjects, the backbone is ResNet-152, and augmentation was needed because data were scarce. The method needs fully labeled data. This session could not retrieve the accuracy numbers. — [bioRxiv](https://www.biorxiv.org/content/10.1101/2021.02.04.429842.full.pdf)
- **PolyU thesis (undated in results):** proposes back feature points and a deep network on point clouds. It reports a mean landmark-extraction error of about 5 mm and a Cobb-angle estimation error of about 3°. — [PolyU thesis](https://theses.lib.polyu.edu.hk/bitstream/200/13506/3/7960.pdf)
- Formetric/DIERS reliability depends on these automatic landmarks:
  - Intra/inter-day ICC was 0.971 for trunk length (VP to sacrum point), 0.963 for kyphotic angle and 0.958 for lordotic apex. The best results came when VP and sacrum markers were placed. — [Intra- and Interday Reliability of Spine Rasterstereography, 2013](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3684097/)
  - Over 4 sessions in 1 week (n=20), ICC was 0.71-0.95 for side deviation and scoliosis angle, and 0.65-0.92 for vertebral rotation and pelvis parameters. Between-week values were lower than same-day values. — [Eur Spine J 2014](https://link.springer.com/doi/10.1007/s00586-014-3664-5)
- Deep learning on rasterstereographic data has also produced a negative result. Overall accuracy for classifying scoliosis severity was 59%, and the authors concluded that rasterstereography is not a valid alternative to radiographs. — [Eur Spine J 2023](https://link.springer.com/10.1007/s00586-023-08052-1)
- A 2023 survey states that research on point-cloud processing for scoliosis is "still limited". — [Intelligent Scoliosis Screening and Diagnosis: A Survey, arXiv 2310.08756](https://arxiv.org/pdf/2310.08756)

### Inferences
- Curvature-based landmarks are a strong zero-label baseline for the team. On a VGGT mesh, compute the shape index and curvedness at several smoothing scales:
  - **Sacral/PSIS dimples:** paired concave cups placed symmetrically about the midline in the lower back.
  - **VP:** the most prominent convex point near the top of the spinal furrow.
  - **Spinal midline:** a valley line (minimum-curvature ridge) between the paraspinal muscles. A further option is the symmetry line that minimizes left-right asymmetry.
- Photogrammetric meshes are noisier than structured-light scans, so expect to need heavier smoothing (for example, Taubin smoothing or a fitted RBF/implicit surface) before computing curvature.
- In forward bend, the curvature pattern differs from standing. The lumbar furrow flattens and the dimples may stretch out, and the classical method was designed for standing posture. Curvature heuristics therefore need to be re-tuned. Alternatively, landmarks could be captured from a short standing segment of the same video.
- Scapular inferior angles have no standard automatic detector in the sources found here. In forward bend the scapulae protract, and their surface signature is weak.

### Gaps
- This session found no published accuracy (in mm) for the automatic VP or dimple localization of Drerup-Hierholzer/DIERS against palpated or radiographic ground truth. Search Drerup's later papers, for example "Drerup 2014 rasterstereographic measurement of scoliotic deformity", in a full-text database.
- This session could not retrieve accuracy numbers for Delgarmi 2021.
- This session found no paper that detects landmarks automatically on smartphone or photogrammetric back meshes, or in forward-bend posture.

## Q2. General 3D mesh/point-cloud landmark methods usable with few or no labels

### Takeaway
With zero labels, the realistic options are, in order:
1. Template/body-model registration followed by landmark transfer (the team's SMPL-X template already carries landmarks).
2. Training-free foundation-feature correspondence: Diff3F, or DINOv2 features rendered and back-projected. A landmark clicked once on the template, or on a single reference mesh, can then be matched onto every new mesh.
3. Unsupervised dense correspondence: 3D-CODED, or deep functional maps.

Heatmap regression (PointNet++/DGCNN) needs tens to hundreds of labeled scans. A 105-subject dataset was considered "scarce" in the Delgarmi preprint. Self-supervised keypoints (KeypointDeformer) find consistent points, but those points carry no anatomical meaning.

### Cited Findings
- **Diff3F (Dutt, Muralikrishnan, Mitra; CVPR 2024).**
  - **How it works:** gives untextured meshes and point clouds semantic features with no training or optimization. It renders depth and normal maps from multiple views, conditions Stable Diffusion with ControlNet on them, and aggregates the intermediate diffusion and DINO features back onto the surface.
  - **Evaluation:** SHREC'19, SHREC'20 and TOSCA, with reliable correspondence across isometric and non-isometric shapes.
  - **Labels needed:** zero.
  - — [arXiv 2311.17024](https://arxiv.org/html/2311.17024v2); [CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/html/Dutt_Diffusion_3D_Features_Diff3F_Decorating_Untextured_Shapes_with_Distilled_Semantic_CVPR_2024_paper.html)
- **Surface-Aware Distilled 3D Semantic Features (2025)** distills Diff3F-like features into a 3D network. A contrastive loss separates geodesically distant points, which fixes symmetric-part confusion, and the paper reports gains in low-data regimes. — [arXiv 2503.18254](https://arxiv.org/html/2503.18254v2)
- **DINOv2 lifted to 3D.**
  - **AffordGen (2026):** pose-normalizes each mesh, renders RGB-D views, runs DINOv2 on each view, and transfers a source keypoint to the target as a weighted average of nearby target vertices. This is effectively one-shot keypoint transfer. — [arXiv 2604.10579](https://arxiv.org/pdf/2604.10579)
  - **Multiview Equivariance (2024):** DINOv2 is the most multi-view-consistent of the ViTs tested, and a small fine-tune improves 3D correspondence. — [arXiv 2411.19458](https://arxiv.org/pdf/2411.19458)
  - **DINeMo (2025):** reports that raw DINO matches often **confuse left and right**. — [arXiv 2503.20220](https://arxiv.org/html/2503.20220v2)
  - **"Geometry Matters" (2026):** uses geodesic distance to filter DINOv2 pseudo-labels. — [arXiv 2605.30093](https://arxiv.org/html/2605.30093)
- **3D-CODED (Groueix et al., ECCV 2018).** Learns to deform a single template mesh onto an input point cloud, which yields correspondences. It needs only the template and a reconstruction loss, with no labels. It was trained on synthetic SMPL humans and works on real scans with noise and holes. — [project page](https://imagine.enpc.fr/~groueixt/3D-CODED/index.html); [arXiv 1806.05228](https://ar5iv.labs.arxiv.org/html/1806.05228)
- **Deep functional maps.**
  - **Litany et al. 2017:** supervised. — [arXiv 1704.08686](https://arxiv.org/pdf/1704.08686)
  - **Unsupervised variants:** Halimi et al. (CVPR 2019) and Roufosse et al. (2018/19), which use an isometry-preservation loss. — [Halimi CVPR 2019](https://arxiv.org/pdf/1812.02415); [Roufosse et al.](https://geometry.stanford.edu/lgl_2024/papers/hlrbk-cvpr-19/hlrbk-cvpr-19.pdf)
  - **NeuroMorph (CVPR 2021):** fully unsupervised correspondence plus interpolation. — [CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/papers/Eisenberger_NeuroMorph_Unsupervised_Shape_Interpolation_and_Correspondence_in_One_Go_CVPR_2021_paper.pdf)
- **KeypointDeformer (Jakab et al., CVPR 2021 oral).** Unsupervised 3D keypoint discovery, learned by deforming a source shape to a target. It uses a PointNet encoder on 1024 points, was trained on ShapeNet with no annotations, and has public code. Its keypoints are consistent within a category but are not named anatomical landmarks. — [CVF](https://openaccess.thecvf.com/content/CVPR2021/html/Jakab_KeypointDeformer_Unsupervised_3D_Keypoint_Discovery_for_Shape_Control_CVPR_2021_paper.html); [GitHub](https://github.com/tomasjakab/keypoint_deformer)

### Inferences
- **Recommended zero-label recipe:** "click once, transfer everywhere."
  1. Place C7, the two PSIS dimples and the midline on the SMPL-X template, or on one carefully chosen real back mesh.
  2. Compute Diff3F or rendered-DINOv2 per-vertex features on every mesh.
  3. Take the nearest-neighbor feature match for each landmark.
  4. Refine with geometric priors: snap the dimples to local curvature minima and the VP to a convexity maximum, and enforce bilateral symmetry.

  Because DINO confuses left and right, use symmetry and the template's frame (for example from VGGT camera poses, or the head and pelvis direction) to resolve the L/R PSIS. This also reduces the risk described next.
- **Main risk of transfer:** registering to a symmetric template biases the result toward symmetry. A deformable registration can "absorb" the rib hump. Landmarks should therefore anchor only a rigid or similarity alignment. Compute asymmetry on the raw mesh, never on the fitted template.
- **Bootstrapping to a supervised detector:** a small heatmap network (PointNet++/DGCNN/Point Transformer) can be trained on pseudo-labels from steps 1-4, after a quick human audit of about 20-50 meshes. The pseudo-label count is a design guess; no source here gives a validated minimum.

### Gaps
- No sources were found on Skeleton Merger, or on how many labels heatmap regression needs for few-shot landmarks on human torsos.
- No sources were found that benchmark Diff3F or DINOv2 transfer specifically on bare human backs, which are smooth and low in texture. The expected accuracy (in mm) for the VP and dimples is unknown.

## Q3. Fitting SMPL/SMPL-X to partial scans (forward-bend, back-only)

### Takeaway
SMPL-X fitting to partial, noisy point clouds is an active area. SegFit (2025) segments body parts first and then fits in two stages, which avoids the multi-restart fragility of SMPLify-X. Two cautions apply. A back-only view constrains pose poorly; the arms, head and legs are missing or foreshortened in forward bend. And SMPL-family shape spaces were learned from non-scoliotic bodies, so they cannot represent rib humps faithfully.

### Cited Findings
- **SegFit (Lascheit et al., 2025)**
  - **How it works:** first assigns per-point body-part labels, then fits SMPL-X in two stages: initial pose and orientation from part centroids, then global refinement.
  - **Results:** more robust convergence than SMPLify-X without multiple restarts, evaluated on EgoBody partial/noisy point clouds.
  - **Prior work cited:** PTF, which fits SMPL to point clouds using local geometric features.
  - — [arXiv 2504.03602](https://arxiv.org/html/2504.03602v1)
- **Proteus (2026 preprint)** distills optimization-based registration into a feed-forward generator. Conditioned on an initial SMPL-X estimate, it aligns SMPL-X-D to raw, possibly partial point clouds and completes the occluded regions. — [arXiv 2611.40830](https://arxiv.org/pdf/2611.40830)
- **AGORA** fits SMPL-X to scans using separate skin and clothing energy terms. — [arXiv 2104.14643](https://arxiv.org/pdf/2104.14643)
- **Limits of SMPL for scoliosis.**
  - A patent notes that SMPL and SCAPE assume all humans deform alike with pose, which is "decidedly not true" for scoliotic subjects. It proposes body-type parameters learned from pathologic subjects. — [USPTO 12016697](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12016697)
  - A 2025 paper fits a skeletal model inside SMPL for scoliosis, first converting SMPL to a watertight mesh. — [arXiv 2502.07844](https://arxiv.org/pdf/2502.07844)
  - SMPL fitted to a CT body surface had a chamfer error of about 15.8 mm. — [arXiv 2607.02156](https://arxiv.org/pdf/2607.02156)
- A 2022 study fitted a deformed spine model into a body-scanner torso image by visually aligning cross-sections. — [Frontiers Bioeng 2022](https://frontiersin.org/articles/10.3389/fbioe.2022.945461/full)

### Inferences
- **Robust automatic alternative to the 4 manual landmarks:**
  - (a) Initialize the global orientation from VGGT camera poses (the subject faces away from the camera) plus PCA of the back point cloud.
  - (b) Restrict SMPL-X fitting to back-surface vertices (a fixed vertex mask on the template) using a one-sided chamfer from the scan to the template.
  - (c) Strongly regularize pose toward the forward-bend template pose, and fix or tightly prior the shape parameters.
  - (d) Use Diff3F/DINO or curvature landmarks as soft correspondence terms.
- **Scale:** the fit also resolves scale, which VGGT output lacks; VGGT reconstructs only up to scale.
- **Keep alignment rigid:** treat the fitted SMPL-X only as a coordinate frame (sagittal plane, spinal axis), not as the measurement surface.

### Gaps
- No published SMPL-X fitting to forward-bend back-only scans was found, and no accuracy for SMPL-based frames versus palpated landmarks in scoliosis.

## Q4. One-shot / feed-forward reconstruction and end-to-end smartphone scoliosis apps

### Takeaway
Feed-forward multi-view models (VGGT, π3) now produce cameras and pointmaps from video in about one second, which removes SfM and post-optimization. Smartphone and tablet 3D-scan apps for scoliosis now have clinical validations from 2025-26, including fully automatic Cobb prediction from a 30-45 s phone video. Direct-from-surface deep regression (Kokabu, depth sensor) reaches a mean absolute error of about 4° for Cobb. A one-run pipeline is therefore feasible. Validated regression of SMPL-X or asymmetry metrics *directly* from video has not been published.

### Cited Findings
- **VGGT (Wang et al., CVPR 2025, Best Paper).**
  - **What it does:** a feed-forward transformer that takes 1 to hundreds of views and outputs camera intrinsics and extrinsics, depth maps, pointmaps and 3D tracks in under 1 s. It uses a DINO patch tokenizer with alternating frame-wise and global attention.
  - **Comparison:** outperforms DUSt3R and MASt3R, which need iterative post-optimization.
  - **Code:** public, facebookresearch/vggt.
  - — [arXiv 2503.11651](https://arxiv.org/abs/2503.11651); [project](https://vgg-t.github.io)
- **π3 (ICLR 2026, arXiv 2507.13347).**
  - **What it does:** permutation-equivariant, with no reference view. It predicts affine-invariant poses and scale-invariant local pointmaps, and accepts single images, video or unordered sets.
  - **Results:** reports state-of-the-art pose, depth and pointmap accuracy. An upgraded model, Pi3X, has been released.
  - **Licensing:** **weights are CC BY-NC 4.0 (non-commercial)**; code is BSD-3.
  - — [arXiv](https://arxiv.org/html/2507.13347v2); [GitHub](https://github.com/yyfz/Pi3)
- **Smartphone video 3D scan with automatic Cobb prediction (Spine Deformity, 2026).**
  - **Protocol:** a 30-45 s video on a regular smartphone, standing and forward-bending. The software automatically corrects for hip flexion.
  - **Validation:** single center, n=125, against radiographs with a blinded surgeon reading the Cobb angle. The authors report "high validity", particularly in mild to moderate AIS.
  - **Not verified here:** exact metrics.
  - — [Spine Deform 2026](https://link.springer.com/article/10.1007/s43390-026-01282-5)
- **Mobile-device (iPad Pro) 3D scanning versus scoliometer (Spine Deformity, 2025, n=258).** A 3D-scan-based model outperformed a scoliometer-based model by AIC. Correlation between 3D and radiographic ATR-related measures was r = 0.64 for both lumbar and thoracic. — [PMC11893700](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11893700/)
- **Scoliosis Assessment App (multicenter prospective, Spine Deformity 2025).** Uses phone optical sensors to capture a 3D torso scan in forward bend, and outputs the probability of clinically significant scoliosis. This session could not retrieve its accuracy. — [Spine Deform 2025](https://link.springer.com/article/10.1007/s43390-025-01062-7)
- **SpineScan3D (handheld scanner paired with a smartphone app).** Reliable and valid for trunk rotation, comparable to a Scoliometer. — [PMC10587198](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10587198/)
- **Scolioscreen (Erasmus MC, Eur Spine J 2021/22).** A smartphone in a casing used as a scoliometer. Pearson r versus Scoliometer was 0.92 when used by parents and 0.97 when used by a surgeon. — [PubMed 34008090](https://pubmed.ncbi.nlm.nih.gov/34008090/)
- **Kokabu et al. (Spine J 2021).** A 3D depth sensor plus deep learning predicts Cobb with MAE 4.0° and RMSE 5.4°. Accuracy was 94% for detecting Cobb ≥10° and 89% for ≥20°. Earlier work from the same group found an asymmetry-index-to-Cobb correlation of r = 0.88; deep learning raised it to 0.91. A 2023 follow-up (n=100) studied the effect of clothing. — [PubMed 33540125](https://pubmed.ncbi.nlm.nih.gov/33540125/); [JCM 2023](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9867485/); [survey](https://arxiv.org/pdf/2310.08756)
- **Fringe projection plus multi-task CNN (2025).** Forward-bend Cobb correlation r = 0.94, about 3.3 s from scan to prediction. The input is a 256×256 map of back surface minus its mirror image, i.e. an asymmetry map. Optical screening systems are approved as medical devices in Japan. — [Spine Deform 2025](https://link.springer.com/article/10.1007/s43390-025-01270-1); [Eur Spine J 2025](https://link.springer.com/article/10.1007/s00586-025-09340-8)

### Inferences
- **A one-run pipeline is achievable:**
  1. Video frames.
  2. VGGT or π3 pointmaps and cameras. Check the license: π3 weights are non-commercial, and the VGGT license should also be checked.
  3. Automatic person/back masking, for example SAM-style or VGGT confidence thresholding.
  4. Mesh or direct point-cloud processing.
  5. Automatic frame estimation: SMPL-X fit (Q3) plus zero-label landmarks (Q1/Q2).
  6. Mirror-difference asymmetry map and indices.

  Stages 5-6 can be made learning-free, which matters because the team has no labels.
- **Mirror-difference map:** used by the fringe-projection study. It is a natural landmark-light representation; it needs only a sagittal symmetry plane, which can be found by maximizing the overlap of the mesh with its reflection.
- **Direct regression of metrics from video:** would need paired labels (radiographs or reference scans), which the team lacks. It is a later-stage option.

### Gaps
- Headline metrics (MAE, AUC, sensitivity/specificity) of the 2026 smartphone-video study and the Scoliosis Assessment App could not be retrieved, because springer.com was blocked.
- No paper found evaluates VGGT, DUSt3R or MASt3R reconstructions of human backs for metric accuracy.

## Q5. Evaluation protocols when no ground truth exists

### Takeaway
Without radiographs, use reliability and agreement designs. Compare automatic landmarks with several human raters' clicks; human-versus-human variability sets the acceptable error. Measure repeatability across repeated captures (test-retest) with ICC chosen and reported per Koo & Li (2016), plus SEM/SDC and Bland-Altman limits of agreement. The formetric literature gives a template: same-day, between-day and between-week ICCs.

### Cited Findings
- **Koo & Li (2016), J Chiropr Med 15(2):155-163.** There are 10 ICC forms. Report the model, type and definition, and the software used. Correlation alone is not reliability. — [PMC4913118](https://pmc.ncbi.nlm.nih.gov/articles/4913118)
- **Updated ICC guidelines (ten Hove, Jorgensen, van der Ark).** Argue that raters should seldom be treated as fixed. — [VU research portal](https://research.vu.nl/en/publications/updated-guidelines-on-selecting-an-intraclass-correlation-coeffic/)
- **Formetric reliability designs** (repeated scans same-day, between-day, between-week; ICC per parameter) — see the 2013/2014 studies in Q1. A 2020 study of 40 parameters in adults without postural deformities stressed SEM and SDC (smallest detectable change) for tracking. — [PMC7040381](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7040381/)
- **Automated topographic analysis in AIS (2022)** reported intra- and inter-rater ICC > 0.90. — [Spine Deform 2022](https://link.springer.com/content/pdf/10.1007/s43390-022-00505-9.pdf)

### Inferences
Suggested protocol for the team:
1. **Landmark agreement:** 2-3 raters click C7, PSIS-L, PSIS-R and the midline on the same meshes, twice, at least 1 week apart.
   - Report per-landmark Euclidean error (mm, after VGGT scale calibration).
   - Report inter-rater, intra-rater and auto-versus-mean-rater error. Count the automatic method acceptable if it falls within the inter-rater spread.
   - Report ICC(2,1) absolute agreement on coordinates and on the derived indices.
2. **Test-retest repeatability:** 3+ repeated videos per subject in one session (and on another day if possible). Report within-subject SD, SEM, SDC95 = 1.96·√2·SEM and ICC per asymmetry index. Use Bland-Altman to compare the fully automatic pipeline with the manual-landmark pipeline.
3. **Sensitivity analysis:** perturb the landmarks by the observed rater error and measure how much the asymmetry indices change. This shows how much landmark accuracy actually matters.
4. **Proxy ground truth:**
   - a scoliometer ATR on the same subjects (cheap and clinically accepted), or
   - a phantom or mannequin with known asymmetry, or
   - an iPhone LiDAR/TrueDepth scan for metric scale.

### Gaps
- This session's search did not retrieve a methods source specifically on Bland-Altman for surface-topography landmarks. The standard reference is Bland & Altman, Lancet 1986, which was not verified in this session.

# Validating and Publishing a Radiograph-Free, Forward-Bend Back-Mesh Scoliosis Screening Method (VGGT -> mesh -> asymmetry indices -> SSI)

Research note. Method caveat: in this session WebFetch was blocked for PMC/NCBI/medRxiv (DNS not allowed), so most findings come from search-result snippets and abstracts, not full texts. Numbers below should be checked against the primary papers before citing. Anything without a source is in "Inferences" or "Gaps".

## Q1. Validation without radiographs (test-retest, inter-device, phantoms, Scoliometer ATR, commercial scanners): how prior surface-topography papers did it and what sample sizes they used

### Takeaway
Prior surface-topography (ST) papers use four main designs. (1) Reliability on small cohorts, n of about 13 to 30, scanned repeatedly with ICCs. (2) Accuracy against inanimate references such as calibration boxes, mannequins or simulated rib humps measured with a metrology scanner. (3) Agreement with the Scoliometer ATR, where correlations with 3D measures are often only moderate (r about 0.35 to 0.44). (4) Diagnostic accuracy against Cobb angle, n of about 55 to 2,158. A radiograph-free paper can credibly report (1) to (3), but reviewers in clinical journals will treat Cobb as the reference standard. Without it, the claim must be framed as "reliability, technical validity and agreement with clinical proxies", not "diagnostic accuracy".

### Cited Findings
**Reliability designs and sample sizes**
- DIERS Formetric 4D reliability (Degenhardt et al., BioMed Res Int 2020): 30 participants over 1 week. ICCs were computed for stationary scans, scans with repositioning, and between days. Between days, ICC was excellent for 26 parameters, good for 10 and fair for 4. — [Degenhardt 2020, Wiley](https://onlinelibrary.wiley.com/doi/10.1155/2020/1796247)
- An ICC interpretation scale commonly used in these papers: <0.40 poor, 0.40–0.59 fair, 0.60–0.74 good, 0.75–1.0 excellent. A study with five investigators reported inter-observer ICCs of 0.918 (lateral deviation) to 0.988 (trunk length). — [Degenhardt 2020 (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC7040381/); [Formetric 4D Rasterstereography, Padulo 2014](https://onlinelibrary.wiley.com/doi/10.1155/2014/315041)
- Formetric validity is contested. One commentary argues it "cannot be considered validated but only reliable", while other papers claim concurrent criterion validity with X-ray. — [Reassessing accuracy/reproducibility of Diers formetric](https://www.researchgate.net/publication/275671181_Reassessing_the_accuracy_and_reproducibility_of_Diers_formetric_measurements_in_healthy_volunteers)
- NSite reproducibility study registered for a 510(k) submission: 13 patients, each scanned by three users. — [NCT05697939](https://clinicaltrials.gov/study/NCT05697939)
- NSite Scoliosis Assessment App (Spine Deformity 2025): inter-rater reliability 0.947 and intra-rater 0.865. Data came from two pediatric centers, Aug–Oct 2023. — [Spine Deformity 2025](https://link.springer.com/article/10.1007/s43390-025-01062-7)
- AI smartphone video-scan app (Bone & Joint Open 2026, prospective): clinic-versus-home inter-rater ICC was only 0.168, and only 51% of patients managed at least one successful home scan. The authors said it is "not yet a reasonable replacement for radiographs". This is a cautionary precedent for smartphone-video capture. — [Bone & Joint Open 2026](https://boneandjoint.org.uk/Article/10.1302/2633-1462.74.BJO-2026-0029.R1); [PubMed 41921982](https://pubmed.ncbi.nlm.nih.gov/41921982/)
- A COSMIN-based reliability meta-analysis of ST (BMC Musculoskelet Disord, 2026) included 11 studies: 6 case-control and 5 case series. — [ResearchGate](https://www.researchgate.net/publication/407276694_Reliability_of_surface_topography_for_scoliosis_assessment_a_systematic_review_and_meta-analysis_based_on_the_COSMIN_guideline)
- A systematic review of 18 ST studies (J Clin Med, vol. 11, 2022) found horizontal-plane measurements had good reliability but poor validity. Of 14 validity studies, 11 correlated ST with Cobb, with good-to-strong correlations for the ST scoliosis angle. — [MDPI JCM 2022](https://www.mdpi.com/2077-0383/11/23/6998)
- A 2025 meta-analysis of 23 studies (Arch Phys Med Rehabil) found the ST scoliosis angle and asymmetry index had sufficient criterion validity, supported by high-quality evidence. Responsiveness was inconsistent (very low quality), validity for vertebral rotation was limited, and correlations with PROMs were weak. — [ScienceDirect 2025](https://www.sciencedirect.com/science/article/abs/pii/S0003999325008718)

**Phantom / mannequin / known-geometry designs**
- Gorton, Young & Masso (Spine, 2012) ran a numeric validation using inanimate models (a calibration box and a mannequin). This was followed by a functional validation of sway/breathing effects and scan-to-scan variability in scoliotic and non-scoliotic volunteers. — [ResearchGate: Accuracy, Reliability, and Validity of a 3D Scanner for Torso Shape in IS](https://www.researchgate.net/publication/51736100_Accuracy_Reliability_and_Validity_of_a_3-Dimensional_Scanner_for_Assessing_Torso_Shape_in_Idiopathic_Scoliosis)
- A technical note (Med Eng Phys, 2018) compared four commercial 3D scanners against a metrology-grade reference using a simulated rib hump. Rib-hump measurements from all scanners were within clinical measurement variability (±4.9°) of the known values. — [Accuracy of 3D surface scanners for clinical torso and spinal deformity assessment](https://www.sciencedirect.com/science/article/abs/pii/S1350453318301693)
- A custom 3D body scanner (BioMed Res Int 2019) was tested on 17 patients and validated against 25 CT scans. It worked well for mild and moderate scoliosis, but severe cases needed further development. — [Roy et al. 2019](https://onlinelibrary.wiley.com/doi/10.1155/2019/4715720)
- A "digital twin of the analog scoliometer" (medRxiv 2023) computes a virtual ATR on 3D scans. It is a direct precedent for computing ATR-equivalents from a mesh. — [medRxiv 2023](https://www.medrxiv.org/content/10.1101/2023.11.30.23298978.full.pdf)
- A semi-automated cosmesis surface-metrics tool for AIS (Sci Rep 2023) was developed and validated for consistency and reliability. — [Sci Rep 2023](https://www.nature.com/articles/s41598-023-32614-4)

**Scoliometer ATR as a proxy**
- Mobile-device 3D scanning versus scoliometer (2025), with scans in upright and forward-bend positions: correlations of 3D lumbar and thoracic trunk-rotation measures with the scoliometer were only 0.35 and 0.44, while correlation with major-curve magnitude was 0.64. A prediction model from 3D measurements beat a model from scoliometer ATR at predicting scoliosis. — [PMC11893700](https://pmc.ncbi.nlm.nih.gov/articles/PMC11893700/)
- In the NSite study the scoliometer had 50% sensitivity and 89% specificity, versus 96.4% and 85.2% for the app (major curve ≥20°, n=55). — [PMC12227481](https://pmc.ncbi.nlm.nih.gov/articles/PMC12227481/)
- Photogrammetry versus scoliometer ATR (J Manipulative Physiol Ther 2020): excellent correlation, RMSE 3°. — [JMPT 2020](https://jmpt.kglmeridian.com/view/journals/ymmt/43/1/article-p50.xml)
- ATR correlates with CT-measured apical vertebral rotation at r = 0.574. — [MDPI JCM 2022 review](https://www.mdpi.com/2077-0383/11/23/6998) (snippet; primary study not identified)
- Ongoing trials compare a depth camera with scoliometer ATR and Cobb in about 80 participants (NCT06717568), and back height difference versus ATR (NCT06643104). — [NCT06717568](https://clinicaltrials.gov/study/NCT06717568); [NCT06643104](https://clinicaltrials.gov/study/NCT06643104)
- A time-of-flight (TOF) camera diagnostic accuracy study (Front Bioeng Biotechnol 2025): 94 AIS patients, 81 of whom also had forward-bend scoliometer measurements, both compared with major Cobb. — [Frontiers 2025](https://www.frontiersin.org/journals/bioengineering-and-biotechnology/articles/10.3389/fbioe.2025.1629872/xml)
- A smartphone inclinometer app used by parents detected trunk asymmetry reliably and accurately. This is a precedent for lay-user reliability designs. — [PMC9354306](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9354306/)

### Inferences
- **Recommended radiograph-free validation stack** (each part maps to prior designs):
  1. *Phantom accuracy:* 3D-print or sculpt a torso/back phantom with programmed rib humps and lateral offsets of known size (for example 0, 3, 5, 7, 10, 15 mm hump; 0–15° rotation). Reconstruct with VGGT from smartphone video and compare with a metrology/Artec reference scan, reporting C2C/Hausdorff error and the error of each index against the designed value. Models: Gorton 2012 and Med Eng Phys 2018.
  2. *Repeatability/reproducibility (test-retest):* about 30 participants (Degenhardt-size), 3 captures per session, 2 sessions, 2–3 operators, possibly 2 phone models. Report ICC(2,1)/ICC(3,1), SEM, MDC95 and Bland–Altman for HAI/SAI/hump indices and the SSI, following GRRAS-style reporting.
  3. *Inter-device agreement:* the same participants captured with smartphone video (VGGT), iPhone LiDAR and Artec/structured light, or DIERS if available. Use Bland–Altman and ICC on the indices, not only on geometry.
  4. *Clinical proxy:* agreement and correlation of hump/rotation indices with Scoliometer ATR (cutoffs 5° and 7°), and classification AUC for ATR ≥7°. Expect moderate r (prior 0.35–0.44), so framing should not rely on high r.
  5. If any Cobb angles exist (even retrospectively for a subset), report them. Without Cobb the work is a measurement-properties study (COSMIN framing), not a diagnostic-accuracy study.
- A sample of about 30 subjects for reliability and about 50–100 for ATR agreement matches published norms. Diagnostic-accuracy claims typically need 55 or more cases with Cobb (NSite) and ideally hundreds.
- Smartphone-video capture failure rates (51% home success in BJO 2026) mean a paper should report capture success rate and the quality-control pipeline explicitly.

### Gaps
- I could not access full texts to extract Bland–Altman limits for depth-camera or smartphone versus scoliometer ATR.
- I found no dedicated phantom study with a known programmed asymmetry for scoliosis ST using a smartphone. This looks like an open niche, though not exhaustively confirmed.
- I found no published sample-size calculations for ST reliability studies.

## Q2. Synthetic and public data that could substitute for ground truth

### Takeaway
No public dataset of scoliotic back surfaces (forward-bend or upright) was found. AASCE is X-ray only. Generic body-scan sets (CAESAR, FAUST, CAPE) contain no scoliosis labels. SKEL/OSSO give a skin-to-skeleton link but explicitly do not model scoliosis well, and one 2025 arXiv paper builds scoliotic SMPL digital humans. Creating a synthetic scoliotic-body generator plus released smartphone-capture simulations is itself a publishable dataset/benchmark contribution.

### Cited Findings
- AASCE 2019 (MICCAI challenge) has 609 public AP spinal X-rays (481 train / 128 validation) plus 98 private test images, from London Health Sciences Centre using EOS. Each image has 4-corner landmarks for 17 vertebrae and 3 Cobb angles. It contains no surface data. Sources differ on the total (609 vs 707). — [AASCE2019 challenge paper](https://repub.eur.nl/pub/136086/Evaluation_and_comparison_of_accurate_automated_spinal_curvature_estimation_algorithms_with_spinal_anterior_posterior_X_Ray_images.pdf); [arXiv 2206.02087](https://arxiv.org/pdf/2206.02087)
- OSSO (CVPR 2022) predicts skeleton from body surface. The authors say it can fail for severe scoliosis and that SMPL does not represent people with scoliosis well. — [OSSO CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/papers/Keller_OSSO_Obtaining_Skeletal_Shape_From_Outside_CVPR_2022_paper.pdf)
- SKEL ("From Skin to Skeleton") re-rigs SMPL with a biomechanical skeleton. Its spine uses constant-curvature joints, and training data is BioAMASS (paired SMPL and BSM skeleton, typical motion, no scoliosis). — [SKEL paper](https://download.is.tue.mpg.de/skel/main_paper.pdf); [arXiv 2509.06607](https://arxiv.org/pdf/2509.06607)
- "Static digital humans and integration with spinal models" (arXiv 2502.07844, 2025) fits a standard skeleton to SMPL to represent scoliotic alignment and notes that simplified SMPL skeletons are unsuitable for scoliosis. I saw no dataset release. — [arXiv 2502.07844](https://arxiv.org/pdf/2502.07844)
- A USPTO patent ("Detecting spinal shape from optical scan") proposes training body-shape parameters on pathologic subjects. — [USPTO 12016697](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12016697)
- FAUST: 300 scans of 10 subjects in 30 poses, non-commercial licence. CAPE: clothed SMPL registrations of 15 subjects. CAESAR: about 4,400 scans (US/Canada and Europe) and commercial, with MPII shape spaces fitted for non-commercial use. — [FAUST](https://ps.is.tuebingen.mpg.de/code/faust-dataset); [CAPE](https://cape.is.tue.mpg.de/dataset.html); [MPII Human Shape](https://www.mpi-inf.mpg.de/departments/computer-vision-and-machine-learning/software-and-datasets/humanshape)
- PointScol (medRxiv preprint, 2026): deep learning on 3D back-surface point clouds, retrospectively tested on 648 participants at Xinhua Hospital. I did not see a data release. — [medRxiv 2026](https://www.medrxiv.org/content/10.64898/2026.02.11.26346069v1.full)

### Inferences
- **Synthetic ground-truth pipeline (paper angle):** Take SKEL/OSSO bodies (or CAESAR-fitted SMPL shapes), apply parametric scoliotic spine deformations (Lenke-like thoracic/lumbar curves with axial rotation that drives a rib-hump surface deformation), pose them in Adam's forward bend, render smartphone-like orbit videos (Blender, with lighting, skin texture, motion blur and partial coverage), run VGGT, then compute indices. Because the curve parameters are known, this yields index-versus-true-deformity calibration curves and sensitivity analyses. Reviewers will ask how realistic the skin-surface response to vertebral rotation is. Mitigate by validating the synthetic surface deformations against published Cobb–ATR relationships.
- Could pair AASCE X-ray curve shapes (real Cobb distributions and landmark geometry) with a body model to sample realistic spine curves for the generator.
- Releasing the synthetic dataset and the capture simulator would suit the MICCAI Data/Benchmark tracks, NeurIPS Datasets & Benchmarks, or Scientific Data. This is an inference; I did not check those venues' calls in this session.

### Gaps
- I found no public back-surface or forward-bend scoliosis dataset. Search was limited and not exhaustive (e.g., I did not check Zenodo/PhysioNet or the SpineWeb listings beyond AASCE).
- CAESAR's current licensing and cost were not verified.

## Q3. Accuracy of smartphone / foundation-model 3D reconstruction for body surfaces, and viability of a "clinical back-scanning reconstruction benchmark"

### Takeaway
iPhone/iPad depth sensors reach roughly 0.7–1.1 mm on faces and small objects against Artec/Vectra/CBCT references. Feed-forward models (VGGT, DUSt3R, MASt3R) are benchmarked at mm level only on object datasets like DTU. No published mm-level evaluation of VGGT/DUSt3R/MASt3R on human backs or torsos was found, so a back-scanning reconstruction benchmark (phantom plus volunteers, Artec reference, indices-level error) looks like a genuine gap and a viable paper.

### Cited Findings
- iPad Pro TrueDepth versus Artec Space Spider on objects: mean deviation about 1.03 mm versus 0.43 mm for Artec, so the 0.5 mm target was not met. Rear LiDAR failed on small objects. — [Technologies 2021, MDPI](https://www.mdpi.com/2227-7080/9/2/25)
- Smartphone LiDAR/TrueDepth face scanning versus CBCT: trueness 0.70–0.85 mm. iPhone photogrammetry versus Vectra M5 had 0.8 mm landmark deviation, and TrueDepth 1.1 mm. — [EM3D app vs CBCT](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11592646/); [Arbrea Labs summary (secondary)](https://arbrea-labs.com/lidar-3d-scanning-accuracy-in-plastic-surgery-what-the-research-shows/)
- AMB3R (2025): on DTU, both AMB3R and VGGT achieve "millimeter accuracy with less than 1% error". — [arXiv 2511.20343](https://arxiv.org/html/2511.20343)
- DUSt3R zero-shot on DTU has about 1.741 mm overall error, and MASt3R triangulation about 0.374 mm. This comes from a secondary blog and needs checking against the MASt3R paper. — [Medium summary](https://papers-100-lines.medium.com/dust3r-made-3d-reconstruction-work-without-camera-poses-mast3r-made-it-accurate-1c54a7d5b7f2)
- VGGT (CVPR 2025) is the original feed-forward model paper. — [VGGT CVPR25](https://jytime.github.io/data/VGGT_CVPR25.pdf)
- HAMSt3R (2025, human-aware MASt3R variant) shows qualitative human reconstructions but reports no mm-level body accuracy. — [arXiv 2508.16433](https://arxiv.org/pdf/2508.16433)
- Comparative MVS study (2026): DUSt3R was most accurate in sparse-view settings, while VGGT was more robust as the number of views increased (scene level). — [arXiv 2604.10246](https://arxiv.org/html/2604.10246v1)
- A cue-conflict study of feed-forward reconstruction models (arXiv 2612.03965, Dec 2026) suggests these models can favour image/picture priors over parallax. This is relevant because subtle back asymmetry may be smoothed by learned priors. — [arXiv 2612.03965](https://arxiv.org/pdf/2612.03965)
- Artec handheld scanners claim up to 0.05 mm accuracy (manufacturer claim). — [Wikipedia: Artec 3D](https://en.wikipedia.org/wiki/Artec_3D)
- Rib-hump measurements from four commercial scanners fell within ±4.9° of known values. — [Med Eng Phys 2018](https://www.sciencedirect.com/science/article/abs/pii/S1350453318301693)

### Inferences
- **Benchmark paper design:** (a) a rigid phantom with known hump geometry, (b) 20–30 volunteers in forward bend, captured simultaneously or sequentially with smartphone video (VGGT, DUSt3R/MASt3R, classic COLMAP/OpenMVS photogrammetry), iPhone LiDAR/TrueDepth apps and an Artec reference. Metrics: metric-scale recovery error, C2C RMSE/Hausdorff on the back ROI, and most importantly the error in clinical indices (hump height in mm, trunk-rotation angle in degrees) against the reference. Add a robustness analysis covering number of frames, motion/breathing, lighting and skin tone. A key risk worth testing is whether learned priors attenuate asymmetry (the cue-conflict finding).
- Scale is a known issue for VGGT/DUSt3R (up-to-scale output). Indices that are ratios or angles are scale-invariant, but hump height in mm needs a metric reference (a scale marker, phone IMU, or LiDAR fusion), and reviewers will ask about it.
- Suitable venues for the benchmark: CVPR/ICCV workshops (e.g., CVPM), MICCAI, Sensors, IEEE JBHI, Medical Engineering & Physics. This is an inference.

### Gaps
- I found no paper reporting VGGT, DUSt3R or MASt3R accuracy on human torsos in mm.
- I found no iPhone LiDAR whole-body or back accuracy study against Artec specifically.

## Q4. Recent (2019–2026) radiation-free scoliosis screening papers: designs, claims, venues, reviewer expectations, and the novelty gap for forward-bend 3D mesh analysis

### Takeaway
The field is crowded with 2D bare-back photo deep learning (JAMA Netw Open 2023, eClinicalMedicine 2024, J Orthop Surg Res 2025, BMC Med Inform Decis Mak 2026) and with depth-sensor or point-cloud systems (Sci Rep 2019, IEEE TNSRE 2025, medRxiv 2026, NSite Spine Deformity 2025). Nearly all validate against Cobb, are single-centre and retrospective, and use upright posture or proprietary devices. The gap for this pipeline is: commodity-smartphone *video* reconstructed with a foundation model, in the *Adam's forward-bend* posture, producing *interpretable geometric indices* (hip/spine/hump asymmetry and SSI) rather than a black-box Cobb regressor, with measurement-property validation (phantom, test-retest, inter-device, ATR) and open code/data.

### Cited Findings
- Kokabu et al. (Sci Rep 2019), prospective multicentre, Xtion Pro Live depth sensor: 170 subjects with suspected AIS. At Cobb ≥10°: sensitivity 0.97, specificity 0.93, AUC 0.98. At ≥20°: sensitivity 0.89, specificity 0.91, AUC 0.94. The authors warn that results may overestimate performance in school-screening populations (enriched sample). — [Sci Rep 2019](https://www.nature.com/articles/s41598-019-46246-0)
- An earlier 76-subject principle validation (Sci Rep 2018): for curves >25°, AUC 0.96, sensitivity 0.97, specificity 0.88. — [PMC6286333](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6286333/)
- Depth-sensor deep learning Cobb prediction considering garments (2023). — [PMC9867485](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9867485/)
- "Intelligent AIS detection based on 3D measurements" (IEEE TNSRE 2025). — [doi 10.1109/tnsre.2025.3601121](https://doi.org/10.1109/tnsre.2025.3601121)
- NSite smartphone ST app (Spine Deformity 2025, n=55): sensitivity 96.4% (95% CI 89.6–100) and specificity 85.2% (71.8–98.9) for major curve ≥20°. Specificity was lower for lumbar curves. It is positioned as clinical decision support. — [PMC12227481](https://pmc.ncbi.nlm.nih.gov/articles/PMC12227481/)
- A smartphone video-based ST app (preliminary report, n=236, Cobb ≥10°): 100% sensitivity and 89% specificity. The developer is unclear. — [PubMed 41747211](https://pubmed.ncbi.nlm.nih.gov/41747211/)
- Zhang et al. (JAMA Netw Open 2023, ScolioNets/AlignProCARE): 2,158 patients, single smartphone back photo. AUC was 0.839 for recommending follow-up and 0.902 for considering surgery, and 0.757 for progression. — [JAMA Netw Open 2023](https://jamanetwork.com/journals/jamanetworkopen/fullarticle/2808701)
- He et al. (eClinicalMedicine 2024, vol 75, 102779): Swin-pix2pix cGAN generates virtual X-rays from a single smartphone back photo. Cohort size was not retrieved. — [eClinicalMedicine 2024 PDF](https://cs.nju.edu.cn/lwj/paper/eClinicalMedicine24_VXI.pdf)
- Dual AttentionUNet on bare-back images (J Orthop Surg Res 2025): accuracy comparable to physicians for severity. — [JOSR 2025](https://link.springer.com/article/10.1186/s13018-025-05564-y)
- EDRNet on bare-back images (BMC Med Inform Decis Mak 2026). — [BMC 2026](https://link.springer.com/article/10.1186/s12911-026-03639-2)
- PointScol (medRxiv 2026), point clouds, n=648 retrospective, single centre. — [medRxiv](https://www.medrxiv.org/content/10.64898/2026.02.11.26346069v1.full)
- PCdare: internal spinal alignment versus back shape, a comparative, reliability and validation study. — [PMC12258602](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12258602/)
- 3D topographic acquisitions to predict curvature, a prospective validation (Bone & Joint Open 2026). It showed poor clinic–home ICC (0.168) and 51% home success. — [BJO 2026](https://boneandjoint.org.uk/Article/10.1302/2633-1462.74.BJO-2026-0029.R1)
- Other modalities: millimetre-wave imaging for IS screening (JMIR Pediatrics 2026) and gait-video screening (ScoliDetect, arXiv 2026). — [JMIR Pediatr 2026](https://pediatrics.jmir.org/2026/1/e92125/PDF); [arXiv 2608.20969](https://arxiv.org/pdf/2608.20969)
- Reviews note that most AI photo studies are single-centre and retrospective and need external validation in community screening. A 2025 meta-analysis of non-ionising methods reports a strong pooled ST–radiograph correlation (r > 0.8). — [JCM 2025 review](https://www.mdpi.com/2077-0383/15/16/6361); [BMC MSK 2025](https://link.springer.com/article/10.1186/s12891-025-09034-8)
- A systematic review specifically on "Surface Topography and Machine Learning" towards radiation-free assessment exists. Venue and year are not retrieved. — [PubMed 42677846](https://pubmed.ncbi.nlm.nih.gov/42677846/)

### Inferences
- **What reviewers expect (from the pattern above):** a Cobb reference standard for any diagnostic claim; prospective enrolment; reporting at multiple Cobb thresholds (10°, 20°, 25°/40°); CIs on sensitivity and specificity; spectrum-bias discussion (enriched clinic sample versus school screening); a scoliometer comparator; reliability (ICC); capture failure rate; and external validation.
- **Novelty gaps for this pipeline:** (1) forward-bend posture in 3D (most 3D/photo work is upright; forward bend is the clinical standard for ATR, but 3D studies are rare, with the 2025 mobile-scanner study as one exception); (2) foundation-model reconstruction from ordinary video, with no LiDAR or depth sensor; (3) interpretable, decomposed indices (hip versus spine versus hump) instead of black-box Cobb regression; (4) open measurement-properties validation plus synthetic ground truth. Collectively, these support a technical/methods paper now and a clinical paper later, once Cobb-paired data are collected.
- **Possible paper set:** (A) a methods/measurement-properties paper (phantom, test-retest, inter-device, ATR) for Sensors, Bioengineering, JBHI, CIBM or Med Eng Phys; (B) a synthetic scoliotic-body plus capture-simulation benchmark for a MICCAI workshop (ShapeMI) or a data/benchmark track; (C) a reconstruction-accuracy benchmark for back scanning (VGGT vs DUSt3R/MASt3R vs photogrammetry vs LiDAR vs Artec) for a CVPR/ICCV workshop or Sensors; (D) later, a prospective diagnostic-accuracy study versus Cobb (STARD) for Spine Deformity, European Spine Journal or Scoliosis and Spinal Disorders.

### Gaps
- I did not verify cohort sizes or AUCs for eClinicalMedicine 2024, EDRNet 2026 and TNSRE 2025 (full text inaccessible).
- I found no 3D forward-bend smartphone-video study validated against Cobb, but the search was not exhaustive.

## Q5. Venues, scope and acceptance norms; ethics/IRB, data release and reporting guidelines

### Takeaway
ShapeMI (MICCAI workshop, LNCS) is a good fit for shape-analysis or synthetic-body work, with a 2025 acceptance of 26/28 and a deadline of about late June. TRIPOD+AI (BMJ 2024, 27 items) replaces TRIPOD 2015 for prediction models, and STARD 2015 / STARD-AI apply to diagnostic accuracy against a reference standard. For radiograph-free reliability/agreement work, GRRAS and COSMIN are the natural frameworks, though I did not verify GRRAS here. Paediatric human-subject capture needs IRB approval with parental consent and child assent.

### Cited Findings
- ShapeMI 2025 (5th edition, with MICCAI 2025, Daejeon) covered shape/spectral analysis, shape modelling and representation, and longitudinal shape analysis. The full-paper deadline was 25 June 2025, extended to 1 July. Proceedings were LNCS vol. 16171, with 26 full papers accepted from 28 submissions. — [ShapeMI site](https://shapemi.github.io/); [dates](https://shapemi.github.io/dates); [Springer proceedings](https://link.springer.com/book/9783032067739); [DBLP](https://dblp.uni-trier.de/db/conf/miccai/shapemi2025.html)
- ShapeMI 2024 call for papers (MICCAI 2024) for an earlier edition. — [ITK Discourse CFP](https://discourse.itk.org/t/call-for-papers-miccai-24-workshop-on-shape-analysis-in-medical-imaging-shapemi/6709); [Springer 2024 proceedings](https://link.springer.com/book/9783031752902)
- Venue precedents observed in this literature: Spine Deformity (NSite 2025), Sci Rep (Kokabu 2019), JAMA Netw Open (2023), eClinicalMedicine (2024), J Orthop Surg Res (2025), BMC Med Inform Decis Mak (2026), IEEE TNSRE (2025), Bone & Joint Open (2026), Front Bioeng Biotechnol (2025), BioMed Res Int (Formetric 2020; scanner 2019), Med Eng Phys (scanner accuracy 2018), Sensors (ST trunk geometry, 108 adults, 2025), J Clin Med (reviews). — sources as cited in Q1–Q4; [Sensors 2025](https://www.mdpi.com/1424-8220/25/21/6626)
- TRIPOD+AI (BMJ 2024): 27-item checklist plus 13-item abstract checklist for regression/ML prediction models, replacing TRIPOD 2015. — [BMJ 2024](https://epub.ub.uni-muenchen.de/116670/1/bmj-2023-078378.full.pdf); [EQUATOR TRIPOD](https://resources.equator-network.org/reporting-guidelines/tripod-statement/)
- STARD-AI is cited alongside other AI reporting guidelines for diagnostic-accuracy studies (STORM-AI orthopaedic reporting paper). — [OAE Publish 2026](https://www.oaepublish.com/articles/ais.2026.59)
- The COSMIN guideline is already used for ST reliability meta-analyses, so reviewers in this field know it. — [COSMIN-based ST reliability review](https://www.researchgate.net/publication/407276694_Reliability_of_surface_topography_for_scoliosis_assessment_a_systematic_review_and_meta-analysis_based_on_the_COSMIN_guideline)
- Trial registration is common even for observational device studies (e.g., NCT05697939, NCT06717568, NCT06643104). — [ClinicalTrials.gov](https://clinicaltrials.gov/study/NCT06717568)

### Inferences
- **Mapping paper type to guideline:** a measurement-properties paper (reliability, agreement) maps to GRRAS + COSMIN terminology. Diagnostic accuracy against Cobb or ATR ≥7° maps to STARD 2015 (or STARD-AI). An SSI built or learned as a risk/severity model maps to TRIPOD+AI. Synthetic/benchmark papers have no clinical guideline, but should include datasheets/model cards.
- **Ethics:** bare-back imaging of adolescents is sensitive (partial nudity, minors), so plan IRB approval, parental consent with child assent, and on-device or face-cropped storage. Releasing meshes (geometry only, no texture or face, back ROI only) is more defensible than releasing RGB video. Synthetic data avoids this entirely and strengthens the case for a synthetic benchmark paper.
- **Venue fit (inference, not verified against current author guidelines):** MICCAI main conference expects strong technical novelty and usually real clinical data, while ShapeMI and similar workshops are more permissive (8–12 page LNCS). IEEE JBHI, CIBM and Medical Image Analysis expect substantial methods plus validation (MedIA is the highest bar). Sensors and Bioengineering (MDPI) accept technical validation and reliability studies with fast turnaround. Spine Deformity, European Spine Journal and Scoliosis and Spinal Disorders expect clinical reference standards (Cobb) and clinical cohorts. CVPR/ICCV workshops such as CVPM suit the reconstruction-benchmark angle.

### Gaps
- I did not retrieve current author guidelines, acceptance rates or impact for JBHI, CIBM, MedIA, ESJ, Spine Deformity, Scoliosis and Spinal Disorders, Sensors, Bioengineering, or the CVPM workshop.
- The ShapeMI 2026 call was not checked. MICCAI 2026 would have been in about Sept–Oct 2026, so the 2027 edition is the next target.
- The GRRAS and STARD 2015 details were not retrieved in this session.

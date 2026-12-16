# Inferring internal spine / ribcage structure from external back surfaces (scoliosis)

Method note: web search only. Full-text fetches failed because arxiv.org, openaccess.thecvf.com, pubmed/ncbi and ar5iv are not reachable from this session. All numbers come from search-result abstracts and snippets, not full papers. Verify every number against the primary paper before citing it.

## Q1. Classical surface topography (DIERS formetric / rasterstereography, Drerup–Hierholzer, Moiré, ISIS, Quantec): how they estimate the spinal midline and rotation, and accuracy against radiographs

### Takeaway
Rasterstereography (DIERS) does not see the spine. It estimates the 3D spinal midline from the back surface:
- landmarks: vertebra prominens (VP) and the sacral dimples (DM), found from surface curvature;
- a symmetry line on the back;
- surface rotation, taken from surface normals along that line;
- a model that maps surface rotation to vertebral rotation.

Agreement with radiographic Cobb is moderate. Typical gaps are about 6° (thoracic) to 9° (lumbar). Vertebral rotation is the least reliable output. These methods are best for tracking change over time, not for exact Cobb values.

### Cited Findings
- The Drerup & Hierholzer (1985, J Biomech) method finds the vertebra prominens objectively from surface curvature ("Objective determination of anatomical landmarks on the body surface: measurement of the vertebra prominens from surface curvature"). — [Drerup review, Scoliosis 2014](https://scoliosisjournal.biomedcentral.com/track/pdf/10.1186/s13013-014-0022-7)
- Surface rotation is computed from the horizontal components of surface normals along the symmetry line. DIERS "lateral deviation" is the RMS deviation of the spinal midline from the straight VP–DM line in the frontal plane. — [DIERS parameter table, Frontiers](https://www.frontiersin.org/api/v4/articles/1461569/file/Table_2.docx/1461569_table_2/1); [PMC7696898](https://pmc.ncbi.nlm.nih.gov/articles/PMC7696898/figure/medicina-56-00610-f001)
- Drerup's 2014 review (Scoliosis and Spinal Disorders, then "Scoliosis") describes a 3D reconstruction of the spinal midline. It is shown as frontal and lateral projections so it can be compared with X-rays. The same review says the correlation of shape parameters with radiological Cobb is poor. — [Drerup 2014, Scoliosis 9:22](https://link.springer.com/10.1186/s13013-014-0022-7)
- Sacral dimples are unreliable landmarks. They sit at a wide range of vertebral levels, and the assumption that they lie at S2 held in only 5 of 68 subjects (Stonelake et al., 1988). The vertebra prominens is most often C7. — [PMC1262019](https://pmc.ncbi.nlm.nih.gov/articles/PMC1262019)
- A multicenter comparison of surface topography (DIERS) with radiographs found an average Cobb difference of 5.8° (thoracic) and 8.8° (lumbar). The authors say ST is not meant as an exact Cobb estimate but for reproducible follow-up between radiographs (Spine, 2016/2017). — [PubMed 27927552](https://pubmed.ncbi.nlm.nih.gov/27927552/)
- A systematic review found most Formetric validation studies report good-to-strong correlation with 2D radiographs (r > 0.60). It cites reliability up to Cobb 80° in treated AIS. — [Diagnostics 2023, 13(14):2431](https://www.mdpi.com/2075-4418/13/14/2431)
- Test–retest reliability: ICC 0.71–0.95 for lateral deviation and the "scoliosis angle", but only "poor to good" for vertebral rotation. — [Search snippet, Drerup/DIERS literature](https://pmc.ncbi.nlm.nih.gov/articles/PMC3489858/figure/F3)
- In a 60-patient study, DIERS rotation correlated positively with Nash–Moe radiographic rotation. Comparisons with Raimondi also exist. — [Diagnostics review](https://mdpi.com/2075-4418/13/14/2431/html)
- A CT-referenced study reports that 2D radiographic Cobb averages about 10° lower than 3D CT Cobb. So the radiograph itself is an imperfect gold standard. — [Diagnostics 2023 review](https://www.mdpi.com/2075-4418/13/14/2431)
- Recent European Spine Journal (2025) work continues DIERS-vs-radiograph comparisons. — [s00586-025-09213-0](https://link.springer.com/article/10.1007/s00586-025-09213-0)
- PCdare (2025) registers 3D back surfaces with biplanar (EOS-type) radiographs. In 252 patients, Cobb angles estimated only from the 3D back surface correlated just moderately with radiographic Cobb. — [PCdare medRxiv 2025](https://www.medrxiv.org/content/10.1101/2025.03.09.25323630.full.pdf); [PMC12258602](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12258602/); [PMC12728027](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12728027/)
- Montreal group (Polytechnique / Ste-Justine): optical digitizers reconstructed the full trunk surface. They report a 95% uncertainty of 2.3° for rib-hump measurement from trunk scans. An SVM on back-surface rotation features in 97 patients predicted curve type with 72.2% accuracy. — [umontreal Scholaris](https://umontreal.scholaris.ca/items/a2280135-d6d4-42b9-bf26-63c4a2509dde); [Scholaris PDF](https://umontreal.scholaris.ca/server/api/core/bitstreams/762d4a72-9fed-4e9f-9db1-0d54164f47fb/content)

### Inferences
- The classical pipeline is: landmarks (VP, DM), then a symmetry line, then surface rotation, then a midline model. Each step can be reproduced on a smartphone mesh, so DIERS-like parameters are a natural non-learned baseline for a paper.
- DIERS is calibrated for upright standing, not forward bend. Adams-position surfaces have no established midline model, which is a gap.
- Surface-to-Cobb error has a floor of roughly 5–9° MAE even with high-end structured light. That is a realistic benchmark for a smartphone paper.

### Gaps
- No primary numbers for Moiré, ISIS/ISIS2 or Quantec were retrieved in this session. They are older (mostly pre-2015), and published reviews treat them as superseded.
- The exact Drerup–Hierholzer surface-rotation-to-vertebral-rotation transfer model (the 1987–1994 papers) was not retrieved.

## Q2. Deep learning that predicts Cobb angle or 3D spine from the back surface, depth or photos

### Takeaway
There are now many learned models, from 2019 to 2026, mapping back-surface data (depth sensor, rasterstereography, fringe projection, point clouds) to Cobb angle or curve class. All of them need paired radiographs. Reported MAE runs from about 3° to 6°. Almost none output a full 3D spine or ribcage, and none were found using forward-bend smartphone meshes.

### Cited Findings
- **Rasterstereography + CNN** (European Spine Journal, 2023). Formetric 4D back images were used to predict radiographic Cobb. n = 900 (720 train, 180 test). MAE 6.1° ± 5.0°, RMSE 8°, r = 0.68. Severity classification accuracy was 59%. — [Springer s00586-023-08052-1](https://link.springer.com/article/10.1007/s00586-023-08052-1)
- **3D depth sensor + CNN** (The Spine Journal, 2021). MAE 4.0°, RMSE 5.4°. Detection accuracy was 94% for Cobb ≥10° and 89% for ≥20°. — [Spine J 2021](https://www.thespinejournalonline.com/article/S1529-9430(21)00055-3/fulltext); [PubMed 33540125](https://pubmed.ncbi.nlm.nih.gov/33540125)
- **Depth sensor, garment effect, external validation** (2023, PMC9867485). The DL model beat the commercial Scoliomap system, and the study also tested clothing. — [PMC9867485](https://pmc.ncbi.nlm.nih.gov/articles/PMC9867485/)
- **Fringe-projection 3D imaging, multi-task** (curve type, direction and Cobb; 2025). MAE 2.9° vs 5.4° for the single-task model; r = 0.96 with radiographs. — [PubMed 40913670](https://pubmed.ncbi.nlm.nih.gov/40913670/)
- Further fringe-projection profilometry + DL Cobb work (2025/26). — [ResearchGate 399823588](https://www.researchgate.net/publication/399823588_Automatic_radiation-free_evaluation_of_Cobb_angle_for_spinal_curvature_based_on_fringe_projection_profilometry_and_deep_learning_technology)
- A markerless 3D surface topography + CNN screening model, and an ensemble CNN two-stage Cobb predictor on surface topography (2025). — [RG 389823286](https://www.researchgate.net/publication/389823286_Three-dimensional_markerless_surface_topography_approach_with_convolutional_neural_networks_for_adolescent_idiopathic_scoliosis_screening); [RG 390654490](https://www.researchgate.net/publication/390654490_Ensemble_learning_of_deep_CNN_models_and_two_stage_level_prediction_of_Cobb_angle_on_surface_topography_in_adolescents_with_idiopathic_scoliosis)
- Another DL Cobb-prediction model for AIS (2024). — [PMC11203267](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11203267/)
- **PointScol** (medRxiv preprint, Feb 2026). A two-stage point-cloud DL screening system on 3D back-surface point clouds. Ground truth came from standing full-spine X-rays. It is designed for "zero-miss" screening followed by severity grading. — [medRxiv 2026.02.11.26346069](https://www.medrxiv.org/content/10.64898/2026.02.11.26346069v1.full)
- **ScolioSIM** (Serbian AI institute project). Compared a CNN on depth maps with a Point Cloud Transformer on point clouds for spinal curvature from back scans. Both reportedly beat the standard optical system. No date or peer-reviewed numbers were found. — [ivi.ac.rs ScolioSIM](https://ivi.ac.rs/en/project/scoliosim-project/)
- 3D back contour metrics have been used for progression prediction (proof of concept, 2024). — [PMC10886742](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10886742/)
- **Smartphone / forward bend:**
  - A study of 125 patients used smartphone 3D surface-topography scans in standing and forward-bending positions. Its authors note that no "virtual scoliometer" existed for remote ATR measurement. Seen only on ResearchGate; publication details unverified. — [ResearchGate figure page](https://www.researchgate.net/figure/a-The-Adams-forward-bending-test-and-b-the-scoliometer_fig1_44806034)
  - A 2026 Frontiers in Public Health model predicts a screening label (Adams positive + ATR ≥5°) rather than radiographic Cobb. — [Frontiers 2026.1923480](https://www.frontiersin.org/journals/public-health/articles/10.3389/fpubh.2026.1923480/xml)
  - Scoliometer baseline: sensitivity 83.3%, specificity 86.8%, r = 0.677 with Cobb. ATR ≥5° triggers follow-up; ≥7° suggests radiographs. — same search results (secondary sources, consumer app pages; treat as background)
  - A clinical trial compared Adams test with a smartphone app. — [NCT04092335](https://clinicaltrials.gov/study/NCT04092335)

### Inferences
- The field is crowded for "surface → Cobb scalar" with paired X-rays. A paper with no radiographs cannot compete on Cobb MAE and should not frame itself that way.
- Predicting a 3D spine curve or ribcage from a surface is far less explored than predicting a Cobb scalar.
- Forward-bend geometry (rib-hump height, virtual ATR along the full trunk length) on smartphone meshes is largely unpublished as a peer-reviewed DL method. ATR is a radiograph-free target that can be validated against a physical scoliometer.

### Gaps
- Dataset sizes and MAE for several papers (PMC9867485, PMC11203267, PointScol, 2025 fringe projection) could not be read in full.
- No paper was found that reports 3D vertebral-centroid error (mm) for a learned surface-to-spine model on real scoliotic patients. This may exist and should be double-checked; search terms: "surface-to-spine", "back-to-spine", "inverse problem trunk surface spine".

## Q3. Body-to-skeleton models (OSSO, SKEL, BOSS, HIT): can they supply a pseudo-ground-truth spine or ribcage?

### Takeaway
OSSO (CVPR 2022) and SKEL (SIGGRAPH Asia 2023) infer a plausible skeleton, including the ribcage and spine, from an SMPL body. They are learned from healthy adults (DXA for OSSO). The OSSO authors state explicitly that scoliosis is not represented and that the spine is simplified. They can supply a "healthy prior" or initialization, not ground truth for scoliotic deformity.

### Cited Findings
- **OSSO** (Keller et al., CVPR 2022).
  - Described as the first method to learn the body-surface-to-skeleton mapping from real data.
  - Trained on paired data from thousands of DXA scans (UK Biobank).
  - Code is for non-commercial use only.
  - Stated limitations: it does not model scoliosis, children, the elderly, extremely thin or obese bodies, or amputees, and it simplifies the spine and lower arm.
  - Sources: [osso.is.tue.mpg.de](https://osso.is.tue.mpg.de/); [CVPR paper](https://openaccess.thecvf.com/content/CVPR2022/papers/Keller_OSSO_Obtaining_Skeletal_Shape_From_Outside_CVPR_2022_paper.pdf); [GitHub](https://github.com/MarilynKeller/OSSO); [arXiv 2204.10129](https://arxiv.org/pdf/2204.10129)
- **SKEL** (Keller et al., "From Skin to Skeleton: Towards Biomechanically Accurate 3D Digital Humans", SIGGRAPH Asia / ACM TOG 2023).
  - Re-rigs SMPL with a biomechanical skeleton. The spine is a biomechanically derived spline, and the shoulder uses a biomechanical scapula.
  - Learned on "BioAMASS" (skeletons fitted inside SMPL meshes over AMASS poses).
  - The skeleton can be re-posed.
  - A third-party summary notes no external validation of the spine against independent skeletal measurements.
  - Sources: [SKEL paper PDF](https://download.is.tue.mpg.de/skel/main_paper.pdf); [MPI page](https://is.mpg.de/ps/publications/keller_skel); [arXiv 2509.06607](https://arxiv.org/html/2509.06607v1); [Pith summary](https://pith.science/paper/2509.06607)
- **BOSS: Bones, Organs and Skin Shape model** (Shetty et al., arXiv 2303.04923, 2023). Learned from CT with probabilistic PCA in a pose-normalized space. Reported mean error is 3.6 mm (bones) and 8.8 mm (organs). — [arXiv 2303.04923](https://arxiv.org/abs/2303.04923v1)
- **HIT: Human Implicit Tissues** (Keller et al., CVPR 2024). Predicts implicit fat, lean tissue and bone from the body surface, learned from full-body MRI. Its bone class focuses on long bones and pelvis, and it uses OSSO to infer the skeleton. — [hit.is.tue.mpg.de](https://hit.is.tue.mpg.de/); [CVPR 2024 paper](https://openaccess.thecvf.com/content/CVPR2024/papers/Keller_HIT_Estimating_Internal_Human_Implicit_Tissues_from_the_Body_Surface_CVPR_2024_paper.pdf)
- **AnaForge / "From Surface to Interior: Articulated Fine-Grained Body Modeling with Decoupled Skin and Skeleton"** (arXiv 2612.20355, Dec 2026).
  - A CT registration pipeline fits the spine to visible vertebrae and anchors skin to bone.
  - Releases AnaForge, 4,729 CT-registered skin–skeleton pairs.
  - Not scoliosis-specific; peer-review status unverified.
  - Source: [arXiv 2612.20355](https://arxiv.org/html/2612.20355)
- A 2026 TU Dortmund paper combines HIT with SKEL for tissue/inertia estimation. — [cg.cs.tu-dortmund.de 2026-inertia](https://cg.cs.tu-dortmund.de/publications/2026-inertia.pdf)

### Inferences
- **Possible use 1, healthy baseline / residual formulation.** Fit SMPL/SKEL to the back mesh and infer the "expected healthy" spine and ribcage with OSSO/SKEL. Then measure or learn the residual between the observed asymmetric surface and the symmetric surface implied by that prior. This is a defensible, radiograph-free framing.
- **Possible use 2, template plus deformation.** Use the OSSO/SKEL ribcage and spine as a template, then apply a parametric scoliotic deformation to make synthetic surface–skeleton pairs (see Q4).
- **Limitations.**
  - DXA is 2D and lying down, while Adams forward bend is flexed. SMPL/SKEL fitting to a partial back-only mesh in forward bend is untested.
  - Adolescents (the AIS population) are out of distribution.
  - The models are symmetric by construction, so they cannot capture axial vertebral rotation or a rib hump.
- AnaForge (CT-derived skin–skeleton pairs at scale) is potentially the most useful new resource if it contains any scoliotic cases. This needs checking.

### Gaps
- OSSO's quantitative accuracy (mm error, number of DXA scans) could not be extracted because the PDF was not fetchable.
- No evidence was found of anyone applying OSSO/SKEL to scoliotic subjects or forward-bend poses.

## Q4. Statistical shape models and synthetic data: making scoliotic surface + spine pairs without your own X-rays

### Takeaway
Several sources exist:
- Montreal finite-element (FE) trunk models (spine, ribs, sternum, skin) personalized from surface scans plus biplanar X-rays;
- public spine CT (VerSe, CTSpine1K);
- warping healthy CT into scoliosis-like volumes;
- the new AnaForge CT skin–skeleton pairs.

No public dataset was found that pairs scoliotic back surfaces with 3D spines. Synthetic generation via deformation or FE is the realistic route.

### Cited Findings
- **Aubin group (Polytechnique Montréal) FE models.**
  - Patient-specific FE trunk models are built from a torso surface-topography scan, a 3D spine reconstruction from biplanar radiographs, and the brace CAD.
  - Vertebrae, discs, ribs, sternum, costal cartilage and abdomen are modeled with elastic beam elements.
  - Used for brace simulation and design (e.g., Guy et al. 2024; Gignac/Aubin 2000 with 20 patients).
  - Sources: [Sci Rep 2024 s41598-024-53586-z](https://www.nature.com/articles/s41598-024-53586-z.pdf); [PMC2900013](https://pmc.ncbi.nlm.nih.gov/articles/PMC2900013); [PMC10853218](https://pmc.ncbi.nlm.nih.gov/articles/PMC10853218); [Springer s005860000135](https://link.springer.com/doi/10.1007/s005860000135)
- **Synthetic scoliosis CT** ("Learning from the unseen: synthetic data for scoliosis AI segmentation", PubMed 2026).
  - Healthy public spine CT was warped into scoliosis-like volumes.
  - nnU-Net trained on them improved Dice on 18 real AIS CTs from 0.765 to 0.842.
  - Synthetic-only training was less stable than mixed training.
  - Source: [PubMed 42864529](https://pubmed.ncbi.nlm.nih.gov/42864529/)
- **CTSpine1K**: 1,005 CT volumes, more than 11,100 labeled vertebrae, including colonography CT (abdomen/torso field of view, so skin is often visible). Available on GitHub/XNAT. — [arXiv 2105.14711](https://arxiv.org/html/2105.14711v4); [GitHub](https://github.com/MIRACLE-Center/CTSpine1K)
- **VerSe 2020**: 300 subjects, 4,142 vertebrae, at least 7 vertebrae per scan. CTSpine1K authors note most VerSe scans are cropped to the spine, which limits skin extraction. Neither dataset is curated for scoliosis. — [Sci Data 2021, PMC8553749](https://pmc.ncbi.nlm.nih.gov/articles/PMC8553749); [arXiv 2105.14711](https://arxiv.org/pdf/2105.14711)
- AnaForge, 4,729 CT skin–skeleton pairs (see Q3). — [arXiv 2612.20355](https://arxiv.org/html/2612.20355)
- **University of Calgary thesis**: full-torso laser scans were used to model the surface–spine relationship, which is described as non-linear and hard to quantify. — [UCalgary Scholaris](https://ucalgary.scholaris.ca/server/api/core/bitstreams/b1eedec3-9297-444a-b4a0-a25fa5190e78/content)
- **CT in surface–spine research**: CT has been used to relate surface to spinal deformity. A Canadian J Surg review covers surface topography vs spine. — [CJS 45(6):453](https://www.canjsurg.ca/content/cjs/45/6/453.full.pdf)

### Inferences
- **Feasible pipeline with no radiographs:**
  1. Extract skin and vertebrae from torso CT (CTSpine1K colonography subsets, or TotalSegmentator-style segmentation of large torso CT; AnaForge if released).
  2. Apply a parametric scoliotic deformation to the spine: lateral curve plus axial rotation plus a ribcage coupling.
  3. Propagate it to the skin with an FE or skinning model (OSSO/SKEL rig or simplified Aubin-style beams).
  4. Simulate forward bend.
  5. Render smartphone-like partial back meshes.
  6. Train a surface-to-spine model and validate on held-out synthetic data plus real CT with natural curves.
- The main reviewer objection will be the sim-to-real gap: how surface rotation relates to vertebral rotation in real AIS. Mitigations are partial validation on any real scoliotic CTs (with skin) and consistency checks against clinical scoliometer ATR.
- Forward-bend simulation from supine CT is a large pose change and the weakest link. Consider stating it as a limitation, or predicting in a canonical standing pose.

### Gaps
- No confirmation of how many CTSpine1K or VerSe cases are scoliotic, or how many have a full skin field of view.
- No public scoliotic surface–spine paired dataset was found. Absence is not certain, since only search snippets were seen.
- TotalSegmentator body/skin label availability was not verified in this session.

## Q5. Rib hump and trunk rotation vs ribcage deformation; ribcage reconstruction from surface

### Takeaway
Ribcage 3D reconstruction in scoliosis is done from biplanar radiographs (statistical / parametric models, rib hump CI under 4°). Surface scans are treated as the reference for the external rib hump. No study was found that reconstructs the internal ribcage from the trunk surface alone. This is a clear open niche.

### Cited Findings
- Personalized 3D rib cage reconstruction for trunk deformity assessment (Medical Engineering & Physics, 2013). Visible ribs are segmented semi-automatically and occluded ribs are predicted within the patient. — [ScienceDirect S1350453313001434](https://www.sciencedirect.com/science/article/abs/pii/S1350453313001434)
- Statistical parametric rib-cage model from biplanar radiographs, validated against CT. The 95% CI for maximal rib hump was under 4° (CMBBE Imaging & Visualization, 2014/2016). — [T&F 21681163.2014.913990](https://www.tandfonline.com/doi/abs/10.1080/21681163.2014.913990)
- Reconstruction of scoliotic ribs from frontal and lateral radiographs (IEEE TBME, 2009). — [IEEE 5272263](https://ieeexplore.ieee.org/document/5272263/)
- Optical trunk surface reconstruction is said to better represent the deformity patients see (the rib hump) than X-rays. Rib-hump 95% uncertainty from surface scans was 2.3°. — [umontreal Scholaris PDF](https://umontreal.scholaris.ca/server/api/core/bitstreams/762d4a72-9fed-4e9f-9db1-0d54164f47fb/content)
- Rib hump size is linked to outcomes: odds ratio per 1 mm hump was 1.72 (boys) and 1.55 (girls). There is also discussion of a remnant rib hump after fusion and the rib level for costoplasty (2023). — [PMC10605549](https://pmc.ncbi.nlm.nih.gov/articles/PMC10605549/)
- A costovertebral angle analysis exists (classical rib/vertebra relationship). — [ResearchGate 5581288](https://www.researchgate.net/publication/5581288_The_Costovertebral_Angle)

### Inferences
- The forward-bend posture maximizes rib-hump visibility, which makes it the natural input for "ribcage from back mesh".
- A radiograph-free paper can treat the rib hump and ATR profile as measurable surface quantities. It can then frame ribcage inference as fitting a statistical rib-cage model (OSSO/SKEL template plus deformation modes) constrained by the observed surface.

### Gaps
- No quantitative data was found on how well surface rib-hump height predicts internal rib angle or vertebral axial rotation in real patients. Older papers (e.g., Thulbourne & Gillespie 1976; Weisz 1980s) exist but were not retrieved.

## Q6. Gaps a forward-bend smartphone-mesh paper could fill

### Takeaway
The open space is:
- 3D structure (midline curve, axial rotation, ribcage), not a Cobb scalar;
- the forward-bend pose;
- commodity smartphone capture;
- radiograph-free training through synthetic data and anatomical priors, with validation against physical scoliometer ATR.

### Cited Findings
- Existing DL methods all use paired radiographs, upright posture and specialized scanners (Formetric, depth sensor, fringe projection). — [ESJ 2023](https://link.springer.com/article/10.1007/s00586-023-08052-1); [Spine J 2021](https://www.thespinejournalonline.com/article/S1529-9430(21)00055-3/fulltext); [PubMed 40913670](https://pubmed.ncbi.nlm.nih.gov/40913670/)
- Remote "virtual scoliometer" ATR from a 3D scan was described as not previously possible. — [ResearchGate](https://www.researchgate.net/figure/a-The-Adams-forward-bending-test-and-b-the-scoliometer_fig1_44806034)
- OSSO excludes scoliosis and children by design. — [OSSO project](https://osso.is.tue.mpg.de/)
- Back-surface-only Cobb correlation remains moderate even with biplanar registration (PCdare, n = 252). — [PMC12258602](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12258602/)

### Inferences
- **Candidate contributions:**
  1. A smartphone forward-bend mesh pipeline with a virtual scoliometer: ATR profile along the trunk, rib-hump height, and asymmetry maps. Validate against a physical scoliometer and test–retest. No X-ray needed.
  2. "Asymmetry residual" against an anatomical prior: fit SMPL/SKEL, compare the observed back to its mirror or to the symmetric model, and localize the deformation level.
  3. Synthetic scoliotic skin–spine–ribcage pairs from CT (CTSpine1K, AnaForge) with parametric deformation and FE/skin propagation. Train a surface-to-spine/ribcage network and report mm errors on synthetic data plus qualitative results on real data.
  4. A benchmark or dataset release of forward-bend smartphone meshes.
- **Positioning:** do not claim Cobb accuracy without X-rays. Report Cobb-like proxies as exploratory and state the sim-to-real limitation. Literature benchmarks for later radiographic validation are surface-to-Cobb MAE of about 3–6° (DL) and 6–9° (DIERS).

### Gaps
- Not confirmed whether any 2025–2026 preprint already does forward-bend smartphone photogrammetry with deep learning. A targeted search of arXiv/medRxiv ("forward bending", "photogrammetry", "NeRF", "Gaussian splatting" plus scoliosis) is needed; arXiv was not fetchable here.

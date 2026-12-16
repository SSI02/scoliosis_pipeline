# What can a forward-bend mesh measure? Six papers ranked for 12 weeks

**Decision on 16 December 2026.** Start #1 with existing meshes. If independent repeat capture is already approved and bookable, promote #2 to first choice and use #1 as its methods experiment. If only the handful of example outputs described in the notes exist, start with procedural surfaces and pursue #4 with rendered views. Do one paper. Week 12 ends **9 March 2027**.

Rank reflects evidence available per week, dependence on new data and how clearly the result differs from published work. All pitches, sample targets, schedules and venue fits are proposals. Literature findings below are sourced facts from accessible articles, abstracts and indexed excerpts. Novelty is a testable distinction from those papers, with no claim of priority.

## Evidence that changes the choice

- **Ordinary video plus forward bend already exists.** The [2026 Spine Deformity study](https://pmc.ncbi.nlm.nih.gov/articles/PMC13282326/) describes 30–45 second phone video, standing and bent scans, software hip-flexion correction and blinded radiographic measurement. The [abstract](https://pubmed.ncbi.nlm.nih.gov/41615635/) reports 125 local participants, supplementary training data and extra test controls. The **51 test scans** yielded Cobb MAE 5.9° overall and 6.4° for AIS curves of 10–50°. These are different denominators. The [236-person preliminary report](https://pubmed.ncbi.nlm.nih.gov/41747211/) used **>10°**, reporting 100% sensitivity and 89% specificity. Keep the studies separate.
- [NSite Medical's Scoliosis Assessment App](https://pmc.ncbi.nlm.nih.gov/articles/PMC12227481/) evaluated 55 people at a major curve threshold ≥20°, with 96.4% sensitivity, 85.2% specificity and reported inter/intra-rater reliability 0.947/0.865. These numbers concern that app and endpoint. A [separate 2026 home study](https://pmc.ncbi.nlm.nih.gov/articles/PMC13043243/) found clinic–home ICC 0.168 and only 32 participants (51%) achieved a successful home scan. That percentage counts people with ≥1 success, not individual attempts.
- [Mobile 3D scanning in 2025](https://pubmed.ncbi.nlm.nih.gov/39663336/) included upright and bent captures and a scoliometer comparator. [SpineScan3D](https://pmc.ncbi.nlm.nih.gov/articles/PMC11893700/) measured forward-bend surface tilt. A virtual inclinometer alone is a weak novelty claim.
- [PointScol v1, 2026 preprint](https://www.medrxiv.org/content/10.64898/2026.02.11.26346069v1.full) describes 648 retrospective Xinhua participants with matched radiography **plus 128 external patients from two institutions**. The notes understate validation. A [retitled v2](https://www.medrxiv.org/content/10.64898/2026.02.11.26346069v2) exists. Counts here refer to v1. No assumption of downloadable training pairs.
- [OSSO](https://inria.hal.science/hal-03937317/file/OSSO.pdf) learns skeletal shape from DXA and its [implementation](https://github.com/MarilynKeller/OSSO) takes a body model. [SKEL's joint list](https://github.com/MarilynKeller/SKEL/blob/master/skel/kin_skel.py) has lumbar body and thorax segments, without independent joints for each vertebra or rib. Neither provides observed internal labels for a cropped bent back. This is a limitation of inference here, not evidence that either model cannot bend.

## Shared study rules

The [local audit](repo_analysis.md) describes FAR and NEAR captures, four manual clicks per mesh, arbitrary scale, bounding-box splitting and silent fallbacks. The [report](../../reports/Scoliosis%20back%20mesh%20paper%20ideas.md) flags inconsistent depth sign and uncalibrated severity scores. Treat these as audit findings pending checks on the actual study exports. Inventory unique people, pose, side orientation, crop, processing version and repeat IDs first. Never assume raw videos, gravity, metric scale, full-body landmarks or a template are available.

For #1–4 define a common dorsal region between visible upper and lower trunk boundaries, with recorded missing coverage. Sample equally spaced transverse sections along a smooth trunk axis. Use one fixed transverse reference across levels so local fitting cannot remove the tilt being measured. Estimate robust left and right crest heights inside each half excluding silhouette edges. Compute signed atan2(height difference, lateral separation) in degrees. Check sign on known left/right examples. Report the 95th percentile absolute tilt and retain the signed profile. Without gravity this is **body-relative surface tilt**. With unknown side, report magnitude only. Use width-normalized distances, no severity categories or Cobb estimates.

Counts below are pilot planning floors, not powered minima. Assume approved adult participation and five to ten bookings per week for four weeks, with repeat scans in the same visit. Verify access and consent for secondary use immediately. Protect identifiable body geometry, release procedural cases and aggregate results only unless separately authorized. Separate people before tuning, keep all derivatives together, bootstrap people or independent phantom shapes, and show exclusions and failures over all attempts. For small samples show individual results and interval widths. A simulated scan never increases human n.

## 1. Which mesh processing choices create a false hump?

**Pitch.** Measure how much apparent asymmetry comes from cropping, tessellation and coordinate choice, then test a more stable estimator.

**Gap and hypothesis.** [SpineScan3D](https://pmc.ncbi.nlm.nih.gov/articles/PMC11893700/) establishes a tilt endpoint. The distinct question is whether the same dorsal geometry receives a different result after irrelevant mesh edits. A fixed central reference and area sampling should reduce drift while preserving injected changes.

**Method and minimum.** Use 15 distinct meshes (5 development, 10 locked, preferably 30 total), one per person, plus 20 procedural backs with known profiles. No recapture. Compare bounding-box and robust central reflection planes crossed with vertex and uniform-area sampling. Hold the crest calculation constant. Change arm extent, outer crop, triangle density, translation, rotation and scale independently. Evaluate only shared intact sections. Treat missing crests as a separate rejection test.

**Validation.** Primary outcome is paired reduction in median absolute tilt drift per person. Also plot response to known unilateral elevations, mirror sign reversal and errors on flat controls. A constant output would pass invariance alone. Report when a fitted plane absorbs real deformation. This tests numerical robustness only.

**Weeks.** W1 inventory and split · W2 define axes and fixtures · W3 reproduce baseline · W4 implement alternatives · W5 pilot perturbation sizes · W6 lock protocol · W7 run held-out mesh edits · W8 test injected effects · W9 estimate intervals · W10 inspect failures and plot · W11 draft · W12 reproduce and submit.

**Targets.** Sensors by W12, or ISBI one-page abstract by W7 if results mature early. ShapeMI later for a stronger geometric method.

## 2. How much change exceeds repeat-capture noise?

**Pitch.** Determine the smallest detectable same-session change in a forward-bend surface profile after a person stands up and bends again.

**Gap and hypothesis.** [NSite](https://pmc.ncbi.nlm.nih.gov/articles/PMC12227481/) and the [home study](https://pmc.ncbi.nlm.nih.gov/articles/PMC13043243/) motivate separating reacquisition and operator effects on a transparent geometric endpoint. The peak location may be less repeatable than regional tilt.

**Method and minimum.** Recruit 20 adults over four weeks, aim for 30. Acquire A1 and A2 after full repositioning plus B1 by another operator, randomized order, same phone and instructions. That gives 60–90 complete scan attempts, twice as many clips if FAR and NEAR are both required. Blind analysts to pairings. If available, obtain two blinded physical scoliometer readings at matched levels and record gravity for a separate comparison.

**Validation.** Primary A1–A2 bias and 95% limits of agreement in degrees. Under stable independent equal-variance errors estimate MDC95 as 1.96 × SD of paired differences. Check magnitude dependence, report absolute-agreement single-measure ICC with intervals, A1–B1 separately and complete-pair yield. Compare physical readings only with a compatible reference frame. Same-day precision cannot establish longitudinal sensitivity or clinical accuracy.

**Weeks.** W1 confirm approvals and bookings · W2 pilot instructions and freeze endpoint · W3 first five · W4 next five · W5 next five · W6 finish recruitment · W7 blinded processing · W8 audit failures and unblind · W9 agreement plots · W10 operator analysis · W11 draft using [GRRAS](https://www.equator-network.org/reporting-guidelines/guidelines-for-reporting-reliability-and-agreement-studies-grrras/) · W12 submit.

**Targets.** Bioengineering or Sensors by W12. Prefer this over a conference rush.

## 3. One-shot automation with an explicit rescan decision

**Pitch.** Give one mesh to a zero-click system that returns a tilt profile or explains why it cannot measure one.

**Gap and hypothesis.** [Automated smartphone prediction](https://pubmed.ncbi.nlm.nih.gov/41615635/) already exists. Test whether coverage and alignment uncertainty predict consequential measurement errors better than mesh density alone.

**Method and minimum.** Use 30 independent meshes (10 development, 20 test), two blinded manual region/axis annotations each. Fit a robust torso axis, search orientation candidates, remove appendages and vary crop and plane initialization. Reject ambiguous orientation, insufficient bilateral support or unstable profiles. Compare with always-accept and vertex-count rules. A single-video claim requires new single-clip captures through reconstruction, e.g. 20 people × two clips over four weeks. A batch wrapper around two videos remains a two-video workflow.

**Validation.** Plot absolute deviation from manual-frame tilt versus fraction retained, compare at fixed coverage and report runtime, clicks saved and rejection reasons. Set tolerance from development-set rater disagreement. Test artificial defects separately from observed failures. Manual agreement measures workflow fidelity.

**Weeks.** W1 define inputs · W2 annotate development cases · W3 fit frame · W4 automate region · W5 add rejection rules · W6 freeze thresholds · W7 double-read test cases · W8 run batch · W9 compare coverage curves · W10 audit confident errors · W11 draft · W12 submit.

**Targets.** CIBM or Sensors by W12. JBHI is a stretch with a second device/site and independent testing.

## 4. Does better reconstruction preserve a small protrusion?

**Pitch.** Benchmark whether global mesh error ranks reconstruction methods in the same order as local hump recovery.

**Gap and hypothesis.** [VGGT](https://vgg-t.github.io/) addresses general geometry and [mobile back scanning](https://pubmed.ncbi.nlm.nih.gov/39663336/) compares assessment modalities. A smooth reconstruction may score well globally while suppressing the local signal.

**Method and minimum.** Zero new people. Generate 12 independent curved base shapes × four known prominence levels including zero × three camera paths = 144 rendered sequences. Vary texture and lighting with paired seeds. Compare VGGT at 5 and 15 frames with COLMAP on the same views. Use identical downstream surfacing where possible. For transfer, film three rigid physical configurations with independently measured offsets on five passes each in one week. Existing meshes can supply additional render geometry, never truth for their original captures.

**Validation.** Align by similarity on unaffected regions only. Primary endpoint is recovered versus true normalized protrusion height. Compare signed bias, tilt error, coverage, reconstruction failures and rank reversals against global surface distance. Hold out base shapes. Without physical tests restrict conclusions to rendering.

**Weeks.** W1 check GPU and renderer · W2 design shapes · W3 verify camera truth · W4 pilot both methods · W5 lock settings · W6 render · W7 reconstruct · W8 physical tests or unseen textures · W9 compare rankings · W10 release fixtures and figures · W11 draft · W12 submit.

**Targets.** CVPR 2027 3D vision or human reconstruction workshop if an appropriate call opens in time, otherwise Sensors. MICCAI main only with substantial methodological gains and an accelerated schedule.

## 5. Visible landmarks with uncertainty on partial backs

**Pitch.** Detect only landmarks that raters can see and quantify how their uncertainty changes downstream tilt.

**Gap and hypothesis.** [Classical automatic back landmarks](https://pmc.ncbi.nlm.nih.gov/articles/PMC3720906/) and a [depth CNN preprint](https://www.biorxiv.org/content/10.1101/2021.02.04.429842.full.pdf) precede this work. The proposed contribution is evaluation of missing landmarks in the [forward-bend setting](https://pmc.ncbi.nlm.nih.gov/articles/PMC11893700/) against human disagreement and downstream consequences.

**Method and minimum.** Pilot five meshes. If raters cannot repeatedly identify the neck prominence and paired lumbar dimples, switch to defined dorsal boundary points and call them geometric anchors. Use 25 people × one mesh × two raters, repeat ten blinded annotations after a week. Record invisible explicitly. Compare curvature extrema with a small annotated atlas transferred by robust registration, using subject-wise cross-validation. Do not force crown or pelvic clicks on partial crops.

**Validation.** Primary median surface localization error as a fraction of trunk width on mutually visible targets. Report visibility precision/recall, misses, inter/intra-rater distances and tilt change when substituting predicted anchors. No claim of vertebral localization.

**Weeks.** W1 visibility pilot · W2 annotation guide · W3 first readings · W4 second readings · W5 blinded repeats · W6 curvature baseline · W7 atlas transfer · W8 cross-validation · W9 propagate uncertainty · W10 error maps · W11 draft · W12 submit.

**Targets.** CIBM or Bioengineering by W12, ShapeMI later.

## 6. Which spine and ribcage configurations could explain the same back?

**Pitch.** Build a synthetic inverse-problem benchmark that measures how much internal structural ambiguity remains after fitting the visible surface.

**Gap and hypothesis.** [PCdare](https://pmc.ncbi.nlm.nih.gov/articles/PMC11954992/) studies internal alignment from back asymmetry. Given the OSSO and SKEL constraints above, test whether several combinations of centerline shift, rib rotation and tissue thickness fit within the same surface-error tolerance. Results are conditional on the simulator.

**Method and minimum.** Zero paired humans. Generate 30 parametric trunks × 20 configurations with a spline spine, elliptical rib arcs and smooth tissue envelope. Vary bend, tissue distribution and rib twist independently within declared bounds. Fit multiple candidate structures to each cropped surface. Compare a single best fit with a set of fits under a noise budget. Use 5–10 existing meshes only to compare observable width and profile ranges. If repeat scans are unavailable sweep assumed tolerances.

**Validation.** Hold out trunk families and change the envelope generator for testing. Measure simulated centerline error, twist error, true-parameter coverage and interval width. Show pairs with near-identical skins and different internals. Include a fixed-thickness control to reveal ambiguity introduced by the model itself. Never report synthetic recovery as patient anatomy.

**Weeks.** W1 specify parameters · W2 build curves · W3 generate envelopes · W4 verify known cases · W5 build inverse fit · W6 implement multi-start search · W7 freeze held-out families · W8 vary generator · W9 quantify ambiguity · W10 visualize counterexamples · W11 draft · W12 submit.

**Targets.** CIBM by W12 if the benchmark is convincing, otherwise ShapeMI later. Highest scientific risk because a toy model may predetermine the result.

## Submission calendar for all six options

| Route | Evidence and action as of 16 December 2026 |
|---|---|
| [MICCAI 2027 main](https://miccai.org/upcoming-conferences/) | Official listing says TBA. **Estimate** late February 2027 from [26 February 2026 precedent](https://conferences.miccai.org/2026/files/downloads/MICCAI2026-AC-Orientation-Slides.pdf). Check for earlier registration in January. For #4 or #6 finish experiments W8 and draft W9. Do not rely on W12. |
| MICCAI workshops and [ShapeMI](https://shapemi.github.io/dates/) | **Estimate** June–July 2027, outside this window. ShapeMI extended to 10 July in 2026. Its 2027 edition and dates remain unverified. |
| [ISBI 2027](https://biomedicalimaging.org/2027/) | Four-page submission closed 2 November 2026. Workshop paper submission listed 26 January 2027 (W6), one-page abstracts 1 February (W7), challenge papers 26 February for eligible challenge work only. Check individual workshop scope. An abstract does not fulfill a full-paper goal. |
| [CVPR 2027 workshops](https://cvpr.thecvf.com/Conferences/2027/CallForWorkshops) | **Estimate** February to early March for individual archival calls. Confirm directly. 29 March is accepted-paper metadata, not a submission deadline. [Main registration](https://cvpr.thecvf.com/Conferences/2027/Dates) already closed. |
| [Sensors](https://www.mdpi.com/journal/sensors/instructions), [Bioengineering](https://www.mdpi.com/journal/bioengineering/instructions), [JBHI](https://www.embs.org/jbhi/), [Computers in Biology and Medicine](https://www.sciencedirect.com/journal/computers-in-biology-and-medicine/publish/guide-for-authors) | Plan regular journal submission by **9 March 2027**, an internal target. No fixed 2027 regular-issue deadline verified. Check current article type, costs and prior-publication rules before choosing one route. Submission is the milestone, not acceptance. |

## Bottom line

**Choose #1 now, #2 if repeat visits can be booked, or #4 if human data are too sparse.** The most credible result is an error bound on a measurable surface feature. The strongest automation paper would also tell the operator when to rescan. Keep internal anatomy explicitly synthetic until paired evidence exists.

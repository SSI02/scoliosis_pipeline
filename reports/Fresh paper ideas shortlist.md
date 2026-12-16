# Fresh paper ideas: combined shortlist (Claude + Codex)

16 December 2026. Two independent brainstorms were run on the same constraints: bare-back meshes plus phone videos only, no X-ray, CT or Cobb angles, and about 3 months.
- Claude: 12 ideas (`research_notes/Scoliosis back mesh paper ideas/claude_fresh_brainstorm.md`)
- Codex: 16 ideas (`research_notes/Scoliosis back mesh paper ideas/codex_fresh_brainstorm.md`)

Both have full method sketches, novelty links and risks. Novelty checks are targeted web searches, not exhaustive literature reviews.

## Where both brainstorms agree

Both put the same idea at **#1, independently**: *Do 3D foundation models (VGGT, π3, MASt3R) erase subtle left–right asymmetry?* It needs no new data, has no ethics dependency, generalises beyond scoliosis, and neither search found prior work.

Both also arrived independently at:
- the bend motion as a signal;
- a synthetic benchmark of asymmetric avatars;
- mirror-based correspondence;
- privacy-preserving screening;
- a 2D-photo-versus-3D-video question.

## Combined shortlist (ranked)

| # | Paper | Source | N / F | Core contribution | Data needed |
|---|---|---|---|---|---|
| 1 | **Do 3D foundation models erase scoliosis?** | both | 5 / 5 | Inject controlled bilateral humps (same-sign versus opposite-sign, as in Codex's design) into synthetic backs, render phone orbits, and measure how much asymmetry VGGT, π3, MASt3R and Gaussian splatting recover. Show whether the loss is specific to symmetry or ordinary smoothing. Optional fix: a symmetric-base plus asymmetry-residual reconstruction (Claude's B). | Synthetic data plus existing videos |
| 2 | **Same score, different backs** | Codex | 5 / 5 | Construct pairs of backs with identical Hip, Spine and Hump indices but clearly different hump location or shape. This proves what the indices lose, and leads to one extra descriptor that separates the pairs. | Existing meshes only |
| 3 | **Seeing the hump through a T-shirt** | Claude | 5 / 4 | Every screening protocol found requires a bare back. Recover the asymmetry map through ordinary clothing, trained on simulated cloth draped over asymmetric bodies and tested on real people scanned bare and clothed. | About 20–30 people scanned bare and clothed (2–3 weeks) |
| 4 | **One photo, two opposite answers / the next frame that settles it** | Codex | 5 / 4–5 | A single view can be explained equally well by a hump on either side; quantify when an extra view breaks this ambiguity. The algorithm half chooses the next camera view that most cuts the ambiguity, so 6 frames match 12. | Synthetic data plus existing videos |
| 5 | **The bend as a load test (4D)** | both | 4–5 / 2–4 | Track how the hump appears and moves along the back during flexion instead of using one frozen pose. | New slow-bend videos (cheap), or simulation only |
| 6 | **ScolioSKEL generator plus surface-to-spine limits** | Claude (E+F), Codex (#9, #10) | 4–5 / 3 | A body model with per-vertebra scoliotic degrees of freedom (curve shapes from AASCE X-ray landmarks), a synthetic paired dataset, and an analysis of which spine configurations the back surface cannot distinguish. This is where your idea 1 (spine or ribcage from meshes) fits. | Synthetic data plus public X-ray curve shapes |
| 7 | **Mirror correspondence that cannot erase the hump** | Codex (#4), Claude (G) | 4 / 4 | Learn left–right correspondences from features blind to the relief being measured, so flexible matching can't explain the hump away. Can extend to an unsupervised anomaly score. | Existing meshes plus synthetic edits |

Your original three ideas, in this framing:
- **Idea 1, spine or ribcage from meshes:** fits as #6, a synthetic study of what the surface can and cannot reveal, not a prediction claim.
- **Idea 2, one-shot pipeline:** becomes the systems component of #1 or #3 rather than a paper of its own.
- **Idea 3, automatic landmarks:** likewise a component, unless #7 is chosen.

## Suggested decision (12 weeks to about 9 March 2027)

- **Weeks 1–2:** pilot #1, the foundation-model asymmetry test, on 3 synthetic body shapes × 4 sign patterns with VGGT. In parallel, try one #2 counterexample on the real index code.
  - If #1 shows a clear symmetry-specific effect, commit to it.
  - If the effect looks like generic smoothing, switch to #2.
- **If you can book about 20 people in January:** run #3 (clothing) as the second paper. Its capture fits alongside the synthetic work.
- **Venues:**
  - MICCAI 2027 main, deadline estimated late February: #1, #3 or #6.
  - CVPR 2027 workshops, around March: #1, #4.
  - ISBI 2027 workshops: papers due 26 January, abstracts 1 February.
  - Journals, any time: JBHI, CIBM, Sensors.

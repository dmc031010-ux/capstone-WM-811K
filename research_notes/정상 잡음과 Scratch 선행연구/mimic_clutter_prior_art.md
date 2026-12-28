# Prior art for training with benign, defect-mimicking distractors

Checked 2026-12-27. Adds to `SymTwin 논문 요건 점검/method_novelty.md`; works already covered there (SPD, COFT-AD, CLINE, CONSULT, CSI, UHR-Net and others) are only referenced.

**Tags.** [FT] = I extracted the full PDF text and read the relevant method/ablation passages, not every page. [FT-W] = full page read through a web-fetch summariser that returned quotations; re-check wording before quoting. [ABS] = abstract only. [SNIP] = search snippet only. Verdicts are my judgement.

## Verdict: how novel is each of the three uses?

### Takeaway
Mimic clutter as "normal" is no longer a safe novelty claim by itself. HLGFA (Feb 2026) already injects synthetic point and stripe noise into normal images to cut false positives, and CenSynCMB (2026) already renders labelled synthetic lesion mimics together with synthetic lesions. I did not find the full three-part construction (clean image pulled to mimic version, synthetic-defect version of the same image pushed away), but its parts are all published, so the claim must be narrow.

| Use of mimic clutter | Verdict | Closest work | What is still open |
|---|---|---|---|
| (1) Positive / invariance signal | **Principle not novel.** Narrow form (clean image paired with a *target-class-mimicking* version of itself in an encoder's SSL loss): no exact match found | HLGFA 2026; Hu et al. 2021 for wafer maps | Explicit clean-vs-mimic pair; clutter shaped like one named defect class; few-label multi-class classifier |
| (2) Labelled hard negatives in supervised / synthetic-data training | **Not novel** | CenSynCMB 2026; CrackSegFlow 2026; CondScat 2026 | Only the wafer-map application was not found |
| (3) Mimic positive + same-image synthetic-defect repulsion | **Exact combination not found; moderate, combination-type novelty** | Adjacent Augmentation 2024 (same three-part shape, but its positives are global augmentations); SPD 2022; CLINE 2021 (text) | The benign side imitates the defect, so "something was added" is not enough to solve the task |

This lowers the earlier note's rating of component E ("most defensible novelty"): HLGFA was not known then.

### Cited Findings
- HLGFA injects "sparse point noise and structured stripe noise into normal samples, mimicking common contamination patterns". [FT] — [arXiv 2602.09524](https://arxiv.org/pdf/2602.09524)
- CenSynCMB: the synthesis module "supplies labelled vessel-like and calcification-like mimics". [FT] — [arXiv 2607.05325](https://arxiv.org/pdf/2607.05325)
- Adjacent Augmentation: "training images paired with synthetic normal images are designated as positive pairs"; those paired with synthetic anomaly images "are designated as negative pairs". [FT-W] — [Sensors 2024, 24(17):5616](https://pmc.ncbi.nlm.nih.gov/articles/PMC11397818/)

### Inferences
- **Do not write:** "first to add synthetic defect-like noise to normal samples", "first to synthesise hard negatives that mimic the defect", or "first to combine synthetic normal positives with synthetic anomaly negatives".
- **Defensible wording:** "To our knowledge, prior work either makes a detector robust to generic contamination noise, or labels synthetic mimics as negatives in supervised detection. We instead tie each unlabeled image to a version carrying clutter that mimics a specific defect class, and separate both from the same image with a true synthetic defect."
- The burden of proof moves to ablation: mimic clutter must beat equal-pixel random clutter, and the pull + push combination must beat each half alone. Without that, a reviewer can call it HLGFA + SPD.

### Gaps
- "Not found" is limited by the search limits listed in the last section.

## Ranked list: which works are closest, and what is the same or different?

### Takeaway
HLGFA and Adjacent Augmentation are the two new must-cite works for an SSL method. CenSynCMB is the must-cite work if the clutter is used as labelled hard negatives.

### Cited Findings

**1. HLGFA, arXiv Feb 2026, industrial anomaly detection [FT]** (highest threat to use 1)
- "normal samples often contain unavoidable nuisance factors such as hairs, stains, or contamination noise... leading to false positives." — [HLGFA](https://arxiv.org/pdf/2602.09524)
- "Noise is applied consistently to both HR and LR views, encouraging the model to focus on stable structural semantics rather than local noise, thereby reducing false positive detections." — [HLGFA](https://arxiv.org/pdf/2602.09524)
- Same: synthetic dots and stripes on normal images, treated as normal, aimed at false positives. Its clutter types overlap with dots and dashed lines.
- Different: the *same* noise is put on both views, so there is no explicit clean-to-noisy pull; alignment is between resolutions; frozen pretrained backbone; no synthetic defect and no repulsion; clutter imitates contamination, not a target class; anomaly detection with no multi-class or few-label classifier.

**2. Adjacent Image Augmentation, Sensors 2024 [FT-W]** (highest threat to use 3's structure; cites SPD)
- "Each training image serves as an anchor, generating Strong Overall, Weak Overall, and negative samples." — [PMC11397818](https://pmc.ncbi.nlm.nih.gov/articles/PMC11397818/)
- The abstract states that synthetic normal images help "learning detailed normal data features and reducing sensitivity to minor variations". — [PMC11397818](https://pmc.ncbi.nlm.nih.gov/articles/PMC11397818/)
- Same: from one anchor, a synthetic normal is pulled and a synthetic anomaly is pushed.
- Different: its "synthetic normals" are global edits (crop, colour jitter, blur, flip), i.e. ordinary SSL views, not local defect-like clutter. The anomalies are mosaic/liquify distortions, not typed defects.

**3. CenSynCMB, arXiv 2026, brain MRI microbleeds [FT]** (settles use 2)
- Motivation is the same as ours: "A model that has seen only positive lesions and generic background may therefore learn the appearance of CMBs without learning enough about nearby mimics." — [CenSynCMB](https://arxiv.org/pdf/2607.05325)
- "we render physics-guided positive CMBs and labelled hard negatives directly into real training backgrounds"; vessel-like negatives "use elongated anisotropic masks to create tubular low-signal structures". — [CenSynCMB](https://arxiv.org/pdf/2607.05325)
- Same: rule-based synthetic target **and** rule-based synthetic mimic, goal of fewer misses and fewer false alarms, small labelled set (72 subjects).
- Different: supervised segmentation; no pretraining, no pairwise or contrastive loss; the passages read do not describe making a defect/mimic pair from the same image.

**4. SPD (ECCV 2022) and COFT-AD (2024)**: same-image synthetic-defect negative without benign mimic clutter. Already analysed in the earlier note. — [SPD](https://arxiv.org/pdf/2207.14315), [COFT-AD](https://arxiv.org/pdf/2402.18998)

**5. Hu, He & Li, IEEE ITC 2021, wafer maps [FT]** (closest in the wafer domain for use 1)
- "we randomly flip good and bad dies at position (i, j)"; "With a small pn value, we largely maintain the present wafer map pattern while introducing a certain degree of perturbation... pn is set to be 0.05." — [NSF PAR 10334810](https://par.nsf.gov/servlets/purl/10334810)
- Same: noise added to a WM-811K map creates a positive view in contrastive pretraining with few labels.
- Different: independent random die flips, not scratch-like structure; negatives are other wafers (SimCLR style); no same-image defect negative.

**6. CLINE (ACL 2021), text**: a meaning-preserving edit is pulled and a meaning-changing edit is pushed. Already analysed; still the clearest analogue of use 3's logic. — [CLINE](https://arxiv.org/pdf/2107.00440)

**7. RePaste, arXiv Apr 2026, industrial [FT]**
- Dust and small scratches that score high are cut out and pasted onto the next normal image, "encouraging the model to incorporate them into the normal features". — [arXiv 2604.07097](https://arxiv.org/pdf/2604.07097)
- Same: scratch-like and dust-like content is deliberately added to normals and kept normal, while the host method (GLASS) also trains on synthetic anomalies.
- Different: pastes *mined* regions rather than synthetic clutter; goal is adapting to specification changes; no pairwise loss.

**8. CrackSegFlow, arXiv 2026, crack segmentation [FT]**
- Rendering synthetic cracks on crack-free backgrounds "directly exposes the segmentor to hard negatives such as shadows, joints, and pavement markings and reduces texture-driven false positives". — [arXiv 2601.03637](https://arxiv.org/pdf/2601.03637)
- Different: the confusers come from the background images/background generator, not a designed mimic; supervised.

**9. CondScat, arXiv Dec 2026, crack segmentation [FT]**
- "Training with synthetic shadows halves the shadow-induced false alarms (-48.8%) at unchanged accuracy." — [arXiv 2612.09271](https://arxiv.org/pdf/2612.09271)
- Different: a robustness side-study in a supervised network; shadows imitate only the darkness cue of a crack.

**10. Purely synthesised chest-nodule training [FT-W]** (same-image positive/negative twins, no mimic)
- Uses "the corresponding negative (lesion-free) images" of each synthetic positive, with a loss on the positive/negative difference and a penalty on the maximum output of negatives. — [PMC11442563](https://pmc.ncbi.nlm.nih.gov/articles/PMC11442563/)

**11. Weaker or partial matches**
- AECGAN (ECG): "pseudo-normal and pseudo-abnormal samples by adding slight and strong Gaussian noise" to features, used to train a classifier. Two-sided augmentation, but separated only by noise strength. [ABS] — [DOI 10.1145/3872429](https://doi.org/10.1145/3872429)
- Noise-induced normal augmentation: "applies noise to normal images and reconstructs them into normal images". [ABS] — [DOI 10.1109/ICCAS59377.2023.10316974](https://doi.org/10.1109/ICCAS59377.2023.10316974)
- HETMM handles *real* "hard-normal examples" that are "often mistaken for anomalies", by template matching, not synthesis. [ABS] — [arXiv 2303.16191](https://arxiv.org/abs/2303.16191)
- WDT-MD (fundus microaneurysm): pseudo-normal *labels* by inpainting, to reduce false positives. It removes lesions; it does not add mimics. [FT, partial] — [arXiv 2511.08987](https://arxiv.org/pdf/2511.08987)
- VID-AD: dataset with controlled visual distraction (clutter, light, blur); its contrastive pairs are texts. [ABS] — [arXiv 2603.13964](https://arxiv.org/abs/2603.13964)
- Lesion Harvester mines *real* hard negatives; ULDor also uses mined false positives. [SNIP] — [arXiv 2001.07776](https://arxiv.org/abs/2001.07776), [arXiv 1901.06359](https://arxiv.org/pdf/1901.06359)

### Inferences
- HLGFA's design (same noise on both views) gives a useful contrast: it can learn to tolerate noise, but its loss never states that clean and noisy versions are equal. This is the clearest technical difference for use 1.
- CenSynCMB is a natural blueprint for a simple competitor: supervised or synthetic-label training with {clean, mimic → none; synthetic defect → its class}. This cross-entropy baseline is needed before claiming a contrastive loss helps.

### Gaps
- I did not check whether HLGFA, CenSynCMB, RePaste, CrackSegFlow or CondScat has been peer-reviewed; cite as arXiv unless confirmed.

## What did the citation tracing of SPD, COFT-AD, CutPaste, NSA and DRAEM show?

### Takeaway
2,664 unique citing papers were collected and keyword-screened. No paper in the screened set was seen to combine synthetic defect-mimicking normals as positives with a same-image defect negative. The screen surfaced HLGFA, Adjacent Augmentation, RePaste and AECGAN.

### Cited Findings
- Citation records returned: SPD 1,013; COFT-AD 40; CutPaste 1,459; NSA 281; DRAEM 1,516. After merging: 2,664 unique, of which 2,129 had an abstract. — [Semantic Scholar Graph API](https://api.semanticscholar.org/graph/v1/paper/arXiv:2207.14315/citations)

### Inferences
- Screen terms included: pseudo-normal, synthetic normal, hard normal, benign, distractor, overkill, nuisance, mimic, look-alike, defect-like, dust, lint, harmless, normal perturbation, normality/label-preserving, hard negative, noise-robust, tolerant, shortcut. 117 papers matched; I read the title and a context line for each and opened the promising ones.
- Most matches used "shortcut" (identity shortcut) or "mimic" in an unrelated sense. Benign-variation papers mostly address lighting or background at test time, not synthetic clutter during training.

### Gaps
- 535 citing papers have no abstract in the API and were screened by title only.
- A paper that adds normal-side clutter but does not say so in its abstract would be missed. HLGFA's own abstract mentions it only as a "noise-aware data augmentation strategy", which shows this risk is real.
- OpenAlex returned "429 Too Many Requests", so there was no cross-check with a second index.

## What exists in industrial inspection and medical imaging?

### Takeaway
Labelling or exposing a model to look-alikes to cut false alarms is standard practice in both fields. Synthetic, rule-drawn mimics are rarer but published (CenSynCMB). For scratches specifically, I found no paper with synthetic dust or fibre used as a non-scratch distractor.

### Cited Findings
- Cracks "are easily confused with cast shadows, joints, stains, and surface texture". [FT] — [CondScat](https://arxiv.org/pdf/2612.09271)
- A painting-crack paper describes "crack-like artistic features such as brush strokes or hair" as the main confuser, but solves it by decomposition, not distractor training. [FT, partial] — [arXiv 2602.09730](https://arxiv.org/pdf/2602.09730)
- ScratchSim (2026) renders synthetic scratches with domain randomisation; a text search of the paper found no mention of lint, distractors or hard negatives. [FT, keyword check] — [arXiv 2607.27065](https://arxiv.org/pdf/2607.27065)
- Film restoration simulates dust, scratches, hair and lint, but all are *targets* to segment, not distractors. [SNIP] — [arXiv 2302.10004](https://arxiv.org/pdf/2302.10004)
- Sonar target recognition: "acoustic mimics" (real rocks and sediment) handled by hard-negative mining plus supervised contrastive learning. The authors report that "neither repays its cost at this data scale". [FT, partial] — [arXiv 2609.21061](https://arxiv.org/pdf/2609.21061)

### Inferences
- The sonar null result is a useful warning: mimic emphasis on top of a strong encoder may add nothing. Its explanation is that the curriculum was "mined on a split the encoder has already fit", which synthetic mimics would avoid.

### Gaps
- No scratch-vs-dust/fibre distractor synthesis paper found; three web searches and one Semantic Scholar query.
- Patents: one search found nuisance-filter and synthetic-defect patents but none stating synthetic *nuisance* images labelled as non-defect. [SNIP only; the KLA document I tried did not download.] This is not a freedom-to-operate check.
- A simulated-wafer scratch paper ([Springer s41060-026-01034-8](https://link.springer.com/article/10.1007/s41060-026-01034-8)) could not be opened; check whether it simulates distractors.

## Is there contrastive work with label-preserving hard positives and label-changing hard negatives in vision?

### Takeaway
The principle is established (CLINE in text, plus same-image negatives in vision). Adjacent Augmentation is the nearest vision version found; none found has a benign side that imitates the target.

### Cited Findings
- Adjacent Augmentation: positives and negatives both derive from one anchor. [FT-W] — [PMC11397818](https://pmc.ncbi.nlm.nih.gov/articles/PMC11397818/)
- CF-VLM makes counterfactual images by "minimal yet semantically crucial edits". [SNIP] — [arXiv 2506.17267](https://arxiv.org/pdf/2506.17267)
- TripletCLIP creates synthetic negative images and captions for a triplet contrastive loss. [SNIP] — [arXiv 2411.02545](https://arxiv.org/pdf/2411.02545)
- A medical SSL paper warns that rigid invariance can cause "spurious invariance, where the model fails to capture the essential medical cues", "inadvertently suppressing task-relevant features". [FT, partial] — [arXiv 2611.05734](https://arxiv.org/pdf/2611.05734)

### Inferences
- The last point is the main scientific risk here. If the clutter looks too much like a real faint scratch, the invariance term teaches the encoder to ignore real scratches and **increases** missed scratches. The repulsion term is a reason to combine both; test this directly by sweeping mimic difficulty and reporting misses and false alarms separately.

### Gaps
- arXiv abstract queries for "label-preserving" + "label-altering" + contrastive, "semantic-preserving" + "hard positive" (cs.CV), "benign perturbations" + anomaly (cs.CV), and "normal variations" + "synthetic anomalies" + "false positives" returned nothing.

## Do wafer-map papers use random or non-pattern noise as a training signal?

### Takeaway
Yes. Random die noise as an SSL positive is known since 2021 and helps. Structured, scratch-mimicking noise was not found.

### Cited Findings
- Hu et al. (ITC 2021), WM-811K, balanced accuracy without → with random die noise, averaged over transformation combinations: 5% labels 80.26 → 81.35; 10% 80.24 → 81.79; 20% 81.73 → 83.82. [FT] — [NSF PAR 10334810](https://par.nsf.gov/servlets/purl/10334810)
- A follow-up (CLLD) also uses "random noise" in both of its augmentation sets, and its inter-wafer augmentation superimposes two wafers to make new pattern classes. [FT, partial] — [NSF PAR 10521458](https://par.nsf.gov/servlets/purl/10521458)
- A momentum-contrast wafer paper goes the other way: it *removes* random dies by median filtering (3×3) and uses rotation and flipping as augmentation. [FT-W] — [Appl. Sci. 2023, 13(10):5894](https://www.mdpi.com/2076-3417/13/10/5894)
- A topological-data-analysis paper adds randomly generated defects as noise when simulating ring, scratch and cluster maps. [SNIP] — [arXiv 2209.08945](https://arxiv.org/pdf/2209.08945)
- Autoencoder augmentation adds noise in latent space for class balance. [SNIP] — [arXiv 2411.11029](https://arxiv.org/pdf/2411.11029)

### Inferences
- "Random die noise" must be a baseline or already be in the ordinary views, and the paper should cite Hu et al. for noise invariance in wafer SSL.
- A 3×3 median filter would probably also damage one-die-wide scratches, which supports learning noise tolerance rather than filtering. This is reasoning, not a sourced result.

### Gaps
- SWaCo's augmentation study could not be read (abstract only), and a 2025 mixed-type contrastive paper ([PMC11860719](https://pmc.ncbi.nlm.nih.gov/articles/PMC11860719/)) was blocked by a browser check. Read both by hand.

## What ablation gains were reported?

### Takeaway
Gains from normal-side clutter are real but modest, mostly in false alarms and localisation. No study found reports a statistically firm gain, and none reports a scratch-like class under few-label classification.

### Cited Findings

| Work | Component isolated | Result |
|---|---|---|
| [HLGFA](https://arxiv.org/pdf/2602.09524) Table 3, MVTec AD [FT] | Noise-aware augmentation, without → with | Image AUROC 96.7 → 97.4; image AP 98.7 → 99.1; pixel AUROC 97.7 → 98.0; **pixel AP 57.0 → 65.3**; PRO 88.2 → 90.2 |
| [CenSynCMB](https://arxiv.org/pdf/2607.05325) Table IV [FT] | Real → + synthetic lesions → + mimics | Recall 76.9 → 73.6 → 75.3; precision 74.6 → 77.0 → 79.3; F1 71.7 → 73.1 → 74.3; **false positives/subject 1.4 → 1.0 → 0.8** |
| [Hu et al.](https://par.nsf.gov/servlets/purl/10334810) Table II [FT] | Random die noise as a view | +1.1 / +1.6 / +2.1 points balanced accuracy at 5 / 10 / 20% labels |
| [CondScat](https://arxiv.org/pdf/2612.09271) [FT] | Training with synthetic shadows | Shadow false alarms -48.8% "at unchanged accuracy" |
| [RePaste](https://arxiv.org/pdf/2604.07097) [FT] | Re-pasting over GLASS | S-AUROC +0.59 / +0.50 points in its two scenarios |
| [Adjacent Augmentation](https://pmc.ncbi.nlm.nih.gov/articles/PMC11397818/) [FT-W] | Synthetic normals | **No isolating ablation**; only the negatives are ablated |
| [CrackSegFlow](https://arxiv.org/pdf/2601.03637) [FT, partial] | Whole synthesis pipeline | +5.37 mIoU / +5.13 F1; no separate figure for the hard-negative backgrounds was seen |

- CenSynCMB cautions that its evidence "remains trend-level rather than statistically definitive"; no paired synthesis ablation test reached p < 0.05. — [CenSynCMB](https://arxiv.org/pdf/2607.05325)

### Inferences
- CenSynCMB shows the pattern to expect: synthetic targets alone cut false alarms but lost some recall (-3.3 points), and adding mimics recovered part of it (+1.7). These differences are within its wide intervals (about ±9-10), so treat them as a hypothesis only.
- Plan several seeds and report both error directions. Expected effects are of the order of 1-2 points in macro metrics, easily hidden by seed noise.
- Suggested minimum table: ordinary views with random die noise; + mimic pull only; + same-image push only; + both; equal-pixel non-mimic clutter + push; same synthetic data with cross-entropy labels (CenSynCMB style); clutter on both views (HLGFA style).

### Gaps
- HLGFA's ablation has no seeds or intervals in the passages read.
- No published test found that compares mimic clutter with equal-amount non-mimic clutter. This would be a genuine contribution.

## Which searches found nothing, and what limits the verdict?

### Takeaway
The "not found" verdict for use 3 rests on one full citation trace plus about 15 web searches, not on a complete literature review.

### Cited Findings
- None (search log only).

### Inferences
- Confidence: high that use 2 is not novel; high that the general principle of use 1 is not novel; moderate that the exact form of use 3 is unpublished.

### Gaps
- **Nothing matching found for:** dust/fibre/lint distractors for scratch detection; simulated dust as contrastive positive with synthetic defect as negative; synthetic confounders in lesion SSL pretraining; "overkill" reduction by synthetic false defects; wafer-map scratch-mimicking noise as a training signal.
- Semantic Scholar keyword search was mostly rate-limited: of 8 final queries, 5 failed (crack-like negatives, pseudo-defect overkill, semantic-preserving/altering, both wafer queries). An earlier batch also failed. The citation endpoint worked.
- OpenAlex was rate-limited, and IEEE Xplore and OpenReview were not searched directly. Korean- and Chinese-language literature was not searched.
- Citations of HLGFA, CenSynCMB and Adjacent Augmentation were not traced. Do this shortly before submission, since the two closest threats appeared in 2026.

# Prior art for the self-supervised pretraining ideas

Evidence tags: [FT] = opened the paper text and read the relevant passage (not necessarily the whole paper). [ABS] = abstract only. [SNIP] = search result or summary tool only. [TITLE] = bibliographic record only. [CODE] / [LOCAL] = read or measured in this repository. "Not found" means not found in the searches listed at the end, not proof of absence.

## Overall verdict: is any of these worth a paper on novelty alone?

### Takeaway
No. Four of the five are not new or are small combinations. Only die-grain matching (idea 3) has no direct match in the wafer papers found, and it is best treated as one component of a paper. It also has an implementation problem that must be fixed before any claim.

### Cited Findings

| Idea | Closest work | Verdict | Paper on novelty alone? |
|---|---|---|---|
| 1. Mean of 4 masked predictions vs EMA target | [ExtreMA](https://arxiv.org/pdf/2206.04667) [FT] | **Not new** in principle; averaging before the loss is a small variation | No |
| 2a. Clustering SSL with one big "empty" cluster (75% prior) | [Self-labelling with arbitrary priors](https://arxiv.org/pdf/2006.13662), [PMSN](https://arxiv.org/pdf/2210.07277) [FT] | **Incremental** | No |
| 2b. Classifier with no prototype for normal, only a scalar threshold | [ADNet](https://arxiv.org/pdf/2203.02048), [NOTA threshold](https://arxiv.org/pdf/2104.08481), [SuperGlue dustbin](https://arxiv.org/pdf/1911.11763) [FT] | **Not new** in general; no wafer version found | No, and it lowered our scores |
| 3. Die-grain matching | [Resampling-factor estimation](https://doi.org/10.1117/1.2912053) [SNIP], [pixel-art block detection](https://www.mdpi.com/2076-3417/16/5/2314) [FT, partial] | Estimator: **not new**. Use in wafer synthesis: **possibly new, narrow** | No; useful as a component |
| 4a. Twin margin | Covered in the earlier note `SymTwin 논문 요건 점검/method_novelty.md` (SPD, COFT-AD) | **Incremental** | See that note |
| 4b. 12x12 residual localization | [FC-Siam-diff](https://arxiv.org/pdf/1810.08462), [Self-Pair](https://arxiv.org/pdf/2212.10236) [FT] | **Incremental** | No |
| 4c. 6x6 complementary views | [SeqCo-DETR](https://arxiv.org/pdf/2303.08481), [KDC-MAE](https://arxiv.org/pdf/2411.12270) [FT] | **Not new** | No |
| 5a. Rotated-OR pretext | [CLLD inter-wafer OR](https://par.nsf.gov/servlets/purl/10521458) [FT] | **Possibly new as an exact task**, but built from known parts | No; worst result of the group |
| 5b. Inpainting SSL | [MAE for wafer bin maps](https://doi.org/10.1016/j.eswa.2024.123601) [TITLE] | **Not new** | No |
| 5c. DINO + JEPA | [iBOT](https://arxiv.org/pdf/2111.07832), [C-JEPA](https://arxiv.org/pdf/2410.19560) [FT] | **Incremental**; no wafer JEPA found | No |

### Inferences
- "Not found on wafers" is a weak claim when the general method is well known. Reviewers would call it an application.

### Gaps
- Several wafer papers sit behind paywalls (see the final section).

## Idea 1: latent multi-mask ensemble consistency

### Takeaway
Not new in principle. ExtreMA already predicts the unmasked image's EMA embedding from several masked copies with a cosine loss. The one remaining difference is averaging the predictions before the loss.

### Cited Findings
**Exact definition** [CODE: `wafer/ver6.py`, `_views`, `consistency_loss`, `_pooled_loss`; `wafer/augment.py`, `checker_mask`]
- The EMA encoder (momentum 0.996) encodes the unmasked image, which is itself randomly rotated.
- Four copies are each rotated by an independent random angle and masked with a 50% checkerboard at a random offset. Cells are 12 px at first and 6 px later.
- The online encoder (ResNet-18) and a 2-layer predictor give p1..p4. The loss is `1 - cos(mean(p_i), z)`. There is no decoder, no mask token, no negatives, and by default no projector.
- The four masks are not complementary by construction. They share the checkerboard pattern with random offsets.

**Closest works**
- **ExtreMA** — closest match. "the momentum encoder processes the full image crop and the base encoder processes the masked image crop"; the masked representation predicts the unmasked one "by simply minimizing the cosine distance". On multiple masks: "The loss as well as the gradient are averaged over multiple masked inputs". [FT] — [arXiv 2206.04667](https://arxiv.org/pdf/2206.04667)
  - Same: EMA target of the unmasked image, several masks, instance-level cosine loss, no mask-token decoder.
  - Different: it averages losses, we average predictions; ViT with 75-90% random masks, ours is a ConvNet with 50% checkerboard; ours adds independent full rotations.
- **MSN** — M masked anchor views are matched to an unmasked target through prototypes. "a random mask is applied to the anchor view, while the target view is left unchanged." [FT] — [arXiv 2204.07141](https://arxiv.org/pdf/2204.07141). Different: a prototype cross-entropy per view.
- **Masked Siamese ConvNets** — the ConvNet case. "We generate multiple masked inputs and apply joint-embedding loss on asymmetric pairs"; this raised accuracy from 65.6% to 67.4%. It also uses random grid masks. [FT] — [arXiv 2206.07700](https://arxiv.org/pdf/2206.07700)
- **data2vec 2.0** — reuses "target representations for multiple masked versions of each sample". Patch-level targets and a decoder. [FT] — [arXiv 2212.07525](https://arxiv.org/pdf/2212.07525)
- **EMP-SSL** — averages embeddings of many patches, then pulls each patch to that mean with cosine similarity. So "use the mean of many view embeddings" is known. The mean there is the target, not the prediction. [FT] — [arXiv 2304.03977](https://arxiv.org/pdf/2304.03977)
- **I-JEPA** — predicts latent features of masked blocks, so it is spatial rather than global. [title page opened; method described from general knowledge] — [arXiv 2301.08243](https://arxiv.org/pdf/2301.08243)
- **SwAV multicrop** — multi-view against shared targets, using crops and cluster codes. [title page opened; method described from general knowledge] — [arXiv 2006.09882](https://arxiv.org/pdf/2006.09882)

**Our own evidence** [LOCAL: `EXPERIMENTS.md`, stage 2]
- Mean-then-loss 0.831 vs per-view loss 0.826 test macro F1. The per-view version's two-seed mean is 0.820.
- The same method moved from 0.831 to 0.783 on seed 1 (two-seed mean 0.8074).

### Inferences
- **Verdict: not new; not worth a paper.** The only distinctive step is mean-before-loss, and its 0.5-point gain is about a tenth of the seed-to-seed swing.
- Mathematically the change is small. With unit-length predictions, mean-then-cosine equals the average cosine divided by the length of the mean vector.
- The document's phrase for this stage, "our own pretraining proposal", should not be used as a novelty claim in a paper.

### Gaps
- I found no paper that averages predictor outputs across masks before a cosine loss to an EMA target, but I ran only one search aimed at this. Do not claim "first".

## Idea 2: null-basket SSL and classifier

### Takeaway
There are two separate ideas here, and the short description fits only the second. The SSL stage **does** have a prototype for the empty cluster. Only the fine-tuning head removes it, and that design is long established outside wafers.

### Cited Findings
**Exact definition** [CODE: `scripts/run_null_basket.py`]
- *SSL stage* (`NullBasketSSLModel`, `prior_sinkhorn`): 1 "empty" + 24 "defect" unit prototypes. Sinkhorn assigns samples with a fixed prior of 0.75 for the empty cluster and 0.25/24 for each other cluster. Loss is SwAV-style swapped prediction plus two complementary 6x6 masked views and their average. The empty prototype starts at the mean embedding; later versions use fixed orthogonal prototypes. No labels tie cluster 0 to normal wafers.
- *Fine-tuning head* (`NullBasketHead`): 2 cosine prototypes for each of 8 defect classes. The normal logit is `scale * tau`, one learned scalar that is the same for every image. Training is ordinary 9-way cross-entropy.

**Closest works for the head**
- **ADNet (Medical Image Analysis 2022)** — the same argument and mechanism. It avoids "modeling the large and heterogeneous background class", keeps only a foreground prototype, scores by scaled cosine similarity (scale 20), and thresholds "using a learned threshold". [FT] — [arXiv 2203.02048](https://arxiv.org/pdf/2203.02048). Different: pixel-level, one foreground class, few-shot episodes.
- **None-of-the-above in few-shot relation classification (2021)** — multi-class version. It describes assigning the none category to queries "whose similarity to all of the target classes does not surpass a predetermined (possibly learned) threshold". [FT] — [arXiv 2104.08481](https://arxiv.org/pdf/2104.08481)
  - This paper also argues **against** the threshold design: learned vectors for "none" beat it in all four settings (for example 79.06 vs 63.41, 5-way 1-shot at 15% none rate).
- **SuperGlue** — the dustbin row and column are "filled with a single learnable parameter" z, then Sinkhorn is applied. This is the scalar-null idea inside optimal transport. [FT] — [arXiv 1911.11763](https://arxiv.org/pdf/1911.11763)
- **Adaptive thresholding (ATLOP)** — replaces a global threshold with "a learnable threshold class"; returns "none" when no class exceeds it. The threshold depends on the input. [FT] — [arXiv 2010.11304](https://arxiv.org/pdf/2010.11304)
- **Entropic Open-Set / Objectosphere** — "we do not add an additional softmax output for the background class"; it raises entropy and shrinks features for background. It also says learning with rejection or background classes "has been around for decades". [FT] — [arXiv 1811.04110](https://arxiv.org/pdf/1811.04110)
- **PROSER** — a dummy classifier acts as the threshold between known and unknown. [FT] — [arXiv 2103.15086](https://arxiv.org/pdf/2103.15086)
- **Negative prototypes** — learns negative prototypes instead of a fixed threshold, the opposite choice. [SNIP] — [CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/papers/Huang_Task-Adaptive_Negative_Envision_for_Few-Shot_Open-Set_Recognition_CVPR_2022_paper.pdf)

**Closest works for the SSL stage**
- **Self-labelling video clustering** — has a section "Clustering with arbitrary prior distributions": "changing the label prior amounts to choosing a different cluster marginal r". [FT] — [arXiv 2006.13662](https://arxiv.org/pdf/2006.13662)
- **PMSN** — extends masked siamese networks "to support the use of arbitrary feature priors" for imbalanced data. [FT] — [arXiv 2210.07277](https://arxiv.org/pdf/2210.07277)
- **P2OT (ICLR 2024)** — imbalanced clustering by partial transport, with an added "virtual cluster" for the unassigned mass. [FT] — [arXiv 2401.09266](https://arxiv.org/pdf/2401.09266)
- **OTA (object detection)** — adds "another supplier - background who supplies negative labels to make up the rest", solved with Sinkhorn. This is a dominant background node with its own large mass. Supervised. [FT] — [arXiv 2103.14259](https://arxiv.org/pdf/2103.14259)

**Wafer side**
- Open-set wafer papers reject *unknown* patterns while "Normal" remains an ordinary class: [Frittoli et al.](https://arxiv.org/pdf/2208.14071) fit a Gaussian mixture on classifier features, and their class list includes 20,309 "Normal" maps. [FT] Another open-set wafer paper is known by record only: [Support Weighted Ensemble](https://doi.org/10.1109/tsm.2020.3012183). [TITLE]
- I found no wafer paper that treats normal as "matches no defect prototype".

**Our own evidence, single seed** [LOCAL: `results/k12*_eval.json`]

| Run | Val macro | Test macro | Test Scratch F1 |
|---|---|---|---|
| Null-basket SSL + ordinary linear head | 0.8166 | 0.8279 | 0.5726 |
| Same encoder + threshold head | 0.8088 | 0.8073 | 0.4980 |
| Null-basket SSL, view version 2 | 0.8016 | 0.8214 | 0.4428 |
| Null-basket SSL, view version 3 | 0.8057 | 0.8085 | 0.4685 |
| Reference SimCLR | 0.8202 | 0.8391 | 0.6161 |

### Inferences
- **Verdict: head not new; SSL stage incremental; not worth a paper.**
- The head can be described very simply. A normal logit that does not depend on the image is the reference-category setup of multinomial logistic regression, here with cosine scores. A reviewer may point this out at once.
- It also performed worse than a plain linear head in our only direct comparison, and the NOTA paper reports the same direction in another field. That is two weak signals against the idea.
- What remains unmatched is the exact SSL recipe: one dominant cluster with a hand-set 75% prior, plus many small uniform clusters, on wafers. This is a prior setting inside known machinery.
- The 75% prior is an assumption about how common normal wafers are. It should be described as such in any write-up.

### Gaps
- "NTU" in the assignment could not be resolved to a specific method. Searches returned nothing relevant.
- The direct comparison is one seed, so "the threshold head hurts" is suggestive, not proven.

## Idea 3: die-grain matching

### Takeaway
This is the only idea without a direct wafer precedent in my searches. The estimator is old image-processing ground, so what may be new is narrow: snapping synthetic wafer defects and noise to each wafer's apparent die size. The current code mostly estimates the wrong size, because it runs after a random-angle rotation.

### Cited Findings
**Exact definition** [CODE: `scripts/run_k13_ssl.py`, `estimate_die_grain`, `snap_mask_to_grain`, `add_grain_matched_noise`; reused in `run_hybrid_ssl.py`]
- Maps of many native sizes are nearest-neighbor resized to 96x96, so one die becomes a block of pixels.
- The estimator picks a block size g of 1, 2 or 3 from how many failing pixels survive 2x2 and 3x3 erosion. Maps with under 12 failing pixels or a fail rate of 35% or more get a random 1 or 2.
- Synthetic defect masks and hard-negative distractors are max-pooled and re-expanded in g x g blocks. Background noise is drawn on a g x g grid.
- **Correction to the brief:** the SSL occlusion masks are not matched to the die grid. They are fixed 6 px cells. Only synthetic defect masks are snapped.
- `run_wafer_recl.py` uses a different estimator (`_estimate_die_scale`, counting columns and rows where the value changes) and only thickens synthetic scratches with it.

**Closest works: the estimator**
- **Suwendi & Allebach (2006, 2008)** — estimate rational nearest-neighbor and bilinear resampling factors above 1x in both dimensions. This is a more general version of our estimator. [SNIP] — [J. Electronic Imaging](https://doi.org/10.1117/1.2912053), [SPIE version](https://doi.org/10.1117/12.647924)
- **Pixel-art block-size detection (2026)** — tests each common divisor k of width and height: downscale by k, upscale, accept if identical. It then edits on the recovered unit grid. Assumes integer factors. [FT, partial] — [MDPI Applied Sciences](https://www.mdpi.com/2076-3417/16/5/2314)

**Closest works: wafers of different die counts**
- **Polar-region wafer classifier (2024)** — handles other die counts by resizing to 26x26 ("resized to reduce or increase the number of dies") and by polar features. Its augmentation is rotation; synthetic Donut patterns address class imbalance, not die size. [FT, partial] — [MDPI Electronics](https://www.mdpi.com/2079-9292/13/7/1360)
- **Frittoli et al.** — avoid the problem using sparse convolutions that process "data at an arbitrary resolution". This is an alternative a reviewer may raise, though it concerns fine defect coordinates rather than die maps. [FT] — [arXiv 2208.14071](https://arxiv.org/pdf/2208.14071)
- Resizing all maps to one grid (for example 36x36) is common practice. [SNIP] — [arXiv 2411.19422](https://arxiv.org/pdf/2411.19422)

**Our own evidence, all single seed** [LOCAL]

| Comparison | Val macro | Test macro | Test Scratch F1 |
|---|---|---|---|
| Synthesis pipeline with grain (`k13_10`) | 0.8542 | 0.8629 | 0.6992 |
| Same, grain fixed at 1 (`k13_10e`) | 0.8384 | 0.8349 | 0.6084 |
| VICReg + twin base | 0.8434 | 0.8671 | 0.6812 |
| Base + grain only | 0.8372 | 0.8360 | 0.6154 |
| Base + hard negatives | 0.8417 | 0.8571 | 0.6743 |
| Base + hard negatives + grain | 0.8466 | 0.8632 | 0.6897 |

- Grain alone also raised normal-to-Scratch false alarms on validation from 47 to 87.

**Estimator check I ran (CPU only, read-only, 6,000 random wafers, true size from the stored native map shapes)** [LOCAL]

| Condition | Agreement with true size (rounded, limited to 1-3), sparse maps |
|---|---|
| Unrotated map | 83% |
| After random rotation, **which is what the synthesis code does** | **48%** |

- The largest class alone is 56% of wafers. After rotation, the most common error is calling size-3 wafers size 2.
- The second estimator collapses completely after rotation. Its correlation with true scale falls from 0.93 to 0.09, and its median reads 1.0 when the true median is 2.6. In `run_wafer_recl.py` it is called on rotated maps, so the scratch-thickening step rarely activates.
- 78% of wafers have a true scale more than 0.15 from any whole number, so g x g blocks cannot line up exactly with real dies.

### Inferences
- **Verdict: possibly new, but narrow; not enough for a paper alone.** Reasonable wording: "to our knowledge, prior wafer augmentation work does not match synthetic defects to each map's apparent die size after resizing."
- A reviewer will ask why the size is estimated at all, since the dataset stores each wafer's native dimensions. The cleaner method is to draw defects and noise **on the native die grid and then resize**. That is exact and handles non-integer scales. It is also so natural that it looks like careful preprocessing rather than a method.
- The estimation story only makes sense where native sizes are lost.
- Reported gains cannot yet be credited to "matching the die size", because the size used was wrong about half the time. The effect may come from thicker or blockier synthetic defects. The two ablations also disagree in sign.
- **Cheap decisive test:** three arms, at least three seeds, same pipeline: (a) no matching, (b) random block size from the same distribution, (c) native-grid synthesis before resize and rotation. Only (c) beating (b) supports the claim. Report small and large wafers separately.
- If (c) wins, a more interesting angle is the *shortcut*: synthetic defects whose block size differs from the host wafer can be recognised by texture alone.

### Gaps
- I did not find a wafer paper on this, but most IEEE Trans. Semiconductor Manufacturing papers are paywalled, and preprocessing details like this rarely appear in abstracts. An unreported precedent is plausible.
- The Suwendi & Allebach text was not opened.
- One patent on synthetic training data ([US 11200659](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11200659)) appeared in results but failed to load. Its relevance is unknown.

## Idea 4: residual injection, twin margin, residual localization, complementary views

### Takeaway
Incremental. The twin margin was already judged in the earlier note. The localization head is synthetic change detection, and complementary masked views are published.

### Cited Findings
**Exact definition** [CODE: `scripts/run_wafer_recl.py`]
- Each wafer x gets a twin x+ with a synthetic defect painted on normal dies: 50% scratch curve, 35% ellipse cluster, 15% partial arc.
- *Non-contrastive version:* VICReg pulls each full image to the average embedding of its two complementary masked views. A softplus margin (one or three terms) requires the x/x+ similarity to be lower than the similarity of each to its own masked views. The contrastive version uses NT-Xent instead.
- *Localization:* a head on `f12(x+) - f12(x)` predicts which 12x12 tiles changed, using weighted BCE. x and x+ are pixel-aligned.
- *Complementary views:* 6 px cells are split at random 40-60%; one view hides a set, the other hides the rest. Each view then gets its own rotation, flip and light noise.

**Closest works**
- Twin margin: SPD, COFT-AD, CARLA and others are analysed in `research_notes/SymTwin 논문 요건 점검/method_novelty.md`. Not repeated here.
- **FC-Siam-diff** — shared encoder; the decoder receives "the absolute value of their difference" to detect changes. Same structure as our head, with a signed difference and a coarse grid in ours. Supervised. [FT] — [arXiv 1810.08462](https://arxiv.org/pdf/1810.08462)
- **Self-Pair (WACV 2023 per general knowledge; venue not checked)** — makes a "bi-temporal pair image with a single temporal image" by synthetic edits and trains change detection from the known change map. This covers training on self-made image/edited-image pairs with a free mask. [FT] — [arXiv 2212.10236](https://arxiv.org/pdf/2212.10236)
- **SeqCo-DETR** — complementary masks on the two branches of a siamese SSL model with a momentum network. [FT; "strict inverse" detail from SNIP] — [arXiv 2303.08481](https://arxiv.org/pdf/2303.08481)
- **KDC-MAE** — "dual complementary masks" through a shared-weight encoder with a KL term between the two representations. Audio-video data. [FT] — [arXiv 2411.12270](https://arxiv.org/pdf/2411.12270)
- **CoMA** — complementary masking for pretraining. [TITLE] — [arXiv 2511.05929](https://arxiv.org/abs/2511.05929)
- ExtreMA also samples its masks "without replacement" and discusses "complementarity" among them. [FT] — [arXiv 2206.04667](https://arxiv.org/pdf/2206.04667)

**Our own evidence, single seed** [LOCAL]
- Complementary-view SSL (`k11_2`, `k11_3`): test macro 0.8238 and 0.8116, below reference SimCLR at 0.8391.
- In the four-part ablation summary, the version with only VICReg + twin scored 0.8671 test macro, against 0.8553 with all four parts. Removing the twin term gave the largest drop (0.8022).

### Inferences
- **Verdict: 4b incremental, 4c not new; not worth a paper beyond the twin itself.**
- Our ablations say the twin term carries the gain, while masking and localization do not help on ResNet-18. Leaving both out would make a simpler and stronger paper.

### Gaps
- I did not find a pretraining paper that uses feature differences of an image and its synthetic-defect twin for localization, but I ran no dedicated search for it.

## Idea 5: rotated OR, inpainting, DINO + JEPA

### Takeaway
Inpainting is not new. DINO + JEPA is a combination of known losses. The rotated-OR pretext has no exact match, but it gave the worst result of all these ideas.

### Cited Findings
**Rotated OR** [CODE: `run_k13_ssl.py`, `make_rot_or_batch`]
- Definition: x is combined by logical OR with its own copy rotated by 45-315 degrees. A classifier separates this from x with random noise added to the same expected fail rate. A second head regresses the wafer's rotational self-overlap beyond chance. A SimCLR term runs alongside.
- **CLLD (ITC 2023)** — OR between two *different* wafers, as augmentation: "equivalent to a 'logic or' operation that preserves the bad die patterns from both wafer maps." It also uses random rotate-twist. [FT] — [CLLD](https://par.nsf.gov/servlets/purl/10521458). Different: no self-rotation, no density-matched control, no discrimination task.
- **Rotated-patch pasting** — pastes a rotated, shrunken copy of an image onto itself and predicts the angle. [SNIP] — [arXiv 2108.00475](https://arxiv.org/pdf/2108.00475)
- Our result: val 0.7865, test 0.7943, test Scratch F1 0.3267. [LOCAL: `k13_3_rot_or_eval.json`] This is below training with no SSL (0.8029 / 0.8204). [LOCAL: part 1 summary]

**Inpainting** [CODE: `make_inpaint_batch`]
- Definition: hide about 35% of 4x4 px blocks, then predict each hidden block's fail density and whether it has any fail, with a decoder used only in SSL. Low-fail wafers get higher weight.
- **MAE for complex wafer bin maps** exists. [TITLE; abstract unavailable] — [ESWA 2024](https://doi.org/10.1016/j.eswa.2024.123601). A second wafer MAE paper is listed in `SymTwin 논문 요건 점검/publication_requirements.md`.
- Our result: val 0.8006, test 0.8130, below reference SimCLR. [LOCAL]

**DINO + JEPA** [CODE: `run_wafer_dino_jepa.py`]
- Definition: an EMA teacher sees the full wafer. The student sees one rotated view and two complementary masked views. DINO loss covers those three plus the average of the masked two. A small predictor with a mask token regresses the teacher's 12x12 features at hidden tiles, with defect tiles weighted 4x.
- **iBOT** — already joins global self-distillation (the DINO loss) with self-distillation on masked patches. "The first loss L[CLS] is self-distillation between cross-view [CLS] tokens. The second loss LMIM is self-distillation between in-view patch tokens". Different: distributions rather than regressed features, no separate predictor. [FT] — [arXiv 2111.07832](https://arxiv.org/pdf/2111.07832)
- **C-JEPA** — joins I-JEPA with VICReg, so JEPA plus an invariance loss is known. [FT] — [arXiv 2410.19560](https://arxiv.org/pdf/2410.19560)
- An existing wafer SSL benchmark thesis already compares DINO and MAE among 12+ frameworks. [from the earlier note] — [thesis](https://github.com/faris-k/self-supervised-wafermaps/blob/master/reports/MS_Thesis_Public.pdf)
- No JEPA paper on wafer maps was found: arXiv API returned 0 results for wafer + JEPA and wafer + "joint-embedding predictive".
- Our result: val 0.8200 for the flat head with the linear-probe-then-fine-tune recipe. [LOCAL: `spwnet_v2_dino_jepa_eval.json`]

### Inferences
- **Verdicts:** rotated OR possibly new as an exact task but not publishable with a negative result; inpainting not new; DINO + JEPA incremental ("first JEPA on wafers" would be an application claim).
- Rotated OR may fail because rotation-symmetric patterns barely change under OR, so the label is weak for rings and near-full maps, while the noise control has a different texture. This is a hypothesis, not tested.
- These runs are still useful as a supporting table of failed alternatives.

### Gaps
- The full text of the wafer MAE papers was not accessible, so I cannot say whether they weight sparse wafers or predict fail density.

## Search log and limits

### Takeaway
Coverage is good for general computer vision and weak for paywalled wafer journals. Any "first" claim needs a manual IEEE Xplore check.

### Cited Findings
Searches that returned nothing relevant:
- arXiv API, zero results: `"wafer map" AND "die size"`; `wafer AND JEPA`; `"joint-embedding predictive" AND wafer`; `"wafer map" AND masked`. One unrelated result: `wafer AND DINO`. This API matches titles and abstracts, not full text ([arXiv API](https://export.arxiv.org/api/query?search_query=all:wafer+AND+all:JEPA)).
- Web search, no match for the exact concept: die-size-aware wafer augmentation or synthesis (three phrasings); threshold-only normal class with defect prototypes (three phrasings); image combined with its own rotated copy as a pretext task; "NTU" / null prototype.
- Crossref, nothing on point: wafer inpainting pretraining; wafer die-size normalization; wafer self-distillation; wafer rotation pretext.

Sources that failed: OpenAlex (rate limit, all queries); US patent 11200659 (load failure). Semantic Scholar had no abstract for the wafer MAE paper.

### Inferences
- Before using "to our knowledge" for idea 3, check IEEE Xplore by hand for: "die size" + "wafer map" + augmentation; "chip size" + "wafer bin map" + synthetic; and "simulated wafer map" + "resolution".

### Gaps
- OpenReview, CVF and GitHub code were not searched separately.
- All local scores quoted are single-seed unless stated. They show direction only.

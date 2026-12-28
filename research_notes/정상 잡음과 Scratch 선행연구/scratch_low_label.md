# Scratch under scarce labels: prior work, numbers to beat, and label ambiguity (checked 2026-12-27)

Evidence tags: **[FULL]** = number read in the full text, table or figure. **[ABS]** = abstract only. **[SNIP]** = search-result summary only, page not opened. **[2nd]** = quoted by another paper. **[CODE]** = public repository, not peer reviewed. **[calc]** = computed here from cited cells.

"S→none" = Scratch map predicted as none (a miss). "none→S" = false alarm. "pp" = percentage points. For reference, 1% of the 1,193 labelled Scratch maps is about 12 maps, or about 10 after an 80% training split.

## 1. Is "keep Scratch from being missed when labels are extremely scarce" an open problem?

### Takeaway
**Probably open in its narrow form, not open in its broad form.** No paper was found that (a) uses all 9 classes including none, (b) trains on about 1% of labels or about 10 Scratch maps, and (c) reports Scratch F1 or S→none. However, "rare wafer classes with few labels", "better Scratch recall" and "synthetic scratches" have each been claimed separately. The claim must therefore be the combination plus the measurement.

### Cited Findings

**Nearest prior work, ranked by threat to a novelty claim**

| # | Work | Scarce labels? | Scratch focus? | none included? | What is left open |
|---|---|---|---|---|---|
| 1 | Jeong & Jung, hierarchical clustering (Korean J. Applied Statistics 2022, plus US/KR patent application) | **Yes**: 4 maps per defect class + 12-472 none | **Yes**, highlights Scratch detection | **Yes** (defect vs normal stage) | One die size only (44x41, 48 Scratch maps). Rule/clustering method, no representation learning. Per-class Scratch is reported only for the full-training case |
| 2 | ASME JMSE 2024: pre-train on simulated maps, fine-tune on few real maps | **Yes**, few-shot | Not in abstract | Unknown | Full text blocked. **Must be read** |
| 3 | IEIE (Korea) 2026: diffusion augmentation for long-tailed maps | Partly: 30 / 80 images per class | Not in abstract | Only 5 defect classes are evaluated | Classes not named in abstract. **Must be read** |
| 4 | ClimEx, IEEE Access 2026 | **Yes**, 1/5/10% | No, all minority classes | Yes | No per-class Scratch numbers |
| 5 | MM-WAE, Micromachines 2026 | **Yes**, 5/10% | Mentions Scratch as a hard class | Yes | Gives a Scratch confusion row at 5%, but its metrics look inconsistent (section 3) |
| 6 | Int. J. Production Research 2026 | No, full labels | **Yes**, Scratch recall is a headline number | Yes, natural distribution | Label scarcity |
| 7 | Wafer-adapted cGAN, Applied Sciences 2027 | No, full labels | **Yes**, Scratch is the main gain | **No** | none class and label scarcity |

Sources and quotes:
- (1) "learning for semiconductor wafer pattern detection and classification may be performed using only five or less samples for each failure pattern and 100 or more normal samples"; "A case of scratch failure is notable among the results." The few-sample condition is also dependent claim 10. Status shown as pending [FULL] — [US20240248959A1](https://patents.google.com/patent/US20240248959A1/en). Journal version with the same 6,133-map data [FULL, partly garbled text layer] — [KoreaScience](https://koreascience.or.kr/article/JAKO202220860167749.pdf)
- (2) "pre-training a classification network with sufficient amounts of simulated WBMs and then fine-tuning it with a few real-WBMs"; it "outperforms the meta-learning methods" [ABS] — [ASME JMSE 146(7)](https://doi.org/10.1115/1.4065255)
- (3) Fine-tunes Stable Diffusion with DreamBooth, using real normal maps for prior preservation. Abstract says macro-F1 and balanced accuracy improve over no augmentation and over geometric augmentation, at 30 and 80 images per class and in a long-tail condition, on "5 defect classes" (translated) [ABS] — [J. IEIE 63(9)](https://doi.org/10.5573/ieie.2026.63.9.99)
- (4) "addresses the extreme class imbalance problem commonly found in WBM datasets through consistency regularization and pseudo-labeling". Full text searched: the word "Scratch" does not appear and there is no per-class table [FULL] — [ClimEx](https://doi.org/10.1109/access.2026.3659740)
- (5) Claims "marked improvements in the classification of minority classes" at 5% labels [FULL] — [MM-WAE](https://doi.org/10.3390/mi17030367)
- (6) "improving Scratch recall from 0.388 to 0.725 relative to the baseline while maintaining stable performance on the normal class" [ABS] — [IJPR](https://doi.org/10.1080/00207543.2026.2752511)
- (7) "wafer-adapted cGAN augmentation can improve minority-class classification, particularly for Scratch" [FULL] — [Applied Sciences 17(1):104](https://www.mdpi.com/2076-3417/17/1/104)

**Other few-label or rare-class wafer papers (numbers not accessible)**
- "Restricted self-supervised and active learning network for **imbalanced few-shot** wafer maps defect recognition" [title only] — [J. Intell. Manuf. 2026](https://doi.org/10.1007/s10845-026-02880-w)
- Dual-Head CNN, "semi-supervised imbalanced classification" [title only] — [ESWA](https://doi.org/10.1016/j.eswa.2023.122301)
- Masked autoencoder for few-shot wafer maps [title only] — [EAAI 2024](https://doi.org/10.1016/j.engappai.2024.109070)
- DefectVICL: in-context learning with a vision-language model reports "average classification accuracy of 96%" over 9 types using "only 0.17% of the available labeled samples". No Scratch value in the abstract [ABS] — [IEEE VTS 2026](https://doi.org/10.1109/vts69484.2026.11563341)
- Active learning starting from **5 labelled images per class, all 9 classes, including 5 Scratch**: macro F1 0.632 ± 0.008 at 95 labels in total (core-set baseline 0.571 ± 0.011), about 0.880 ± 0.002 after 1,000 more labels, 3 repeats. No Scratch F1 is given [FULL] — [preprint](https://www.researchsquare.com/article/rs-3438794/latest.pdf)

### Inferences
- Safe wording: "to our knowledge, the first study that targets missed Scratch (S→none) at about 1% labels in the 9-class setting with none, and reports both error directions". Do not claim "first few-label Scratch detection", because of item 1, or "first rare-class method under scarce labels", because of items 4 and 5.
- Item 1 raises an awkward baseline: a density/clustering rule catches most scratches in one die size without any Scratch label. A reviewer in Korea is likely to know it. A simple line or cluster rule should be included as a baseline.
- The active-learning result is a warning about the framing: with a human in the loop, about 1,000 well-chosen labels reach macro F1 0.88. The setting should be stated as "labels fixed in advance, cannot be chosen".

### Gaps
- Items 2 and 3 are the two papers most able to weaken the claim. Both were abstract-only here.
- Absence is based on OpenAlex title/abstract queries and web searches in English, Korean and Chinese. Full texts behind paywalls were not searched.

## 2. Scratch-specific methods and Scratch augmentation: before and after

### Takeaway
Classical line/cluster methods report about 83-95% Scratch recognition on small or in-house sets. Generative augmentation at full labels adds only about 2.5 pp Scratch F1 under careful testing, and simple geometric augmentation gets most of that gain.

### Cited Findings

**Line, curve and cluster methods**

| Method | Scratch result | Protocol | Evidence |
|---|---|---|---|
| Hough-based defect cluster classification, incl. scratches at arbitrary angles | no number in abstract | industrial | [ABS] [IEEE TSM 2008](https://doi.org/10.1109/tsm.2008.2000269) |
| Rotation-invariant polar, line and arc masks | no Scratch number in abstract | real data | [ABS] [IEEE TSM 2019](https://doi.org/10.1109/tsm.2019.2944181) |
| Five-phase hidden-scratch enhancement | "more than 89%" for scratch/line, over 94% for all types | not stated in abstract | [ABS] [ETS 2020](https://doi.org/10.1109/ets48528.2020.9131598), [IEEE TSM 2020](https://doi.org/10.1109/tsm.2020.3040998) |
| Hough reconstruction, no training | "high recall, precision and accuracy in all cases", no number | six products + public data | [ABS] [IEEE TSM 2022](https://doi.org/10.1109/tsm.2022.3146857) |
| Hierarchical clustering, **defect-vs-normal detection** | Scratch detected **83.3% (1.4)**. DBSCAN 32.1, mean filter 27.1, median filter 16.7. none correct 92.0 | WM-811K 44x41 only, half of data for training (24 Scratch), 10 repeats | [FULL] [patent Table 4](https://patents.google.com/patent/US20240248959A1/en) |
| Same, **no Scratch map in training** | still **83.3% (1.4)**. DBSCAN falls to 20.0 | same | [FULL] [patent Table 4](https://patents.google.com/patent/US20240248959A1/en) |
| Same, with only 4 maps per defect class | all-defect recall 95.9-98.1, F1 58.5-71.4. No Scratch value given | cases 1-5 | [FULL] [patent Table 3](https://patents.google.com/patent/US20240248959A1/en) |
| Same + random forest, **defects only** | Scratch precision 95.0, recall 76.3, F1 84.5. Main error is Loc, 17.5% | none removed, 50/50 split | [FULL] [patent Tables 6-7](https://patents.google.com/patent/US20240248959A1/en) |
| Hough-based Taiwanese master's thesis | 95.45% single-pattern, 76.21% mixed-pattern | unknown | [SNIP] [NDLTD record](https://ndltd.ncl.edu.tw/cgi-bin/gs32/gsweb.cgi/login?o=dnclcdr&s=id%3D%22110NCU05442014%22.&searchmode=basic) |

**Networks aimed at Scratch (all full labels)**

| Method | Scratch before → after | Protocol | Evidence |
|---|---|---|---|
| Augmentation + class-weighted focal loss | recall **0.388 → 0.725**; macro F1 0.882 ± 0.009 | all 172,950 maps, 9 classes, natural test distribution, 30 random stratified splits | [ABS] [IJPR 2026](https://doi.org/10.1080/00207543.2026.2752511) |
| Axial attention for thin lines | recall 79.50 → **82.85** (+3.35 pp; the "before" value is [calc]) | split and none class not in abstract | [ABS] [ICAIIC 2026](https://doi.org/10.1109/icaiic68212.2026.11454367) |
| Capsule network with better scratch reconstruction | overall F1 98.1, mixed-type data | MixedWM38 + synthetic arcs, not comparable | [FULL, parts] [IEEE Access 2025](https://doi.org/10.1109/access.2025.3621299) |
| ResNeSt vs ResNet-50 | reported "43.06%" improvement on Scratch; exact cells not readable | none included; split not checked | [FULL, parts] [JPCS 2024](https://doi.org/10.1088/1742-6596/2741/1/012019) |

- The capsule paper creates synthetic scratches as 1-pixel-wide arcs with arbitrary radius and position. It also makes a "Scratch-Real" version, a randomly broken arc with random isolated dots [FULL] — [IEEE Access 2025](https://doi.org/10.1109/access.2025.3621299). **This is direct prior art for a "broken arc + background noise" scratch generator.**

**Generative augmentation of Scratch (full labels)**

Best-controlled study: 8 defect classes, **none excluded**, lot-based splits, ResNet-18, 10 seeds, 571 Scratch training maps [FULL] — [Applied Sciences 17(1):104, Tables 1, 7, 8, 10](https://www.mdpi.com/2076-3417/17/1/104)

| Training | Scratch F1, main split | Scratch F1, mean of 5 lot splits |
|---|---|---|
| No augmentation | 79.94 ± 2.55 | 79.60 |
| Random oversampling | 80.34 ± 1.54 | 80.55 |
| **Geometric augmentation (flip/rotate type)** | 82.60 ± 1.88 | 81.63 |
| DCGAN | 81.55 ± 1.79 | 81.29 |
| Proposed cGAN | **83.39 ± 1.95** | **82.14** |

- cGAN minus none: +2.54 pp [95% CI 1.73, 3.34]. cGAN minus geometric: +0.51 pp [-0.28, 1.30], so **not distinguishable** [FULL] — [same, Table 10](https://www.mdpi.com/2076-3417/17/1/104)
- Scratch **recall was higher with geometric augmentation (84.45%) than with the cGAN (79.79%)** [FULL] — [same, section 3.2](https://www.mdpi.com/2076-3417/17/1/104)
- With none excluded, the main Scratch error is Loc (14.8%) [FULL] — [same, Figure 7a text](https://www.mdpi.com/2076-3417/17/1/104)
- Public negative result: a conditional VAE lowered test macro F1 from 0.871 to 0.824 when its Near-full, Donut and Random maps were added. For Scratch, the baseline classifier recognised only **2%** of the synthetic maps as Scratch, "almost all 'none'", because the VAE "blurs a one-die-wide line into background noise" [CODE, 2 seeds] — [waferwise](https://github.com/ritikakarande/waferwise)
- Diffusion augmentation helped the validation score but "does not improve, and slightly regresses" on the original held-out test set. It targeted Near-full, not Scratch [ABS] — [ICETCI 2026](https://doi.org/10.1109/icetci71772.2026.11710793)
- One study found VAE better than DCGAN for generating scratches, no classifier score in abstract [ABS] — [CVIDL 2024](https://doi.org/10.1109/cvidl62147.2024.10603465)
- Diffusion-made synthetic anomalies with a die-grid mask gave +21.2 pp pixel-level Scratch F1 in anomaly **localisation**, a different task [ABS] — [preprint 2026](https://doi.org/10.21203/rs.3.rs-10556858/v1)

### Inferences
- Rule-drawn scratches avoid the failure seen in blurry generators, since a thin line survives. That supports a rule-based generator over a learned one when only about 10 examples exist, but it is not itself new.
- Any generator must be compared with rotation/flip augmentation at an equal update count. This is the baseline that nearly closed the gap in the best-controlled study.
- No generator study read here tested Scratch gains at about 10 real examples. That regime is untested, not shown to work.

### Gaps
- Scratch before/after for the CycleGAN, class-conditional diffusion ([C&IE 2024](https://doi.org/10.1016/j.cie.2024.110209)), latent-space augmentation ([Pattern Recognition 2026](https://doi.org/10.1016/j.patcog.2026.114854)) and StyleGAN2 ([Sci. Rep. 2026](https://doi.org/10.1038/s41598-026-68884-x)) papers was not accessible.

## 3. What Scratch numbers must be beaten, by label budget?

### Takeaway
At about 1% labels there is **no published Scratch number to beat**. At 5% there is one 9-class source (Scratch recall 82.6 for FixMatch, 86.3 for the best model), but its scores are not consistent with a natural test distribution. At 100% labels with none included, credible Scratch F1 is about 0.72-0.78, not the 0.95+ of balanced benchmarks.

### Cited Findings

**Table 3A. Low-label and few-shot settings**

| Labels | Method | Scratch result | none included? | Split, seeds | Evidence |
|---|---|---|---|---|---|
| **1%** | any | **nothing found** | - | - | - |
| 5% (42 Scratch) | Supervised CNN | recall 68.4; S→none **22.0**; S→Loc 9.5; none→S 4.6 | Yes | random 70/10/20; matrix from 1 seed | [FULL, Fig. 6] (a) |
| 5% | Pseudo-label | recall 72.5; S→none 14.8; none→S 0.5 | Yes | same | (a) |
| 5% | MixMatch | recall 80.6; S→none 9.5; none→S 0.1 | Yes | same | (a) |
| 5% | FixMatch | recall 82.6; S→none 8.6; none→S 0.1 | Yes | same | (a) |
| 5% | MM-WAE | recall **86.3**; S→none **4.4**; none→S 0.3 | Yes | same | (a) |
| 10% | ResNet-18 | P 57.1, R 74.6, **F1 64.7** | Yes, but resampled | SMOTE + under-sampling, split unclear, no seeds | [FULL] (b) |
| 10% | Mean Teacher | P 56.8, R 82.4, **F1 67.3** | same | same | (b) |
| 10% | SupCon / Mean Teacher + SupCon | F1 94.6 / 79.4 | same | same | (b) |
| 10% | CLLD vs 5TCLWMPR | class accuracy 88.9 vs 82.3 | Yes | original "training" part only, 54 Scratch test maps | [FULL] (c) |
| 4 maps per class | Hierarchical clustering | Scratch not broken out | Yes | one die size | [FULL] (d) |
| 1 / 20 shots | DINOv2, Scratch held out from training | recall 30.6 / 52.1 | No | 5 seeds | [FULL, from earlier notes] (e) |
| Zero-shot | Multimodal LLM with rules | accuracy 80.9 | No, 6 classes | 936 Scratch maps | [FULL] (f) |

- (a) [MM-WAE, Micromachines 2026](https://doi.org/10.3390/mi17030367); (b) [arXiv 2411.18533, Table II](https://arxiv.org/abs/2411.18533); (c) [CLLD](https://par.nsf.gov/servlets/purl/10521458); (d) [patent](https://patents.google.com/patent/US20240248959A1/en); (e) [IEEE Access 2026](https://doi.org/10.1109/access.2026.3722981); (f) [arXiv 2610.35080, Table 4](https://arxiv.org/abs/2610.35080)

**Warning on (a).** The paper states a test set of 34,590 maps, which would hold about 29,486 none maps and 239 Scratch maps [calc]. In its own matrix, 0.9% of none goes to Donut. That would be about 265 false Donuts against about 103 true ones, so Donut precision would be at most about 0.28, and Scratch precision about 0.68. This cannot give the reported macro precision of 95.45%. Either precision was computed from row-normalised or balanced data, or the matrix is wrong [calc]. Its FixMatch macro F1 at 5% (90.4) is also far above the 0.803 measured by [ClimEx](https://doi.org/10.1109/access.2026.3659740). **Do not adopt its macro F1 as a target; its Scratch recall is only a rough reference.**

**Table 3B. Full labels, none included**

| Method | Scratch result | Split, seeds | Evidence |
|---|---|---|---|
| MobileNetV3 | R 0.695, P 0.892, **F1 0.781**; **S→none 57 of 239 (23.8%)**, S→Loc 12; none→S 10 of 29,486 | random 80/20, one matrix | [FULL, Fig. 6; P/R/F1 calc] [Sensors 2023](https://doi.org/10.3390/s23041926) |
| Focal loss + augmentation | R 0.725 (baseline 0.388) | 30 random splits | [ABS] [IJPR 2026](https://doi.org/10.1080/00207543.2026.2752511) |
| Ambiguity-matrix training | **F1 0.864 ± 0.013** vs 0.840 ± 0.018 for the comparison matrix | random 70/10/20, 4 seeds | [FULL] [arXiv 2609.21866, Table 3](https://arxiv.org/abs/2609.21866) |
| CNN on imbalanced classes | F1 0.622 | not in abstract | [ABS] [ICACI 2025](https://doi.org/10.1109/icaci65340.2025.11096243) |
| Classical ML | F1 0.32 | not checked | [ABS] [ECSarXiv 2026](https://doi.org/10.1149/osf.io/y6rcs) |
| Oversampled CNN, duplicate-disjoint | P 0.71, R 0.73, F1 about 0.72 [calc] | 70/15/15 | [CODE] [waferwise](https://github.com/ritikakarande/waferwise) |
| CNN vs random forest | F1 0.777 vs 0.246 | 80/20, one seed | [CODE] [repository](https://github.com/Aditya251007/wafer-map-defect-classifier) |
| Selective learning (abstains) | F1 0.11 at 89% coverage; only 27 of 87 Scratch maps answered | "training" part only, 80/20 | [FULL, Table II] [DAC 2020](https://par.nsf.gov/servlets/purl/10192082) |
| MoCo + prototypes | F1 0.894 | random 60/40 | [FULL, from earlier notes] [MDPI 2023](https://www.mdpi.com/2076-3417/13/10/5894) |
| HybridCNN-ViT + pseudo-labels | accuracy 97.3. Also lists earlier methods: 98.7, 82.4, 34.0, 86.0 [2nd] | says original train/test split; copied rows use other protocols | [FULL, Table 3] [Electronics 2026](https://doi.org/10.3390/electronics15071437) |

**Table 3C. Full labels, none excluded (easier: S→none cannot occur)**

| Method | Scratch F1 | Split | Evidence |
|---|---|---|---|
| ResNet-18 + cGAN | 0.834 (0.821 over 5 splits) | lot-based, 10 seeds | [FULL] [Applied Sciences 2027](https://www.mdpi.com/2076-3417/17/1/104) |
| Small CNN | **0.699**; 0.348 when dies are shuffled within radial bins | lot- and duplicate-disjoint, 3 seeds | [FULL, mean from text] [arXiv 2611.31292](https://arxiv.org/abs/2611.31292) |

**Balanced or filtered benchmarks, not usable as targets**
- A 26x26-only benchmark with none cut from 13,489 to 2,489 reports Scratch recall 0.96-0.99, and precision 0.99-1.00. In the same table ResNet-50 and EfficientNet-B0 get Scratch recall 0.70 and 0.75 [FULL] — [Frontiers 2026](https://doi.org/10.3389/felec.2026.1750707). The 26x26 group has only 72 Scratch maps [FULL] — [arXiv 2306.00202](https://arxiv.org/abs/2306.00202)

### Inferences
- **Practical targets.** Since nothing is published at 1%, the comparison must be re-run on the project's own split: supervised + rotation/flip, FixMatch, ClimEx-style class thresholds, WaPIRL-type pretraining, and a line/cluster rule.
- The project's reference (5% labels, test Scratch F1 0.477, with 41 S→none and 44 none→S errors, from the project instructions) is well below the full-label values of about 0.72-0.78. There is visible head-room, but it is not comparable with rows (a) and (b).
- Always report Scratch precision with recall. A none→S rate of only 0.3% already gives about 88 false alarms against 239 true Scratch maps on a 20% test set [calc].
- With about 119 Scratch test maps (10% split), one map is 0.84 pp of recall. Repeated label draws and seeds are essential.

### Gaps
- No N-way K-shot wafer paper with a readable Scratch-specific result **and** a none class was found.
- The value 0.699 in Table 3C comes from the paper's prose ("0.348 to 0.699"); the text layer of its table is misaligned.
- The first full-label row of the IJPR paper has no Scratch precision in the abstract.

## 4. Are Scratch labels noisy, and has S→none confusion been studied?

### Takeaway
Yes, there is quantitative evidence, but only from a public repository: Scratch had the **highest suspected-error rate of the classes listed (5.4%)**. S→none is repeatedly shown as the main Scratch error when none is included, but no paper was found that studies it as its topic.

### Cited Findings

**Label audit [CODE, not peer reviewed]** — [waferwise README](https://github.com/ritikakarande/waferwise), [suspect list](https://github.com/ritikakarande/waferwise/blob/HEAD/audit/suspect_labels.csv)
- Method: out-of-fold predictions, confident learning, plus agreement of three models. Training part only.
- 563 maps (0.47%) were flagged by both signals: "**5.4% of Scratch labels**, 4.8% of Loc and 2.3% of Edge-Loc, against 0.23% of 'none'".
- Direction of the flagged Scratch labels, counted here from the CSV [calc]:

| Filter | Labelled Scratch, model says | Labelled something else, model says Scratch |
|---|---|---|
| Strict (563 dropped) | 45 maps: none 23, Loc 16, Edge-Loc 4, Donut 2 | 9 maps: none 5, Loc 4 |
| Confident learning only (862) | 66 maps: Loc 36, none 23, Edge-Loc 5, Donut 2 | 104 maps: none 48, Loc 46, Edge-Loc 4, Donut 4, Center 2 |

- The author's manual review says many suspects are clear errors, but "A few are model mistakes, mostly **thin scratches the 64x64 CNN does not see**".
- Cleaning did not help: macro F1 0.869 vs 0.871, Scratch recall 0.76 vs 0.78 (2 seeds).
- 13% of Scratch maps were predicted as none.

**Published statements**
- "WM-811K ... contains class imbalance and substantial label noise"; low results on Loc, Edge-Loc and Scratch "indicated that labeling ambiguity and morphological similarity limited the performance ceiling". The authors kept only 293 expert-chosen typical maps [FULL] — [Electronics 2025](https://doi.org/10.3390/electronics15010130)
- The most confused defect pairs for a cross-entropy model include {Scratch, Loc}. The authors discourage {Scratch, Nonpattern} as a diagnostic pair and return {Scratch, Loc} instead [FULL] — [arXiv 2609.21866](https://arxiv.org/abs/2609.21866)
- Scratch and Loc are often confused because both can appear on one map that carries a single label [FULL, from earlier notes] — [MDPI 2023](https://www.mdpi.com/2076-3417/13/10/5894)
- Among defect-labelled maps, only 3 pixel-identical pairs had conflicting labels, so exact contradictions are rare there [FULL] — [arXiv 2611.31292](https://arxiv.org/abs/2611.31292). Including none, the repository counts 3,250 groups of identical maps, some with different labels [CODE] — [waferwise](https://github.com/ritikakarande/waferwise)
- "Wafer map datasets exhibit significant label noise"; no class breakdown [FULL] — [arXiv 2604.27629](https://arxiv.org/abs/2604.27629)
- Active learning under artificially noisy labels exists for wafer maps [ABS] — [Adv. Eng. Informatics 2026](https://doi.org/10.1016/j.aei.2026.104621)

**How large is S→none?**

| Source | Labels | S→none | S→Loc |
|---|---|---|---|
| [MobileNetV3](https://doi.org/10.3390/s23041926) | 100% | **23.8%** | 5.0% |
| [waferwise](https://github.com/ritikakarande/waferwise) [CODE] | 100% | 13% | not read |
| [MM-WAE's supervised CNN](https://doi.org/10.3390/mi17030367) | 5% | **22.0%** | 9.5% |
| [MM-WAE](https://doi.org/10.3390/mi17030367) | 5% | 4.4% | 5.9% |

### Inferences
- S→none is the largest single Scratch error for the plain supervised models that include none. Papers that drop none see Loc as the main error instead, so they **cannot** support a claim about missed Scratch.
- The audit cannot separate wrong labels from faint scratches the model fails to see. The 23 "Scratch → none" suspects are therefore an upper-bound type of evidence, not proof of mislabelling.
- With only about 10 labelled Scratch maps, a 5% error rate means about a 40% chance that at least one of them is wrong [calc: 1 - 0.946^10 = 0.43]. Several random label draws, or a hand check of the chosen maps, would address this.
- A small expert or multi-rater review of S/none boundary maps would be a contribution on its own, since none was found.

### Gaps
- No inter-annotator agreement study and no peer-reviewed estimate of Scratch label error was found.

## 5. Has any paper claimed Scratch or rare-class improvement under scarce labels as its main contribution?

### Takeaway
Rare-class improvement under scarce labels: **yes**, several. Scratch improvement: **yes, but at full labels**. Both together as the main claim: **none found**, except partly the clustering work, whose Scratch claim concerns detection of unseen or few-sample patterns.

### Cited Findings
- **Rare classes + scarce labels.** ClimEx: "addresses the extreme class imbalance problem ... ensuring balanced representation across classes even under extreme imbalance" [FULL] — [IEEE Access 2026](https://doi.org/10.1109/access.2026.3659740)
- MM-WAE: existing models "degrade in performance, particularly for minority defect classes" under "scarce labeled data, long-tailed class distributions" [ABS] — [Micromachines 2026](https://doi.org/10.3390/mi17030367)
- **Scratch, full labels.** IJPR 2026 and the cGAN paper, quoted in section 1. Also a 2-stage capsule network, better "especially on the categories 'Donut' and 'Scratch'" [ABS] — [ATS 2021](https://doi.org/10.1109/ats52891.2021.00019), and a lightweight network where Scratch and Donut accuracy are "significantly improved" by augmentation [ABS] — [CIT 2022](https://doi.org/10.1049/cit2.12126)
- A 2022 thesis on WM-811K also reports improvement mainly for minority classes, "mainly for the class Scratch" (translated from Czech) [ABS, via the OpenAlex index; no DOI, full text not opened]; title "Machine Learning for Wafer Bin Map Defect Pattern Classification" — [OpenAlex search](https://openalex.org/works?search=Machine%20Learning%20for%20Wafer%20Bin%20Map%20Defect%20Pattern%20Classification)
- **Scratch + few samples, detection only.** The proposed clustering "yields 83.3%, which is significantly higher than other methods" for Scratch, with or without Scratch in training [FULL] — [patent](https://patents.google.com/patent/US20240248959A1/en)

### Inferences
- The strongest framing is a three-part gap: (i) few-label papers do not report Scratch; (ii) Scratch papers use full labels; (iii) several Scratch papers remove none, which hides the miss. Table 3A-3C documents all three.

### Gaps
- The thesis above should be opened, since it combines semi/self-supervised baselines with a Scratch claim.

## 6. Korean, Chinese and patent literature (light search)

### Takeaway
One Korean work matters (Jeong & Jung). No Chinese paper or patent was found that targets Scratch at scarce labels, but the Chinese search was shallow.

### Cited Findings
- Korean journal article and patent application on hierarchical clustering, as above — [KoreaScience](https://koreascience.or.kr/article/JAKO202220860167749.pdf), [US20240248959A1](https://patents.google.com/patent/US20240248959A1/en)
- Korean 2026 diffusion augmentation for long-tailed maps [ABS] — [J. IEIE](https://doi.org/10.5573/ieie.2026.63.9.99)
- Korean 2020 CNN study for "small-quantity, imbalanced" wafer-map training data; title and abstract start only, no DOI found — [OpenAlex search](https://openalex.org/works?search=%EC%A0%81%EC%9D%80%20%EC%88%98%EB%9F%89%20%EB%B6%88%EA%B7%A0%ED%98%95%20%EC%9B%A8%EC%9D%B4%ED%8D%BC%20%EB%A7%B5)
- Korean 2023 capsule-network paper says vector-output networks do much better on scratches than feature-map networks [SNIP] — [J-KICS](https://journal.kics.or.kr/digital-library/full-text/view?doi=10.7840%2Fkics.2023.48.9.1179)
- Early US patent: rule-based scratch recognition on wafers using a "scratch factor" [SNIP] — [US5913105A](https://patents.google.com/patent/US5913105A/en)
- Chinese patent: autoencoder augmentation + residual network for WM-811K imbalance, no Scratch-specific number seen [SNIP] — [CN115115921A](https://patents.google.com/patent/CN115115921A/zh)

### Inferences
- Because a pending patent application covers "five or less samples for each failure pattern and 100 or more normal samples" with hierarchical clustering, it should be cited in related work. Its claims read here are tied to hierarchical clustering, not to learned representations.

### Gaps
- CNKI, Wanfang, RISS and DBpia were not searched directly. "None found" for Chinese literature is weak evidence.

**Papers to fetch by hand, in order:** ASME JMSE 2024 (few-shot with simulated maps); J. IEIE 2026 (diffusion, long-tail); IJPR 2026 (Scratch recall); JIM 2026 (imbalanced few-shot); Dual-Head CNN, ESWA.

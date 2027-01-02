# Do wafer bin map (WBM) classifiers trained on WM-811K generalize to other fabs, products or periods?

Evidence tags used on every claim:

- **[FT]** read in the paper's full text (for one MDPI paper, the first ~60% of it)
- **[REPO]** read in an author's public repository or split files; **not peer reviewed**
- **[ABS]** abstract only
- **[SNIP]** search-engine snippet or summary only; original not opened. Do not quote as a verified number.

"pp" = percentage points. Research date: 2026-12-30.

## Overall answer: will a model developed only on WM-811K be overfitted when used in a real fab?

### Takeaway
A drop should be expected, but "overfitted" is usually the wrong word: the measured drops inside WM-811K occur in models that pass held-out tests, so they are distribution shift, not sample memorisation. **No study was found that trains on WM-811K and reports a before/after score on a second real fab, so the size of the cross-fab drop is unknown.** The nearest measured proxies are roughly 4-9 pp macro-F1 for unseen wafer geometries and 13-22 pp for forward-in-lot-number or official-split tests, all within WM-811K.

### Cited Findings
- Same dataset, official Training to Test: accuracy was 97/94/94% on three internal splits of "Train", but the model "performs poorly" on "Test". The authors state that good results on unseen "Train" samples show "no over-fitting is taking place" and attribute the failure to "data discrepancy". They give no Test accuracy figure. [FT] — [Alawieh et al., DAC 2020](https://par.nsf.gov/servlets/purl/10192082)
- Official split, independent replication: CNN 73.0 macro-F1 on the official split vs 85.6-88.1 across five lot-grouped re-splits (8 defect classes). [REPO, paper under review] — [Tran 2026](https://github.com/TienTranHM/wm811k-lot-leakage)
- Lot-disjoint evaluation "does not establish transfer to another fab or acquisition process", according to a recent paper that uses it. [FT, paraphrased by the fetch tool] — [MDPI Mathematics 14(22):4139](https://www.mdpi.com/2227-7390/14/22/4139)

### Inferences
- Defensible wording: "A WM-811K-only model has not been shown to work in another fab. Within WM-811K, scores already fall by 13-22 pp under the harder splits, so a target-fab validation set and some target labels should be treated as required."
- Not defensible: "It will lose X% in a real fab", or "lot-wise testing proves it generalizes".

### Gaps
- No WM-811K to second-real-fab number, before or after adaptation, was found in about ten searches. Absence from these searches is not proof that none exists; several IEEE/Elsevier full texts were inaccessible.

## Q1. Which papers test on a different dataset, fab, product, node or period, and what numbers did they report?

### Takeaway
Cross-dataset WBM studies found all pair WM-811K with MixedWM38 or synthetic maps, and they run mostly **toward** WM-811K, not from it to a fab. The best measured cross-product evidence in semiconductors is on SEM defect images (Infineon), not WBMs: accuracy fell from about 98% to 58-81%.

### Cited Findings

**WBM, cross-dataset**

| Study | Source to target | Reported result | Source-only / in-domain reference | Tag |
|---|---|---|---|---|
| DC-ADDA (Chou, Wang, Chen; IEEE TSM 2025) | Synthesized multi-bin WBMs to WM-811K | Accuracy 75.61%, F1 74.81% **after** adaptation | Not found | [SNIP] [IEEE](https://ieeexplore.ieee.org/document/11165116/) |
| Same method, as reported on the page of another paper | MixedWM38 to WM-811K | Accuracy 66.46%, F1 68.41% **after** adaptation | Not found | [SNIP] [ResearchGate](https://www.researchgate.net/publication/399136457_Fuzzy_Inference_System_for_Interpretable_Classification_of_Wafer_Map_Defect_Patterns) |
| ada-can | Both directions, WM-811K and MixedWM38 | Code only; no numbers published in README | None | [REPO] [GitHub](https://github.com/WindJammer6/ada-can) |
| JFLAN (2020) | "Offline source" to online wafer maps, adversarial + pseudo-labels | Target figure not found | Not found | [SNIP] [IEEE](https://ieeexplore.ieee.org/document/9129821/) |

- A frozen multimodal model with fixed prompts, with no training on either set, scored 92.9% macro / 93.8% overall accuracy on MixedWM38 but 79.1% / 81.3% on 9,000 WM-811K maps. The prompts were developed by the authors, so this shows that the datasets differ in difficulty or labelling, not a trained-model transfer loss. [FT] — [arXiv 2610.35080](https://arxiv.org/pdf/2610.35080)

**WBM, simulated to real**
- Intel (Nakazawa and Kulkarni 2018) trained on 28,600 simulated maps, 22 classes. The 98.2% accuracy is on a 6,600-map test set; the 1,191 real wafers were used for image retrieval (3.7% error). It should **not** be cited as 98.2% on real wafers. [SNIP] — [Nature Electronics summary](https://www.nature.com/articles/s41928-018-0050-z); [IEEE TSM DOI](https://doi.org/10.1109/TSM.2018.2795466)
- KAIST (Kim et al. 2024) pre-trained on simulated WBMs and fine-tuned on a few real ones, beating meta-learning baselines "on a real-dataset". The abstract gives no numbers and does not say which dataset. [ABS] — [ASME J. Manuf. Sci. Eng.](https://doi.org/10.1115/1.4065255)

**Studies using real proprietary fab data (not transfer tests from WM-811K)**
- Frittoli et al. train and test a sparse CNN plus Gaussian-mixture novelty detector on a real production dataset of wafer *defect* maps (defect coordinates, not die pass/fail). [ABS] — [arXiv 2208.14071](https://arxiv.org/abs/2208.14071). They reportedly did not use WM-811K because its images are small. [SNIP] — [ResearchGate](https://www.researchgate.net/publication/386724912_Deep_Open-Set_Recognition_for_Silicon_Wafer_Production_Monitoring)
- Shin et al. (Computers in Industry 2025) evaluate unknown-pattern detection on a company's real maps **and** on a WM-811K subset; the snippet describes two evaluations, not training on one and testing on the other. [SNIP] — [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0166361524001362)

**Nearest real cross-product evidence: Infineon SEM defect images, NOT WBMs [FT]** — [arXiv 2506.15260](https://arxiv.org/pdf/2506.15260)

Two defect classes, three product technologies, ResNet-101 accuracy:

| Train to test | Own product | Other product, no adaptation | With 5% target labels added (baseline) |
|---|---|---|---|
| Domain 0 to 1 | 98.1% | 81.0% (-17 pp) | 92.84% |
| Domain 0 to 2 | 98.1% | 66.9% (-31 pp) | 87.3% |
| Domain 1 to 0 | 98.2% | 69.9% (-28 pp) | not tested |
| Domain 1 to 2 | 98.2% | 58.3% (-40 pp) | not tested |

- For 1 to 0, unlabelled offline pseudo-labelling raised accuracy from 69.9% to 88.79%. The authors say the best adaptation method depends on the source domain and use case.

### Inferences
- The two DC-ADDA results (66-76% after adaptation) sit far below the 90%+ accuracies common on random WM-811K splits, but without a source-only score the *gain* from adaptation cannot be stated.
- SEM backgrounds differ visibly between products, whereas WBMs are three-valued grids. The Infineon percentages should not be transferred to WBMs.

### Gaps
- No WBM paper found with a named second fab, technology node or calendar period as test domain plus before/after numbers.
- DC-ADDA, JFLAN and the fuzzy-inference paper need full-text checks (403 or empty page). The 66.46% figure comes from a page for a different paper than DC-ADDA's own.

## Q2. How do random, official, lot-wise, product-wise and time-wise splits differ?

### Takeaway
Random versus lot-wise makes little difference (about 0-2 pp macro-F1). Unseen geometry costs more (about 4-14 pp, with high seed variance). The official split and a forward-lot-order split cost most (about 13-22 pp), and much of that is class mix and a narrow product slice rather than proven passage of time.

### Cited Findings

**Split comparison A: Tran 2026, 8 defect classes, macro-F1 [REPO; paper under review]** — [GitHub](https://github.com/TienTranHM/wm811k-lot-leakage)

| | LightGBM | CNN |
|---|---|---|
| Random minus lot-grouped (5 split seeds) | +1.0 (range +0.2 to +2.2) | +0.5 (range -0.4 to +2.6) |
| Lot-grouped, 5 splits | 82.0-83.7 | 85.6-88.1 |
| Official Training/Test | 67.5 | 73.0 |

- 11.8% of random-split test wafers have their nearest training wafer in the same lot; those neighbours share the label 95.8% of the time, vs 81.9% for neighbours from other lots. (same source)

**Split comparison B: wafer-tool-shift, 9 classes, macro-F1 [REPO; not peer reviewed]** — [RESULTS.md](https://github.com/gggg8657/wafer-tool-shift/blob/HEAD/RESULTS.md)

| Model | Random | Lot-disjoint | Geometry-disjoint | Forward lot order |
|---|---|---|---|---|
| CNN, GroupNorm | 0.8855 (0.8837, n=3, separate session) | 0.8647 (n=3) | 0.8467 ±0.0346 (n=3) | 0.6985 (n=3) |
| CNN, BatchNorm | 0.8594 | 0.8522 (n=3) | 0.7682 | 0.6440 |
| Size-invariant features + MLP | 0.8532 | 0.8417 | 0.7986 | 0.6496 |
| Spectral operator | 0.8573 | 0.8538 | 0.7197 | 0.6796 |

Cells without "n" are single-seed. "Geometry-disjoint" holds out whole die-grid shapes, used by the author as a proxy for an unseen product.

- The forward-order drop is **not** clean evidence of time drift. The test side has only 19 geometries (338 in training). Restricting *random-split* models to those geometries already costs 0.059-0.083, which is 32-43% of the total 0.18-0.22 drop.
- Within the forward test set, wafers of never-seen geometry were not harder than those of seen geometry.
- Lot number tracks geometry and failed-die rate (permutation p = 0.000 each) but the defect-class trend is not significant (p = 0.055). The author says this cannot separate production order from product blocking.

**Official split**
- Third independent observation: validation macro-F1 (from Training) 0.945 vs 0.748 on Test with test-time augmentation; one run, `none` capped at 10,000. A hand-crafted-feature + CNN hybrid scored 0.805. [REPO] — [rubinolorenzo](https://github.com/rubinolorenzo/wafer-defect-classifier)
- The class mix differs strongly between the parts. Counting the published split file (defect classes only): [REPO, own count] — [split_orig_8cls.csv](https://github.com/TienTranHM/wm811k-lot-leakage/blob/HEAD/splits/split_orig_8cls.csv)

| Class | Train (n=15,691) | Test (n=7,894) |
|---|---|---|
| Edge-Ring | 48.5% | 14.3% |
| Center | 19.4% | 10.5% |
| Edge-Loc | 14.0% | 35.1% |
| Loc | 9.5% | 25.0% |
| Scratch | 2.9% | 8.8% |

- The official split is lot-disjoint, but exact duplicate maps occur in both parts. [FT] — [arXiv 2611.31292](https://arxiv.org/pdf/2611.31292)

### Inferences
- Lot-wise splitting is good hygiene but is a weak stand-in for a new fab, because it keeps nearly the same product and class mix. (The repo's measured label-shift distance is 0.0028 random, 0.0058 lot, 0.10 geometry, 0.13 forward.)
- From the counts above, the official Train/Test class-mix distance (total variation) is about 0.43 over the eight defect classes (own arithmetic). Because macro-F1 depends on class precision, part of the drop is mechanical label shift. How much is not measured in the sources.
- High scores on random splits of WM-811K, or of its "Train" part only, are not evidence of deployment performance.

### Gaps
- WM-811K has lot names but no confirmed timestamp. No calendar-based split was found.
- How the original authors chose Training vs Test was not verified in the 2015 paper.
- The shift repository gives two different reproducibility floors (0.0054 and 0.0187) and two unseen-geometry counts (6,118 and 7,630). Treat differences below about 2 pp as unresolved.

## Q3. Which shifts matter in WBM data?

### Takeaway
Class-mix, die-grid/product and labelling-boundary shifts have direct or partial support inside WM-811K. A layout-only shortcut is measured. Background-failure-rate and labelling-criterion effects on accuracy have not been isolated in any source found.

### Cited Findings
- **Layout shortcut.** A CNN seeing only the die layout, with no pass/fail information, reached macro-F1 0.3829, vs 0.8563 with the full map. Adding only the failure count gave 0.5803, and approximate radial position 0.7439. Scratch rose from 0.348 to 0.699 when exact positions were restored. Lots and duplicate maps were kept separate, layouts were not. Single public dataset, one CNN; preprint. [FT] — [arXiv 2611.31292](https://arxiv.org/pdf/2611.31292)
- **Boundary confusions under the official split.** 29% of Edge-Ring were called Edge-Loc and 34% of Center called Loc; the next most common error was weak patterns called `none`. [REPO] — [rubinolorenzo](https://github.com/rubinolorenzo/wafer-defect-classifier)
- **Label inconsistency exists.** Three pairs of exactly identical maps carry different labels. [FT] — [arXiv 2611.31292](https://arxiv.org/pdf/2611.31292)
- **New class.** With Near-full left out of training, plain recall on it was 0%; with the reject option at 50% target coverage the model abstained on all of those wafers. [FT] — [Alawieh et al.](https://par.nsf.gov/servlets/purl/10192082)

**Shift types with WBM examples** (definitions are standard; the mapping is this note's own, supported where linked)

| Type | What changes | WBM example | Evidence status |
|---|---|---|---|
| Label (prior) shift | P(y) | Edge-Ring 48.5% to 14.3% between official parts | Shift measured; share of the score drop not isolated |
| Covariate shift | P(x), same rule for y | New die count/size, aspect ratio, background failure rate | Geometry hold-out measured; failure rate drifts with lot number, effect not isolated |
| Concept shift | P(y given x) | Same faint edge cluster called `none` in one period or fab and Edge-Loc in another | Plausible; only 3 conflicting duplicate pairs directly seen |
| Open-set / new label space | New or mixed classes | Unseen Near-full; mixed-type defects absent from the WM-811K labels | Shown by leaving a class out, not with true new fab defects |

### Inferences
- Layout correlating with class is a mechanism by which a model could fail on a new product, but the 0.38 does not prove full-map models rely on it.
- Label shift can be partly corrected if target priors are known; concept shift cannot be fixed without target labels or an agreed labelling rule. Checking labelling rules should therefore come before choosing an adaptation method.

### Gaps
- No inter-fab or inter-engineer agreement study for WBM labels was found.
- No controlled experiment separating background failure rate from product and time was found.

## Q4. Which methods have measured benefit under such shifts, and which failed?

### Takeaway
The best-supported practical steps are a small labelled target set, re-checking thresholds on target data, and a reject option as an alarm. Generic domain-generalization losses did not beat plain training in the only WBM benchmark found. Most claimed WBM gains from self-supervision or synthetic data are reported within one dataset, not under shift.

### Cited Findings

| Method | Evidence under shift | Verdict | Tag |
|---|---|---|---|
| Few target labels | Infineon SEM, ResNet-101: 5% target labels raised 81.0 to 92.84% and 66.9 to 87.3% | Helps, but SEM not WBM | [FT] [arXiv 2506.15260](https://arxiv.org/pdf/2506.15260) |
| Unsupervised adaptation | Same study: large gains in some directions; little gain over the baseline once 5% labels existed | Mixed, method-dependent | [FT] same |
| GroupDRO, mixup, CORAL, DANN, IRM, HSIC | WM-811K lot-disjoint, 8 seeds: none beat plain training; GroupDRO -0.0201 (p = 0.0017) and domain mixup -0.0180 (p = 0.0051) were worse | Failed | [REPO] [wafer-tool-shift](https://github.com/gggg8657/wafer-tool-shift/blob/HEAD/RESULTS.md) |
| Same losses, unseen geometry | Single seed: all changes from +0.0001 to -0.27 | No benefit seen | [REPO] same |
| Test-time adaptation (AdaBN, TENT) | Lot-disjoint BatchNorm CNN: -0.045 and -0.027 | Harmful | [REPO] same |
| Normalisation layer | GroupNorm vs BatchNorm: +0.078 unseen geometry, +0.055 forward order, but unequal seeds (3 vs 1); lot-disjoint difference (+0.013) judged unresolved | Promising, unconfirmed | [REPO] same |
| Size-invariant features / native-resolution model | On unseen geometry, 0.7986 and 0.7197 vs 0.8467 for the resized GroupNorm CNN | Did not beat simple resizing | [REPO] same |
| Self-supervised pre-training (masked-die, lot-adversarial) | Lot-disjoint: 0.8134 vs 0.8671 from scratch; also worse at matched learning rates | Failed in this one implementation | [REPO] same |
| Calibration and thresholds | Fitted on Training data, tested on official Test: calibration error rose from 0.025 to 0.067; a 99% accuracy target gave 92.6% | Failed to transfer | [REPO] [rubinolorenzo](https://github.com/rubinolorenzo/wafer-defect-classifier) |
| Selective prediction | At 50% target coverage, coverage was 45-57% on internal splits but about 5% on official Test, with 99% accuracy on accepted wafers | Works as a shift alarm; automation nearly vanishes | [FT] [Alawieh et al.](https://par.nsf.gov/servlets/purl/10192082) |
| Hand-crafted physical features + CNN | Official split, one run: hybrid 0.805 vs CNN 0.748 | Promising, single run | [REPO] [rubinolorenzo](https://github.com/rubinolorenzo/wafer-defect-classifier) |

- The two selective-prediction rows partly conflict: accepted-wafer accuracy held at 99% in Alawieh et al. but fell to 92.6% in the other project. Different thresholds, class sampling and models were used.
- **A conclusion that changed on real data:** topological features were reported as better than a CNN on idealised synthetic maps. On real WM-811K with lot-disjoint testing, the topology-only model trailed the CNN at full label budget (80.62 vs 86.83 macro-F1), led by 13.5 pp at 25 labels per class, and fell behind by 400 per class. [FT, first ~60%] — [MDPI Mathematics](https://www.mdpi.com/2227-7390/14/22/4139)
- Self-supervised WBM papers report low-label gains, for example a masked autoencoder pre-trained on 180,000 WM-811K maps and fine-tuned on 2,070. [SNIP] — [Expert Systems with Applications 2024](https://www.sciencedirect.com/science/article/abs/pii/S0957417424004664)
- An active-learning framework with a one-class SVM for unknown patterns is reported to detect unknowns while keeping known-class performance. The snippet summary says it was also tested on industrial data; no numbers seen. [SNIP] — [Expert Systems with Applications 2024](https://www.sciencedirect.com/science/article/abs/pii/S0957417424022450)

### Inferences
- Minimum evidence for a "works in a fab" claim: frozen model, target-fab test set, results by product and period, then a label-budget curve (for example 0, 5, 10, 25 per class) against training from scratch on the same target labels.
- One repository's negative results do not show that domain generalization or self-supervision is useless for WBMs; they show that a benefit cannot be assumed.

### Gaps
- No WBM study found that measures a label-budget curve on a second fab.
- No physics-inspired synthetic-data study found with a verified shifted-domain gain in numbers.

## Q5. Comparable lessons from adjacent fields (ANALOGY ONLY, not WBM evidence)

### Takeaway
In fields with real multi-site test sets, sizeable drops are normal and generic robustness losses rarely close them. These numbers show that a large drop is possible, not how large a WBM drop would be.

### Cited Findings
- WILDS, plain training, in-distribution vs out-of-distribution [FT] — [Koh et al.](https://arxiv.org/pdf/2012.07421)

| Dataset | Metric | ID | OOD | Gap |
|---|---|---|---|---|
| Camelyon17 (new hospital) | Accuracy | 93.2 | 70.3 | 22.9 |
| iWildCam (new cameras) | Macro-F1 | 47.0 | 31.0 | 16.0 |
| FMoW (later years, worst region) | Accuracy | 48.6 | 32.3 | 16.3 |
| RxRx1 (new experiment batches) | Accuracy | 39.8 | 29.9 | 9.9 |

- On Camelyon17, CORAL (59.5), IRM (64.2) and GroupDRO (68.4) did not beat plain training (70.3). Adding **one slide** from the new hospital to training raised accuracy from 71.0 to 82.9. Seed variation is large (standard deviations of 6-10 pp). [FT] — [same paper](https://arxiv.org/pdf/2012.07421)
- Industrial inspection: state-of-the-art anomaly detectors average below 60% AU-PRO on MVTec AD 2, which includes lighting conditions not necessarily seen in training. This reflects overall dataset difficulty, not a clean before/after gap. [SNIP] — [arXiv 2503.21622](https://arxiv.org/abs/2503.21622v1)

### Inferences
- The pattern "generic robustness losses fail, a little target data helps" appears in WILDS and partly in the Infineon SEM study, which makes it a reasonable working hypothesis for WBMs.

### Gaps
- No clean ID vs OOD gap for industrial inspection was verified in full text.

## Q6. Overfitting to samples, benchmark-reuse overfitting, and distribution shift

### Takeaway
They are three separate problems with different tests. The WM-811K evidence directly supports distribution shift; benchmark-reuse overfitting is plausible but unmeasured for WM-811K.

### Cited Findings
- **Test-set reuse.** On newly collected test sets, accuracy fell by 3-15% on CIFAR-10 and 11-14% on ImageNet. Model ranking was almost exactly preserved, and later models lost less, so the authors conclude adaptive overfitting is an "unlikely explanation"; they attribute drops to slightly harder images. They note that not every form of adaptive overfitting is ruled out. [FT] — [Recht et al. 2019](https://arxiv.org/pdf/1902.10811)
- **Selection on test in WM-811K.** Choosing the best of 78 cells on test instead of validation would have reported 0.8862 instead of 0.8798. [REPO] — [wafer-tool-shift](https://github.com/gggg8657/wafer-tool-shift/blob/HEAD/RESULTS.md)

| Problem | Meaning | How to detect | WM-811K status |
|---|---|---|---|
| Sample overfitting | Memorises training wafers | Train vs held-out gap under the **same** distribution | Not the main cause in Alawieh et al. (94% on held-out Train wafers) |
| Leakage (related, separate) | Near-copies in train and test | Random vs lot/duplicate-disjoint split | Small on average, about 0-2 pp |
| Benchmark-reuse overfitting | Community or author tunes to one test set | Fresh test set from the same process; check whether ranking holds | No fresh WM-811K test set found; unmeasured |
| Distribution shift | New data differ | Test by product, period, fab | Measured inside WM-811K; cross-fab unmeasured |

### Inferences
- More regularisation addresses the first problem only. A deployment gap caused by shift needs target data, aligned labelling rules, or monitoring.
- The Recht result comes from natural images with large test sets. WM-811K has only 149 Near-full wafers in total, so selection noise on rare classes could be larger. This is a reasoned caution, not a measured result.

### Gaps
- No Recht-style replication for any WBM dataset was found.

## Source reliability and what to verify next

### Takeaway
The strongest full-text WBM evidence is Alawieh et al. 2020. Most split comparisons come from 2026 repositories and preprints that agree with each other on direction but are not peer reviewed.

### Cited Findings
- The official-split drop is supported by three independent sources: [Alawieh et al.](https://par.nsf.gov/servlets/purl/10192082) (peer reviewed, no Test accuracy figure), [Tran](https://github.com/TienTranHM/wm811k-lot-leakage) and [rubinolorenzo](https://github.com/rubinolorenzo/wafer-defect-classifier) (repositories, with figures).
- The small random-vs-lot gap is supported by two: [Tran](https://github.com/TienTranHM/wm811k-lot-leakage) and [wafer-tool-shift](https://github.com/gggg8657/wafer-tool-shift/blob/HEAD/RESULTS.md).
- The geometry and forward-order results and the domain-generalization failures rest on **one** repository.

### Inferences
- The most useful next checks are the DC-ADDA full text (source-only row), JFLAN's source/target definition, and Shin et al.'s company-data table.

### Gaps
- Paywalled full texts listed above were not read. A search-tool summary attributed the 0.945 to 0.748 result to a second repository (ilo-love7); that repository uses synthetic data, and the figure belongs to rubinolorenzo only.

# Empirical findings F1-F7: already published? Enough for an evaluation-style paper? (checked 2026-12-27)

Evidence tags: **[FULL]** full text, table or README read; **[ABS]** abstract only; **[SNIP]** search-engine summary only, page not opened; **[NOTE]** taken from the earlier notes in `SymTwin 논문 요건 점검` (tag there kept in brackets); **[calc]** computed here; **[OURS]** the unpublished result as stated in the assignment, not re-checked. "pp" = percentage points. "SSL" is written out as *self-supervised* or *semi-supervised* where it matters.

## 1. Verdict per finding: which are new?

### Takeaway
None of the seven is new as a general machine-learning idea. For wafer maps, the open parts are narrow: F1 (gain vanishing against a tuned scratch model), F3 (semi-supervised methods below a supervised baseline) and F6 (seed noise plus validation size at low labels). F5 has been largely taken by a 2026 journal paper and two 2026 public audits. F7 has a very close November 2026 precedent. **The value lies in the controlled combination under scarce labels, not in any single finding.**

### Cited Findings

| | Published for wafer maps? | Published in general vision / other fields? | Status |
|---|---|---|---|
| **F1** pretraining gain disappears against a good scratch recipe | Not found as a claim. One student repository shows the opposite at 5% with a cosine recipe | Yes, repeatedly | **Open for wafers**, contested |
| **F2** 0.13M CNN from scratch matches ResNet18 | "Small is enough" is published with ample labels. Low-label comparison with a self-supervised ResNet18 not found | Yes (medical, NeurIPS 2019) | **Partly open** (low-label part only) |
| **F3** pseudo-labels flooded by none; below supervised | Skew noted in one repository [SNIP]. "Worse than supervised" not found; published wafer papers claim the opposite | Mechanism well known since 2020 | **Open for wafers**, but the causal claim is weak |
| **F4** full balancing causes false alarms; partial helps | Yes, informally, in public repositories; no peer-reviewed study found | Standard long-tail practice | **Not new**; supporting detail only |
| **F5** wafer size / lot as shortcut | **Yes**: JIM 2026, arXiv 2611.31292, public benchmark repositories | Yes (shortcut learning) | **Mostly taken**. Open: Scratch misses on small wafers vs false alarms on large ones, at low labels |
| **F6** noise as large as claimed gains; oversized validation set | Split noise measured in a repository; no literature-wide audit found | Yes, repeatedly | **Open for wafers** as a systematic audit |
| **F7** synthetic pretraining: better frozen, similar fine-tuned | Not found for wafer *bin maps*. Near-identical pattern published for optical wafer and surface images | Yes | **Pattern not new**; bin-map case open |

Details and quotes for each finding are in sections 2-4.

### Inferences
- F1, F3 and F6 form one coherent question: "with few labels, does unlabeled data help on wafer maps once the baseline is fair?" F2 and F4 are the ingredients of the fair baseline. F5 is the error analysis. F7 is an explanatory side experiment.
- Do not claim "first to show size shortcut", "first to show lot leakage" or "first to show small CNNs suffice".

### Gaps
- Absence here means "not found". OpenAlex stopped answering part-way (daily quota used up), so several Boolean searches returned nothing for technical reasons. Those empty results are **not** evidence of absence (list in section 6).

## 2. F1, F2, F7: pretraining, small networks, synthetic pretraining

### Takeaway
General vision has established all three. For wafers, the tuned-scratch comparison at 1-5% labels is still missing from the literature read, but one public project found a large SimCLR gain at 5% under a cosine schedule, so F1 must be presented as conditional.

### Cited Findings

**F1, wafer evidence**
- Published wafer papers report the opposite headline: self-supervised gains of about +13 pp macro F1 at 5% over a supervised ResNet-18. The same method gains only +0.2 pp against another published CNN baseline [NOTE, P / P-repro] — [WaFixMatch, IEEE Access](https://doi.org/10.1109/access.2024.3522180), [WaPIRL table reproduction](https://dmqa.korea.ac.kr/uploads/seminar/20201120_Self_Supervised_Representation_Learning_Seokho.pdf). This is the strongest existing hint for F1; no paper read states it.
- **Counter-evidence.** Student repository, ResNet-18, lot-disjoint split, 10 seeds, "5%" = 608 labels: "With the same cosine schedule, SimCLR pretraining raised mean Macro-F1 by 0.112 over training from scratch" (0.631 ± 0.026 vs 0.520 ± 0.027). Common settings used no augmentation [FULL, README, not peer reviewed] — [each-yi/intro2DNN](https://github.com/each-yi/intro2DNN)
- The same repository: at full labels the scratch CNN had the best median macro F1 (0.767, vs 0.758 autoencoder and 0.729 SimCLR), so the benefit fades with more labels [FULL] — [each-yi/intro2DNN](https://github.com/each-yi/intro2DNN)
- A 2026 wafer preprint on self-supervised representation learning claims 91.7% vs 88.4% for training from scratch [SNIP; page returned 403] — [ResearchGate](https://www.researchgate.net/publication/401969694_Rethinking_Wafer_Inspection_as_a_Self-Supervised_Representation_Learning_Problem)

**F1, general evidence**
- He et al. 2018, Zoph et al. 2020 and Newell & Deng 2020 already show pretraining gains shrinking with more labels, longer training or stronger augmentation. Quotes are in the earlier notes, Q3 [NOTE, F] — [arXiv 1811.08883](https://arxiv.org/pdf/1811.08883), [2006.06882](https://arxiv.org/pdf/2006.06882), [2003.14323](https://arxiv.org/pdf/2003.14323)
- Brigato et al.: "tuning learning rate, weight decay, and batch size on a separate validation split results in a highly competitive baseline, which outperforms all but one specialized method" [FULL] — [arXiv 2108.13122](https://arxiv.org/pdf/2108.13122)
- Journal version: "The untuned baseline ... underperforms the baseline trained with HPO ... by 13 percentage points" [FULL] — [arXiv 2212.12478](https://arxiv.org/pdf/2212.12478)
- **Opposite direction.** Huang et al. (CVPR 2024), with equal tuning time, still find real gains on three of four medical datasets: "+5 points of balanced accuracy on TissueMNIST, +10 points on PathMNIST, and +5 points on AIROGS against strong labeled-set-only baselines"; but "most tested methods do not add significant gains on TMED-2" [FULL] — [arXiv 2307.08919](https://arxiv.org/pdf/2307.08919)
- The rare-class half of F1 also has a precedent. Yang & Xu (NeurIPS 2020): classifiers "first pre-trained in a self-supervised manner consistently outperform their corresponding baselines" under class imbalance [FULL] — [arXiv 2006.07529](https://arxiv.org/pdf/2006.07529)
- Industrial sensor data, October 2026: self-supervised pretraining raises fault-classification macro F1 strongly on two datasets, "yet on CMAPSS remaining-useful-life estimation no pretrained checkpoint reliably improves upon a from-scratch baseline"; keywords include "negative results" [FULL, preprint] — [arXiv 2610.35280](https://arxiv.org/pdf/2610.35280)

**F2, small networks**
- Transfusion (NeurIPS 2019): "simple, lightweight models can perform comparably to ImageNet architectures". With 5,000 images, ResNet50 goes from 92.2% to 94.6% AUC with pretraining, a small CNN only from 93.6% to 93.7-93.9%. "transfer primarily helps the large models" [FULL] — [arXiv 1902.07208](https://arxiv.org/pdf/1902.07208). This is F1 and F2 combined, for medical images.
- Wafer maps, real foundry data, 58 categories: "the use of much smaller, purpose defined neural networks is possible without much accuracy loss" [ABS] — [JIM, Pinzari et al.](https://doi.org/10.1007/s10845-024-02390-7)
- A 0.15M-parameter CNN with attention reaches near-ceiling scores on a *balanced* set derived from WM-811K [FULL for size; score from SNIP] — [Frontiers in Electronics 2026](https://www.frontiersin.org/journals/electronics/articles/10.3389/felec.2026.1750707/full). So 0.13M is not remarkable in itself.
- Public lot audit, scratch models, one seed. Balanced accuracy of ResNet18 vs a 0.55M CNN: 0.499 vs 0.443 at a 5k-map pool, 0.804 vs 0.768 at 20k, 0.858 vs 0.870 at full scale; "do not support a universal architecture ranking" [FULL, manuscript inside a data archive, not peer reviewed] — [Zenodo 23211358](https://zenodo.org/records/23211358). **At small label counts the larger network was ahead there, which is the opposite of F2.** At 5k the test set was tiny (1,041 maps).

**F7, synthetic pretraining**
- Closest precedent, Kim & Kim, Applied Sciences, November 2026 (three surface-defect sets plus an exploratory eight-class *optical* wafer set): "synthetic pretraining did not improve the fine-tuned classifier on any collection"; "Frozen readouts favored synthetic features on NEU and MVTec-FS without a corresponding fine-tuning gain"; on wafers, "no wafer difference met the rule" [ABS re-read here; full text read in earlier notes] — [doi 10.3390/app162311816](https://doi.org/10.3390/app162311816)
- Newell & Deng: linear evaluation did not correlate with fine-tuning performance [NOTE, F] — [arXiv 2003.14323](https://arxiv.org/pdf/2003.14323). Counterpoint, a study of 26 models and 11 datasets: "in-domain linear/kNN probing protocols are, on average, the best general predictors for out-of-domain performance" [ABS] — [arXiv 2407.12210](https://arxiv.org/abs/2407.12210)
- Reference point for SimCLR on wafer maps: an earlier thesis reports k-NN macro F1 of 71.0 for SimCLR, with all training labels voting [NOTE, P] — [thesis](https://github.com/faris-k/self-supervised-wafermaps/blob/master/reports/MS_Thesis_Public.pdf)

### Inferences
- **F1 wording that survives review:** "for a compact network with rotation/flip augmentation and tuned sampling, the added value of pretraining at about 7,000 labels is small". The opposing repository used 608 labels, a ResNet-18 and no augmentation, so the two results may both be right. Crossing network size x recipe x label count would resolve it and is itself the interesting experiment.
- **F2 is confounded as stated.** It changes architecture, masking and pretraining together. The minimum fair design is 2x2: {small CNN, ResNet18} x {scratch, pretrained}, all with the same recipe and tuning budget.
- **F7's SimCLR score (Scratch F1 0.09 [OURS]) will be questioned.** The thesis value is a different metric, but suggests SimCLR features are not that poor in general. Expect reviewers to ask about crop augmentation (cropping can erase thin scratches), training length and the class weighting of the linear head. Also, a synthetic set that draws scratch-like lines favours a Scratch probe by design; a shuffled-pattern control is needed.

### Gaps
- No wafer paper was found that tunes scratch and self-supervised models equally at 1% and 5%.
- Full texts of WaPIRL, SWaCo and the masked-autoencoder papers remain unread; a small side remark matching F1 could exist there.

## 3. F3 and F4: pseudo-labels, class balance, false alarms

### Takeaway
The general mechanism of F3 is textbook knowledge since 2020, but no wafer paper was found that reports semi-supervised methods losing to a supervised baseline; the published ones claim large gains. The "86-88% none" figure alone does not prove the cause, because none is about 85% of labeled maps anyway. F4 is common practice and should not be a headline.

### Cited Findings

**F3**
- DARP (NeurIPS 2020): under imbalance, semi-supervised algorithms "can severely suffer when generalizing to a balanced testing criterion, since they utilize biased pseudo-labels of unlabeled data toward majority classes"; "pseudo-labels are even more severely imbalanced compared to true labels" [FULL] — [arXiv 2007.08844](https://arxiv.org/pdf/2007.08844)
- CReST (CVPR 2021): "subsequent training with such biased pseudo-labels intensifies the bias and deteriorates the model quality". It adds that minority pseudo-labels have low recall but high precision [FULL] — [arXiv 2102.09559](https://arxiv.org/pdf/2102.09559)
- Semi-supervised learning falling below supervised is also known: "adding unlabeled data from a mismatched set of classes can actually hurt performance compared to not using any unlabeled data at all" [FULL] — [Oliver et al., arXiv 1804.09170](https://arxiv.org/pdf/1804.09170). In Huang et al., FixMatch's worst case across four medical sets was about 4 points below the best labeled-only baseline (3.8 or 4.5; the extracted table has shifted rows, re-check before quoting) [FULL] — [arXiv 2307.08919](https://arxiv.org/pdf/2307.08919)
- Transfer baselines can also beat semi-supervised methods: their performance "pales in comparison to a transfer learning baseline" [FULL] — [Su et al. CVPR 2021, arXiv 2104.00679](https://arxiv.org/pdf/2104.00679)
- **Wafer papers claim the opposite of F3.** At 5%, WaFixMatch reports 0.841 vs 0.659 for supervised ResNet-18 [NOTE, P] — [WaFixMatch](https://doi.org/10.1109/access.2024.3522180). FixMatch re-run elsewhere gets 0.803 and ClimEx, which adds per-class thresholds for exactly this imbalance, 0.823 [NOTE, P] — [ClimEx](https://doi.org/10.1109/access.2026.3659740). ClimEx reports no supervised from-scratch row [NOTE, P].
- Wafer pseudo-label skew has been noticed: a repository applying FixMatch to WM-811K says pseudo-labels "were heavily concentrated on the dominant None class" [SNIP; the repository now returns 404] — [Seotay/SSL_WBMC](https://github.com/Seotay/SSL_WBMC)
- None is 85.2% of the 172,950 labeled maps [FULL] — [Zenodo 23211358](https://zenodo.org/records/23211358)

**F4**
- The sampling family is standard. Decoupling (ICLR 2020) defines sampling probability proportional to count^q, with q = 1 (natural), 0 (balanced) and 1/2 ("square-root sampling", described as "commonly used" and credited to 2013 and 2018 papers) [FULL] — [arXiv 1910.09217](https://arxiv.org/pdf/1910.09217). The count^0.35-0.5 setting is one point of this family.
- Wafer map repository: "Full inverse weighting causes unstable false positives; square-root weights lift minority recall without collapsing precision" [FULL, README] — [kronos-cyber](https://github.com/kronos-cyber/Wm811k-wafer-defect-classifier)
- Wafer map repository with a lot-aware split: full balancing raised Scratch recall from 3.95% to 34.46% but cut accuracy from 0.9663 to 0.9330 and macro F1 from 0.7745 to 0.7534; square-root weights gave macro F1 0.7861 and Scratch recall 0.1977 [FULL, README, Korean] — [seunghyun949-dot](https://github.com/seunghyun949-dot/wafer-map-defect-classification)
- Two recent audits use square-root inverse class weights as their default recipe [FULL] — [lot-leakage repository](https://github.com/TienTranHM/wm811k-lot-leakage), [Zenodo 23211358](https://zenodo.org/records/23211358)

### Inferences
- **Main weakness of F3:** an 86-88% none share among accepted pseudo-labels [OURS] is almost the natural 85% rate, so on its own it shows no excess bias. (The real none rate in the unlabeled pool is unknown.) The likelier mechanism is that the *supervised* arm uses rebalanced batches while pseudo-labels bring the natural distribution back. To support causation: (a) compare with pseudo-labels resampled to the supervised arm's distribution, (b) test ClimEx or CReST-type rebalancing, (c) report per-class precision and recall of pseudo-labels on held-out labeled maps.
- F3's contradiction with WaFixMatch and ClimEx is what makes it publishable, and also what reviewers will attack. Reproduce the published setting first (their 80/10/10 random split, their backbone), show the published score is reached, then swap in the strong baseline.
- F4 can appear as an ablation: a curve of none→defect false alarms and Scratch recall against the exponent. Compare at matched recall or via threshold curves; otherwise the "halved false alarms" may only be a shifted operating point.

### Gaps
- No peer-reviewed wafer study of the sampling exponent, or of false alarms as a function of it, was found.

## 4. F5 and F6: size shortcut, noise, validation size

### Takeaway
F5's main message is already published: a 2026 Journal of Intelligent Manufacturing paper stress-tests wafer classifiers by wafer map size, and others quantify layout-only prediction and unseen geometry. F6's ingredients are known, and good wafer-specific noise numbers exist, but nobody was found auditing published low-label wafer gains against that noise.

### Cited Findings

**F5**
- **Closest prior work.** Fu et al., JIM 2026: "underspecification arises due to the inability of standard machine learning training procedures to identify whether models have learned true defect characteristics or spurious correlations"; widely used deep models are examined "through stress tests" [ABS, preprint] — [TechRxiv](https://doi.org/10.36227/techrxiv.176315829.99987178/v2), [journal version](https://doi.org/10.1007/s10845-026-02890-8)
- Same paper: "Wafer map size itself does not define a defect but may co-vary with certain defect types"; its loss raises average CNN test accuracy from 69.30% to 82.04% "under wafer map size-based stratification" [SNIP; both full texts blocked] — [Springer](https://link.springer.com/article/10.1007/s10845-026-02890-8)
- Layout alone, without failures, gives macro F1 0.3829 on eight classes vs 0.8563 for full maps; the author lists "shortcut learning" as a keyword [FULL, preprint] — [arXiv 2611.31292](https://arxiv.org/pdf/2611.31292)
- **wafer-tool-shift**, a public benchmark with 344 map sizes and iid / unseen-lot / unseen-size / future-lot protocols: "geometry and defect class are entangled in this corpus". **But** "meeting an unseen geometry costs approximately nothing" [FULL, README, not peer reviewed] — [gggg8657/wafer-tool-shift](https://github.com/gggg8657/wafer-tool-shift). This weakens a strong "die count is a shortcut" claim.
- Lot effects are measured: random minus lot-grouped balanced accuracy is +0.016 [0.005, 0.029] in total, but the part attributable to real lots is 0.006 [-0.005, 0.020], not distinguishable from zero [FULL] — [Zenodo 23211358](https://zenodo.org/records/23211358). The earlier notes cover a second lot audit (+0.5 to +1.0 pp).

**F6**
- Musgrave et al. (ECCV 2020): "state of the art loss functions perform marginally better than, and sometimes on par with, classic methods"; "Those small improvements would be more meaningful if the results were averaged over multiple runs, and confidence intervals were included" [FULL] — [arXiv 2003.08505](https://arxiv.org/pdf/2003.08505)
- Industrial equivalent, JIM: "recent advancements do not always lead to statistically significant improvements" (surface-defect detection, ANOVA and Tukey's test) [ABS] — [Lema et al.](https://doi.org/10.1007/s10845-025-02672-8)
- Wafer noise sizes: the choice of lot-grouped split alone moves macro F1 by up to 2.5 pp [NOTE, F] — [lot-leakage repository](https://github.com/TienTranHM/wm811k-lot-leakage). Four-seed SDs are 0.4-0.9 pp for a ResNet-34, whose variants differ by about 1 pp (0.9093-0.9201) [FULL, preprint] — [arXiv 2609.21866](https://arxiv.org/pdf/2609.21866)
- A wafer paper that sells a small step: SemiWaferNet's self-supervised step alone adds +0.26 pp macro F1 (10 runs, paired t-tests) [NOTE, F] — [Electronics 2026](https://www.mdpi.com/2079-9292/15/7/1437)
- Validation size. Oliver et al. warned in 2018; Huang et al. repeat it: many papers tune "on a labeled validation set that is larger (sometimes much larger) than the limited labeled train set. Such experimental settings are unrealistic" [FULL] — [arXiv 2307.08919](https://arxiv.org/pdf/2307.08919)
- In the main wafer protocol (80/10/10 of 172,950 maps, 6,918 and 1,383 labels at 5% and 1%) [NOTE, P] the validation split of about 17,295 maps is **2.5 times the labels at 5% and 12.5 times at 1%** [calc] — protocol from [WaFixMatch](https://doi.org/10.1109/access.2024.3522180), [ClimEx](https://doi.org/10.1109/access.2026.3659740). In the student repository it is 17,192 vs 608, or 28 times [calc] — [each-yi/intro2DNN](https://github.com/each-yi/intro2DNN)

### Inferences
- What is left of F5: the *direction* of Scratch errors by die count (misses on small wafers, false alarms on large ones) under scarce labels. A physical explanation competes with "shortcut": few dies means a scratch covers few pixels, and every map is resized to one grid. Call it "size-dependent error" unless a test intervenes on size, for example by resampling the same map to fewer dies, or by matching die count across classes.
- "Lot acts as a shortcut" is not supported by the best available audit; avoid it.
- F6 wording: "many published 1 pp gains are within noise" is only defensible after a literature table listing claimed gain, seeds, SD and split for each paper. The larger wafer claims (WaFixMatch over WaPIRL, about 5 pp at 5%) are not covered by a 0.5 pp noise band. Three seeds [OURS] is also too few to define a noise floor; vary splits too.

### Gaps
- Whether Fu et al. report Scratch separately, their size strata, seeds and use of the none class: unknown. **Must be read through a library before any F5 claim.**

## 5. What do successful evaluation papers contain, would a wafer version be new, and where could it go?

### Takeaway
Accepted evaluation papers re-run roughly 8-14 methods on 3-6 datasets with 5-10 repeats (up to 30) and an equal tuning budget. A "label-scarce wafer classification reality check" was not found and appears new, but the general evaluation space for WM-811K filled quickly in September-December 2026, all with full or large label sets. The present findings are a good core but short on methods, second dataset, repeats and tuning parity.

### Cited Findings

**Templates**

| Paper, venue | Methods | Datasets | Repeats | Tuning parity |
|---|---|---|---|---|
| Oliver et al., NeurIPS 2018 | Several semi-supervised methods + supervised + transfer | SVHN and CIFAR-10 mainly | SD over five trials in the label-amount figures | 1,000 trials for every method *and* the baseline |
| Musgrave et al., ECCV 2020 | 13 losses + 1 loss/miner combination | 3 | 10 runs, 95% confidence intervals | 50 Bayesian-optimisation steps, 4-fold cross-validation each |
| Brigato et al., ICCV Workshops 2021 | Baseline + 8 methods | 6 | 10 runs | ASHA search per method and dataset |
| Brigato et al., **IEEE Access** 2022 | Baseline + 10 methods | 5 | 30 per method and task (3 splits x 10 runs) | Same number of trials for all methods |
| Huang et al., CVPR 2024 | 6 semi- + 7 self-supervised + 3 labeled-only baselines | 4 medical | 5 seeds | Same wall-clock hours; validation never larger than training; over 20,000 GPU hours |
| Lema et al., **JIM** (2025 online) | Latest object detectors (count not verified) | 1 (NEU) | Not verified; ANOVA + Tukey | Not verified |
| Kim & Kim, **Applied Sciences** 2026 | Synthetic vs direct route, with shuffled-label, equal-budget, head-only and generic-source controls | 3 + 1 wafer case study | Paired cells, joint resampling interval | Matched heads and budgets |

Sources, in order: [1804.09170](https://arxiv.org/pdf/1804.09170) [FULL]; [2003.08505](https://arxiv.org/pdf/2003.08505) [FULL]; [2108.13122](https://arxiv.org/pdf/2108.13122) [FULL]; [2212.12478](https://arxiv.org/pdf/2212.12478) [FULL, parts]; [2307.08919](https://arxiv.org/pdf/2307.08919) [FULL]; [doi 10.1007/s10845-025-02672-8](https://doi.org/10.1007/s10845-025-02672-8) [ABS]; [doi 10.3390/app162311816](https://doi.org/10.3390/app162311816) [ABS].

**Competing wafer evaluation work (none is about scarce labels)**
- Fu et al., JIM 2026: size-based stress tests [ABS/SNIP] — [doi](https://doi.org/10.1007/s10845-026-02890-8)
- "Partition and information contracts in WM-811K wafer-map benchmarks: a placebo-controlled lot audit", October 2026. Full manuscript in the archive; the file paths contain "manuscript_jim", so a JIM submission is likely but not confirmed [FULL] — [Zenodo](https://zenodo.org/records/23211358). It has fixed-seed runs on 1k, 5k and 20k pools, but the scarce-label question is not its subject.
- wafer-tool-shift: 6 representations, 11 objectives, "a fair test of the methods people bring to it"; domain shift, not label scarcity [FULL, README] — [GitHub](https://github.com/gggg8657/wafer-tool-shift)
- Lot-leakage study with fixed split files, stated as under review [NOTE, F] — [GitHub](https://github.com/TienTranHM/wm811k-lot-leakage)
- Layout-shortcut preprint, November 2026 [FULL] — [arXiv 2611.31292](https://arxiv.org/pdf/2611.31292)
- Student comparison of scratch / autoencoder / SimCLR at 5, 20 and 100% labels, 10 seeds: the nearest *design* to the proposed paper [FULL] — [each-yi/intro2DNN](https://github.com/each-yi/intro2DNN)
- MS thesis benchmarking 12+ self-supervised frameworks, without scratch or fine-tuning comparison [NOTE, P] — [thesis](https://github.com/faris-k/self-supervised-wafermaps/blob/master/reports/MS_Thesis_Public.pdf)

**Venue facts new to these notes** (general rules are in `publication_requirements.md`)
- NeurIPS Evaluations & Datasets 2026: 3,757 valid submissions, 970 accepted, 25.8% [FULL, blog via extraction tool] — [NeurIPS blog](https://blog.neurips.cc/2026/12/04/reflections-on-the-neurips-2026-evaluations-datasets-track/)
- Its reviewer guide: "Negative findings are valued when well-supported"; "If a negative result: is it deep and carefully controlled?"; "New framing is sufficient - no need to beat a baseline"; "Findings must be grounded in rigorous, systematic analysis" [FULL, via extraction tool] — [reviewer guidelines](https://neurips.cc/Conferences/2026/EvaluationsDatasetsReviewerGuidelines)
- Reproducibility papers: in 2026 the ML Reproducibility Challenge was an official NeurIPS track requiring prior TMLR acceptance; failures to reproduce are in scope [SNIP] — [call](https://neurips.cc/Conferences/2026/CallForReproducibility)

### Inferences

**Venue fit (judgement, not policy)**

| Venue | Fit | Why |
|---|---|---|
| **JIM** | Best thematic fit | Published both a statistical "are the gains real" paper and a wafer stress-test paper. Expect reviewers who know both |
| **IEEE Access** | Safest | Published Brigato's benchmark, WaFixMatch and ClimEx; high novelty not required |
| **IEEE TSM** | Good if framed for engineers | WaPIRL and SWaCo appeared there. No pure re-evaluation paper found there |
| **TMLR** | Good for a careful negative/conditional result | Judges evidence, not novelty; needs a mechanism and probably a second domain |
| Applied Sciences | Fallback | Kim & Kim is an almost exact template |
| NeurIPS E&D | Long shot | One small-domain dataset is a weak basis |

**Gap between the current findings and an acceptable paper**

| Need | Suggested minimum (my synthesis) |
|---|---|
| Methods | About 8: tuned scratch; SimCLR or BYOL; WaPIRL; masked autoencoder; synthetic pretraining; FixMatch; WaFixMatch; ClimEx; plus frozen DINOv2 or ImageNet transfer |
| Backbones | Two (small CNN and ResNet18), fully crossed with scratch/pretrained |
| Label fractions | 1%, 5%, 10%, plus one higher; report where the curves cross |
| Repeats | At least 5 lot-grouped splits x 2-3 seeds, paired, with intervals |
| Tuning | Equal trials or hours for every arm, **including scratch**, and one run set with validation no larger than the training labels |
| Second dataset | MixedWM38 or another; a WM-811K-only paper is viable for JIM / IEEE Access but weaker |
| Bridge to old results | Reproduce at least one published score in its own protocol before showing it shrink |
| Mechanism | Pseudo-label resampling test (F3), size intervention (F5), sampling-exponent curve (F4) |

- Biggest risk: if only the *own* small CNN gets the good recipe while baselines keep defaults, the paper repeats the flaw it criticises.
- A clean title-level claim would be "Do unlabeled wafer maps help when labels are scarce? A tuned-baseline re-evaluation on WM-811K". Drop "reality check" of the whole field unless most methods above are included.
- Timing matters: at least five WM-811K evaluation works appeared between September and December 2026. A preprint would protect the scarce-label angle.
- As a companion to a method paper, F1 + F3 + F6 work well as a "baseline protocol" section. F2, F4, F5 and F7 fit as ablation or analysis there without novelty claims.

### Gaps
- Method count, runs and tuning in Lema et al. not verified (full text blocked).
- No venue states a minimum number of methods, datasets or seeds; the minimums above are inferred from accepted examples.

## 6. Search log and items to read by hand

### Takeaway
Four searches for a direct equivalent of the proposed paper found none, but coverage is limited by blocked publishers and an exhausted OpenAlex quota.

### Cited Findings
- All wafer-map titles returned by four arXiv API queries ("wafer map", "wafer bin map", "WM-811K", "WM811K") were scanned; none is a scarce-label re-evaluation — [arXiv listing API](https://export.arxiv.org/api/query?search_query=all:%22wafer+map%22&max_results=80)

### Inferences
Searches that ran properly and found **nothing matching**:
- Wafer map + critical evaluation / benchmark / reality check / reproducibility + few labels (web, OpenAlex, Crossref)
- Self-supervised pretraining on wafer maps reported as "no improvement" over scratch at 1% or 5% (web)
- FixMatch below a supervised baseline on WM-811K (web)
- Peer-reviewed square-root vs balanced sampling study on WM-811K (web); no matching title for "WM-811K" + class-balanced sampling (OpenAlex)
- Per-class accuracy, especially Scratch, against wafer die count (web); only Fu et al. and the resolution studies came near
- "Wafer bin map" + "partial convolution" (OpenAlex): zero hits
- Systematic "tuned scratch vs self-supervised" benchmark for industrial *image* defects in 2025-2026 (web)

Searches that returned nothing for a **technical reason** and should be repeated: OpenAlex for WM-811K + audit; lot-disjoint / lot-grouped; weak baseline; imbalanced semi-supervised; small wafers; surface defect + semi-supervised + tuning.

### Gaps
Read through a library, in this order:
1. Fu et al., JIM 2026, [10.1007/s10845-026-02890-8](https://doi.org/10.1007/s10845-026-02890-8). Decides F5. Marked open access (CC BY) as a preprint; blocked only for automated access.
2. Lema et al., JIM, [10.1007/s10845-025-02672-8](https://doi.org/10.1007/s10845-025-02672-8). Template for F6 in the best-fitting journal; also open access.
3. ClimEx, [10.1109/access.2026.3659740](https://doi.org/10.1109/access.2026.3659740). Check for pseudo-label class distributions (F3).
4. "Rethinking Wafer Inspection as a Self-Supervised Representation Learning Problem", [ResearchGate](https://www.researchgate.net/publication/401969694_Rethinking_Wafer_Inspection_as_a_Self-Supervised_Representation_Learning_Problem). Possible counter-evidence to F1.

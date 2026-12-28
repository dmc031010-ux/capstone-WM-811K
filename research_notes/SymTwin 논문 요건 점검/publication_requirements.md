# Evidence required to publish a self-supervised pretraining method for wafer map / industrial defect classification

Researched 2026-12-27. Verification tags used on findings:
- **[F]** = page or paper text opened and read (for web pages, via an extraction tool; for arXiv PDFs and code, the text itself).
- **[S]** = seen only in a search-engine extract of the cited page; the page itself was blocked or not opened. Re-check before quoting.
- **[A]** = abstract only; full text paywalled.

"pp" = percentage points.

## Q1. What do the venues officially require (scope, criteria, acceptance)?

### Takeaway
No venue publishes a numeric bar for datasets, seeds or effect size. The official differences are about fit: applied journals want a named engineering contribution plus validation, IEEE Access and TMLR explicitly do not require high novelty, and top ML venues now accept negative or conditional findings, but only when these are explained and surprising. Official acceptance rates were found only for IEEE Access and the big conferences.

### Cited Findings

**Semiconductor-specific**
- IEEE Trans. Semiconductor Manufacturing (TSM): papers "should have a clear relevance to manufacturing practice, as opposed to device design and device characterization"; topics include yield analysis and enhancement, metrology and process control. Regular papers are normally eight published pages, letters at most three; a cover letter is required [S] — [IEEE EDS, Information for Authors](https://eds.ieee.org/publications/transactions-on-semiconductor-manufacturing/information-for-authors)
- TSM: research papers must be original and not duplicate derivations available elsewhere; at least two independent reviewers, single-anonymous, plagiarism screening [S] — [IEEE EDS, TSM page](https://eds.ieee.org/publications/transactions-on-semiconductor-manufacturing)
- IEEE/SEMI ASMC 2027: abstract of at most two pages / 1,000 words; original, non-commercial, unpublished work; management approval needed; papers are peer-reviewed by the ASMC Technical Committee. The abstract deadline (2026-11-13) has passed. Draft manuscripts due 2027-03-24, conference 2027-06-14 to 17 [S] — [SEMI ASMC author kit](https://www.semi.org/en/asmc/asmc-author-kit)
- ISSM 2026 was listed for 7-8 December 2026 in Tokyo [S] — [imec event page](https://www.imec-int.com/en/events/international-symposium-semiconductor-manufacturing-issm). No official review criteria found.

**Applied AI / manufacturing journals**
- Engineering Applications of AI (EAAI): "Submitted papers should report novel aspects of AI used for a real-world engineering application". Papers failing listed conditions "will be desk-rejected without being sent for peer review"; these include: "The abstract should clearly specify which is the contribution in AI, and which is the application in engineering", no undefined acronyms in title/abstract, single-column format. Impact factor shown: 9 [F] — [Elsevier EAAI page](https://shop.elsevier.com/journals/engineering-applications-of-artificial-intelligence/0952-1976)
- EAAI: work should also be validated using public data sets, for replicability [S] — [Elsevier EAAI page](https://shop.elsevier.com/journals/engineering-applications-of-artificial-intelligence/0952-1976). Desk rejection for exceeding 50 pages or 100 MB; methods must be detailed enough for an independent researcher to reproduce [S] — [EAAI Guide for Authors](https://www.sciencedirect.com/journal/engineering-applications-of-artificial-intelligence/publish/guide-for-authors)
- Expert Systems with Applications (ESWA): "original papers dealing with the design, development, testing, implementation, and/or management" of expert and intelligent systems. The special "convincingly demonstrate their contribution" hurdle is written for nature-inspired algorithm papers, not SSL. Impact factor shown: 9.4; no acceptance rate [F] — [Elsevier ESWA page](https://shop.elsevier.com/journals/expert-systems-with-applications/0957-4174)
- Computers in Industry: "original, high-quality, application-oriented research papers"; "Papers solely focusing on ICT or manufacturing processes may be considered out of scope." Impact factor shown: 10; no acceptance rate [F] — [Elsevier Computers in Industry page](https://shop.elsevier.com/journals/computers-in-industry/0166-3615)
- Journal of Intelligent Manufacturing (JIM): positions itself as a link between the research community and industry practitioners for AI applications in manufacturing [S, older mirror page] — [Chapman & Hall instructions](https://www.chapmanhall.com/ji/ins.htm). The current Springer pages returned errors.

**Broad / faster venues**
- IEEE Access: binary accept/reject. "Experiments, statistics, and other analyses are performed to a high technical standard"; conclusions "supported by the data"; articles "are not necessarily expected to have a high level of novelty, but they should be distinct from previous publications and technically sound" [F] — [IEEE Access reviewer guidelines](https://ieeeaccess.ieee.org/reviewers/reviewer-guidelines/)
- IEEE Access average acceptance rate: 20% on the current About page, "4 to 6 weeks" submission to publication [F] — [IEEE Access About](https://ieeeaccess.ieee.org/about/). **Conflict:** a 2025 IEEE reviewer PDF is reported as saying 27% [S] — [Reviewer Information PDF](https://ieeeaccess.ieee.org/wp-content/uploads/2025/09/Reviewer-Information.pdf). Impact factor 4.2 (2025 JCR) [F] — [IEEE Access bibliometrics](https://ieeeaccess.ieee.org/about/bibliometrics/)
- MDPI (all journals incl. Sensors, Electronics, Applied Sciences): reviewers rate novelty ("Is the research question original and well defined? Do the results advance the current knowledge?"), significance, scientific soundness, and "Are the results reproducible based on the details given in the Methods section?" [F] — [MDPI reviewer page](https://www.mdpi.com/reviewers)
- Applied Sciences: impact factor 2.9, 16 days to first decision [S] — [MDPI Applied Sciences stats](https://mdpi.com/journal/applsci/stats). No official rejection rate found.

**Top ML / CV**
- CVPR 2026 reviewers: not exceeding state-of-the-art accuracy is not by itself grounds for rejection; "has been done before" claims need specific references; honest limitations are to be weighed "POSITIVELY"; code encouraged, not required [F] — [CVPR 2026 Reviewer Guidelines](https://cvpr.thecvf.com/Conferences/2026/ReviewerGuidelines)
- CVPR 2026: 16,092 submissions (official); accepted count reported between 4,071 and 4,090, i.e. about 25% [S] — [CVPR 2026 closing news](https://cvpr.thecvf.com/Conferences/2026/News/Closing), [CVPR 2026 explorer](https://gisbi-kim.github.io/cvpr2026-explorer/output/cvpr2026_explorer.html)
- NeurIPS 2026 main track: 30,709 valid submissions, 7,899 accepted, 25.7% [F] — [NeurIPS blog, Dec 2026](https://blog.neurips.cc/2026/12/04/reflections-on-the-neurips-2026-main-track-review-process/)
- ICML 2026: 6,352 of 23,918 accepted, 26.6% [S, secondary] — [RIKEN AIP](https://aip.riken.jp/news/icml2026/). Reviewers are told "originality does not necessarily require introducing an entirely new method" [F] — [ICML 2026 Reviewer Instructions](https://icml.cc/Conferences/2026/ReviewerInstructions)
- NeurIPS 2026 has separate contribution types. **Use-Inspired:** "A use case should not be artificially constructed to present an interesting methodological problem"; "Originality need not mean wholly novel methods" [F] — [NeurIPS 2026 Reviewer Guidelines](https://neurips.cc/Conferences/2026/ReviewerGuidelines). (Negative Results type: see Q3.)
- VAND 4.0 workshop at CVPR 2026: 8-page full papers only, double-blind, no rebuttal, published alongside the CVPR proceedings; topics are anomaly/novelty/OOD detection, few-shot and active learning, and industrial inspection [F] — [VAND 4.0 call for papers](https://sites.google.com/view/vand4-cvpr2026/call-for-papers)
- TMLR (rolling journal) uses two criteria: claims "supported by accurate and convincing evidence", and whether some of its audience would be interested. "novelty of the studied method is not a necessary criterion for acceptance"; lack of state of the art is not a rejection reason [F] — [TMLR acceptance criteria](https://jmlr.org/tmlr/acceptance-criteria.html)

**Korean venues**
- Journal of KIIE (대한산업공학회지): publishes "산업공학 분야의 이론 및 응용에 관한 독창적 연구논문과 산업체 적용사례 논문"; at least two reviewers; accepted when all reviewers recommend, otherwise the editor-in-chief decides on the board's recommendation; reviewers anonymous [F] — [KIIE regulations, 2022-06-02](https://kiie.org/data/[20220602%EB%8C%80%ED%95%9C%EC%82%B0%EC%97%85%EA%B3%B5%ED%95%99%ED%9A%8C_%EA%B7%9C%EC%A0%95_%EC%B5%9C%EC%A2%85%EB%B3%B8.pdf)
- IEIE journal (전자공학회논문지): "독창적인 연구결과", not previously published; editorial board decides after review; review fee 40,000 KRW (100,000 KRW express) [F, older PDF whose fees match the current page extract] — [IEIE submission rules PDF](https://www.theieie.org/download/paper_submission_guideline.pdf), [current IEIE page](https://www.theieie.org/pages_journal/journal_info.vm)

### Inferences
- Scoring rule: at TSM, EAAI, JIM and Computers in Industry the "manufacturing/engineering relevance" item is a gate. A pure benchmark-gain paper is weaker there than one showing label savings, rare-defect behaviour or an engineer-facing consequence.
- VAND's scope centres on anomaly detection. Supervised fine-tuning on wafer classes fits only through its few-shot / industrial-inspection topics, so it is a possible rather than natural home.
- KIIE's explicit "industrial application case" category and originality wording make it a lower-risk domestic option, but no acceptance rate supports calling it "easy".

### Gaps
- No official acceptance rate found for TSM, ESWA, EAAI, JIM, Computers in Industry, MDPI titles, ASMC, ISSM, VAND, KIIE or IEIE. Do not quote any.
- KIISE (정보과학회) review rules were not found. ISSM and ASMC scoring rubrics were not found.
- ScienceDirect, Springer, SEMI and IEEE EDS pages blocked direct access, hence the [S] tags. Impact factors for TSM and JIM not verified.

## Q2. What did comparable accepted wafer-map papers actually contain?

### Takeaway
The accepted norm is low: usually one dataset (WM-811K or a mixed-type set), 3-5 baselines, one ablation table, and no significance test. Multiple label fractions are common, and 5-10% is standard. Where numbers were readable, gains over a plain supervised model were about 7 to 16 pp; gains over the closest competing method were mostly about 1-6 pp, with one 11 pp outlier on a private dataset. Random wafer-level splitting is common.

### Cited Findings

| # | Paper, venue | Data | Label fractions | Baselines | Repeats / tests | Ablation | Reported gain |
|---|---|---|---|---|---|---|---|
| 1 | WaPIRL (self-supervised, NCE), **IEEE TSM 2021** [A + code] | WM-811K only | Several proportions (values not verified) | Not verified | Not verified | Not verified | "Substantially improves" when labels are scarce; no numbers in abstract. Code public |
| 2 | SWaCo (contrastive, OOD-aware), **IEEE TSM 2023** [A] | WM-811K only | "Small amount of class information" (values not verified) | Not verified | Not verified | Augmentation study mentioned | Better than existing methods; no numbers in abstract |
| 3 | Contrastive learning with wafer transforms, **ITC 2021** (submitted version) [F] | WM-811K, 54,355 labelled maps, 90/10 split | 1, 5, 8, 10, 20, 30, 50% | SVM, weighted SVM, CNN, SimCLR | None found in text | 24 transform combinations; batch size | Balanced accuracy, average: CNN 70.83, SimCLR 75.58, proposed 77.56 (small batch) and 77.90 (large). About +7 over CNN, +2.0 to +2.4 over SimCLR |
| 4 | FixMatch + saliency cutout, **IEEE Access 2024** [A] | Dataset not named in abstract | 5, 10, 25, 50% | At least WaPIRL and Manivannan's method | Not verified | Not verified | Macro F1 0.841 / 0.856 / 0.874 / 0.891. Over WaPIRL: +6.2 / 3.5 / 1.7 / 1.2% |
| 5 | MM-WAE (semi-supervised), **Micromachines (MDPI) 2026** [F] | WM-811K, 172,950 labelled, 70/10/20 | 5% (6,053 labels), 10% | Supervised CNN, pseudo-label, MixMatch, FixMatch, MMVAE | 3 seeds, mean ± SD; no test | 4 variants, no SD | F1 at 5%: 95.66 vs 79.30 supervised, 90.41 FixMatch, 91.32 MMVAE |
| 6 | SemiWaferNet (semi-supervised), **Electronics (MDPI) 2026** [F] | WM-811K, dataset's own train/test partition | Not a low-label study; adds 150,000 unlabelled | 5 published classifiers | 10 runs, paired t-tests; 5-fold CV | SSL, pseudo-label rule, depth | SSL step alone: +0.37 pp accuracy, +0.26 pp macro F1 |
| 7 | Global + local contrastive, **Sensors (MDPI) 2025** [F] | One private set, 19,000 maps, 38 classes | 1, 5, 10, 25, 50, 100% | Jigsaw, SimCLR, MoCo v2 | Not reported | Module ablation | +11.1 pp accuracy over MoCo v2 |
| 8 | Graph contrastive, **JIM 2026** [A] | WM-811K | 25% cited | Not verified | Not verified | Not verified | 98.6% accuracy full labels, 95.7% at 25%; also reports inference time, memory, cost and OOD rate |
| 9 | Test-time-training clustering, **Scientific Reports 2026** [F] | MixedWM38 (38,015 maps), random 67/33 | 10% | SWaCo, DC-Net, AL-UDR | 100 bootstrap samples; no test | None | Accuracy 0.95 vs 0.92-0.94 |
| 10 | Masked autoencoder, **ESWA 2024** [S] | WBM data incl. WM-811K | Not verified | Other SSL methods | Not verified | Not verified | "Outperforms other existing self-supervised methods" |

Sources: (1) [OpenAlex abstract/DOI](https://doi.org/10.1109/TSM.2020.3038165), [code](https://github.com/hgkahng/WaPIRL); (2) [DOI](https://doi.org/10.1109/TSM.2023.3280891); (3) [UCSB PDF](https://web.ece.ucsb.edu/~lip/publications/ConstrastiveLearning-ITC2021-Submitted.pdf); (4) [DOI](https://doi.org/10.1109/access.2024.3522180); (5) [MDPI](https://www.mdpi.com/2072-666X/17/3/367); (6) [MDPI](https://www.mdpi.com/2079-9292/15/7/1437); (7) [MDPI](https://www.mdpi.com/1424-8220/25/4/1272); (8) [Springer](https://link.springer.com/article/10.1007/s10845-026-02906-3); (9) [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC13722599/); (10) [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0957417424004664).

- An EAAI 2024 paper also uses masked autoencoder pretraining for few-shot wafer map recognition on WM-811K and claims to be the first to introduce it in this field [S] — [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0952197624012284)
- WaPIRL's public code splits labelled wafers 80/10/10 with a class-stratified random split and a fixed seed; the lot name is loaded but not used for splitting [F, code read] — [process_wm811k.py](https://github.com/hgkahng/WaPIRL/blob/master/process_wm811k.py)
- In paper 4 the margin over WaPIRL shrinks steadily as labels increase (6.2% at 5% labels to 1.2% at 50%) [A] — [IEEE Access DOI](https://doi.org/10.1109/access.2024.3522180)
- Paper 3 is an example of a noisy comparison: its CNN scores 71.41 at 8% labels but 66.74 at 10% [F] — [UCSB PDF](https://web.ece.ucsb.edu/~lip/publications/ConstrastiveLearning-ITC2021-Submitted.pdf)
- Recent practice is improving: a September 2026 preprint reports macro F1 as mean ± SD over four seeds, re-drawing the split per seed and using the same split for all compared methods; differences between its variants are around 1 pp with SDs of 0.4-0.8 pp [F, not peer-reviewed] — [arXiv 2609.21866](https://arxiv.org/pdf/2609.21866)
- A frozen general-purpose foundation model is now a published baseline: DINOv2-base reports 91.87% accuracy and 88.78% macro F1 on WM-811K, and self-distillation beat masked reconstruction there [S] — [IEEE Xplore 11652981](https://ieeexplore.ieee.org/document/11652981/)

### Inferences
- Meeting "what got accepted" (one dataset, 3-5 baselines, one ablation, 2+ label fractions) is a low bar that a careful draft can exceed with lot-grouped splits, seeds and a tuned scratch baseline.
- Macro F1 values across these papers are **not comparable**: splits, class sets (8 vs 9), test prevalence and fractions differ. Paper 4's 0.841 at 5% and paper 5's 95.66 F1 at 5% illustrate this. Baselines must be re-run under one protocol, not copied.
- A reviewer in this area will most likely ask for: WaPIRL and SWaCo (same task, same journal), SimCLR/MoCo-type SSL, a masked autoencoder, FixMatch-type semi-supervised learning, and an ImageNet or DINOv2 transfer baseline.

### Gaps
- Full texts of papers 1, 2, 4, 8 and 10 were not accessible. Their seeds, tests and ablations are unknown, **not** absent.
- Paper 3 was read as the submitted version; final text may differ. "None found" there means no seeds or tests turned up in a keyword search.

## Q3. What do methodological references say, and is a gain that vanishes against a tuned from-scratch recipe publishable?

### Takeaway
Yes, but not as "our pretraining improves accuracy". The literature treats a tuned scratch baseline as mandatory and has repeatedly published the finding that pretraining gains shrink or vanish with more labels, longer training or stronger augmentation. A conditional result is publishable when it maps where the gain exists and explains why; a method paper needs at least one regime where the gain survives equal tuning.

### Cited Findings

**Tuned baselines and equal effort**
- Oliver et al. (NeurIPS 2018) recommend: same underlying model for all methods; "Report well-tuned fully-supervised and transfer learning performance where applicable as baselines. The goal of SSL should be to significantly outperform the fully-supervised settings"; vary both labelled and unlabelled amounts; vary class-distribution mismatch [F] — [arXiv 1804.09170](https://arxiv.org/pdf/1804.09170)
- They gave the supervised baseline and every SSL method the same budget of 1,000 tuning trials. They note that two papers reported nominally the same supervised baseline with accuracies differing by up to 15% [F] — [arXiv 1804.09170](https://arxiv.org/pdf/1804.09170)
- "SSL" in that paper means **semi**-supervised learning. Applying it to self-supervised pretraining is an extension, though the same low-label logic holds.

**Validation set size**
- For a realistic validation set (10% of the training set size), "differentiating between the performance of the models is not feasible"; being 95% confident of validation error within 1% absolute needs "nearly 20,000" examples by Hoeffding's bound [F] — [arXiv 1804.09170](https://arxiv.org/pdf/1804.09170)
- They warn not to "over-tweak hyperparameters on an unrealistically large validation set", and note that such a set would in practice be used for training [F] — [arXiv 1804.09170](https://arxiv.org/pdf/1804.09170)

**When pretraining gains vanish**
- He et al.: training from scratch on COCO matches ImageNet pretraining if trained long enough, even with 10% of the data. Below that it breaks down: at 1k images, 9.9 AP pretrained vs 3.5 scratch, and a grid search for scratch only raised it to 5.4. The breakdown point is "somewhere between 3.5k to 10k training images". They conclude the community "should be more careful when evaluating pre-trained features (e.g., for self-supervised learning)" [F] — [arXiv 1811.08883](https://arxiv.org/pdf/1811.08883)
- Zoph et al. (NeurIPS 2020): "stronger data augmentation and more labeled data further diminish the value of pre-training". Pretraining helps at 20% of COCO labels and hurts by 1.0 AP at full data with the strongest augmentation; a SimCLR checkpoint also hurt (-0.7). Self-training helped in all regimes and was additive to pretraining [F] — [arXiv 2006.06882](https://arxiv.org/pdf/2006.06882)
- Newell & Deng (CVPR 2020): the most common outcome is that the pretrained model "converges to baseline performance before accuracy plateaus". They define utility as **label saving**: the extra fraction of labels a scratch model needs to match the fine-tuned model. Linear evaluation did not correlate with fine-tuning performance. Hyperparameters were tuned and scratch and fine-tuned models got equal training time [F] — [arXiv 2003.14323](https://arxiv.org/pdf/2003.14323)

**Variance and statistics**
- Bouthillier et al. (MLSys 2021): weight-initialisation seeds are a small part of total variance, "much smaller than the variance due to perturbing the split of the data". Recommendations: randomise as many sources as possible, prefer multiple random splits to one fixed test set, account for variance before claiming a win [F] — [arXiv 2103.03098](https://arxiv.org/pdf/2103.03098)
- Their criterion: probability of outperforming P(A>B) with threshold 0.75 and a bootstrap confidence interval above 0.5. Reliable detection at that threshold needs about 29 paired runs [F] — [arXiv 2103.03098](https://arxiv.org/pdf/2103.03098)
- They note that tests across datasets (Wilcoxon, Friedman) have very limited power with 3-5 datasets; accepting a method that improves on **all** datasets, with multiple-comparison control, suits small sets better [F] — [arXiv 2103.03098](https://arxiv.org/pdf/2103.03098)
- NeurIPS checklist: claims must match scope; state assumptions and limitations; give some reasonable avenue for reproducibility; "The factors of variability that the error bars are capturing should be clearly stated"; report compute [F] — [NeurIPS Paper Checklist](https://neurips.cc/public/guides/PaperChecklist)

**Official policy on negative / conditional results**
- NeurIPS 2026 has a "Negative Results" contribution type. Quality: it must "not be simply an empirical observation that some experiment did not turn out as expected or hoped". Significance: "informative in changing how the community addresses a question". Originality: "surprising or unexpected in some way", running "counter to a popularly held understanding" [F] — [NeurIPS 2026 Reviewer Guidelines](https://neurips.cc/Conferences/2026/ReviewerGuidelines)
- The NeurIPS 2026 Evaluations & Datasets track lists negative results and critical analyses in scope, and a submission need not "beat a baseline" [S] — [E&D call](https://neurips.cc/Conferences/2026/CallForEvaluationsDatasets), [NeurIPS blog](https://blog.neurips.cc/?p=1482)
- The "I Can't Believe It's Not Better" workshop at ICLR 2025 was themed "Challenges in Applied Deep Learning" and sought negative results; the ICLR 2026 edition was LLM-only [S] — [2025 call](https://lists.cnsorg.org/hyperkitty/list/comp-neuro@lists.cnsorg.org/thread/VVETGKHYB5WTIZUST3INQZEG7ZLIVZ2A/), [2026 call](https://groups.google.com/g/ML-news/c/ZOPDi5FT39M)

### Inferences
How the outcome maps to a claim and a venue (my judgement, not venue policy):

| Outcome against an equally tuned scratch recipe | Defensible claim | Plausible homes |
|---|---|---|
| Gain survives at the main label fraction and over several splits | "Improves low-label classification" | TSM, EAAI, ESWA, JIM, IEEE Access |
| Gain survives only at smaller fractions or for rare classes | "Label saving / conditional benefit", with a curve and crossover point | TSM, JIM, IEEE Access, TMLR, KIIE |
| Same final score, but less tuning or faster convergence | "Robustness / cost benefit"; needs a tuning-budget curve | IEEE Access, MDPI, TMLR |
| Gain vanishes everywhere | Evaluation or negative-result paper; needs mechanism and several methods, not only one's own | TMLR, NeurIPS Negative Results or E&D (hard), ICBINB-type workshop |

- The vanishing gain must be disclosed. Reporting only the weak baseline after having seen the tuned one would make the headline claim misleading and is the failure Oliver et al. describe.
- If the strong recipe is applied to scratch, it must also be applied to the pretrained arm. The relevant test is "tuned + pretrained" vs "tuned scratch", with equal search budget and equal epochs.
- He and Newell give opposite-looking but consistent guidance: gains are expected at small label counts. If a method shows nothing at 5%, 1% and lower fractions are the informative test, while noting that rare classes may then have only a handful of examples.
- Validation: with about 7,000 training labels, a validation set much larger than that gives an unrealistic advantage. State its size as a ratio to the training labels, and add a run with validation reduced to 10-20% of the labels or with cross-validation.
- 29 paired runs exceeds what any wafer paper read here did. A practical compromise is 5 lot-grouped splits x 2-3 seeds, paired, with a confidence interval and P(A>B), and wording limited to what that supports.

### Gaps
- No wafer-map paper was found that explicitly reports its SSL gain disappearing against a tuned scratch baseline. That may be an open niche, but the search was not exhaustive.
- No reference prescribes an exact validation-to-label ratio; the 10% figure is Oliver's example of "realistic", not a rule.

## Q4. Is there a known critique of WM-811K evaluation?

### Takeaway
Yes, but it is very recent and not yet peer-reviewed: two late-2026 works document lot overlap, duplicate maps and a wafer-layout shortcut. Measured inflation from random splitting is small (about 0.5-1 pp macro F1), whereas simply choosing a different lot-grouped split moves scores by up to 2.5 pp, which is as large as many claimed improvements.

### Cited Findings
- **Random vs lot-grouped split** (macro F1, eight defect classes, 5 split seeds): random splitting adds +1.0 pp for LightGBM (range +0.2 to +2.2) and +0.5 pp for a CNN (range -0.4 to +2.6), "small and unstable for the CNN" [F, paper stated as under review] — [wm811k-lot-leakage repository](https://github.com/TienTranHM/wm811k-lot-leakage)
- **Split noise:** the choice of lot-grouped split alone moves the score by up to 2.5 points, so results should be the mean over several fixed lot-grouped splits. Five fixed split files are provided for the 8- and 9-class tasks [F] — [same repository](https://github.com/TienTranHM/wm811k-lot-leakage)
- **Mechanism:** under a random split, 11.8% of test wafers have their nearest training wafer in their own lot; these neighbours share the label 95.8% of the time vs 81.9% for other lots [F] — [same repository](https://github.com/TienTranHM/wm811k-lot-leakage)
- **The dataset's own Training/Test split** is lot-disjoint but has a strong class shift: the same CNN scores 73.0 there vs 85.6-88.1 on lot-grouped re-splits. The two are not comparable [F] — [same repository](https://github.com/TienTranHM/wm811k-lot-leakage)
- **Duplicates:** an independent audit found 92 exact maps present in both official train and test sets, and 3 duplicate pairs with conflicting labels. It built "strict groups" joining lots that share an identical map [F, preprint] — [arXiv 2611.31292](https://arxiv.org/pdf/2611.31292)
- **Layout shortcut:** a CNN given only the wafer layout, with no failure information, reached macro F1 0.383 on eight classes. Scores rose to 0.580 with failure count, 0.744 with radial distribution and 0.856 with full maps. Scratch rose from 0.348 to 0.699 only when exact positions were restored [F, preprint] — [arXiv 2611.31292](https://arxiv.org/pdf/2611.31292)
- That study used 3-fold grouped cross-validation, 3 seeds and a group-level bootstrap with 2,000 resamples for 95% confidence intervals [F] — [arXiv 2611.31292](https://arxiv.org/pdf/2611.31292)
- **Imbalance and metric choice:** the ITC 2021 authors rejected plain accuracy because predicting "None" for everything already scores 67.6% in their subset, and used balanced accuracy [F] — [UCSB PDF](https://web.ece.ucsb.edu/~lip/publications/ConstrastiveLearning-ITC2021-Submitted.pdf). In the dataset's own test split, "None" is about 93% [F] — [Electronics 2026](https://www.mdpi.com/2079-9292/15/7/1437)
- **Macro F1:** the lot-leakage protocol recommends macro F1 as primary metric, with per-class F1 and accuracy, mean and SD over the five splits, and a statement of 8- vs 9-class task [F] — [repository](https://github.com/TienTranHM/wm811k-lot-leakage)
- **Rare classes are unstable:** Near-full has only 149 wafers in total, so its results "are likely to be unstable" [F] — [arXiv 2611.31292](https://arxiv.org/pdf/2611.31292)

### Inferences
- An improvement below roughly 2-3 pp macro F1 on a single split is within the range that split choice alone produces. The comparison must be **paired on the same splits**, where much of that shared noise cancels.
- For self-supervised work there is an extra leak not measured in these sources: unlabelled pretraining wafers from the same lots as test wafers, or exact duplicates of test maps. State whether the pretraining pool excludes test lots, or show results both ways.
- Because layout alone is predictive, a stratified report by layout or die count is a cheap and convincing control.
- Macro F1 weights Near-full equally with common classes, so a change of a few wafers can move it. Always publish per-class F1 with the counts.

### Gaps
- No peer-reviewed critique was found; both main sources are single-author 2026 works. Cite them as preprint / under review.
- No source quantified leakage at low label fractions, or leakage through the unlabelled pretraining pool.

## Q5. Practical scoring checklist (met / partly met / not met)

### Takeaway
Items A1-A7 are the minimum for a defensible paper anywhere; B items move a draft from the MDPI/IEEE Access level to TSM/EAAI/ESWA/JIM; C items are for top ML venues. Thresholds are my synthesis, not official rules.

### Cited Findings
- Basis for each item is given in the last column and points to the sources cited in Q1-Q4. Key anchors: [Oliver 2018](https://arxiv.org/pdf/1804.09170), [Bouthillier 2021](https://arxiv.org/pdf/2103.03098), [NeurIPS checklist](https://neurips.cc/public/guides/PaperChecklist), [lot-leakage protocol](https://github.com/TienTranHM/wm811k-lot-leakage), [EAAI page](https://shop.elsevier.com/journals/engineering-applications-of-artificial-intelligence/0952-1976), [IEEE Access guidelines](https://ieeeaccess.ieee.org/reviewers/reviewer-guidelines/).

### Inferences

| ID | Requirement | Met | Partly met | Not met | Basis |
|---|---|---|---|---|---|
| **A1** | Tuned from-scratch baseline | Same network, same search budget and epochs; pretrained arm also uses the tuned recipe | Tuned, but unequal budget | Default recipe only | Oliver, He, Newell |
| **A2** | Leak-free split | Lot-grouped, duplicates handled, pretraining pool checked | Lot-grouped only | Random wafer split, undisclosed | Q4 |
| **A3** | Repeats | 5+ paired runs over several splits and seeds | 3 seeds on one split | One run | Bouthillier; accepted MDPI papers use 3-10 |
| **A4** | Metrics | Macro F1 + per-class F1 + counts | Macro F1 only | Accuracy only | Q4 |
| **A5** | Label fractions | 3+ fractions incl. one below the main one | 2 | 1 | Oliver; papers 3, 4, 7 |
| **A6** | SSL baselines re-run in the same protocol | 3+ incl. a wafer-specific one | 1-2 generic | Numbers copied from papers | Oliver; Q2 |
| **A7** | Claims match evidence; limitations stated | Conditional results disclosed in abstract | Only in discussion | Omitted | NeurIPS checklist; IEEE Access; CVPR |
| **B1** | Component ablation with variance | Each component isolated, with SD | Without SD | None | Q2 norm |
| **B2** | Second dataset (e.g. MixedWM38 or fab data) | Same direction on both | Run but inconclusive | One dataset | Bouthillier; not universal in accepted papers |
| **B3** | Transfer and semi-supervised baselines | ImageNet or DINOv2 **and** FixMatch-type | One of them | None | Oliver, Zoph; papers 4, 5 |
| **B4** | Uncertainty statement | Paired CI + P(A>B) or suitable test | SD only | None | Bouthillier |
| **B5** | Engineering value | Label saving, rare-defect errors, compute cost | Mentioned, not measured | None | TSM, EAAI, Computers in Industry scope |
| **B6** | Realistic validation size | Ratio stated + small-validation check | Ratio stated | Large validation, undisclosed | Oliver |
| **B7** | Reproducibility | Code, split files, settings, compute | Settings only | None | EAAI, MDPI, NeurIPS |
| **C1** | Generality beyond wafers | 2+ other domains | One | None | Judgement |
| **C2** | Mechanism | Controlled experiment explains when and why | Visualisation only | None | NeurIPS Negative Results criteria |
| **C3** | Statistical power | About 29 paired runs, or justified alternative | 10-15 | Under 10 | Bouthillier |

Suggested reading of the score (judgement):

| Venue tier | Needs | Can usually tolerate missing |
|---|---|---|
| Korean journals (KIIE, IEIE), ASMC / ISSM | A1-A4, A7 | A5 depth, B2, C |
| MDPI, IEEE Access | All A, B1, B7 | B2, strong novelty (IEEE Access), C |
| TSM, JIM, EAAI, ESWA, Computers in Industry | All A, most B; B5 is essential | C |
| TMLR | All A, B1, B4, B7, C2 | Novelty, state of the art |
| CVPR workshops (VAND) | All A, B1, B3, topic fit | B5 |
| CVPR / NeurIPS / ICML main | All A, B and C | Little |

Highest-value order of work for a typical draft: A1, A2, A3/A4, A5, A6, then B2 and B3.

### Gaps
- The tier mapping cannot be validated against rejected papers, since journals do not publish them. Several accepted papers in Q2 fail A2-A4, so the checklist is stricter than observed practice, on purpose.
- Papers cited as [A] or [S] should be opened through a library subscription before being quoted in a manuscript, especially the two TSM papers, which are the closest precedents.

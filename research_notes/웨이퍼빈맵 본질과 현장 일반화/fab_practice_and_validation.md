# Wafer bin map (WBM) analysis in production fabs: use, validation, maintenance

Researched 2026-12-30. Evidence tags on every finding:

- **[FULL]** I read the text of the paper or standard (relevant sections, not always every page).
- **[PAGE]** Web page or patent read through an automated extraction tool. Paraphrase is reliable, wording should be checked before quoting.
- **[ABS]** Abstract only. **[SNIP]** Search-result summary only, page not opened.
- **[VENDOR]** Marketing or self-reported company claim, not independently verified.
- **[CALC]** My arithmetic from cited numbers.

Terms: WBM = pass/fail or bin map from electrical wafer test. WDM = wafer defect map from optical inline inspection. ADC = automatic defect classification of SEM/optical images of single defects. These are three different inputs. Several of the best fab case studies are on WDM or ADC, and this is flagged each time.

## 1. What decisions do WBM patterns drive, what do errors cost, and how is workload handled?

### Takeaway
A pattern label is an intermediate step. The end product is a yield issue detected, evidence collected and an action taken, usually at lot or trend level. I found clear descriptions of the decisions and the human workflow, but no public figure for the cost of a WBM false alarm or miss.

### Cited Findings

**Decisions**
- "One of the most important objectives in wafermap analytics is to detect a yield issue, collect evidence, and generate an action. Analyzing 'patterns' is just a means." The authors (UCSB, with thanks to Qualcomm staff for input) say the important question "is never about the accuracy of a pattern classification scheme". The practical questions they list are: is there a systematic trend, is there a problematic lot, which other lots show the same problem. **[FULL]** — [WM-Graph, ITC 2024](https://par.nsf.gov/servlets/purl/10568511)
- They define a "problematic lot" by two axes together: yield loss and systematic strength. In early production with low yield, the emphasis is on persistence of a trend; later, at high yield, it is on catching an excursion. **[FULL]** — [WM-Graph](https://par.nsf.gov/servlets/purl/10568511)
- **Yield analysis at Intel.** End-of-line maps are searched for "gross failure areas", which signal things such as a failing tool, mismatched tools, or a change in one step affecting another. Results are pushed to yield engineers, who do the root-cause analysis. **[PAGE] [VENDOR, self-reported]** — [Intel IT](https://intel.com/content/www/us/en/it-management/intel-it-best-practices/transforming-manufacturing-yield-analysis.html)
- **Root cause on an NXP-related product line.** A novel wafer pattern was traced to three lift bins used by asher tools. In a separate analysis, e-test drift was traced to a tool recipe change; rolling the recipe back removed the drift and improved yield. **[FULL]** — [Nero, Shan, Wang (UCSB), Sumikawa (NXP), 2018](https://arxiv.org/pdf/1807.03920)
- **Statistical lot disposition (automotive).** AEC-Q002 Rev B sets limits on yield (SYL) and on bin counts (SBL). Wafers or lots beyond 3 sigma "shall be flagged for engineering review"; lots beyond 4 sigma "may be quarantined", followed by risk assessment. Material below the minimum yield threshold or with high reliability risk is scrapped. Major excursions need root cause and corrective action. The trigger is yield and bin count, **not** spatial pattern. **[FULL]** — [AEC-Q002 Rev B, 2012](http://www.aecouncil.com/Documents/AEC_Q002_Rev_B.pdf)
- **Outlier die screening.** In "good die in bad neighborhood" (GDBN), a die that passes but is surrounded by failing dies is failed at sort or sent for extra test. Z-PAT stacks the wafers of a lot to find die positions that fail repeatedly. **[PAGE]** — [Semiconductor Engineering, geo-spatial outliers](https://semiengineering.com/geo-spatial-outlier-detection)
- **Why spatial analysis is used beside SPC.** Signatures such as scratches can be missed by count- or density-based SPC when raw counts are low. Micron is named as having integrated the tool into its excursion monitoring (inspection maps, 2004). **[PAGE] [VENDOR]** — [KLA-Tencor release](https://phys.org/news/2004-07-kla-tencor-yield-enables-baseline-automated.html)

**Cost of errors**
- During an excursion "the line may be stopped for the affected products", affecting tool utilization and shipments. No amounts given. **[PAGE] [VENDOR, sponsored Synopsys blog]** — [Semiconductor Engineering, 2025](https://semiengineering.com/improving-fab-engineering-efficiency-with-autonomous-data-analytics)
- In die screening the false alarm is "overkill", i.e. good dies discarded, and the miss is a latent defect shipped. If screening is too aggressive, yield loss becomes the primary driver of cost. **[FULL]** — [Automated Die Inking, IEEE TDMR 2020, UT Dallas + ams AG](https://personal.utdallas.edu/~yiorgos.makris/papers/tdmr20.pdf)
- Not all pattern types deserve an alarm. An Infineon-affiliated framework multiplies in an expert-set criticality per pattern type (0 = uncritical, 1 = critical). In both real product datasets only one type was set critical (1 of 8, and 1 of 4). It separates two alarm-error sources: misrecognised pattern and misjudged criticality. **[FULL]** — [Schrunner et al., 2021](https://arxiv.org/pdf/2103.13058)
- Alawieh, Boning and Pan state that in practice accuracy on defect classes matters more for yield analysis than accuracy on None. **[FULL]** — [Deep Selective Learning](https://par.nsf.gov/servlets/purl/10192082)

**Workload**
- Intel: manual detection was limited by engineer hours, so not every issue on every wafer was documented, and accuracy depended on the engineer's experience. **[PAGE] [VENDOR]** — [summary of the Intel IT paper](https://connectedsocialmedia.com/19803/itintel-transforming-manufacturing-yield-analysis-with-ai). The system now covers "100 percent of end-of-line wafers". **[PAGE] [VENDOR]** — [Intel IT](https://intel.com/content/www/us/en/it-management/intel-it-best-practices/transforming-manufacturing-yield-analysis.html)
- NXP-related study: filter uninteresting maps first. On product M (8,300 wafers) the first two recognizers, for sparse random fails and slightly denser random fails, absorbed more than 88% of maps. After five recognizers about 5% remained for human attention, and about 70% of those fell into six novel, recurring classes. **[FULL]** — [Nero et al. 2018](https://arxiv.org/pdf/1807.03920)
- Manual die inking is described as time-consuming and inconsistent between engineers, with minor discrepancies even for the same engineer. **[FULL]** — [Automated Die Inking](https://personal.utdallas.edu/~yiorgos.makris/papers/tdmr20.pdf)

### Inferences
- A WBM classifier most plausibly acts as **triage and grouping** for yield engineers, not as an automatic lot-hold trigger. I found no source where a WBM pattern class alone triggers an automatic hold.
- Errors have unequal cost by pattern type. Macro F1 weights all classes equally and therefore does not represent fab cost; it is a benchmark metric.
- Confusing Loc with Edge-Loc may cost little if both go to the same engineer. Predicting None for a real pattern removes it from view.
- Wafer-level recall may understate usefulness: catching several wafers of an affected lot may be enough to raise the issue.

### Gaps
- No public money, cycle-time or wafers-at-risk figure for a WBM false alarm or miss.
- No published target false-alarm rate for WBM pattern alarms.
- Search summaries describe patents on tool commonality that test whether a tool holds more affected lots than chance would explain ([US 7,415,386](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/7415386)) **[SNIP]**. An Intel lecture on this topic ([NASA DASHlink](https://c3.ndc.nasa.gov/dashlink/static/media/other/Lecture3Tuv.pdf)) could not be opened.

## 2. Published deployments and case studies on real fab data

### Takeaway
Verified public evidence of deployment is thin: STMicroelectronics (inline defect maps) and Intel (end-of-line maps, self-reported) are the two clearest. Real systems combine maps with bins, e-test, tool/chamber history and trace data, and reported performance is not comparable with WM-811K scores.

### Cited Findings

| Case | Input and size | Result | Status |
|---|---|---|---|
| **STMicroelectronics**, Agrate, 2022 | **WDM, not WBM**; 31,893 maps, Normal + 12 classes defined by ST engineers | 10-fold CV. Normal accuracy 0.933; defect classes 0.744 (ClusterSmall) to 0.986 (Slice); GeoScratch 0.869; 1vs1-AUC 0.989 | Paper states "deployment of our solution in several STMicroelectronics production sites" **[FULL]** [arXiv 2208.14071](https://arxiv.org/pdf/2208.14071) |
| **Intel**, Dec 2021 (date from search summary) | End-of-line wafers, 100% coverage | ">90 percent accuracy in detecting baseline patterns"; no accuracy given for unknown patterns | In use per Intel **[PAGE] [VENDOR]** [Intel IT](https://intel.com/content/www/us/en/it-management/intel-it-best-practices/transforming-manufacturing-yield-analysis.html) |
| **NXP co-author**, 2018 | WBM + 501/596 e-tests + 140/2,367 probe tests + final test; 8,300 and 7,052 wafers | About 5% of maps left for review on both products; led to tool findings | Study on production data; deployment not stated **[FULL]** [arXiv 1807.03920](https://arxiv.org/pdf/1807.03920) |
| **Infineon / KAI**, 2021 | Analog (parametric) wafer maps; 4,324 maps with 8 patterns, 679 maps with 4 | Critical-pattern alarm F1 peaks near 0.8 on the 8-pattern product, lower than on the other datasets | Case study; deployment not stated **[FULL]** [arXiv 2103.13058](https://arxiv.org/pdf/2103.13058) |
| **ams AG** + UT Dallas, 2020 | WBM with bin numbers; 120 industrial wafers | F1 above 0.8 within the first lot when learning online from engineers' inking; weak on scratch-type ink patterns | Experiment on industrial data **[FULL]** [IEEE TDMR](https://personal.utdallas.edu/~yiorgos.makris/papers/tdmr20.pdf) |
| **UCSB**, 2024 | WBM split by test bin; 12,782 wafers, 666 lots | Trends and problem lots found per bin; no accuracy reported | Demonstration **[FULL]** [WM-Graph](https://par.nsf.gov/servlets/purl/10568511) |
| **IBM / NY CREATES**, 2025 | **No maps**; tool, recipe and route IDs, timestamps; 787 wafers, hundreds of steps | Correlation with defect density up to 0.87 after optimisation (details omitted); long waiting times suggested as cause | Research **[PAGE]** [arXiv 2507.20357](https://arxiv.org/html/2507.20357v1) |
| **Semiconductor company** (search summary says SK hynix) | WBM, mixed patterns | Denoising + clustering without fixing the number of clusters | Validation on real data **[ABS]** [Kim, Lee, Kim, IISE Trans. 2018](https://ideas.repec.org/a/taf/uiiexx/v50y2018i2p99-111.html) |

**Data beyond the map**
- Production data in the NXP-related study: lot-level tool route and time, wafer-level chamber route and time, chamber sensor waveforms, e-test, probe bins, final test. Product A had more than 790 stages with two or more tools. **[FULL]** — [Nero et al.](https://arxiv.org/pdf/1807.03920)
- PDF Solutions' root-cause patent matches a new map to earlier maps of the same product flow and transfers the known root cause. It keeps equipment history, FDC and metrology for drill-down, because wafers in the same map cluster can have different root causes. It warns that rescaling maps between dissimilar products may introduce errors. **[PAGE] [VENDOR patent, no evidence of performance]** — [US 11,763,446 B2](https://patents.google.com/patent/US11763446B2/en)
- Synopsys says its product joins sort, e-test, inline metrology, defect scans, tracking and trace data. **[PAGE] [VENDOR]** — [Semiconductor Engineering](https://semiengineering.com/improving-fab-engineering-efficiency-with-autonomous-data-analytics)

**Problems reported**
- **Resolution.** ST concluded that binning 20,000×20,000 defect maps down to 224×224 loses relevant information. This is about WDM. **[FULL]** — [Frittoli et al.](https://arxiv.org/pdf/2208.14071)
- **Imbalance.** At ST, ResNet50 had the best prevalence-weighted AUC through about 96% Normal accuracy, but was worse than their model on nine of twelve defect classes. **[FULL]** — [Frittoli et al.](https://arxiv.org/pdf/2208.14071)
- **Root-cause data.** Wafers per unique process condition can be as low as one, wafers in a lot are not independent, and tool traces are missing for some tools. **[PAGE]** — [IBM](https://arxiv.org/html/2507.20357v1)
- **Pattern count.** The Infineon-affiliated authors suggest alarm quality suffers as the number of pattern types grows. **[FULL]** — [Schrunner et al.](https://arxiv.org/pdf/2103.13058)

### Inferences
- The gap between ST's real classes (several below 0.80) and WM-811K papers claiming up to 99% suggests benchmark scores overstate field accuracy. This is only suggestive: data type, classes and splits all differ.
- A map alone cannot separate root causes that produce the same shape. A WM-811K study should claim **pattern recognition**, not root-cause identification.

### Gaps
- No usable public deployment report found for Samsung, SK hynix (beyond the 2018 paper), TSMC, GlobalFoundries or Onto. Korean searches returned academic papers and blogs only.
- The full Intel white paper PDF was not accessible (403/redirect), so accuracy definition, number of patterns and false-alarm rate are unknown.
- No source reported false-alarm rate or engineer time saved after deployment.

## 3. How do production data differ from WM-811K?

### Takeaway
WM-811K is real fab data, but it is a frozen, single-label, pass/fail snapshot with a defect-enriched labelled part. It lacks timestamps, product identity, bin codes, tool history and root causes.

### Cited Findings

**What WM-811K contains**
- 811,457 maps, 172,950 labelled. The Kaggle file has six columns including map, dieSize, lotName, failure type and the train/test label; map values are only 0 (no die), 1 (pass), 2 (fail). **[FULL]** — [Hidden Clues in WM-811K, 2026 preprint](https://arxiv.org/pdf/2611.31292)
- Lot count is reported inconsistently across papers: 46,293, about 46,393, and 47,543. **[SNIP]** — [Wafer2Spike](https://arxiv.org/pdf/2411.19422), [TDA clustering](https://arxiv.org/pdf/2505.03848); I did not trace which paper gives which number. Count it from the file.

**Prevalence**
- 25,519 labelled maps have a defect class. **[FULL]** — [Hidden Clues](https://arxiv.org/pdf/2611.31292). That is 14.8% of labelled maps, and 3.1% of all maps. **[CALC]**
- The original "Train" part has 54,355 maps, of which 36,730 are None, so 32.4% defective. **[FULL + CALC]** — [Alawieh et al., Table II](https://par.nsf.gov/servlets/purl/10192082). By subtraction the original "Test" part has 118,595 maps, about 6.7% defective. **[CALC]** So defect prevalence differs almost fivefold inside the dataset.
- The same authors call a None-dominated test set "natural in a usage scenario". **[FULL]** — [Alawieh et al.](https://par.nsf.gov/servlets/purl/10192082)

**The original split already shows a large shift**
- A model scoring 94% on a held-out part of "Train" "performs poorly on the 'Test' set". With a 50% coverage target, actual coverage was 45–57% on Train splits but about **5%** on Test. The authors conclude there are major distribution differences, then drop the original Test set for the rest of the paper. **[FULL]** — [Alawieh et al.](https://par.nsf.gov/servlets/purl/10192082)
- On the original Test set, excluding None, the original SVM method reaches 44.35% accuracy. **[FULL, as reported by]** [Alawieh et al.](https://par.nsf.gov/servlets/purl/10192082)

**Shortcuts and leakage**
- Lots are disjoint between original Train and Test, but 92 exact maps occur in both. With lots and exact duplicates kept apart (25,513 defect maps, 8 classes, no None), Macro F1 was 0.383 from **wafer layout alone**, 0.580 adding fail count, 0.744 adding radial position, 0.856 with the true map. Scratch depended most on exact 2-D arrangement (0.348 radial-shuffled vs 0.699 original). One CNN, preprint. **[FULL]** — [Hidden Clues](https://arxiv.org/pdf/2611.31292)

**Taxonomy and ambiguity**
- Six consecutive wafers from one lot showing one visible trend would be labelled Loc, Donut, Loc, Donut, Loc and Center-or-Loc under WM-811K definitions. The authors use this to argue that fixed classes can hide a systematic trend. **[FULL]** — [WM-Graph](https://par.nsf.gov/servlets/purl/10568511)
- Edge-Loc and Edge-Ring are ambiguous; UCSB proposed per-user "patch" models so a user can re-label without retraining the main model. **[FULL]** — [MINIONs, ITC 2021](https://par.nsf.gov/servlets/purl/10357288)
- Real taxonomies are local: ST uses 12 classes including BasketBall, Fingerprints, Grid, HalfMoon and ZigZag. **[FULL]** — [Frittoli et al.](https://arxiv.org/pdf/2208.14071). In the NXP-related study a **grid** pattern may point to a test-probe problem. **[FULL]** — [Nero et al.](https://arxiv.org/pdf/1807.03920). WM-811K has no grid class.
- Only three exact-duplicate pairs in WM-811K had conflicting labels. **[FULL]** — [Hidden Clues](https://arxiv.org/pdf/2611.31292). This does not measure expert disagreement on similar but non-identical maps.

**Bin-level information**
- In the UCSB private line, maps from bin B1 and bin B2 were analysed separately and gave different patterns; all six B2 patterns were grid variants. **[FULL]** — [WM-Graph](https://par.nsf.gov/servlets/purl/10568511). A pass/fail map merges such bins.

**New products and different die counts**
- Two results point in different directions:
  - Transfer looked fine for coarse patterns: recognizers trained on one product, applied to another with about one fifth of the dies, absorbed 84% of maps vs 88% at home, leaving about 5% in both. But the novel patterns on the second product were **different**. No labelled accuracy was measured. **[FULL]** — [Nero et al.](https://arxiv.org/pdf/1807.03920)
  - Transfer failed badly in Infineon SEM defect images, **not WBM**: MobileNet trained on one product technology scored 0.976 at home, 0.707 and 0.662 on two others. **[FULL]** — [Infineon domain adaptation, 2025](https://arxiv.org/pdf/2506.15260)

**Mixed patterns**
- Mixed patterns are treated as a real problem in work on real company data. **[ABS]** — [Kim et al. 2018](https://ideas.repec.org/a/taf/uiiexx/v50y2018i2p99-111.html). Intel reports multiple issues per wafer. **[PAGE] [VENDOR]** — [Intel IT](https://intel.com/content/www/us/en/it-management/intel-it-best-practices/transforming-manufacturing-yield-analysis.html). WM-811K gives one label per map.

### Inferences
- The labelled part is probably not a random sample of production, given that Train and Test prevalence differ so much. Precision measured on it does not transfer to a fab.
- A random split inside the labelled set answers "can the model interpolate within this snapshot?", not "will it work next month or on the next product?".
- A 5%-label experiment simulates label scarcity, but if labels are drawn at random it does not simulate a new product or a new period.

### Gaps
- No measured share of mixed-type wafers in a real fab, and no inter-rater agreement figure for WBM labels.
- No measured label delay for WBMs. AEC-Q002 implies root cause is recorded after disposition, but gives no duration.
- True defect-pattern prevalence in production was not published by any source found.

## 4. Drift, retraining, unknown patterns, human review, thresholds and standards

### Takeaway
The published pattern is consistent: filter normal maps, classify known patterns, send unknown or low-confidence maps to an engineer, add the confirmed pattern and retrain. No standard found specifies how to validate a WBM classifier; AEC and SEMI documents cover neighbouring issues only.

### Cited Findings

**Unknown patterns**
- Intel runs separate handling for baseline and unknown patterns. After engineers find the root cause, the new pattern joins the repository and the model is retrained. **[PAGE] [VENDOR]** — [Intel IT](https://intel.com/content/www/us/en/it-management/intel-it-best-practices/transforming-manufacturing-yield-analysis.html)
- ST evaluated unknown detection by **leave-one-defect-class-out**, always keeping Normal as known, and scored it with AUC so no threshold had to be chosen. They note that similar classes (such as ClusterSmall and Incomplete) are harder to detect as novel. **[FULL]** — [Frittoli et al.](https://arxiv.org/pdf/2208.14071)
- PDF Solutions' patent uses two distances: close enough to inherit a root cause, and too far to be similar. Beyond the second, the wafer is "unknown" and a user is asked. **[PAGE] [VENDOR patent]** — [US 11,763,446 B2](https://patents.google.com/patent/US11763446B2/en)
- An online method tested on WM-811K groups unknown maps into recurring modes, treating one odd wafer as a candidate and not as an established mode. Full pipeline: ARI 56.8%, 13.3 points above the best online baseline. The stream is simulated. **[FULL]** — [WaferHDC, 2026 preprint, UCSD/IBM](https://arxiv.org/pdf/2610.28949)

**Thresholds, abstention and human review**
- Selective learning on WM-811K: 94% accuracy at full coverage, 96.6% at about 89% coverage, 99% at 27–58% coverage. **[FULL]** — [Alawieh et al.](https://par.nsf.gov/servlets/purl/10192082)
- Caution: at 50% target coverage only 4 of 87 Scratch test maps were accepted, and at 75% target 27 of 87. At 50%, None and Edge-Ring made up 5,317 of the 5,650 accepted maps, so the 99% says little about hard classes. **[FULL, my reading of Table II, whose columns were scrambled in text extraction; accepted counts sum to the printed total, but check against the PDF before quoting]** — [Alawieh et al.](https://par.nsf.gov/servlets/purl/10192082)
- Their unknown-class test held out only Near-Full, and all those samples were rejected. **[FULL]** — [Alawieh et al.](https://par.nsf.gov/servlets/purl/10192082)
- Unusually **low coverage is itself a drift alarm**: the drop from about 50% to 5% exposed the Train/Test shift without labels. **[FULL]** — [Alawieh et al.](https://par.nsf.gov/servlets/purl/10192082)
- ams AG study: proposes monitoring the Brier score of recent wafers; above a threshold, notify engineers, correct the map and update the model. Tested in manufacturing order inferred from **lot and wafer ID**, and in a reordered set where edge-defect wafers appear only at the end; online learning matched or beat the static model. **[FULL]** — [Automated Die Inking](https://personal.utdallas.edu/~yiorgos.makris/papers/tdmr20.pdf)

**Update frequency (guideline for statistical limits, not for ML)**
- AEC-Q002: build limits from at least six lots; in the first six months update for example every two diffusion lots or 30 days; use data since the last update or at least the last eight lots and not older data; afterwards update at least twice a year. **[FULL]** — [AEC-Q002 Rev B](http://www.aecouncil.com/Documents/AEC_Q002_Rev_B.pdf)
- AEC-Q001 Rev D: new part-average-test limits are required after wafer-level design changes, die shrinks or process changes. It prefers dynamic limits, set per lot or wafer, because they need not absorb lot-to-lot variation. **[FULL]** — [AEC-Q001 Rev D](http://www.aecouncil.com/Documents/AEC_Q001_Rev_D.pdf)
- AEC-Q001 says both guidelines "are not intended to be a requirement". They concern electrical outliers and yield/bin limits, not pattern classes. **[FULL]** — [AEC-Q001 Rev D](http://www.aecouncil.com/Documents/AEC_Q001_Rev_D.pdf)

**Map data standards**
- SEMI G85 defines a map file format, covers representation and not meaning, and is now inactive (last revision G85-0703). **[SNIP]** — [SEMI store, G85](https://store-us.semi.org/products/g08500-semi-g85-specification-for-map-data-format)
- SEMI E142 defines data items to report, store and transmit substrate maps; current revision E142-0224E per search summary. **[SNIP]** — [SEMI store, E142](https://store-us.semi.org/products/e14200-semi-e142-specification-for-substrate-mapping). Its structure includes layout, device IDs, bin codes and transfer data, with configurable origin and axis directions, and it is presented as suited to traceability. **[PAGE] [VENDOR]** — [PDF Solutions on E142](https://www.pdf.com/standards/semi-e142-specification-for-substrate-mapping/). A major revision was under way in April 2026. **[SNIP]** — [SEMI Standards Watch](https://www.semi.org/en/standards-watch-2026-apr/major-revision-underway-for-semi-e142)

### Inferences
- E142's configurable origin and axes mean orientation errors are a real integration risk. A rotation/flip-invariant model hides such errors; it also discards any information in the angular position of a defect.
- The AEC update rhythm is a reasonable analogy for a model review schedule, but calling it a WBM ML requirement would be wrong.

### Gaps
- Actual retraining frequency, confidence thresholds and review quotas used in fabs are not public.
- I did not read the SEMI standards themselves (paid). Whether G81 defines G85's data items came from a search summary only.
- No SEMI or AEC document found that sets acceptance criteria for ML pattern classifiers. This is absence in my search, not proof of absence.

## 5. What validation protocol does this imply for a team with only WM-811K?

### Takeaway
WM-811K can support tests of shift, prevalence, rejection and robustness, but it cannot show fab readiness. The most defensible addition is the original Train→Test split with None included, because a published shift there is already documented and it needs no new data.

### Cited Findings
Practices with a direct published precedent:
- **Group split:** keep lots and exact duplicate maps in one part. **[FULL]** — [Hidden Clues](https://arxiv.org/pdf/2611.31292)
- **Original Train→Test as a shift test.** **[FULL]** — [Alawieh et al.](https://par.nsf.gov/servlets/purl/10192082)
- **Leave-one-class-out unknown detection, threshold-free AUC.** **[FULL]** — [Frittoli et al.](https://arxiv.org/pdf/2208.14071)
- **Risk–coverage reporting, and coverage drop as drift signal.** **[FULL]** — [Alawieh et al.](https://par.nsf.gov/servlets/purl/10192082)
- **Ordering wafers by lot/wafer ID when no timestamp exists** (done with the manufacturer on its own data). **[FULL]** — [Automated Die Inking](https://personal.utdallas.edu/~yiorgos.makris/papers/tdmr20.pdf)
- **Layout-only and count-only controls** to expose shortcuts. **[FULL]** — [Hidden Clues](https://arxiv.org/pdf/2611.31292)
- **Applying a model to a product with a different die count.** **[FULL]** — [Nero et al.](https://arxiv.org/pdf/1807.03920)

### Inferences

**Recommended protocol, in priority order**

| # | Test | Basis | What it can show | Limit |
|---|---|---|---|---|
| 1 | Lot- and duplicate-disjoint split | Sourced | Score without direct leakage | Near-duplicates may remain |
| 2 | Train on original Train, evaluate on original Test, None included | Sourced | Behaviour under a real, documented shift | Cause of shift unknown; not proven to be time |
| 3 | Prevalence-adjusted precision at 15%, 6.7%, 3%, 1% | Inference; low pattern prevalence is sourced | Engineer review load | Assumes recall and false-positive rate stay constant |
| 4 | Leave-one-class-out rejection for **every** defect class, not just Near-full | Sourced design (ST) | Unknown-pattern detection | Held-out classes are not truly new fab patterns |
| 5 | Risk–coverage curve **per class** | Sourced idea; per-class reporting is my addition | Whether Scratch is simply being rejected | Threshold must be set on validation data only |
| 6 | Layout-held-out split (map shape + die count as product proxy) | Inference | Transfer to unseen grids | No product ID; one product may share a layout with another |
| 7 | Lot-number-ordered split | Precedent exists on another dataset; **unverified for WM-811K** | Possible time effect | WM-811K lot numbers may be anonymised or not chronological. Call it "lot-order split", not "time split" |
| 8 | Stress tests: re-gridding to other die counts, added random background fails, small rotations/shifts, missing dies | Inference; ST injected noise as augmentation | Smooth or sudden failure | Synthetic; labels can become wrong at high noise |
| 9 | Lot-level metric: share of affected lots with at least one or two correctly flagged wafers | Inference from lot-based use | Closer to the real decision | Unlabelled wafers in lots bias it |

**Worked example for test 3 [CALC, illustrative].** Assume 90% recall and a 6.7% false-positive rate. The second figure is borrowed from ST's 0.933 Normal accuracy; the recall is my assumption.

| Defect prevalence | Precision | Maps flagged per 1,000 | of which false |
|---|---|---|---|
| 14.8% (all labelled WM-811K) | 70% | 190 | 57 |
| 6.7% (original Test) | 49% | 123 | 63 |
| 1% (hypothetical) | 12% | 75 | 66 |

At 1% prevalence and 90% recall, the false-positive rate must fall to about 0.9% for precision to reach 50%. Formula: precision = r·p / (r·p + f·(1−p)), where r is recall, p prevalence and f false-positive rate.

**Suggested acceptance statement (inference).** Fix before running: maximum tolerated Macro F1 drop from test 1 to tests 2 and 6; recall per class at a fixed false-positive rate on None (for example 1%); minimum rejection AUC per held-out class. Report mean ± standard deviation over seeds, and bootstrap by **lot**, because wafers in a lot are not independent.

**What real readiness would additionally need (inference).**
1. Retrospective test on the target fab's own later lots and on a new product.
2. Silent "shadow" run beside engineers, counting alarms per day and misses found later.
3. Blind double-labelling of a sample to measure expert agreement, which caps achievable accuracy.
4. Linking flagged groups to tool/chamber history to see whether they lead to confirmed causes.
5. Defined owner, review queue, retraining trigger, rollback and version log.

**Limits the study should state**
- Single public snapshot; no timestamps, product IDs, bin codes, parametrics, tool history or confirmed root causes.
- Nine fixed single labels; no real mixed or novel patterns to verify against.
- Labelled prevalence is not production prevalence, so reported precision is not field precision.
- Results support "pattern recognition on WM-811K under these shifts", not "ready for fab use" or "finds root causes".

### Gaps
- Whether WM-811K lot numbers follow time is unverified. No source found confirms it.
- No published study found that measures labelled accuracy loss of a WBM classifier on a truly new product in a real fab.
- The noise and re-gridding ranges in test 8 have no published reference values; derive them from the observed spread of None maps and layouts.

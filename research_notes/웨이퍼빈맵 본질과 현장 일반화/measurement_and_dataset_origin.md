# How wafer bin maps are measured, and where WM-811K came from

Researched 2026-12-30. Evidence tags on each finding:
**[FULL]** = page or PDF text read directly. **[PART]** = page read through a summarising fetch tool, so quotes were not checked against the original layout. **[ABS]** = abstract or bibliographic metadata only. **[SNIP]** = search-result summary only.
**[REPO]** = an unreviewed personal GitHub project (usable as an independent count, not as authority).

The full text of the original WM-811K paper (Wu, Jang, Chen 2015) was **not** obtained: it is closed access, and the MIR Lab site returned HTTP 500 or timed out on 2026-12-30. Everything about its content below is from its abstract, its metadata, or papers that cite it.

## 1. How does wafer probe (CP / EDS) turn electrical measurements into bin codes, and what is lost when bins are collapsed to pass/fail?

### Takeaway
A map value is the end state of a test program for one die: which test it failed (soft bin), mapped to a disposition (hard bin). It is not an image of a defect. WM-811K keeps only no-die / pass / fail, so the failing test, any later failures, the measured values and the retest history are absent.

### Cited Findings
- After fabrication, electrical die sorting (EDS) tests are run on each die and one decimal bin code is assigned. In the fab data of this paper, codes 1 to 9999 are failures; passing dies, untested dies and non-wafer area have their own separate codes. **[FULL, partial read]** — [Bin2Vec, Applied Sciences 2019](https://www.mdpi.com/2076-3417/9/3/597)
- The same paper shows a "simplified binarization" in which every failing code gets one colour, and argues that ordinary colouring does not reflect relationships between bin codes. **[FULL, partial read]** — [Bin2Vec](https://www.mdpi.com/2076-3417/9/3/597)
- Any number of soft bins can map to one hard bin. The hardware-bin section stores the name, PASS or FAIL, whether to reprobe, and the maximum reprobe count (Schlumberger ITS9000 description). **[FULL]** — [IEEE P1450 working-group binning notes, 2008](https://grouper.ieee.org/groups/1450/dot4/docs_for_wg_meetings/P1450_binning_041708.pdf)
- In stop-on-fail mode the tester powers down the site, skips the remaining tests and goes to binning. "Continue on fail" on one platform registers only the first failed bin. Behaviour differs by tester; the ITS9000 has no stop-on-fail mode as such. **[FULL]** — [IEEE P1450 notes](https://grouper.ieee.org/groups/1450/dot4/docs_for_wg_meetings/P1450_binning_041708.pdf)
- Bin codes can expose a tester fault that pass/fail hides: in one worked example every bin-63 failure belongs to probe site 1, which is then judged defective. **[PART]** — [US7453261B1](https://patents.google.com/patent/US7453261B1/en)
- Good/bad decisions on whole wafers also depend on the engineer: a wafer "normal" to one engineer may be "bad" to another, because each looks at a few familiar bin codes. **[FULL, partial read]** — [Bin2Vec](https://www.mdpi.com/2076-3417/9/3/597)
- WM-811K stores 0 = no die, 1 = healthy die, 2 = failed die, and `dieSize` equals the count of 1s and 2s for every map. **[FULL]** — [Hidden Clues in WM-811K, arXiv 2611.31292](https://arxiv.org/abs/2611.31292)

### Inferences
- Two wafers with the same 0/1/2 map can have different electrical causes, and one physical cause can give different maps under different test programs or limits. Test order matters too, since a stop-on-fail die reports only the first failure.
- WM-811K has no "untested" value. Whether untested or skipped dies were coded as 0, 1 or 2 is unknown.
- A `none` label means "no recognised spatial pattern", not "no failures" (see the fail-rate figures in section 4).

### Gaps
- No source was found that measures how much classification information is lost by collapsing bins to pass/fail.
- No source states which bins WM-811K counted as "fail".

## 2. Which test-side factors create or change patterns?

### Takeaway
Probe site, contact resistance, cleaning, temperature, retest policy and outlier rules can all change die results with no change in the wafer. Site faults and retest have the best numbers. The rest is mostly mechanism, without published effect sizes on map patterns.

### Cited Findings

**Multi-site probe card**
- Vendor example, 8 sites: first-pass yield was 37.25% on site 2 and 72.41% on site 5, versus about 90 to 96% on the other six. Overall yield was 82.63%. **[FULL]** — [Teslence, SWTest 2019](https://www.swtest.org/library/2019proc/pdf/S02_02_Chang_SWTest_2019.pdf)
- A bad site in a two-site card shows as "a distinct pattern of odd/even columns". Disproportionate fail counts between sites for one soft bin signal a bad probe. **[PART]** — [US7453261B1](https://patents.google.com/patent/US7453261B1/en)
- Another patent uses chi-square tests on wafer partitions to separate a special pattern from a probe-card defect. It uses fan-shaped partitions for clusters and strips for lines, and groups dies by site for the card check. **[PART]** — [US9435847B2](https://patents.google.com/patent/US9435847B2/en)
- Named causes of site-to-site variation: pad or probe contamination, temperature variation across the chuck, card planarity, and tip damage from excess current. Ignoring it "can result in failing good die, as well as passing bad die". **[PART]** — [Semiconductor Engineering, site-to-site variation](https://semiengineering.com/coping-with-parallel-test-site-to-site-variation)

**Contact resistance, needle wear, cleaning**
- Each touchdown adds dirt and dirt raises contact resistance. Tips are cleaned after a set number of touchdowns, from 20 to 100. **[PART]** — [Semiconductor Engineering, wafer retest](https://semiengineering.com/managing-wafer-retest)
- Probe-tip debris causes false test indications and artificially low yield. **[SNIP]** — [US6777966](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/6777966)

**Retest and recovery**
- In the same vendor example, inline retest raised overall yield from 82.63% to 87.60% and site 2 from 37.25% to 62.75%. The flow is first pass, inline retest, yield check, disposition, offline retest. **[FULL]** — [Teslence, SWTest 2019](https://www.swtest.org/library/2019proc/pdf/S02_02_Chang_SWTest_2019.pdf)
- Even the vendor's "normal yield" example moved from 89.91% to about 93.7% after retest. **[FULL; the slide table extracted imperfectly]** — [Teslence, SWTest 2019](https://www.swtest.org/library/2019proc/pdf/S02_02_Chang_SWTest_2019.pdf)
- Retest is "valid and beneficial" for a test-setup problem, "but not if the device is actually bad". A die may be touched three to six times, and some industries limit touchdowns. **[PART]** — [Semiconductor Engineering, wafer retest](https://semiengineering.com/managing-wafer-retest)
- If a site is judged defective, the entire lot may be retested, or only the dies affected by that site. **[PART]** — [US7453261B1](https://patents.google.com/patent/US7453261B1/en)

**Multiple insertions, merging, orientation, untested dies**
- DRAM wafers may be tested, repaired and tested again. Two sort maps can be merged as a union (pass in either) or an intersection (pass in all), so the final map depends on the merge rule. **[PART]** — [US7383259](https://patents.google.com/patent/US7383259)
- That patent uses a separate default code, `$NA`, for dies not tested or hit by a tester malfunction, and a notch list to orient the map. **[PART]** — [US7383259](https://patents.google.com/patent/US7383259)
- CP1 at ambient and CP2 at hot is described as typical. **[SNIP]** — [yieldHUB](https://www.yieldhub.com/our-platform/)

**Temperature**
- Hot sort is given as +125 to 200 °C and cold as -40 to -55 °C. Chuck movement heats or cools the probe card asymmetrically and moves needles in Z. A spiral touchdown path is advised over arbitrary jumps or row-by-row marching. **[FULL]** — [Teradyne, SWTW 2018](http://www.swtest.org/swtw_library/2018proc/PDF/P01_02_Buckholtz_SWTW2018.pdf)

**Rule-based changes to the map**
- Good die in bad neighbourhood: a die that passed every test but has failing neighbours can be "failed at wafer sort" or sent for extra testing. **[PART]** — [Semiconductor Engineering, geo-spatial outliers](https://semiengineering.com/geo-spatial-outlier-detection)
- Inline part average testing can ink off dies from inspection data rather than an electrical failure. **[SNIP]** — [KLA-Tencor, AEC 2018](https://www.kla.com/documents/KLA-Tencor_I-PAT_AEC_2018.pdf)
- Not every regular pattern is a tester artefact: stepper fields can "impose a checkerboard effect", and edge dies normally yield lower. **[PART]** — [Semiconductor Engineering, geo-spatial outliers](https://semiengineering.com/geo-spatial-outlier-detection)

### Inferences
- Likely map signatures (reasoned, not measured): site fault = periodic columns or blocks; gradual contamination = failures following the probing path; neighbourhood rules = thicker, smoother clusters; lenient retest = fewer isolated failures.
- A failure band along the probing path could resemble a process pattern such as Scratch or Edge-Loc. No source was found that demonstrates this.
- Whether a map is first-pass, final or merged is a domain variable comparable to product or fab. A classifier moved between fabs should record it.

### Gaps
- No quantitative source was found on how test-limit or program revisions, needle wear, or partial-edge-die handling change WBM patterns.
- Notch orientation was found only as a bookkeeping item. Whether WM-811K maps share one orientation is not documented in anything read.

## 3. WM-811K provenance: fab, period, products, test stage, lots, labellers, split

### Takeaway
A TSMC origin is strongly indicated: one author was at TSMC and TSMC is the registered funder. The accessible sources say only "real-world" maps. Fab, period, products, test stage, retest status and the split rule were not found. Labels came from domain experts, and coverage changes sharply along the lot order.

### Cited Findings

**Origin**
- Authors' affiliations: National Tsing Hua University (Computer Science), National Taiwan University (CSIE), and the Manufacturing Technology Center of TSMC, Hsinchu. **[ABS]** — [OpenAlex record](https://api.openalex.org/works/doi:10.1109/TSM.2014.2364237)
- The registered funder is Taiwan Semiconductor Manufacturing Company. **[ABS]** — [Crossref record](https://api.crossref.org/works/10.1109/TSM.2014.2364237)
- The abstract says a public set "comprising 811 457 real-world wafer maps" was built to validate the system. It names no fab, product, period or test stage. **[ABS]** — [OpenAlex record](https://api.openalex.org/works/doi:10.1109/TSM.2014.2364237)
- One educational site says outright that the data were "provided by TSMC". The same page claims only 172,950 maps are real and the rest simulated, which contradicts the abstract, so it is unreliable. **[PART]** — [GlobalSino](https://www.globalsino.com/ICs/page4236.html)
- A "real 300 mm production line" also appears in secondary literature; no primary support was found. **[SNIP]** — [search result, academia.edu review](https://www.academia.edu/145225667/Machine_Learning_and_Deep_Learning_in_Wafer_Defect_Detection_Current_State_and_Future_Directions)
- The widely used Kaggle copy (uploaded 2018-02-26) gives only the paper citation as its description. It is marked CC0 by the uploader, who is not shown to be an author. **[FULL]** — [Kaggle metadata](https://www.kaggle.com/api/v1/datasets/view/qingyi/wm811k-wafer-map)

**Size**
- Direct counts of the file give 46,293 lots, 632 distinct map sizes, 3 to 48,099 dies per map (median 953), and 24,531 lots without exactly 25 wafers. **[FULL, REPO]** — [Sammers45 data quality](https://github.com/Sammers45/wafer-defect-ml/blob/HEAD/reports/data_quality.md), [EDA](https://github.com/Sammers45/wafer-defect-ml/blob/HEAD/reports/eda.md)
- Papers disagree on lots: [46,293](https://arxiv.org/abs/2411.19422), [46,294](https://arxiv.org/abs/2411.18533), [47,543](https://arxiv.org/abs/2411.11029) **[FULL]**. Direct counts support 46,293, which [a second project](https://github.com/drewOrc/wafer-defect-classifier) also reports **[FULL, REPO]**.

**Labelling**
- "Domain experts were recruited to annotate the pattern type for approximately 20% of the wafer maps". This looks like text from the dataset page, but was read in a third-party README. **[PART]** — [MakinaRocks dataset list](https://github.com/makinarocks/awesome-industrial-machine-datasets/blob/master/data-explanation/WM-811K(LSWMD)/README.md)
- In Wu et al.'s method, domain experts also relabelled misclassified support vectors to improve accuracy. **[FULL of the citing paper; not checked in the original]** — [Alawieh, Boning, Pan 2020](https://par.nsf.gov/servlets/purl/10192082)
- Coverage is very uneven along the lot order: only the last two tenths are labelled densely. **[FULL, REPO]** — [Sammers45 EDA](https://github.com/Sammers45/wafer-defect-ml/blob/HEAD/reports/eda.md):

| Tenth of lots | Labelled | `none` share of labels |
|---|---|---|
| 1 | 11.6% | 70.7% |
| 2 | 2.2% | 0.1% |
| 3 | 4.2% | 0.0% |
| 4 | 8.9% | 62.5% |
| 5 | 3.6% | 0.1% |
| 6 | 1.1% | 10.8% |
| 7 | 0.5% | 0.0% |
| 8 | 2.9% | 0.0% |
| 9 | 43.7% | 92.6% |
| 10 | 93.3% | 94.2% |

- That project concludes that in five of the ten stretches almost every labelled wafer is a defect, with clean wafers left unlabelled rather than marked `none`. **[FULL, REPO]** — [Sammers45 data quality](https://github.com/Sammers45/wafer-defect-ml/blob/HEAD/reports/data_quality.md)
- One analysis reports a median labelled share per lot of 23% in Training and 100% in Test. **[SNIP; exact source page not identified]** Another project independently says most Training lots were labelled only in part. **[FULL, REPO]** — [drewOrc](https://github.com/drewOrc/wafer-defect-classifier)

**Official split**
- Counts are 54,355 Training and 118,595 Test; `none` is 68% of Training and 93% of Test. **[FULL, REPO]** — [drewOrc](https://github.com/drewOrc/wafer-defect-classifier). This agrees with the audit's 32.4% and 6.7% defect rates.
- No lot appears on both sides, but 92 exact maps do. **[FULL]** — [arXiv 2611.31292](https://arxiv.org/abs/2611.31292)

### Inferences
- The defect-rate gap between Training and Test is explained at least partly by **selective labelling**: Training behaves like "mark the interesting wafers", Test like "label whole lots". The true defect rate of production cannot be read from Training, and an unlabelled Training-side wafer is not a random draw.
- The likely reason for the split is a curated training set and a near-natural test set. This fits the numbers, but no author statement was found.
- Lot number may follow time, but that is unproven. One project states the dataset has "no reliable time order" ([drewOrc](https://github.com/drewOrc/wafer-defect-classifier)). "Drift over time" claims should be worded as drift over lot order.

### Gaps
Not found in any source read (the closed full text may contain some of it):
- Fab, dates, products, technology node, wafer diameter from a primary source.
- Test stage (CP1, CP2, final sort), first-pass versus after-retest, test temperature, bins counted as fail.
- Number of annotators, their instructions, agreement rate, and whether they saw process or bin information.
- How lots were chosen for labelling and how the official split was made.
- What `lotName` encodes, and whether lots were renamed for release.

**Best next step:** obtain the paper through a university library (DOI 10.1109/TSM.2014.2364237) and check its dataset section for these items.

## 4. What data-quality problems of WM-811K have been published?

### Takeaway
Train/test mismatch is documented in a published paper, and duplicates have a preprint plus independent counts. Label noise is widely asserted but rarely measured. One public audit describes lots that repeat another lot's maps, which partly matches the near-identical pairs in our audit, but nobody documents why.

### Cited Findings

**Train/test distribution difference**
- A model trained on 70% of official Training reached 97%, 94% and 94% on the train, validation and test parts of Training, but did "poorly" on official Test. The authors infer "major differences in the distributions" and drop the official Test set. **[FULL]** — [Alawieh et al. 2020](https://par.nsf.gov/servlets/purl/10192082)
- Under selective prediction with a 50% coverage target, coverage was 45 to 57% on Training-derived parts but about 5% on official Test. **[FULL]** — [Alawieh et al. 2020](https://par.nsf.gov/servlets/purl/10192082)
- They also report that Wu et al.'s method gets only 44.35% accuracy on official Test once `none` is excluded, because overall accuracy is dominated by `none`. **[FULL of the citing paper]** — [Alawieh et al. 2020](https://par.nsf.gov/servlets/purl/10192082)
- 70% of Training's defect wafers come from die-count groups with no `none` example. Adding unlabelled Training-lot wafers as `none` cut false alarms on Test `none` from 31% to 20% across three seeds; the author says this is not proof of cause. **[FULL, REPO]** — [drewOrc](https://github.com/drewOrc/wafer-defect-classifier)
- A model scored macro-F1 0.974 on the first 80% of lots and 0.855 on the last 20%. The author attributes this to a mix of drift and changed labelling. **[FULL, REPO]** — [Sammers45](https://github.com/Sammers45/wafer-defect-ml)

**Duplicates and conflicting labels**
- Among the 25,519 defect-labelled maps, 3 duplicate pairs carry conflicting labels. **[FULL]** — [arXiv 2611.31292](https://arxiv.org/abs/2611.31292)
- Across all labelled wafers including `none`, 28 wafers have an exact copy with another label. There are 3,252 exact duplicates among labelled wafers and 114,858 in the whole file. **[FULL, REPO]** — [Sammers45 data quality](https://github.com/Sammers45/wafer-defect-ml/blob/HEAD/reports/data_quality.md)
- "Some lots repeat another lot's maps at the same wafer positions under a different lot name." 2,131 lots share a non-trivial map (at least 20 failing and 20 passing dies) with another lot. **[FULL, REPO]** — [Sammers45 data quality](https://github.com/Sammers45/wafer-defect-ml/blob/HEAD/reports/data_quality.md)

**Label noise and ambiguity**
- One project reviewed the 922 strongest of 1,530 model-flagged maps, relabelled 107 and excluded 631. It places 113 of 981 test errors on bad or unclear labels. Flagged maps are not a random sample, so this is not a dataset-wide noise rate. **[PART, REPO]** — [bluefinnian PR #7](https://github.com/bluefinnian/wafer-triage/pull/7)
- WaferSAGE says wafer map datasets show "significant label noise" and finds sub-clusters inside classes, but allows that these may be real subtypes. No noise rate was seen. **[FULL, partial read]** — [arXiv 2604.27629](https://arxiv.org/abs/2604.27629)
- A 2026 paper argues that forcing one label is less useful near class boundaries and allows two-class answers. **[PART, abstract]** — [arXiv 2609.21866](https://arxiv.org/abs/2609.21866)
- Some maps may show more than one pattern, while each has one label. **[FULL]** — [Alawieh et al. 2020](https://par.nsf.gov/servlets/purl/10192082)

**Imbalance and overlap with `none`**
- `none` is 85.24% of labels; Near-full has 149 wafers, Donut 555, Random 866, Scratch 1,193. **[FULL, REPO]** — [Sammers45 EDA](https://github.com/Sammers45/wafer-defect-ml/blob/HEAD/reports/eda.md)
- Median fail rate is 9.8% for `none` and 9.2% for Scratch, so fail count alone cannot separate them. **[FULL, REPO]** — [Sammers45 EDA](https://github.com/Sammers45/wafer-defect-ml/blob/HEAD/reports/eda.md)

**Shortcut from wafer layout**
- With failures erased and only the die layout kept, a CNN still reached macro-F1 0.3829 on the eight defect classes, versus 0.8563 on original maps. Splits separated lots and exact copies, but not layouts. **[FULL]** — [arXiv 2611.31292](https://arxiv.org/abs/2611.31292)

### Inferences
Comparison with the existing audit:

| Audit finding | Literature | Status |
|---|---|---|
| 172,950 labelled; 54,355 / 118,595 split; 32.4% / 6.7% defects | Same counts, 68% / 93% `none` | Confirmed |
| 14 groups of identical maps with different labels | 28 wafers with a conflicting copy | Consistent if each group is a pair. The preprint's 3 pairs cover defect classes only |
| Near-identical pairs in adjacent lot numbers | Lots repeating another lot's maps at the same wafer positions | Partly confirmed. Adjacency and "a few more failures" were not found in any source |
| Looks like the same wafer measured again | Retest and multiple insertions are normal practice | Plausible, undocumented |

- On the re-measurement reading: recovery retest of failed dies should **reduce** failures. A copy with a few **more** failures fits a second insertion, a full re-probe, tighter limits, or an added outlier rule better than simple recovery. Data copying or processing for release is also possible. The file alone cannot decide between them.
- Lot-disjoint splitting is not enough; near-copies need grouping across lots.

### Gaps
- No peer-reviewed, dataset-wide label-noise rate or expert re-annotation with agreement statistics was found.
- No publication was found that describes the near-identical (not exact) pairs. That may be a new observation, but the search was not exhaustive.

## 5. How do other public or semi-public WBM datasets differ?

### Takeaway
MixedWM38 is the main alternative, but it is a partly GAN-generated, class-balanced set on one 52×52 grid. It is not an independent natural test of field generalisation. No other public, real, labelled WBM set was confirmed.

### Cited Findings

| | WM-811K | MixedWM38 |
|---|---|---|
| Origin | "Real-world" maps; TSMC co-author and funder | "A wafer manufacturing plant", unnamed |
| Real or synthetic | Described as real | Real plus GAN-generated, added for class balance |
| Size | 811,457 (172,950 labelled) | About 38,000 (38,015 in a secondary source) |
| Grid | 632 sizes | 52×52 only |
| Values | 0 / 1 / 2 | 0 / 1 / 2, same meaning |
| Labels | One of 9 | 8-bit multi-label; 38 patterns (1 normal, 8 single, 29 mixed) |

- WM-811K column: sources as in sections 1 and 3. MixedWM38 column: **[FULL]** — [MixedWM38 repository](https://github.com/Junliangwangdhu/WaferMap); the 38,015 count is **[SNIP]** — [arXiv 2303.13827](https://arxiv.org/abs/2303.13827)
- The MixedWM38 maps come from "testing the electrical performance of each die on the wafer through test probes". The description does not give the real/synthetic ratio. **[FULL]** — [MixedWM38 repository](https://github.com/Junliangwangdhu/WaferMap)
- MixedWM38 had label errors too: the C7 and C9 labels were corrected after release. **[FULL]** — [Kaggle metadata](https://www.kaggle.com/api/v1/datasets/view/co1d7era/mixedtype-wafer-defect-datasets)
- One documentation page calls MixedWM38 an extension of WM-811K, which contradicts its maintainers. **[SNIP]** — [wafermap docs](https://telecasterer.github.io/wafermap/examples/mixedwm38.html)
- Company datasets with real bin codes exist in papers, e.g. 27,701 WBMs in Bin2Vec. No public release was seen. **[FULL, partial read]** — [Bin2Vec](https://www.mdpi.com/2076-3417/9/3/597)

### Inferences
- Moving from WM-811K to MixedWM38 changes fab, grid, label definition, class balance and real/synthetic status together, so a score drop cannot be pinned on one cause.
- Within WM-811K, holding out die-count groups or late lots is a cleaner test of generalisation, though late lots also differ in labelling completeness.

### Gaps
- No per-sample real/synthetic flag for MixedWM38 was found, and the full paper was not read.
- No public WBM dataset with raw bin codes, retest history or test-stage metadata was found. The search was brief.

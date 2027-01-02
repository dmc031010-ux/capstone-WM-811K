# Why manufacturers analyse wafer bin maps (WBMs), and why they automate it

Researched 2026-12-30.

**Evidence tags**
- **[FULL]** passage read in the paper's own text. **[PAGE]** web page read, partly through an extraction tool.
- **[ABS]** abstract only. **[SNIP]** search result only, page not opened.
- **[VENDOR]** claim by a company that sells related products or describes its own system.
- **[PRIOR]** carried over from `fab_practice_and_validation.md` or `physical_causes.md` (same date); not re-read today.
- Items under "Inferences" are my reasoning, not sourced facts.

**One-paragraph answer.** Yield says *how many* dies failed. The map says *where*, and a non-random "where" suggests a shared physical cause that engineers can look for. Automation helps because most maps are uninteresting, engineer hours are limited and human judgement varies. Labels are scarce because only experts can give them and maps arrive faster than experts can label. A map narrows the search; it does not prove the cause.

## 1. What does the spatial pattern tell engineers that yield alone does not?

### Takeaway
It separates systematic loss (an assignable cause that can be fixed) from background random loss, and suggests which kind of equipment to check. A documented case links a map pattern to a specific tool part, but I found no public case that also gives the yield or money recovered.

### Cited Findings
1. **Systematic versus random.** If losses came only from stable random defects, there should be no spatial correlation across the wafer; poor edge and dead-centre yield are "clearly systematic problems". Progress is typically faster on the systematic side, because its signatures can be analysed to help find root causes. **[FULL]** — [Leachman, UC Berkeley, 2014](https://fog.misty.com/perry/cod/references/yield_models.pdf)
2. **Best concrete case: pattern to tool part.** In production data from an NXP-related product line, automatic filtering left a novel wafer pattern. Investigation "reveals that the issue was related to the 3 lift bins used by the Gasonics asher tools" ("lift bins" is the paper's wording; probably lift *pins*). The paper reports no yield or cost gain for this case. **[FULL]** — [Nero, Shan, Wang, Sumikawa, 2018](https://arxiv.org/pdf/1807.03920)
3. **Same paper, two fixes that did raise yield, but not found from a wafer pattern.** (a) After a tool recipe was rolled back, parameter drifts disappeared "and the yield was improved"; found from e-test correlation plots. (b) One tester had six times more failing parts than the other two combined; after the fix "the yield was improved". Neither gain is quantified. **[FULL]** — [Nero et al., 2018](https://arxiv.org/pdf/1807.03920)

### Inferences
- Two wafers can both yield 80%, one with scattered failures and one with a solid edge ring. The yield number is identical; only the second points to an edge-related process problem. (Illustration, not data.)
- Do not merge findings 2 and 3 into "a wafer pattern led to a recipe fix that raised yield". The paper does not say that.

### Gaps
- No public case found with all three of: WBM pattern, confirmed fix, and measured yield or cost gain.
- A 2014 ITC paper by Freescale and UCSB is described as reporting significant yield improvement on silicon after process-parameter changes **[SNIP]**. I could not open it, have no figure, and it concerns correlation of failure groups, not clearly map patterns.

## 2. Why does speed matter?

### Takeaway
Electrical wafer test comes near the end of a process lasting weeks to months, so a fault can affect many wafers before test reveals it. Real losses can be very large, but the best-documented figure is a chemical contamination case, not a WBM case.

### Cited Findings
4. **Process time.** A fab takes on average 1 to 1.5 days per mask layer (best fabs 0.8). Approximate cycle times: 40 days at 28 nm, 60 days at 14/10 nm, 80 to 85 days at 7 nm. Trade press, February 2017; the 7 nm figure was a projection. **[PAGE]** — [Semiconductor Engineering](https://semiengineering.com/battling-fab-cycle-times)
5. **Real loss from late detection.** In 2019 a contaminated photoresist batch affected 12/16 nm wafers at TSMC Fab 14B. It "was detected later on when the wafers deviated from normal yield". TSMC expected Q1 2019 revenue to fall by about US$550 million and gross margin by 2.6 points. **[PAGE, company primary source, February 2019]** — [TSMC](https://pr.tsmc.com/english/news/1984)
   - Not a permanent loss of that size: replacement wafers were expected to add about US$550 million in Q2. The full-year effect was put at 0.2 points of gross margin. Same source.
   - TSMC does not mention wafer maps. Use this for the cost of late detection, **not** as a WBM success story.
   - Media counts of 10,000 to 30,000 affected wafers were not confirmed by TSMC. **[SNIP]**
6. **Modelled cost of late detection.** KLA-Tencor authors estimate US$21 million per excursion if found at end of line (+30 days) and not inline, for a fab with 25,000 wafer starts per month and a net 25% yield loss. It covers only re-manufacturing scrapped wafers. This is a **hypothetical model** by an inspection-tool vendor, about December 2014 (date inferred from the page). **[PAGE] [VENDOR]** — [Price and Sutherland](https://sst.semiconductor-digest.com/?p=62763)

### Inferences
- WBM analysis cannot save wafers already finished. Its value is in shortening the time to find the cause, which limits further exposure of wafers still in the line.
- Finding 6 is mainly an argument for **inline inspection**, which acts earlier. WBMs complement it by catching what inline sampling misses.

### Gaps
- No measured figure found for how many wafers are typically exposed before electrical test finds a fault.
- No figure found for money or time saved by WBM analysis itself.

## 3. Why automate, and why are humans alone not enough?

### Takeaway
The case rests on volume, limited engineer time and inconsistent judgement. The direction is well supported; published measurements specific to WBMs are rare.

### Cited Findings
7. **Most maps do not need an expert.** On one product (8,300 wafers), the first two automatic recognizers absorbed more than 88% of maps, and about 5% remained after five recognizers. **[FULL]** — [Nero et al., 2018](https://arxiv.org/pdf/1807.03920)
8. **Limited hours.** Intel says manual detection was limited by engineer hours, so not every issue was documented, and accuracy depended on experience. **[PRIOR, PAGE] [VENDOR]** — [summary of Intel IT paper](https://connectedsocialmedia.com/19803/itintel-transforming-manufacturing-yield-analysis-with-ai). Intel says its system covers "100 percent of end-of-line wafers". **[PRIOR, PAGE] [VENDOR]** — [Intel IT](https://intel.com/content/www/us/en/it-management/intel-it-best-practices/transforming-manufacturing-yield-analysis.html)
9. **Human inconsistency, measured on a neighbouring task.** A 2007 AMD and Rudolph paper reported 43% agreement among experienced operators and 93% repeatability for operators. The context is review of **optical inspection images, not WBMs**. Reported second-hand; original not read. **[PAGE]** — [Semiconductor Engineering, 2021](https://semiengineering.com/fabs-drive-deeper-into-machine-learning)
10. **Label uncertainty in WBMs.** Manual labelling by engineers "leads to a high level of uncertainty", described as a major cause of reduced classifier performance. **[ABS]** — [Park, Jang, Kim, J. Intelligent Manufacturing, 2021](https://ideas.repec.org/a/spr/joinma/v32y2021i1d10.1007_s10845-020-01571-4.html)
11. **Ambiguity in WM-811K itself.** The original dataset authors reportedly had difficulty labelling samples near class boundaries consistently; some Center maps could be read as Donut or Local. **[FULL for the citing preprint; original Wu et al. not read]** — [Chu and Chung, 2026](https://arxiv.org/pdf/2609.21866)

### Inferences
- Automation gives consistency and coverage, but a model trained on uncertain labels inherits their uncertainty. Some "errors" on WM-811K may be label ambiguity.
- The realistic role is triage: the model filters and groups, and the engineer investigates.

### Gaps
- No published human accuracy, inter-rater agreement or labelling time per map found for WBMs. Do not present 43% as a WBM figure.
- No independently verified figure for engineer hours saved after deployment.

## 4. Why are labels scarce, and why do low-label methods matter?

### Takeaway
Unlabelled maps are plentiful; expert labels are slow, costly and can become outdated as products change. Studies on WM-811K report useful accuracy with 5 to 10% of labels, but this is benchmark evidence, not proof from a fab.

### Cited Findings
12. **Cost, with an industry co-author.** "Manually annotating wafer map data is expensive and time-consuming, which drives up the demand for exploring label-efficient methods." One author is from NXP. No cost is given. **[FULL]** — [Wang et al., ITC 2023](https://par.nsf.gov/servlets/purl/10521458)
    - Other stated reasons: data confidentiality, specialised knowledge, and differences between production lines plus short product cycles, which "often render timely data labeling unfeasible". Asserted in an introduction, not measured. **[FULL]** — [arXiv 2311.12840](https://arxiv.org/pdf/2311.12840)
    - The public dataset shows the same imbalance: 172,950 of 811,457 WM-811K maps are labelled (about 21%, my arithmetic). **[PRIOR, FULL]** — [Hidden Clues in WM-811K](https://arxiv.org/pdf/2611.31292)
13. **Low-label results on WM-811K.**
    - Jo and Kim: macro F1 of 0.841 with 5% labels, 0.856 with 10%, 0.874 with 25% and 0.891 with 50%. At 5% they report 6.2% above WaPIRL; the abstract as read does not make clear whether this is relative or in points. **[ABS]** — [IEEE Access, via Semiconductor Engineering, 2024](https://semiengineering.com/wafer-bin-map-defect-classification-using-semi-supervised-learning)
    - Wang et al.: balanced accuracy with 5% labels of 81.35% for their semi-supervised method versus 66.10% for a supervised CNN. **[FULL, but table columns were scrambled in extraction; check Table I in the PDF before quoting]** — [ITC 2023](https://par.nsf.gov/servlets/purl/10521458)

### Inferences
- In Jo and Kim's results, ten times more labels (5% to 50%) adds 0.05 macro F1. That supports the low-label setting: much of the benefit is available early.
- The two studies use different metrics, and splits may differ. Do not compare them with each other or with this project's scores.
- A random 5% sample simulates few labels. It does not simulate a new product or a new defect type, which is the harder fab problem.

### Gaps
- No published cost or time per WBM label.
- No measurement found of how label scarcity affects a production deployment.

## 5. What can WBM analysis not do?

### Takeaway
It shows where dies failed electrically, not why. Treat it as a clue that directs further checks.

### Cited Findings
14. **It cannot prove root cause.** Published cause tables disagree about the same shape. For example, Center is attributed to RF or liquid-flow faults in one paper, and to chemical stains or mechanical equipment faults in another. **[PRIOR, FULL]** — [arXiv 2607.00961](https://arxiv.org/pdf/2607.00961), [arXiv 2006.13824](https://arxiv.org/pdf/2006.13824)
    - Wafers with similar maps can have different root causes, so a PDF Solutions patent also keeps equipment history, fault-detection and metrology data. **[PRIOR, PAGE] [VENDOR patent]** — [US 11,763,446 B2](https://patents.google.com/patent/US11763446B2/en)
    - The pattern may come from the test, not the wafer: whole failed rows can be a test effect. **[PRIOR, FULL]** — [Leachman](https://fog.misty.com/perry/cod/references/yield_models.pdf)
15. **It cannot see defects that do not fail the test.** In a 1994 study, 44% of dies with an inline defect failed final sort, so the other 56% (my arithmetic) passed and would look normal on a pass/fail map. **[PRIOR, FULL]** — [Wallace et al., ISSM 1994](https://bbp.kla.com/wp-content/themes/pint/assets/bbp/pdf/1994-issm-2130-wallace-development-of-an-optimal-sampling-strategy-for-wafer-inspection.pdf)
    - Passing dies can still be risky, so some manufacturers reject or retest a good die surrounded by failing dies. **[PRIOR, PAGE]** — [Semiconductor Engineering](https://semiengineering.com/geo-spatial-outlier-detection)

### Inferences
- **Single-die random failures** carry no shape, so a pattern classifier has nothing to recognise. Reducing them means a cleaner process and equipment, not better map reading.
- **It acts late.** The map exists only after the wafer is processed and tested.
- **Pass/fail maps lose detail.** WM-811K keeps only pass or fail, so different electrical failure types look the same.
- Safe claim for the capstone: "recognises failure patterns with few labels, to help engineers prioritise". Avoid: "finds the root cause" or "improves yield".

### Gaps
- No study found that measures how often engineers identify the correct root cause from a map alone.

## Access problems
- Blocked or not opened: Jeong et al., Scientific Reports 2023 (states that labelling is labour- and cost-intensive and varies between engineers; **[SNIP]**, [link](https://www.nature.com/articles/s41598-023-34147-2)); the Freescale ITC 2014 paper; the Intel lecture on spatial signature analysis; a JMP user abstract on low-yield wafer clustering.
- No Korean-language sources were searched in this round.

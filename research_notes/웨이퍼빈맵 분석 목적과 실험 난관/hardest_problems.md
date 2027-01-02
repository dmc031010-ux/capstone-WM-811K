# Hardest problems across all WM-811K wafer map experiments (local records only, compiled 2026-12-30)

**How to read this file**

- Source prefixes: **R\** = `F:\umm_export\capstone-WM-811K\`; **M\** = `C:\Users\HoMe\AppData\Roaming\orca\claude-profiles\247f7ae9-f58d-4ce2-90cd-67f4e75173bd\home\projects\F--umm-export\memory\`; **PR\** = `R\research_notes\2026-12-29_round3_peer_review\`. `:n` = line number.
- Short names: **SUM** = `R\reports\2026-12-29_wm811k_research_summary.md`; **EXP** = `R\EXPERIMENTS.md`; **REP** = `R\docs\presentation_backbone_ssl\REPORT.md`; **INV** = `R\research_notes\실험 전체 새로움 후보 선별\inventory_evidence.md`; **V6** = `R\results\ver6_experiments.md`.
- **[JSON]** = read directly from the metrics file for these notes. **[calc]** = average or difference computed here from those files.
- pp = percentage points. S→none = Scratch wafers missed as none. none→S = none wafers wrongly called Scratch. Val has 119 Scratch, Test has 120 (INV:14).
- **Weak recipe** = `ver3_ft`, 90 epochs. **Strong recipe** = `spwnet_v2_tournament_60ep`, 60 epochs. Scores must not be compared across the two (`F:\umm_export\AGENTS.md:73-77`).
- R0 = 0.13M model `wmr131k_rzp` without pretraining. R1 = the same model with die-grid SymTwin pretraining.

## Which problems were hardest, in order?

### Takeaway
The hardest problem was finding a method that is both new and better: about 60 ideas, then at least 27 named candidates, and none passed. Second was Scratch versus none, which improved a lot but is still the largest error group. Third was telling real gains from seed noise and weak baselines, which caused most of the withdrawn conclusions.

### Cited Findings

| Rank | Problem | Attempts | Before → after | End state |
|---|---|---|---|---|
| **1** | A method that is new **and** better | ~60 ideas by 12-27; at least 27 named candidates after that [calc]; 100+ further ideas untested | 0 passed both gates | **Unsolved** |
| **2** | Scratch vs none | 40+ variants touch it [calc, approximate] | Strong recipe, 3 seeds, Test Scratch F1: ResNet18 0.661 → R0 0.733 → R1 0.769 | **Partly solved** |
| **3** | Seed noise, weak baselines, unfair comparison | At least 10 misleading cases (listed below) | Seed-0 only → 3 seeds, pre-set rules, matched controls | **Partly solved** (procedure, not noise) |
| **4** | Getting value from unlabeled wafers | 5 pseudo-label methods, 4 SSL families | Pseudo-labels lost to supervised; SSL gain on 0.13M shrank to +0.39 / +0.06 pp; die-grid SymTwin and soft distillation later won 3/3 seeds | **Partly solved** |
| **5** | Small-die wafers | 4 input or grid changes in the final phase | All 4 below the baseline | **Unsolved**, closed |
| **6** | Can the evaluation be trusted? (near-duplicate wafers, lots, label conflicts) | 1 audit plus 8 decision runs | 34% of Test Center wafers have a near-twin in train; removing twins cost no Macro F1 | **Mostly settled** for the tested case |
| **7** | Machine limits: RAM, disk, one GPU, reused files | 2 abnormal reboots on 2026-12-28 | Launch and output rules written | **Controlled by rules**; disk cause open |

- Rank 1: "no single new method passed prior-work Gate 1 and evidence Gate 2 at the same time" — [SUM:4]. "About 60 ideas, none both new and proven" — [R\reports\실험 전체 새로움 후보 선별.md:3]
- Rank 2: largest remaining error axis is `none ↔ {Edge-Loc, Loc, Scratch, Center}` — [SUM:32]
- Rank 5: four input/grid transforms all below R0; axis closed — [SUM:128]

### Inferences
- The ranking is a judgement. Criteria: number of separate attempts, repeated failure, withdrawn conclusions, and whether it is still open. Compute was not logged consistently enough to rank by hours.
- The problems are linked. Rank 3 (noise) made ranks 1 and 4 look solved several times when they were not.
- Partial compute evidence: `sec=` fields in the 57 files `R\runs\log_*.txt` add up to about **148 hours** [calc]. This covers only the early versions with logs there, not the k-series, SP-WNet, SymTwin or Colab work.

### Gaps
- No record gives total GPU hours, Colab units spent, or person-hours.

## Scratch: how did F1, misses and false alarms move, and what helped or failed?

### Takeaway
There is no single clean line from first version to best model, because recipe, backbone and seed count all changed. Inside matched comparisons, two steps are solid: **the small backbone roughly halved misses, and die-grid SymTwin cut false alarms.** Loss tricks, mask tuning and input changes mostly traded one error for the other.

### Cited Findings

**Table A. Early phase: ResNet18, 5% labels, seed 0 only.** Fine-tuning recipes are not all identical (see the supervised row). All values [JSON]: `R\runs\resnet18\p0.05\seed0\<tag>\metrics.json`; in `ver3` and `ver7` the F1 lines are :176, :185 (Val) and :292, :301 (Test).

| Version | Val Macro / S F1 | Val S→none / none→S | Test Macro / S F1 | Test S→none / none→S |
|---|---|---|---|---|
| supervised | 0.8050 / 0.386 | 56 / 25 | 0.8004 / 0.439 | 56 / 19 |
| FixMatch | 0.7289 / 0.409 | 70 / 14 | 0.7234 / 0.413 | 76 / 14 |
| WaFixMatch | 0.7879 / 0.313 | 48 / 32 | 0.7950 / 0.465 | 47 / 24 |
| ver3 (SimCLR) | 0.8202 / 0.553 | 32 / 28 | 0.8391 / 0.616 | 30 / 19 |
| ver6 (first masking) | 0.7884 / 0.354 | 51 / 77 | 0.7859 / 0.362 | 47 / 66 |
| ver7 (6 px masking) | 0.8184 / 0.446 | 46 / 43 | 0.8314 / 0.477 | 41 / 44 |
| ver7.5 (focal loss) | 0.7971 / 0.325 | 35 / **165** | 0.8071 / 0.346 | 32 / **155** |
| ver7.91 (softer sampling) | 0.8219 / 0.420 | 57 / 17 | 0.8371 / 0.493 | 48 / **14** |
| k13.4 (synthetic defects + look-alike noise) | 0.8547 / 0.658 | 30 / 31 | 0.8619 / 0.698 | 17 / 37 |
| k13.10 | 0.8542 / 0.689 | 28 / 21 | 0.8629 / 0.699 | 24 / 29 |

- SymTwin first version M6, weak recipe, seed 0: Val 0.8481, S 0.679, 17 / 33; Test 0.8705, S 0.714, 14 / 37 [JSON] — [R\results\d_m6_lin_sym_hn_resnet18_p0.05_s0_eval.json; also R\SESSION_HANDOFF_2026-12-23.md:14-17]

**Table B. Best matched comparison: strong recipe, 5% labels, seeds 0/1/2, means** [JSON, calc]

| Model | Val Macro / S F1 | Val S→none / none→S | Test Macro / S F1 | Test S→none / none→S |
|---|---|---|---|---|
| ResNet18 11.2M, no pretraining | 0.8375 / 0.631 | 31.7 / 35.3 | 0.8505 / 0.661 | 23.7 / 32.0 |
| ResNet18 11.2M + SimCLR | 0.8360 / 0.600 | 34.7 / 26.3 | 0.8448 / 0.634 | 26.3 / 27.3 |
| ResNet18 11.2M + SymTwin | 0.8571 / 0.719 | 19.3 / 31.7 | 0.8682 / 0.728 | 13.3 / 33.0 |
| **R0: 0.13M, no pretraining** | 0.8573 / 0.697 | **15.3** / 42.7 | 0.8708 / 0.733 | **11.7** / 39.7 |
| 0.13M + old SymTwin | 0.8612 / 0.717 | 14.3 / 39.3 | 0.8714 / 0.745 | 7.3 / 40.3 |
| 0.13M + pixel-grid SymTwin | 0.8604 / 0.706 | 15.0 / 39.0 | 0.8723 / 0.730 | 10.7 / 37.7 |
| 0.13M + die-grid, look-alike noise off | 0.8662 / 0.722 | 14.3 / 38.0 | 0.8739 / 0.741 | 7.7 / 40.7 |
| **R1: 0.13M + die-grid SymTwin** | **0.8702 / 0.741** | 15.0 / **31.7** | **0.8772 / 0.769** | 9.0 / **33.3** |

- Files: `R\results\strong_recipe_audit\resnet18\p0.05\seed*\`, `R\results\tourney_ft_wmr131k_rzp\seed*\`, `R\results\tourney_ft_wmr131k_rzp_diegrid\seed*\`. Scratch F1 lines: R0 file `wmr131k_rzp_nossl_metrics.json:26` (Val) and `:292` (Test); R1 file `wmr131k_rzp_diegrid_metrics.json:28` and `:294`. Means agree with [SUM:12-17].
- Seed values, R0 → R1 Test Scratch F1: 0.744 → 0.749, 0.709 → 0.787, 0.747 → 0.770 [JSON, same files]
- "Most of R1's Scratch gain comes from fewer none→Scratch false alarms (42.7 → 31.7)" — [SUM:25, SUM:32]

**1% labels, strong recipe, 3 seeds** [JSON, calc]: Test Scratch F1 0.638 → 0.721 with old SymTwin; S→none 31.7 → 19.0; Macro only 0.7870 → 0.7912, so the pre-set Macro rule failed — [R\results\tourney_ft_wmr131k_rzp\p0.01\; R\reports\SymTwin 논문 요건 점검.md:41-50]. The Scratch signal was found after looking at results, and its 95% interval is about −0.8 to +17.6 pp — [R\reports\정상 잡음과 Scratch 선행연구.md:48]

**What failed**

| Attempt | Result | Source |
|---|---|---|
| "Resizing breaks the line" | Rejected: 95% of Scratch wafers are enlarged, not shrunk; dilated input (ver7.3) scored 0.799 / 0.803 | EXP:71-73 |
| Mask cell 12 / 6 / 4 px, 3 views, 30% masking | Scratch stayed at 0.44-0.52; smaller cells were worse | V6:99, V6:133 |
| View attention or gates (ver9.2A-C) | 0.8296 / 0.8148 / 0.8165, below plain averaging | EXP:82-83 |
| Focal loss (ver7.5) | none→S rose to 155 | EXP:88; Table A |
| Class weights (ver7.8-7.83) | Recall traded for precision; Test 0.769-0.818 | EXP:89 |
| Rotation-OR task (k13.3), low-density inpainting (k13.2) | Val S F1 0.293 and 0.390 | REP:147 |
| Noise-only contrast (k14.2) | Val S F1 0.242 | REP:159 |
| TinyViT | none→S = 534 on Val | REP:99 |
| Failed-die point cloud (y19), 3 seeds | Macro −7.6, Scratch −37 pp vs K4 (Val) | INV:139 |
| Grid-shift augmentation, 3 seeds | Val S F1 0.646, none→S 63.7 vs 42.7 for R0 | [JSON] `R\results\grid_shift_ft\p0.05\`; M\debate-direction-2026-12-28.md:11 |

**What helped, with evidence strength**

| Attempt | Result | Evidence | Source |
|---|---|---|---|
| Synthetic defects + look-alike noise (k13.4 = K4) vs SimCLR | Macro +2.1 Val / +1.7 Test; Scratch about +9 pp | 3 seeds, weak recipe | INV:82 |
| Twin repulsion inside SymTwin | Val Scratch +30.6 pp vs same loss without it | 3 seeds, Val only; the version without it is itself weak | INV:101 |
| 0.13M residual backbone | Misses halved (Table B) | 3 seeds, strong recipe | Table B |
| Drawing on the real die grid vs 96-pixel grid | Scratch +3.4 Val / +3.9 Test, 3/3 | After-the-fact metric; pre-set Macro rule narrowly failed | M\diegrid-symtwin-result.md:11 |
| Look-alike noise vs none, die grid | Scratch +1.9 / +2.8, 3/3 | After-the-fact; pre-set rule failed | M\diegrid-symtwin-result.md:13 |
| Line + Belief + Pool modules (ver9.4B2) | Scratch +11 to +23 pp vs ver7 | 2 seeds; **no Scratch gain when placed on SimCLR** | INV:66-67, INV:167 |

**Why Scratch is hard, per the records**
- Fail rate does not separate it: median 0.09 for Scratch vs 0.10 for none; only 48 labeled Scratch wafers at 5% — [V6:132]
- Controlled test with the same drawn line (ver8, 2 seeds): called Scratch 90 / 86% on many-die wafers but 55 / 57% on few-die wafers; a 2-die-thick line was called Loc 88 / 93% — [R\runs\hough_eda\fewdie_test.txt:20-24]
- Real Test recall by die count: 0.23 at 600-1199 dies, 0.66 at 1200-2399 — [R\runs\hough_eda\fewdie_test.txt:10-11]

### Inferences
- Table B reads as two separate gains. ResNet18 → R0 cut Val misses from 31.7 to 15.3 but **raised** false alarms (35.3 → 42.7). R0 → R1 cut false alarms to 31.7 and left Val misses unchanged (15.3 → 15.0).
- "Scratch F1 went from 0.44 to 0.77" is not a like-for-like claim: it mixes recipe, backbone, pretraining and one seed vs three. A safe claim is 0.661 → 0.769 on Test (strong recipe, same 3 seeds, backbone and pretraining both changed).
- On Test, R1 still sends about 9 of 120 Scratch wafers to none and about 33 none wafers to Scratch, so false alarms are now the larger side.

### Gaps
- SUM presents the ResNet18 and 0.13M rows as one strong-recipe baseline (SUM:10-17). I confirmed 60 epochs for both but did not confirm identical weight decay and warm-up.
- The "40+ variants" count is approximate; many runs were not aimed only at Scratch.

## Search for a new method: how many candidates, why rejected, what was believed and withdrawn?

### Takeaway
No candidate passed. Two walls recurred: either the idea already existed under another name, or the gain vanished with more seeds or a fair control. Several "wins" were believed for a while and then withdrawn.

### Cited Findings

**Count**
- By 2026-12-27: about 60 distinct ideas; four kept as paper candidates, none both new and proven — [INV:29; R\reports\실험 전체 새로움 후보 선별.md:3-14]
- After that, at least **27 named candidates** closed [calc; my count, small overlaps possible]:
  - 3 on the GPU track (DualMetric-WNet, grid shift, 3-teacher distillation) — [SUM:55-60]
  - 15 in three debate rounds (A1, A3, C2 lot prior, M1, M2, W1, W2, W3, Yield Field, OR-Homomorphism, C1 Fiber-Twin, R3-A, R3-B, R3-C, mt) — [SUM:62-76]
  - `mono` — [SUM:109-110]
  - 3 "axes" (LayerNorm amplification, small-die gap, D4 disagreement) — [SUM:116-134]
  - 3 wafer-specific principles (re-measured pairs, lot siblings, label censoring) — [R\research_notes\단일_방법론_토론\r2_claude.md:5-11]
  - 2 decision rules (die evidence sum −7.24 pp, similarity voting −0.12 pp) — [M\decision-rule-spike.md:9-10]
- On 2026-12-30: 26 entries in one idea log, of which entries 5-26 are marked "no experiment, no literature search" — [R\research_notes\창의적 방법론 탐색\기록.md:6-279]. A second log lists 108 core ideas — [R\research_notes\2026-12-30_creative_methods\README.md:3]. These are ideas, not results.

**Rejected mainly because of prior work**

| Candidate | Closest prior work named in the record | Source |
|---|---|---|
| Radial zone pooling (RZP) | CCP-net 2018, LPN 2020, PolarGNet 2026 | R\reports\RZP 구역 풀링 새로움 점검.md:3 |
| SymTwin | SPD (ECCV 2022) | R\reports\SymTwin 논문 요건 점검.md:7 |
| C1 Fiber-Twin | SGAN (Salimans 2016), same loss | PR\wild_r2_claude.md:7 |
| W2 defect transplant | US patent US10657638B2 | SUM:70 |
| M1 NullGate | DeYO (ICLR 2024); upper bound also only +0.2 pp | SUM:67 |
| Axis 3 fixes (p4m G-CNN, Equi-Tune, SWA/SAM) | General ML work | SUM:134 |

**Rejected mainly because of no gain**

| Candidate | Result | Source |
|---|---|---|
| Grid shift, 4 variants | Val 0.834-0.843 vs R0 0.857 | SUM:59 |
| DualMetric-WNet | 0.8549 / 0.8653 vs 0.8573 / 0.8708 | SUM:58 |
| Lot siblings | −0.83 pp, 0/3 | r2_claude.md:99 (단일_방법론_토론) |
| R3-C thinning pretraining | −1.37 pp; 76-86% of thinned Scratch predicted as none | SUM:75 |
| Evolved defect-drawing code at 5% | 84.2-84.9 vs 84.8 for real labels at equal training steps | M\evolved-defect-program.md:8 |

**First believed, later withdrawn or cut back**

| First belief | Later finding | Source |
|---|---|---|
| SymTwin raises 5% Macro (+1.0 / +1.2 pp, weak recipe) | +0.39 / +0.06 pp under the strong recipe; pre-set rule failed | INV:225-226; M\tourney-ft-symtwin-result.md:7-9 |
| `mono` +0.96 pp, 3/3 seeds | −0.11 pp over 54 runs with new initialisations; first result was chance | SUM:88, SUM:94, SUM:103, SUM:110 |
| `mono` "prevents blank-wafer collapse 9/9" | The untreated baseline collapsed 0/9 times, so nothing was prevented; only a max 6% false-alarm rate went to 0% (re-checked: `b0` max 0.063 [JSON]) | PR\paper_audit_r1_claude.md:19-33; R\results\stage1_mono_results.jsonl |
| C1: none is almost random (AUC 0.61) | Stronger test gives 0.78; first choice withdrawn | PR\wild_r2_claude.md:5-11 |
| R3-B gives 0% false alarms on blank wafers | Raw values were 100 / 100 / 0% | PR\wild_r3_claude.md:44-51 |
| "Only die-grid SymTwin is immune to collapse" | Plain ResNet18 was also 0/3; claim rejected | PR\claude_ssl_r2.md:33-34 |
| M2 label selection: +8.6 / +6.8 pp over fail-rate strata at 1% | Lead over the strongest rival fell from +2.0 to +0.9 pp at 5%; estimated on a simple classifier | PR\claude_r2.md:7-9; PR\claude_r3.md:5 |
| 12% label conflict = label noise limit | All 8 conflicts come from one product (533 dies), two lot ranges | PR\paper_audit_r1_claude.md:43-45 |
| Judging standards drift with lot order | Direction reversed after matching product, blob size and fail rate; unresolved | M\judge-criterion-drift.md:11 |
| A diagnostic paper is realistic | Withdrawn; judged a reject for SCI(E) | PR\paper_audit_r1_claude.md:5-13 |

### Inferences
- The most expensive lesson was order of work: prior-art checks came after RZP and SymTwin had been built. The note itself says this was "confirmed late" and tells later sessions to check first — [M\novelty-check-2026-12.md:10-11].
- "Rejected" does not always mean "disproved". Small-CNN screenings used 20 epochs, and 60 epochs alone gave +1.61 pp, so those rejections (mono, decision rules) carry a caveat — [M\type-error-analysis.md:14-16].

### Gaps
- Prior-work verdicts rest largely on abstracts and search summaries; IEEE Xplore was not searched directly — [R\reports\실험 전체 새로움 후보 선별.md:197]. I did not re-check any paper.

## Which cases of noise, weak baselines and unfair comparison misled the project?

### Takeaway
Single-seed differences below roughly 3 pp were not reliable, yet most early design choices used one seed. Fair baselines removed several headline gains.

### Cited Findings

**Noise size**
- Same-seed reruns move Macro by about 1-3 pp — [INV:6]
- Changing only the initial values moved the small-CNN baseline from 0.789 to 0.805 (1.6 pp) — [SUM:49]
- About 77% of prediction disagreement came from training randomness, not from which labels were drawn (small CNN) — [M\type-error-analysis.md:12]. The Axis 3 split (31 / 29 / 40%) points the other way and mixes three pretraining methods — [SUM:131; PR\paper_audit_r1_claude.md:37-41]. **The two records disagree.**

**Concrete cases**
1. **ver7 second seed.** Test 0.831 at seed 0, 0.783 at seed 1 — [EXP:69] (0.8314 / 0.7835 [JSON]).
2. **ver9.4 "±0.0001" stability.** Documented 2-seed Test 0.8527 ± 0.0001, Scratch 0.6777 — [EXP:119]. The stored rerun of seed 0 gives Test 0.8504, Scratch 0.651 [JSON: `R\runs\resnet18\p0.05\seed0\ver9.4_ssl50_ft30_cos\metrics.json`].
3. **ver9.4B2.** Documented seed 0 Test 0.8479 — [EXP:117]; stored 0.8297 [JSON: `ver9.4B2_ssl50_ft30\metrics.json:334`]. Also noted in [INV:15].
4. **ver9.1B.** Documented 0.829, stored 0.7960; the gain was not reproduced — [EXP:113; INV:15; INV:56].
5. **`nomask`.** First at seed 0 (Val 0.8751), sixth over 3 seeds (0.8591 ± 0.0115) — [REP:19, REP:128].
6. **Weak supervised baseline.** Early text compares SimCLR 0.8391 with supervised 0.8004 (+3.9 pp Test). That baseline used a different setup: lr 0.01, flip+shift, 100-epoch stage 1 [JSON: `R\runs\resnet18\p0.05\seed0\supervised\metrics.json`, `args`]. With the same fine-tuning, no-SSL reached Test 0.8204 and SimCLR 0.8343, so the gain is about +1.4 pp — [R\results\resnet18_delta_optimization_summary.json; INV:39]. Under the strong recipe SimCLR was slightly **below** no pretraining over 3 seeds (Table B).
7. **Recipe effect as large as any idea.** Strong vs weak fine-tuning on the same small net: +1.66 / +1.76 pp — [INV:126].
8. **Unequal training length.** Synthetic pretraining looked better than a 450-step control (81.2) but only equalled an 1150-step control (84.8) — [M\evolved-defect-program.md:8].
9. **Wrong die size in synthetic defects.** The estimator ran after rotation and matched the true size only 48% of the time — [R\reports\실험 전체 새로움 후보 선별.md:52]. This led to the die-grid rewrite.
10. **Threshold shift mistaken for gain.** A D4 disagreement penalty seemed to give +0.20 pp; the threshold-free gain was 0.00 pp — [SUM:132].
11. **0.13M vs other light models.** The small model wins by +2.04 / +3.00 pp over MobileNetV3-Small with ImageNet weights, but the recipe was tuned for the small model and input size differs — [M\light-backbone-compare.md:7-9]. Still open.

**What changed**
- Default became 5% labels and 3 seeds — [M\eval-5pct-3seeds.md:7]. Pass rules were fixed before runs, for example — [R\research_notes\방법론 방향 토론\결론.md:20-24].

### Inferences
- Three seeds is still thin. With n = 3 even "3/3 same direction" has a sign-test p of 0.25 — [INV:20]. This applies to R1 as well: it was chosen after 70+ experiments — [PR\paper_audit_r1_claude.md:49].

### Gaps
- R1 has no seeds beyond 0-2 in the files read.

## Self-supervised and semi-supervised learning: what went wrong and what worked?

### Takeaway
Pseudo-labels lost to supervised training, the first masking design partly collapsed, and 20% of unlabeled wafers are nearly blank, a type almost absent from the labels. Unlabeled data did pay off late, through die-grid SymTwin and soft distillation.

### Cited Findings

**Pseudo-labels (5 methods, seed 0)**
- FixMatch 0.7234, WaFixMatch 0.7950, ver1 0.7883, ver1.1 0.7928, ver2 0.7557, all below supervised 0.8004 (Test Macro) — [EXP:24-25; JSON]
- 86-88% of accepted pseudo-labels were none; acceptance reached 0.6 by epoch 4 — [EXP:29]
- **Caution:** labeled wafers are 85.2% none anyway, so this share alone does not prove the cause — [R\reports\실험 전체 새로움 후보 선별.md:74]
- FixMatch Val Macro was still jumping in its last three epochs: 0.310, 0.361, 0.581 — [R\runs\log_fixmatch_p0.05_s0.txt:183-185]
- Cluster pseudo-labels after SimCLR also hurt: Test 0.8094 with, 0.8475 without — [EXP:34-35; JSON]

**Representation collapse**
- ver6: loss fell to 0.06 within 12 steps and z_std was about 0.02 (healthy is about 0.044) — [EXP:47; V6:38]
- Fixes (50% checkerboard, separate rotations, 2-layer predictor) raised Test Macro 0.786 → 0.831 — [EXP:48-52]. Three things changed at once, so the credit cannot be split — [V6:95]
- Partial collapse remained in every version, about half the healthy value — [V6:101]
- ver7 stayed below SimCLR in both seeds — [INV:41]. Adding repulsion or a projector (ver9.5B-F) did not lift it: Test 0.8115-0.8240 vs ver7 0.8314 — [EXP:141-147]
- Null-Basket (k12.1-12.4) also failed: Val 0.8016-0.8166, feature cosine 0.9984 — [REP:83, REP:141]

**Blank-wafer trap**
- 128,246 of 638,507 unlabeled wafers (20.1%) have fail rate ≤ 0.005; the training split has 2 such wafers — [PR\claude_ssl_r1.md:23-27]
- Seed 1 called all 862 zero-fail wafers in a 10,000 sample Scratch with confidence ≥ 0.90; seeds 0 and 2 called none — [PR\claude_ssl_r1.md:31-36]
- Rotation agreement does not catch it: 292 of 300 passed — [PR\claude_ssl_r1.md:39]
- 9 of 42 saved 5% models called more than half of zero-fail wafers defective — [PR\claude_ssl_r2.md:13-30]
- Val and Test hardly contain such wafers, so fixing it does not raise Macro — [PR\claude_ssl_r1.md:46; M\decision-rule-spike.md:12]. A one-line rule (zero fails = none) covers the zero-fail case — [PR\paper_audit_r1_claude.md:95]

**SSL benefit depends on model size and recipe** (strong recipe, 5%, 3 seeds, Val / Test gain over no pretraining) [calc from JSON]

| Pretraining | ResNet18 11.2M | 0.13M |
|---|---|---|
| SimCLR | −0.15 / −0.57 | not found |
| Old SymTwin | **+1.96 / +1.77** | +0.39 / +0.06 |
| Die-grid SymTwin | not found | **+1.29 / +0.64** (3/3 seeds) |

**Methods that used a trained teacher or rebalancing on the 0.13M model (3/3 seeds up on Val and Test)** — [R\research_notes\단일_방법론_토론\r1_antigravity.md:24-30; JSON `R\results\teacher_unlabeled_ft\p0.05\`]

| Method | Val / Test Macro | Test Scratch F1 |
|---|---|---|
| Soft distillation (`soft_kd`) | 0.8681 / **0.8819** | 0.751 |
| Boundary sampling (`da_boundary`) | 0.8665 / 0.8793 | 0.727 |
| Label propagation | 0.8657 / 0.8787 | 0.764 |
| Classifier-only retraining (`crt`, labels only, 34 s) | 0.8641 / 0.8782 | 0.760 |

- All four are known techniques, so they do not count as a new method — [r1_antigravity.md:42-44]

### Inferences
- **"Current best" depends on the split.** SUM:14 calls R1 the best single model; that holds on Val (0.8702), the project's selection metric. `soft_kd` is higher on Test (0.8819 vs 0.8772). State which one is meant.
- No record shows that blank wafers caused the FixMatch failure; the note says this was not checked — [PR\claude_ssl_r2.md:115].

### Gaps
- The proposed 3-teacher experiment (K0/K1) has no stored result; it was ruled out by the no-ensemble rule — [SUM:60].
- The early pseudo-label results have one seed each.

## Two more hard problems: small-die wafers and evaluation trust

### Takeaway
Correcting for die size failed four times. Near-duplicate wafers looked like a serious leak but did not change scores in the decision test.

### Cited Findings

**Small-die wafers (< 1200 dies)**
- Gap to large wafers: Donut −18.7 pp, Scratch −16.6 pp; 53-62% of the overall gap was attributed to base rates — [SUM:122-123]
- Final attempts, all below baseline: DualMetric-WNet, grid shift, CSDR 3-channel (0.8590 / 0.8695), raw + K1 2-channel (0.8589 / 0.8649) vs 0.8620 / 0.8727 for the Colab baseline — [SUM:124-128]
- CSDR did help its target (Scratch +1.9 pp, S→none −33 to −38%) but lost Near-full and small Donut — [SUM:126]
- Earlier die-count inputs (ver8.1, ver8.2) changed sign between seeds — [INV:50]

**Evaluation trust**
- 33,043 near-identical, non-identical wafer pairs; 146 of 430 Test Center wafers (34%) have one in train; about 7-12 at 5% labels — [r2_claude.md:13, r2_claude.md:35, r2_claude.md:133 (단일_방법론_토론)]
- Decision test, 100% labels, same Test wafers: twins removed 0.9199 (0.13M) / 0.9170 (ResNet18) vs same number removed at random 0.9183 / 0.9131. No drop, no rank change, so the topic was closed — [SUM:155-173; R\results\twin_leak_decision_results.json]

### Inferences
- The twin test had 1 seed and 15 epochs — [M\wm811k-remeasured-twins.md:18]. It supports "no large effect", not "no effect".

### Gaps
- No lot-disjoint evaluation at 5% labels was found.

## Practical problems: RAM, crashes, disk, GPU, reused files

### Takeaway
Two abnormal reboots on 2026-12-28 forced strict launch rules. The first is tied to RAM exhaustion by parallel CPU jobs; the cause of the second is not established.

### Cited Findings
- **First crash:** a CPU job with 5 parallel workers hit a numpy memory error at 20:03:45; last normal time 20:03:49; the PC has 16 GB RAM. No GPU driver error was found — [M\gpu-crash-disk-errors-2026-12-28.md:11-13]
- **Second crash:** no memory error recorded; 8 CPU jobs of about 0.8 GB plus another search were running; disk errors at 20:11 — [same file:14]. Another note says parallel experiments were running both times — [M\parallel-job-ram-limit.md:8]
- **Disk:** controller errors on the F: SSD (282 at 19:48, 557 at 20:11). SMART and cable were not checked — [M\gpu-crash-disk-errors-2026-12-28.md:15]
- **Measured peak RAM:** checkpoint evaluation scripts 5.05 and 7.01 GB; small CPU training about 0.8-1.1 GB — [M\ram-aware-job-launch.md:15]
- **GPU:** one RTX 4060 with 8 GB, one GPU job at a time — [F:\umm_export\AGENTS.md:40, :50, :92]. Early pretraining took 3.3-4.3 hours per version on a 4 GB RTX 3050 laptop, and ver6.5 about 6.4 hours — [V6:57]. k10.3 pretraining took 318 minutes — [REP:142]
- **Silently reused files:** the tournament script skips a run if a file exists and the seed is not in the name; the hybrid SSL script reuses an old encoder for the same tag; the evaluation script overwrites checkpoints in a shared folder — [F:\umm_export\AGENTS.md:67-71]

### Inferences
- These problems cost runs and time but did not decide any scientific conclusion in the records read.

### Gaps
- No record names a specific published number that was wrong because of a reused file; the rule states only that it can happen.

## What turned out to work?

### Takeaway
The clearest wins are simple: a small residual network, a better training recipe, synthetic defects drawn on the real die grid, and strict testing rules.

### Cited Findings
- **0.13M beats 11.2M at this label level.** No pretraining, strong recipe, 3 seeds: 0.8573 / 0.8708 vs 0.8375 / 0.8505 (Table B), with about 1/85 of the parameters (130,961 vs 11,174,857) [JSON, calc]. Limit: with SymTwin, ResNet18 reaches 0.8571 / 0.8682, about equal.
- **Dropping hand-made geometric features helped.** The plain residual branch alone kept Val 0.8602 (seed 0); removing all hand-made branches and extra input channels gave the 3-seed Val leader `topo_ch1` (0.8660) — [REP:69, REP:126]
- **Zone pooling is a real effect, though not new.** +2.1 / +2.3 pp over an equal-parameter control, 3/3 seeds (weak recipe) — [M\rzp-control-result.md:7]. It shrinks to +0.77 / +0.88 under the strong recipe — [INV:118]
- **Die-grid SymTwin (R1).** Best Val Macro of the stored 3-seed 0.13M runs read here; beats no pretraining 3/3 on Val and Test — [SUM:14; Table B]
- **Softer class balancing** cut none→defect false alarms from 299 to 143 — [EXP:90] (seed 0)
- **Controls worked.** The 54-run `mono` test took 13 minutes and stopped a false claim — [SUM:96, SUM:110]

### Inferences
- The project's strongest asset is its record of controlled failures. The internal review says the same: excellent as a capstone, not yet a journal paper — [PR\paper_audit_r1_claude.md:86, :151-152].

### Gaps
- R1 has not been compared with `soft_kd` on extra seeds, and the two have not been combined, in the files read.

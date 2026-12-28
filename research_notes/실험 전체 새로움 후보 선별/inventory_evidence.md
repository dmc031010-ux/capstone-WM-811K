# Inventory of every idea tried in capstone-WM-811K and the strength of its evidence

## How to read this file: recipes, seeds, sources, authorship

### Takeaway
Most ideas were tested on seed 0 only, and same-seed reruns move Macro F1 by about 1-3 pp, so any single-seed effect below about 3 pp is not evidence. Only a handful of comparisons have three paired seeds.

### Cited Findings
All differences are percentage points (pp), written Val / Test; "M" = Macro F1, "S" = Scratch F1. "same sign" refers to all seeds. No class-scale "tuned" number is used. Paths are relative to `F:\umm_export\capstone-WM-811K`.

- **Recipe "weak" (ver3_ft, "순정 FT")**: AdamW lr 1e-3 constant, wd 3e-4, batch 256, 90 epochs, class-balanced 1:1 sampling, rotation only, CE, best epoch by Val macro. The `*_ssl50_ft30` runs are the same budget (3 rounds x 30 epochs). [Source](../../scripts/eval_ver3_ft.py), [Source](../../wafer/selfsup.py)
- **Recipe "strong" (tournament)**: 60 epochs, lr 1.5e-3, sampling proportional to count^0.35 weighting (`sample_pow` 0.35), rotate + hflip, CE, cosine; the topo/r4 presets add wd 3e-4, 5 warmup epochs and an LR floor. [Source](../../run_spwnet_v2_tournament.py)
- **Recipe "warmcos"** (teammate, y16): weak recipe + 5-epoch warmup + cosine to 5%. On git ref `origin/yeeun`, `runs/y16/`. The ver9.4 and tournament runs used a similar schedule earlier.
- **Seeds**: in the local branch a seed changes label subset, SSL subset and initialisation. In the teammate's verification runs the label set is fixed (lab0), except in the label-subset study. Val has about 17,295 wafers; Val/Test Scratch only 119/120, Near-full 15. [Source](../../wafer/data.py)
- **Rerun noise**: ver9.4B2 documented Test .8479, stored metrics .8297; ver9.1B .8286 vs .7960 ([Source](../../EXPERIMENTS.md)); the user's M6 seed 0 Val .8481 vs teammate's .8329; k13.4 vs K4_e (teammate, same lab0) .8424/.8472/.8519 vs .8450/.8540/.8410. [Source](../../docs/presentation_backbone_ssl/REPORT.md), `runs/resnet18/p0.05/seed0/`
- **Authorship (git log)**: commit ea33f15 by dmc031010 contains ver1 to ver8.3 (code and results). Hanbandoche commits: ver9.1-9.9 (view gates, Line, Belief, Pool), k10-k14, SP-WNet v1/v2, ReCL, DINO-JEPA, hybrids, M-series, y19 three-seed run (58ba078). dmc031010 on `origin/yeeun`: y9.1-y9.3, y12-y18, warmcos, K4/M6 verification, y19 design.
- **Name collision**: `origin/main` renumbers ver9.x (main 9.4 = Line = local 9.70; main 9.5 = Belief = local 9.80; main 9.6 = Pool = local 9.90; main 9.1 = the teammate's Frangi idea). This file uses LOCAL names.

### Inferences
- With n=3 the paired-t 95% interval is about 2.5 x SD, so even "3/3 same sign" is suggestive (sign test p = 0.25), not proof.

### Gaps
- Git author is not necessarily the originator. Project docs call ver3-ver8.3 "ours", while git attributes the upload to dmc031010. Whose idea each was cannot be settled from the repository; do not credit ver1-ver8.3 to the user without asking.
- RZP, SymTwin on small nets, zone controls and tourney_ft results are partly uncommitted working-tree files; authorship is inferred from the local machine.

## What distinct ideas were tried, and what does each one show?

### Takeaway
Roughly 60 distinct ideas exist. Synthetic-defect SSL, twin repulsion and radial zone pooling have controlled 3-seed support; almost everything else is seed-0, superseded, or negative.

### Cited Findings
Fraction is 5% unless stated. Author: H = Hanbandoche, D = dmc031010 (git), D? = in D's initial commit, origin ambiguous.

**A. Supervised, pseudo-label and masked-latent line** (ResNet18 11M, weak recipe). Results: `runs/resnet18/p0.05/seed*/<tag>_ssl50_ft30/metrics.json`; code [Source](../../wafer/ver6.py), [Source](../../wafixmatch.py)

| Idea (from code) | Tags | By | Control | Seeds | dM Val/Test | dS Val/Test | Same sign | Confounds / later contradiction |
|---|---|---|---|---|---|---|---|---|
| Weak/strong consistency with pseudo-labels, wafer-specific variants | fixmatch, wafixmatch, ver1, 1.1, ver2 | D? | supervised .8050/.8004 | 1 | fixmatch -7.6/-7.7; wafixmatch -1.7/-0.5; ver1 -3.8/-1.2; ver2 -4.9/-4.5 | wafixmatch -7.3/+2.6 | n/a | Pseudo-label collapse to none |
| SimCLR on 100k unlabeled wafers, then FT | ver3 | D? | supervised | 1 pair | +1.5/+3.9 (or +1.7/+1.4 vs local noSSL rerun) | +16.7/+17.7 (rerun +3.6/+9.8) | n/a | noSSL ResNet18 has one seed |
| Cluster pseudo-labels after SimCLR | ver3_cut | D? | same without PL | 1 | -2.1/-3.8 | - | n/a | PL hurts |
| 4 masked, independently rotated views; their mean prediction matches the EMA embedding of the intact wafer; no decoder | ver6 (20% block), ver6.2 = ver7 (6 px checker, 50%) | D? | ver3 SimCLR | 2 | ver7: s0 -0.2/-0.8, s1 -2.7/-5.5 | s0 -10.6/-14.0, s1 -6.2/-12.9 | yes, negative | **Below SimCLR**; frozen kNN Scratch recognition 0 |
| Mask cell size, ratio, view count, linear predictor | 6.1, 6.3-6.6 | D? | ver7 | 1 | -1.2 to -2.8 / -0.2 to -2.4 | - | n/a | within noise |
| Per-view loss | 7.2 | D? | ver7 | 2 | +0.2/+1.2 mean | - | no | noise |
| Dilated defect map as 2nd input channel; triplet; focal; both | 7.3, 7.4, 7.5, 7.6 | D? | ver7 | 1 | -3.5/-2.9; -0.4/+0.2; -2.1/-2.4; -2.2/-2.3 | - | n/a | dilation negative |
| Stripe mask | 7.7 | D? | ver7 | 1 | -1.3/-0.4 | -0.5/+6.0 | n/a | Test-only gain |
| Loss class weights | 7.8-7.83 | D? | ver7 | 1 | -0.7 to -6.6 / -1.4 to -6.2 | - | n/a | negative |
| Sampling: natural, or proportional to count^0.5 | 7.9, **7.91** | D? | ver7 | 1 | 7.91 +0.4/+0.6 | -2.6/+1.6 | n/a | test none->S 44 -> 14; mild sampling was reused in the strong recipe (sample_pow .35) |
| 7.91 + stripe encoder / + triplet; crops; curriculum | 7.92, 7.93, 7.X, X1, X2 | D? | ver7 | 1 | -0.6/-1.2; +0.7/-0.4; -1.0/+0.5; -0.7/-1.0; -2.2/-3.8 | - | n/a | noise |
| ResNet34 backbone | 7.1 | D? | ver7 | 1 | -2.4/-3.8 | - | n/a | bigger is not better |
| Wafer die-count embedding in head; FiLM on log die count; class-wise learned pooling | 8.1, 8.2, 8.3 | D? | ver7 | 2, 2, 1 | 8.1 +0.4/+1.8; 8.2 -1.8/+0.1; 8.3 +0.1/+0.4 | - | no | die count not a useful input |

**B. ver9.x structural modules on ResNet18** (weak recipe; all by H; code [Source](../../wafer/models.py); control ver7 .8184/.8314, S .4464/.4766 unless stated)

| Idea | Tags | Seeds | dM | dS | Same sign | Notes |
|---|---|---|---|---|---|---|
| Spatial self-attention at one ResNet stage | 9.1A-C | 1 | -1.1 to -1.4 / -2.9 to -3.5 | - | n/a | documented 9.1B Test gain not reproduced |
| Attention, similarity or conditioned gate over the masked views in SSL | 9.2A-C | 1 | 9.2B -1.7/-1.8; 9.2C -1.3/-0.1 | - | n/a | negative |
| **Line**: density-removed map -> 8-orientation zero-mean ridge kernels (k9/k15), max and anisotropy, max-pooled side stream | 9.70 | 1 | -0.9/-0.8 | -0.6/+2.6 | n/a | alone not better |
| Line with learnable widths / inhibition | 9.70B | 1 | +0.2/+0.8 | +2.6/+5.7 | n/a | |
| Line with kernel dilation set from estimated die pixel size | 9.70C | 1 | +1.4/+0.5 | +9.2/+6.6 | n/a | in the full combo: Val +0.4, Test -0.6 vs B2 |
| Max or average pyramid downsampling | 9.70A, D | 1 | +0.1/+0.1; +0.3/+0.7 | D +6.7/+7.1 | n/a | |
| **Belief**: per-cell class softmax fed back into 3 weight-shared attention steps, aux loss | 9.80 | 1 | -0.5/-0.3 | -8.2/-6.9 | n/a | negative alone |
| Belief temperature 2/1/0.5 + entropy-scaled update (temp_ent) | 9.80C | 1 | -0.2/+0.3 | +1.2/+1.1 | n/a | noise |
| Belief top-k gate / radial geometry / consensus | 9.80A, B, D | 1 | -0.5 to -1.2 / -1.8 to -2.5 | - | n/a | negative |
| **Pool**: zero-init gated attention pooling; radial zone embedding; peak (max-mean) residual | 9.90, 9.90B, 9.90D | 1 | -0.4/-0.4; -0.7/-0.8; -0.8/+0.1 | -5.8/-3.7; -5.0/+1.7; -9.8/-0.6 | n/a | negative on Val |
| **Line+Belief+Pool combined** | 9.4B2 | 2 | +0.9,+3.6 / -0.2,+6.2 | +12.7,+19.5 / +11.3,+22.6 | S yes; Test M no | stored rerun numbers; docs higher |
| Same stack on ver3 SimCLR | ver3_B2 | 1 | vs ver3 +0.5/+2.5 | -3.1/+0.4 | n/a | **Scratch gain vanishes on SimCLR** |
| Combined + cosine; + SimCLR | 9.4_cos, 9.4_simclr_cos | 1 | .8433/.8504; .8531/.8611 | .602/.651; .635/.664 | n/a | several changes at once |
| Module choices combined ("star1-6") | star | 1 | +1.1 to +2.6 / -0.5 to +2.1 | star5 +20.2/+19.6 | n/a | 6-way search on same Val |
| 9.5 variants, 9.6 hybrid SSL (and with B2) | 9.5A-F, 9.6A/B | 1 | 9.6A -1.3/-1.4; 9.6A_B2 +2.0/+2.1; 9.6B_B2 +1.2/+0.7 | 9.6A_B2 +14.8/+10.0 | n/a | 9.5B-F numbers exist only in docs |

**C. k-series SSL pretext tasks** (ResNet18, weak recipe, all H unless stated; `results/k*_eval.json`). Control ver7 for k10-k12; for k13/k14 SimCLR (local rerun .8198/.8343, S .511/.572).

| Idea | Tags | Seeds | dM | dS | Notes |
|---|---|---|---|---|---|
| 15 single changes to ver7 (flip, dense target, mask value, polar mask, GeM...) | k10.1-10.15 | 1 | -3.8 to +0.8 / -2.7 to +1.1 | - | best is k10.3 (stem without maxpool): +0.8/+0.1, S +12.5/+9.9; confounded with flip and BN width |
| Contrast between averaged embeddings of complementary masked pairs (together cover all dies) | k11.1-11.3 | 1 | k11.2 -1.6/-0.8; k11.3 -0.1/-2.0 | k11.3 +9.7/+10.3 | below SimCLR |
| One "empty" prototype with prior .75 plus 24 defect prototypes via prior-constrained Sinkhorn; classifier with no `none` prototype | k12.1-12.4 | 1 | -0.2/-0.4 (best) | +3.6/+9.6 | frozen kNN .43 vs SimCLR .64: weak encoder |
| **Classify and localise synthetic die-grain-snapped defects injected in real unlabeled wafers** | k13.1 | 1 | +2.3/+0.5 | +13.2/+7.8 | [Source](../../scripts/run_k13_ssl.py) |
| Low-density-weighted inpainting of fail density | k13.2 | 1 | -1.9/-2.1 | -12.1/-13.7 | negative |
| Rotation-OR vs density-matched noise discrimination + SimCLR | k13.3 | 1 | -3.3/-4.0 | -21.8/-24.6 | negative |
| **k13.1 + hard-negative "clean" distractors (stubs, specks)** | k13.4 = K4 | 3 (D's verification) | **+2.1 (+2.2/+2.9/+1.4) / +1.7 (+2.0/+1.2/+2.0)** | Val +9.5 / Test +9.0 | M and Val S all same sign; see ranking for confounds |
| Rotation-symmetry aux, both, edge, light SimCLR, others | k13.5-13.9 | 1 | within .8427-.8534 / .8494-.8668 | - | not separable from k13.4 |
| + parallel scanline ticks | k13.10 | 3 (D) | vs k13.4 Val +0.5 (+1.5/+0.5/-0.5) | -3.6 | no gain; failed D's Near-full floor |
| **Grain ablation**: defects not snapped to estimated die size | k13.10e | 1 | grain effect +1.6/+2.8 | +8.3/+9.1 | frozen kNN S .30 vs .02; best seed-0 ablation |
| **HN ablation**: no hard negatives / replaced by random fails | k13.10c / d | 1 | HN effect +2.1/+0.8; vs random +0.7/+0.7 | +5.0/+1.9; +4.4/+3.8 | |
| No SimCLR / no localisation / no background noise | k13.10a / b / f | 1 | component effect +1.1/+1.1; +1.6/+2.1; +0.3/+0.2 | a: -2.5/0 | |
| Donut realism, compact localisation | k13.11, 13.12 | 1 | +0.1/-0.2; -0.4/-1.1 | - | noise |
| Class-agnostic synthetic shapes (noise / curve / blob) + loc + SimCLR | k14.1 | 1 | +2.5/+2.2 vs SimCLR; -1.0/-0.7 vs k13.10 | +14.1/+7.2 | suggests class-specific templates are not essential; needs seeds |
| Noise-only asymmetric SimCLR | k14.2 | 1 | -4.9/-4.3 | -26.9/-33.2 | negative; k14.3 has no result |

**D. ReCL, SymTwin, M-series, DINO-JEPA** (H). Code [Source](../../scripts/run_wafer_recl.py), [Source](../../scripts/run_hybrid_ssl.py), [Source](../../scripts/run_wafer_dino_jepa.py)

| Idea | Tags | Control | Seeds | Recipe | dM | dS | Same sign | Confounds / contradiction |
|---|---|---|---|---|---|---|---|---|
| **Pixel-aligned same-wafer twin (x vs x + synthetic defect) used only as repulsion, in VICReg, + loc on feature difference** | ReCL-NC | ResNet18 SimCLR | 3 | weak | +2.24 (1.56/2.27/2.90) / +2.52 (1.80/2.38/3.37) | +12.2 / +11.9 | yes, all four | s0 control is a local rerun, s1/s2 from other files |
| same, 1% labels | ReCL-NC | SimCLR | 1 | weak | +4.3/+3.2 | +32.6/+28.9 | n/a | |
| Twin as InfoNCE hard negative | ReCL | r4d_topo_attn noSSL | 1 | 90-epoch strong-like | +0.1/-1.0 (vs tournament noSSL) | - | n/a | FT lengths differ |
| **SymTwin / M6**: VICReg + twin margin between (clean + linear clutter) and (clean + defect); defect twin has no clutter | M6 | ResNet18-L3 SimCLR | 3 | weak | +2.24 (1.62/2.80/2.30) / +2.63 (1.90/4.22/1.76) | +12.0 / +9.8 | M yes; Val S yes; Test S no (s2 -0.04) | clutter present only on the "clean" side: possible shortcut |
| same, teammate replication, Val only | M6 | S_e | 3 | weak | +0.84 (0.96/0.51/1.04) | +10.4 | yes | missed D's preregistered bar; **M6 - K4 = -1.30 (all negative)** |
| **Twin term removed** | noTwin | M6 | 3 (D) | weak | twin effect **+3.67 (4.69/2.67/3.65)** Val | **+30.6 (38.3/22.7/30.6)** Val | yes | no Test. Without it VICReg is 2.8 below SimCLR, so part of the effect is repairing a weak base |
| M-variants: nested, die-scaled or count-matched HN, defects v2, +loc, compact, scratch boost, cross-twin, one-sided HN | M1-M5, M7-M10 | M6 | 1 | weak | -0.1 to -1.3 / -0.9 to -2.6 | - | n/a | M6 picked as best of about 11 on seed 0 |
| Factorial grain x HN | p1 | M6 family | 1 | weak | both .8466/.8632; grain .8372/.8360; HN .8417/.8571; class only .8342/.8477 | - | n/a | |
| CMV masking / VICReg / twin / loc factorial | p2 | all four .8370/.8553 | 1 | weak | no twin .7857/.8022; twin+VICReg .8434/.8671 | - | n/a | twin is the only essential part |
| EMA self-distillation + complementary-mask JEPA | DINO-JEPA | noSSL (r4d hier), 1% | 1 | 90-epoch strong-like | -2.5/-3.1 | -24/-27 | n/a | negative; 5% also -3.6/-4.0 vs tournament noSSL |
| Hybrids of k13 heads and ReCL on nof12 | h1, h2, h3 | nof12 noSSL .8526/.8596 | 1 | weak | -0.8 to +1.0 / -0.6 to +1.9 | - | n/a | noise |

**E. Small backbone and pooling** (H; `results/sp_wnet_v2_tourney/`, `results/zpool_*`, `results/symtwin_*`; code [Source](../../sp_wnet/model.py))

| Idea | Control | Seeds | Recipe | dM | dS | Same sign | Notes |
|---|---|---|---|---|---|---|---|
| SP-WNet v1: radial, sector, Radon 1D statistics + gate/pruning | CNN, v1 bench | 1 | focal+balanced | full -0.5/-0.9; sp1d -9.5; sp2d -3.5 (Val) | - | n/a | gate + pruning no gain |
| v2 geometric branches (curved Radon, polar circular conv, curvilinear branch) | r0_cnn .8270/.8362 | 1 | strong | .8063-.8343 / .7957-.8289 | - | n/a | mostly below CNN |
| WaferTopoRes residual stem with valid-die masks | r0_cnn | 1 | strong | r4b +3.4/+2.8; r4d_fast +4.1/+3.6 | +8.3/+11.5; +10.6/+9.3 | n/a | dropping all geometric branches (topo_only) keeps .8602/.8655: geometry not needed |
| Hierarchical head (defect vs none, then class) | flat | 1 x 2 | strong | +0.7/-0.3; -0.3/+0.6 | +1.5/-0.9; -6.5/+0.2 | n/a | no effect |
| TinyViT | r0_cnn | 1 | strong | -14.0/-16.3 | - | n/a | negative |
| **RZP: masked max per radial zone (r<.45, <.75, rest) with separate linear maps + global max/avg** | same net, equal parameters, no zones, SymTwin | 3 | weak | **+2.11 (2.21/1.16/2.96) / +2.27 (1.76/1.98/3.07)** | +3.7/+0.5 | M yes; Val S yes; Test S no | preregistered criterion met |
| same, noSSL | nof12_nozone (131,033 vs 129,485 params) | 3 | strong | +0.77 (1.29/-0.05/1.08) / +0.88 (1.05/1.20/0.40) | +2.8/+3.1 | Test M yes, Val M no; S yes | effect shrinks to about a third |
| same, topo_ch1 net | topo_ch1_nozone | 3 | strong | +1.55 / -0.18 | +0.5/+0.1 | Val yes, Test no | |
| same, ResNet18-L3 + SimCLR (no shift/crop) | GAP | 3 | weak | +0.81/+1.39 | -3.6/**-4.3** | M yes; Test S all negative | |
| same, ResNet18-L3 + M6 | GAP | 3 | weak | +0.73/**-0.94** | -1.8/-0.9 | Val all +, **Test all -** | **contradiction** |
| 2 zones / soft zones / zone max+avg | nof12 | 3 | strong | 2-zone -0.85/-0.65 (all neg); soft -0.37/-0.46; max+avg -0.48/-0.27 | - | partly | 3 hard zones reasonable |
| Valid-die mask in pooling | nomask | 3 | strong | +0.27/+0.95 | +1.9/+1.6 | Test M yes | 94.6% of 4,000 wafers have all 36 cells valid, so mechanism is weak |
| Attention block; MLP block | removed | 3 | strong | attention +1.71/-0.70; MLP +0.10/-1.14 | - | attention: Val all +, Test all - | overfits Val |
| 1 input channel vs 2 or 3 | ch2, ch3 | 3 | strong | +1.48/-0.07; +1.26/+0.35 | - | Val yes, Test no | extra channels unnecessary |
| Strong vs weak FT on nof12 | nof12 ver3_ft | 3 | - | +1.66/+1.76 | +5.1/+4.9 | M yes | recipe effect is as big as any idea |
| ResNet18 stride-16 | RZP added | 1 | weak | RZP +2.7/+1.1 | +9.0/+7.6 | n/a | b128 vs b256 projection: +0.34/+0.09, a tie |

**F. Teammate (D) ideas, `origin/yeeun`, ResNet18, Val only unless stated**

| Idea | Tags | Seeds | Recipe | dM Val | dS Val | Same sign | Notes |
|---|---|---|---|---|---|---|---|
| Frangi-type line response as 2nd input channel vs zero channel | y9.2 | 3 | weak | +2.36 (1.68/2.73/2.67) | +14.3 (15.4/13.1/14.3) | yes | ver8 encoder; original prereg missed (Random dropped at s0), revised rule passed; overlaps H's Line idea |
| Length-weighted Frangi | y9.3a | 3 | weak | -0.33 vs y9.2 | +0.3 | M all neg | negative |
| Noise-style SSL pilots | y9.1a-d | 1 | 10-epoch SSL | .7938-.8146 | - | n/a | negative |
| Warmup + cosine FT | y16 | 3 | - | best epoch: K4 +0.73, SimCLR +1.25; late epochs K4 +2.51 | - | yes | recipe, not a method |
| Clean background; hidden fails; die separation; hide fails | y12, y13, y14, y15 | 1,1,3,1 | mixed | -0.3; -1.9; y14 -0.66 (0.73/-1.80/-0.91); y15 +0.15 vs K4_e s0 | y13 -14.0 | no | closed |
| 7 wafer-level statistics in head | y18 | 3 | warmcos | +0.22 (0.80/0.37/-0.52) | +0.3 | no | missed bar |
| Failed-die point cloud network (110K, k=8), run by H | y19 | 3 | noSSL | -7.6 (5.9/7.9/9.1 lower) vs K4 | -37 | yes | negative |

**G. Ensembles**: averaging ver3 and ver6.2 gives .837/.846 on seed 0 vs .8202/.8391 for ver3 alone; there is no same-method two-seed ensemble control. [Source](../../ensemble_eval.py)

### Inferences
- The Line and RZP ideas share a theme (inject wafer geometry), but the SP-WNet ladder shows that hand-made geometric feature branches are dispensable while the simple zone pooling survives.
- k13, ReCL-NC and SymTwin are one family: known synthetic defects placed on real wafers. The twin/HN contrast is the part with ablation support.

### Gaps
- ver9.5B-F: no stored metrics located. k14.3: no result.
- Almost none of sections B and C has a repeat seed. y-series Test was mostly kept sealed.

## How strong is the evidence, ranked?

### Takeaway
Strongest: K4 synthetic-defect SSL over SimCLR, then the necessity of the twin term, then RZP over a parameter-matched control. All three were shown mainly under the weak recipe.

### Cited Findings
| Rank | Claim | Why it ranks here | What weakens it |
|---|---|---|---|
| 1 | Synthetic-defect SSL with hard negatives (k13.4) beats SimCLR (idea H, verification D) | Val +2.14, Test +1.73, 3/3; other label sets 9/9 pairs positive; holds under warmcos (+1.62, 3/3) | SSL batch 128 / 39,050 steps vs SimCLR 256 / 19,500; s0 SSL resumed without RNG state; no noSSL control under a strong recipe |
| 2 | Twin repulsion is the active ingredient of SymTwin (idea H, 3-seed test D) | Val M +3.67, S +30.6, 3/3, preregistered; seed-0 factorial agrees | Val only; shown only inside VICReg, whose twin-less form is below SimCLR; clutter asymmetry |
| 3 | Radial zones beat an equal-parameter head | +2.11/+2.27, 3/3 on both, preregistered; Test positive again in strong recipe (+0.88) | shrinks with recipe; Test all negative on ResNet18-L3 + M6 (-0.94); Scratch not improved on Test |
| 4 | 0.13M net at least matches 11M ResNet18 without SSL | see next section | plain ResNet18 has one seed; recipe parity |
| 5 | ReCL-NC and SymTwin beat SimCLR on ResNet18 | 3 seeds, all M same sign | weak recipe; D's replication gives M6 only +0.84 and below K4; near zero on the small net |
| 6 | Frangi channel (D) | Val +2.36, S +14.3, 3/3, narrow spread | no Test, weak recipe, criterion revised |
| 7 | Warmup + cosine (D; similar schedule used earlier by H) | late epochs +2.5, all pairs | standard practice |
| 8 | SSL helps Scratch at 1% labels | SymTwin S +12.8/+8.4, 3/3 (small net, strong recipe); K4 vs SimCLR S Val +39, Test +38.6 (3 seeds) | Macro not improved consistently (+0.36/+0.41 mixed; K4 Test +2.3/+5.0/-2.5); K4 Near-full falls .794 -> .432; Scratch focus was post hoc for SymTwin |
| 9 | Line+Belief+Pool raises Scratch | 2 seeds, S +11 to +23 | no Macro gain on Test s0; no Scratch gain over SimCLR |
| 10 | Seed-0 hints: die-grain snapping, HN vs random fails, class-agnostic shapes, die-scaled Line kernels | direct ablations, sizeable Scratch effects | one seed each |
| 11 | Negative or closed | pseudo-labels, latent masking vs SimCLR, view gates, dilation, focal/weights, k11, k12, k13.2, k13.3, k14.2, DINO-JEPA, size conditioning, ViT, v1 pruning, y12-y15, y18, y19 | mostly one seed |

### Inferences
- Best value for extra seeds: k13.10e (grain) and k13.10c/d (hard negatives), because they test the mechanism of the top-ranked idea and have only seed 0.

### Gaps
- Rank 1 lacks a step-matched SimCLR control; ranks 1, 2, 5 and 6 lack a strong-recipe noSSL control on ResNet18.

## Is "a 0.13M model beats 11M ResNet18 without pretraining" supported?

### Takeaway
Partly. The direct comparison with plain ResNet18 is one seed in each recipe; three-seed support exists only against modified 11M ResNet18s. Once ResNet18 gets SymTwin SSL, the advantage disappears under the weak recipe.

### Cited Findings
nof12 = 131,033 parameters. d = nof12 noSSL minus the comparator.

| Comparator | Recipe | Seeds | dM Val | dM Test | Same sign | Parity |
|---|---|---|---|---|---|---|
| r0_cnn (ResNet18-type 11M), noSSL | strong | **1** | +4.02 | +4.48 | n/a | **Not identical**: r0_cnn uses wd 1e-4, no warmup, cosine to 0; nof12 uses wd 3e-4, 5 warmup epochs, LR floor |
| plain ResNet18 noSSL | weak | **1** | +4.97 | +3.91 | n/a | identical |
| ResNet18 stride-16 + RZP b128, noSSL | weak | 3 | +1.20 (0.96/0.91/1.74) | +1.81 (0.66/2.49/2.28) | yes | identical; comparator also has our RZP |
| ResNet18 stride-16 + RZP 512, noSSL | weak | 3 | +0.93 (1.22/1.18/0.38) | +1.76 (2.25/2.10/0.94) | yes | identical |
| ResNet18 + SimCLR | weak | 3 | +2.71 (3.28/1.94/2.92) | +3.00 (2.52/3.18/3.31) | yes | small net has no SSL |
| ResNet18 + ReCL-NC | weak | 3 | +0.47 (1.72/-0.33/0.02) | +0.49 (0.73/0.80/-0.07) | no | tie |
| ResNet18-L3 + SymTwin | weak | 3 | -0.24 (0.48/-1.02/-0.18) | **-0.69 (-1.06/-0.08/-0.93)** | Test all negative | small net does not win |

- nof12 three-seed means: strong .8618/.8762, weak .8452/.8585. A separately run noSSL baseline on the near-identical wmr131k_rzp gives .8573/.8708. [Source](../../results/sp_wnet_v2_tourney/topo_min_avg_nof12_metrics.json), [Source](../../results/tourney_ft_wmr131k_rzp/)
- Plain ResNet18 noSSL and r0_cnn: seed 0 files only. [Source](../../results/resnet18_part2_baselines_ver3ft.json), [Source](../../results/sp_wnet_v2_tourney/r0_cnn_metrics.json)

### Inferences
- A defensible wording: "a 0.13M network without pretraining outperforms a SimCLR-pretrained ResNet18 and modified, unpretrained ResNet18s in 3 of 3 seeds under one fixed recipe". The plain-ResNet18 claim needs seeds 1 and 2 in both recipes, with r0_cnn rerun at matching wd/warmup.
- nof12 was selected on this Val set after about 40 configurations while the CNN was not tuned, so Val gaps are optimistic.

### Gaps
- No same-recipe pair at 1% labels. No lightweight published baseline (for example MobileNet-size) was found in the results.

## Does the SSL gain shrink as the FT recipe and backbone improve?

### Takeaway
The pattern fits the data but is not cleanly established. The recipe effect rests on one 0.13M network; the backbone effect mixes one-seed ResNet18 results with three-seed small-net results.

### Cited Findings
SSL minus noSSL, pp:

| Backbone | Recipe | Labels | SSL | Seeds | dM Val | dM Test | dS Val/Test |
|---|---|---|---|---|---|---|---|
| ResNet18 | weak | 5% | SimCLR | 1 | +1.69 | +1.39 | +3.6/+9.8 |
| ResNet18 | weak | 5% | ReCL-NC | 1 | +3.25 | +3.19 | +10.9/+17.2 |
| ResNet18 | weak | 5% | SymTwin M6 | 1 | +4.52 | +5.00 | +20.4/+24.0 |
| ResNet18 | weak | 5% | k13.4 | 1 | +5.18 | +4.15 | +18.3/+22.4 |
| ResNet18 stride-16 GAP | weak | 5% | M6 | 1 | +3.35 | +2.02 | +13.1/+12.8 |
| ResNet18 s16 + RZP b128 | weak | 5% | M6 | 3 | +1.42 (1.58/1.21/1.47) | +0.91 (0.71/0.72/1.31) | +7.3/+6.9 (mixed) |
| ResNet18 s16 + RZP b256 | weak | 5% | M6 | 3 | +0.70 (0.83/0.04/1.22) | +0.97 (0.97/1.16/0.77) | +8.5/+10.0 (3/3) |
| r4d_fast 0.23M | weak | 5% | ReCL-NC | 3 | +2.33 (2.41/1.40/3.19) | +2.38 (2.21/0.67/4.27) | +14.0/+14.1 (3/3) |
| nof12 0.13M | weak | 5% | ReCL-NC | 3 | +0.78 (0.35/0.90/1.10) | +0.01 (-0.36/-0.79/1.19) | +3.8/+2.7 |
| nof12 0.13M | weak | 5% | ReCL-NC-min | 3 | +0.75 (mixed) | +0.25 (mixed) | +3.0/+1.0 |
| wmr131k_rzp 0.13M (noSSL = nof12) | weak | 5% | SymTwin | 3 | +0.95 (0.97/0.06/1.84) | +1.18 (1.17/-0.15/2.51) | +5.0/+1.8 |
| wmr131k_rzp 0.13M | **strong** | 5% | SymTwin | 3 | **+0.39 (0.21/1.12/-0.16)** | **+0.06 (0.42/-0.29/0.04)** | +2.0/+1.2 |
| r4b 0.23M (noSSL = 60-ep tournament, SSL = 90-ep FT) | strong-like | 5% | SimCLR / k11.3 | 1 | -1.9 / -0.4 | -2.0 / -0.2 | -5.6/-12.3 ; -0.1/-8.5 |
| ResNet18 | 90-ep strong-like | 1% | ReCL | 1 | +5.28 | +6.30 | +29.7/+28.8 |
| r4d_fast | weak | 1% | ReCL-NC | 1 | +4.06 | +3.23 | +39.1/+37.3 |
| nof12 | weak | 1% | ReCL-NC | 1 | +2.07 | +3.03 | +8.2/+14.8 |
| wmr131k_rzp | strong | 1% | SymTwin | 3 | +0.36 (1.28/-1.31/1.10) | +0.41 (2.50/-0.51/-0.76) | +12.8/+8.4 (3/3) |
| r4d_topo_attn, hier head | 90-ep strong-like | 1% | DINO-JEPA / ReCL | 1 | -2.46 / +3.74 | -3.06 / +5.40 | -24/-27 ; +16/+21 |

- Related, SSL vs SSL: K4 minus SimCLR goes from +2.14 (weak) to +1.62 (warmcos) on ResNet18 Val, 3 seeds, still 3/3 positive (`origin/yeeun`, `runs/m6verify`, `runs/y16`).
- ReCL-NC on nof12 at 5% roughly equals noSSL, whereas a better recipe adds +1.66/+1.76 to the same net.

### Inferences
- Recipe effect, same net: +0.95/+1.18 (weak) to +0.39/+0.06 (strong). The two sets of three seeds overlap, so "shrinks" is a trend. Also the weak-row control differs slightly (nof12 has an extra LayerNorm).
- Scratch at 1% is the exception: SSL still helps with a strong recipe and a small net.

### Gaps
- **No SSL-vs-noSSL pair for ResNet18 at 5% under tournament or warmcos, and only seed 0 for plain ResNet18 noSSL.** These runs are the ones needed to make the claim.

## Which confounders and diagnostics affect interpretation?

### Takeaway
Pseudo-label collapse is documented; size sensitivity is real but conditioning on size does not help; lot leakage was scripted but no numeric result was found.

### Cited Findings
- Accepted pseudo-labels were 86-88% `none`, with acceptance about 0.6 by epoch 4. [Source](../../EXPERIMENTS.md)
- Small-wafer (<1200 dies) Scratch recall was 31% for ver7 vs 44% for SimCLR; none->Scratch errors concentrate in large wafers. Resize blur was rejected as the cause because 95% of Scratch wafers are upsampled. [Source](../../EXPERIMENTS.md)
- RZP vs no-zone (weak) gains on both strata: Val small +2.6, large +1.2; Test small +1.3, large +2.0.
- M6 vs noSSL on RZP-ResNet18 b128: Val small +0.3, large +2.9; Test small -0.3, large +0.6. The gain is mainly on large wafers.
- nof12 vs r0_cnn (seed 0) improves Test on both strata: small +4.9, large +3.6.
- Lot confounding appears as a figure (`results/lot_confounder_simclr_ver9.png`). Lot/duplicate leakage scripts `leak.py` and `lotdis.py` exist in the chat-scratch folder without saved output.
- RZP and SymTwin prior-art checks are already written. [Source](<../../reports/RZP 구역 풀링 새로움 점검.md>), [Source](<../../reports/SymTwin 논문 요건 점검.md>)
- Documentation errors: REPORT.md labels the ver9 fine-tuning "30ep" although the history has 90 epochs, and calls r0_cnn's recipe the same as the others although wd and warmup differ. [Source](../../docs/presentation_backbone_ssl/REPORT.md), [Source](../../run_spwnet_v2_tournament.py)

### Inferences
- Random wafer-level splits can place wafers of one lot in train, SSL and test. This affects all methods' absolute scores and may favour some; it should be measured before publication.

### Gaps
- Quantitative lot overlap and lot-disjoint scores: not found.
- Stratified numbers for the ResNet18 + SimCLR three-seed set: seed 1's file lacks them.

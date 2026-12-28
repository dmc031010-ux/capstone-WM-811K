# Network-architecture ideas: prior art and novelty verdicts (searched 2026-12-27)

Evidence tags: **[FULL]** relevant parts of the paper text read; **[ABS]** abstract read; **[SNIP]** search summary or third-party description only; **[CODE]** our repository; **[NOTE]** taken from an earlier notes file in this folder tree, not re-checked. "Not found" never means "does not exist". Ring/zone pooling itself is covered in the earlier zone-pooling notes and is not repeated.

## Overview: which idea could carry a paper?

### Takeaway
No idea here is new enough as a layer to carry a methods paper alone. The best candidate is idea 6 as an **evidence claim** (a tiny model from scratch matches a large one at 5% labels), not as an architecture. The only component without a close match in wafer work is the die-size-adaptive line filter, but its principle is published elsewhere and our evidence is one seed.

### Cited Findings

| # | Idea | Verdict | Can novelty carry a paper? |
|---|---|---|---|
| 1a | Oriented line branch, fixed or learnable kernels | **Not new** as a principle; **incremental** as a wafer layer | No |
| 1b | Line kernel adapted to each wafer's estimated die size | **Possibly new in wafer maps; incremental in general vision** | Not alone; at most one contribution |
| 2 | Per-token class belief fed back into attention, 3 steps | **Incremental** (exact combination not found) | No |
| 3 | Zero-initialised attention pooling | **Not new** | No |
| 4 | Modules 1+2+3 for thin defects with few labels | **Incremental combination** | Weak; only with much stronger evidence |
| 5a | Geometric stem (Radon, polar, curvature) | **Incremental** | No, and it lost to a plain small CNN |
| 5b | Class-sensitivity EMA for reading and pruning | **Incremental** | No |
| 5c | Hierarchical head | **Not new** | No |
| 6a | Valid-die mask re-applied after each stage | **Not new** as a principle; incremental in wafer CNNs | No |
| 6b | 0.13M-parameter wafer classifier | **Not new** | No |
| 6c | 0.13M from scratch vs 11M at 5% labels | **Possibly new as a finding** | Possibly, after a fair comparison |

### Inferences
- A safe paper would present 6c as the finding, use zone pooling and masking as ablated design choices, and mention 1b only if it survives several seeds and a native-grid control.

### Gaps
- OpenAlex blocked most Boolean searches part-way (daily quota). IEEE Xplore, PeerJ and ResearchGate pages refused automated reading. Closed papers may contain relevant details.

## 1. Oriented line branch and its die-size-adaptive variant

### Takeaway
Oriented zero-mean line filters with a max over directions are classical, and learnable versions exist. Rescaling a line filter by each wafer's die size was **not found** in any wafer source. The same principle, however, is published for LiDAR range and medical voxel spacing.

### Cited Findings

**Exact definition** [CODE: `F:\umm_export\capstone-WM-811K\wafer\models.py`, line 353]
- Input 96x96. The defect map minus the wafer's own mean defect rate, inside the wafer only.
- 8 directions; kernels 9x9 and 15x15; Gaussian ridge with two negative side lobes, zero mean, unit L1 norm. These are fixed unless a variant says otherwise.
- Two outputs per scale: the maximum over directions, and maximum minus **mean** over directions ("anisotropy").
- Six channels go through a small CNN that shrinks only with max pooling, 96 to 6, and join the ResNet features.
- `learn`: four numbers per kernel size are trained (width, side-lobe position, side-lobe width, length).
- `scale`: die block size s = 96 / (number of columns or rows where the pixel value changes + 1), averaged over x and y, limited to 1-3. One 9x9 kernel is applied at dilation 1, 2 and 3, and the responses are linearly mixed by s.

**Closest works, general vision**

| Work | Same | Different |
|---|---|---|
| Ricci & Perfetti line operator, 2007, and its multi-scale version | Oriented lines, max over directions, minus a background mean, several lengths | Subtracts a **square-window** mean, not the mean over directions; not a CNN branch |
| Gabor CNNs, 2017 | Oriented filter bank inside a CNN | Modulates learned filters; no thin-line stream |
| Learnable Gabor networks, 2020 | Filter shape parameters trained; orientation channels kept or pooled | General rotation robustness |
| Strip Pooling, CVPR 2020 | Long narrow kernels | Horizontal and vertical only |
| Dynamic Snake Convolution, ICCV 2023 | Kernel built for thin tubular structures | Deforming path, not fixed directions |

- The single-scale operator uses 12 oriented lines; the response is the largest line average compared with the window mean, and scales are combined by changing line length [FULL of a later implementation paper; the 2007 original was not read] — [arXiv 1612.09524](https://arxiv.org/pdf/1612.09524)
- Gabor CNNs put Gabor filters into deep networks to resist orientation and scale changes [ABS] — [arXiv 1705.01450](https://arxiv.org/abs/1705.01450). Learnable Gabor modulation allows orientation to be "retained or pooled" [ABS] — [arXiv 2011.11734](https://arxiv.org/abs/2011.11734)
- Strip pooling uses "a long but narrow kernel" [ABS] — [arXiv 2003.13328](https://arxiv.org/abs/2003.13328). Dynamic snake convolution targets thin tubular structures [ABS] — [arXiv 2307.08388](https://arxiv.org/abs/2307.08388)

**Closest works, wafer maps**
- Snake convolution is **already applied to WM-811K**, with a topological continuity loss for "elongated or curved" defects; 95.5% top-1 accuracy [ABS] — [ICIPCA 2025](https://doi.org/10.1109/icipca65645.2025.11138732)
- Axial-iFormer uses row-wise and column-wise attention, motivated by weak bias for "thin, line-shaped defects such as scratches"; Scratch recall 82.85%, +3.35 points [ABS] — [ICAIIC 2026](https://doi.org/10.1109/icaiic68212.2026.11454367)
- A CNN with a Radon front end was proposed for scarce wafer data [ABS + partial FULL] — [Scientific Reports 2023](https://www.nature.com/articles/s41598-023-34147-2)
- Radon and Hough features for wafer maps go back to at least 2018 [title only] — [IEEE TSM 2018](https://doi.org/10.1109/tsm.2018.2806931)
- A patent mentions a line-enhancement filter applied to a two-dimensional wafer map [SNIP] — [US 9646379](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/9646379)

**Closest works for the die-size-adaptive kernel (hard search)**
1. **Range-conditioned dilated convolution, 2020: closest mechanism.** Dilation is a continuous function of measured distance so that the same weights cover an object at any apparent size; sampling is bilinear [FULL, method] — [arXiv 2005.09927](https://arxiv.org/pdf/2005.09927). Difference: per pixel, from a sensor reading, learned kernel.
2. **SPAD-conv, 2023: closest "one physical unit per image" idea.** Kernel and stride are transformed from the scan's voxel spacing [FULL, method] — [arXiv 2312.07630](https://arxiv.org/pdf/2312.07630). Difference: reduces the depth axis under strong anisotropy; spacing comes from metadata.
3. **HyperSpace, 2024.** A hypernetwork conditions the weights on voxel spacing so images can be processed at native resolution [ABS] — [arXiv 2407.03681](https://arxiv.org/pdf/2407.03681)
4. **ASCNet, 2019.** Learns a dilation rate per pixel [ABS + SNIP] — [arXiv 1907.03241](https://arxiv.org/abs/1907.03241)
5. **Resampling-factor estimation, 2008.** Estimating the nearest-neighbour enlargement factor from an image is known in image forensics [SNIP] — [DOI 10.1117/1.2912053](https://unpaywall.org/10.1117%2F1.2912053)
6. **Adaptive DBSCAN for wafer maps, 2021.** Sets clustering radius and minimum points from each wafer map's characteristics [SNIP]. It is the nearest wafer example of per-map scale adaptation, but it is clustering — [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0026271421001499)

**Our own evidence** [CODE: `F:\umm_export\capstone-WM-811K\EXPERIMENTS.md`, Stage 6; seed 0 only]
- Line branch alone, Test Macro / Scratch F1: base 0.8230 / 0.5024; `learn` 0.8393 / 0.5333; `scale` 0.8361 / 0.5425.
- With the other two modules: `learn` 0.8598 / 0.6273; `scale` 0.8234 / 0.6891. The adaptive kernel has the best Scratch score but a lower macro score.

### Inferences
- **Verdict 1a:** not new. "Max minus mean over directions" is a small variation of a known operator. I did not find that exact formula with this CNN stream, but it is not a claim that would survive review alone.
- **Verdict 1b:** possibly new for wafer maps, incremental in general. A safe wording is "to our knowledge, the first wafer-map classifier whose line filter length follows the die size of each wafer".
- **Main technical objection.** After nearest-neighbour enlargement by s, a filter dilated by s reads one sample per die. That nearly equals running the undilated filter on the original die grid. A reviewer will ask why the map was enlarged at all. The required control is the same 9x9 filter on the native die grid.
- **Weaknesses in the estimator:** two neighbouring rows or columns that happen to be identical are merged, so s is over-estimated. Horizontal and vertical scale are averaged, so non-square maps are handled only approximately. Maps with more than about 96 dies per side are clamped to s = 1. True map size is known from the raw data, so estimation is not strictly needed.
- Because `scale` also drops the 15x15 kernel, it changes two things at once. The Scratch gain cannot yet be credited to die-size adaptation.

### Gaps
- **Searches that found nothing relevant:** web: wafer scratch + oriented / Gabor / die-size-adaptive kernel; die pitch or chip size + filter size + wafer bin map + patent; nearest-neighbour factor + filter scale normalisation. GitHub code: wafer with line kernel / oriented kernels / Gabor (0 hits); wafer with die scale / die pitch + dilation (0 hits). OpenAlex: "die size" + kernel or convolution + adaptive or scale (0 hits).
- OpenAlex searches for wafer map + Gabor, strip pooling, snake convolution, and die size failed on quota, so they are **unknown, not empty**.
- Google Patents, Korean and Chinese sources were not searched systematically for this point.
- Frangi filters and lane-detection networks were not separately verified; do not cite them from this note.

## 2. Iterative class-belief attention

### Takeaway
Feeding predicted class probabilities back into the next refinement step is an old idea: auto-context, CRF-as-RNN and iterative label refinement. The exact form (soft 9-class belief added to 36 tokens before shared self-attention, for image-level labels) was not found, but it is a recombination.

### Cited Findings

**Exact definition** [CODE: `wafer/models.py`, line 105]
- 6x6 = 36 tokens. Each step: a shared linear layer predicts 9 class probabilities per token; a linear map of them is added to the normalised token; self-attention with 2-D relative position bias; then a feed-forward layer with 3x3 depthwise convolution.
- The same weights are used for 3 steps. Only two small step scales, starting at 0.05, differ per step.
- During training, each step also gives an image-level class prediction by gated averaging, used for an auxiliary loss. Tokens have **no location labels**.
- `temp_ent`: temperature 2.0, 1.0, 0.5; the attention update is multiplied by 0.5 + normalised entropy, so uncertain tokens change more.

**Closest works**

| Work | Same | Different |
|---|---|---|
| Auto-context (Tu & Bai) | Probability map from one round is input to the next [SNIP] | Separate classifiers in sequence, pixel labels |
| CRF-as-RNN, ICCV 2015 | Repeated belief update as a recurrent layer, trained end to end [ABS] | Mean-field update with pairwise potentials; segmentation |
| Iterative structure refinement, 2019 | Output labels repeatedly fed to a refinement network [ABS] | Text labelling |
| Feedback Networks, 2016 | Iterative representation using feedback from the previous output [ABS] | Recurrent CNN; no per-token class map |
| Universal Transformers, 2018 | Recurrent self-attention model [ABS] | No class feedback |
| OCRNet, ECCV 2020 | Per-pixel class prediction guides attention [ABS] | One pass, class-region vectors, segmentation labels |
| CaiT, 2021 | Small learnable scales (LayerScale); separate class-attention layers [FULL, short check] | No class probabilities in tokens |
| Slot Attention, 2020 | Attention-based grouping into slots [ABS] | Slots, not classes |
| Deeply-Supervised Nets, 2014 | Losses at intermediate layers [ABS] | No feedback |

Sources: [Auto-context PDF](https://pages.ucsd.edu/~ztu/publication/pami_autocontext.pdf); [CRF-as-RNN](https://arxiv.org/pdf/1502.03240); [iterative refinement](https://arxiv.org/abs/1909.03285); [Feedback Networks](https://arxiv.org/abs/1612.09508); [Universal Transformers](https://arxiv.org/abs/1807.03819); [OCRNet](https://arxiv.org/pdf/1909.11065); [CaiT](https://arxiv.org/pdf/2103.17239); [Slot Attention](https://arxiv.org/abs/2006.15055); [Deeply-Supervised Nets](https://arxiv.org/abs/1409.5185)

- Our evidence, seed 0: belief module alone gives Test Macro 0.8288 (base) and 0.8348 (`temp_ent`), against 0.8314 for the project reference; three of the four variants score below the base [CODE: `EXPERIMENTS.md`, Stage 7].

### Inferences
- **Verdict:** incremental. Attaching "belief propagation" to the name would be inaccurate: there are no message-passing equations or a probabilistic model.
- The entropy gate and temperature schedule look like small tuning choices. The single-seed gains are of the same size as seed noise.
- Needed controls if kept: same block without the belief input; 3 steps versus 1; shared versus separate weights.

### Gaps
- Web searches for wafer map + recurrent / feedback / deep supervision / iterative attention found no matching network, only iterative clustering and semi-supervised loops. The matching OpenAlex searches failed on quota.
- No exact general-vision match was found in three searches. This literature is very large, so a match may well exist.

## 3. Zero-initialised spatial evidence pooling

### Takeaway
Not new. It is ordinary attention pooling with the last layer set to zero, so it starts as average pooling. Both halves are published, and one 2026 paper states the same "equals mean pooling at the start" property.

### Cited Findings

**Exact definition** [CODE: `wafer/models.py`, line 507]
- LayerNorm, linear, GELU, dropout, linear to one score per cell, softmax over cells, weighted sum. The last linear layer starts at zero, so all weights are equal at first.
- It is a two-layer score network, **not** the tanh x sigmoid "gated attention" of the multiple-instance literature. Calling it "gated attention" would confuse readers.
- `peak`: adds (max - mean) with a zero-initialised scale per channel. `radial`: adds a zero-initialised embedding for centre / edge / corner of a 3x3 map.

**Closest works**
- Attention-based multiple-instance pooling: learned weights per instance and a weighted sum, with a gated version [ABS + FULL, short check] — [arXiv 1802.04712](https://arxiv.org/abs/1802.04712)
- ReZero gates each residual connection with one zero-initialised parameter [ABS] — [arXiv 2003.04887](https://arxiv.org/abs/2003.04887). SkipInit comes from the study of batch normalisation biasing residual blocks toward the identity [ABS] — [arXiv 2002.10444](https://arxiv.org/abs/2002.10444)
- LEAN, 2026: zero-initialised attention-pooling queries make the module "exactly equivalent to mean pooling at initialization" [SNIP] — [arXiv 2612.03679](https://arxiv.org/pdf/2612.03679). Text compression, not images.
- WaferNet: masked max plus masked average pooling on wafer CNN features, because averaging dilutes thin defects [NOTE, full text read earlier] — [Atlantis](https://www.atlantis-press.com/article/126022708.pdf)
- Our evidence, seed 0: base pooling alone Test Macro 0.8275; `peak` 0.8325; `radial` 0.8239 [CODE: `EXPERIMENTS.md`, Stage 7].

### Inferences
- **Verdict:** not new. Zero initialisation is a sensible training detail, worth one sentence. `peak` is a learnable mix of max and average pooling.

### Gaps
- OpenAlex "wafer map" + "attention pooling" returned 0 works. "Multiple instance" failed on quota.

## 4. The three modules combined for thin defects and few labels

### Takeaway
Each part has a known counterpart, and thin-defect wafer networks already exist. I found no paper with this same trio, or one that evaluates a thin-structure wafer network at 5% labels. That leaves an application contribution, which a simpler model of ours now beats.

### Cited Findings
- **Definition** [CODE]: full-resolution line branch + 3-step belief attention + zero-initialised pooling on a ResNet-18.
- Our reported result: 0.8468 +/- 0.0011 Test Macro over **2 seeds** for the structure alone; 0.8527 +/- 0.0001 with a changed training recipe. The starting point was 0.8074 +/- 0.0239 [CODE: `EXPERIMENTS.md`, Stage 4].
- Removing the belief module costs 2.05 points at seed 0 [CODE: `EXPERIMENTS.md`].
- Our plain 0.13M model without pretraining reaches 0.8762 over 3 seeds [CODE: `results/sp_wnet_v2_tourney`]. The recipes differ, so this is not a clean comparison.
- Existing thin-defect wafer networks: [snake convolution, 2025](https://doi.org/10.1109/icipca65645.2025.11138732) [ABS]; [axial attention, 2026](https://doi.org/10.1109/icaiic68212.2026.11454367) [ABS]; a capsule network with scratch reconstruction, 2025 [SNIP] — [ResearchGate](https://www.researchgate.net/publication/396583400_Mixed-defect_Wafer_Map_Classification_using_CapsNet-based_Models_with_Precise_Scratch-pattern_Reconstruction)

### Inferences
- **Verdict:** incremental combination. A paper stacking three adapted modules invites the criticism "assembled parts", and the smaller plain model weakens the motivation.
- Worth reviving only if the line branch adds clear Scratch gains **on top of the 0.13M model** over at least 3-5 seeds.

### Gaps
- The two closest wafer papers were read only as abstracts; their label budgets, Scratch F1 and splits are unknown.

## 5. Geometric-factor network, sensitivity pruning and hierarchical head

### Takeaway
Trainable line-transform layers, polar networks, gradient-based pruning and tree-structured heads are all published. The full mixture was not found, but our own ablation shows the hand-designed geometric parts were not needed.

### Cited Findings

**Exact definition** [CODE: `F:\umm_export\capstone-WM-811K\sp_wnet\model.py`]
- 1-D stem: learnable ring centres and widths, sector angles and widths, and line-projection angles and bins, summarised as named numbers (maximum, spread, contrast).
- "Curved Radon": projection with **three learnable curvature values** (-0.35, 0, 0.35 at the start), plus fixed strip filters. It is not a spline.
- "Curvature evidence": despite the name, this is a small masked CNN with 3x3, 1x5 and 5x1 depthwise filters and zone max pooling. No curvature is computed.
- Sensitivity: absolute gradient of the loss at each named factor, averaged per class with momentum 0.95. Used to scale factors, rank them per class, and remove the lowest 30% while protecting the top 6 per class.
- Head: **four groups, not "none vs defect, then type"**: none; Center/Donut/Edge-Ring; Edge-Loc/Loc/Scratch; Random/Near-full. The final probability is group probability x probability within the group.

**Closest works**
- Deep Hough-Transform Line Priors: a trainable Hough block in a deep network, explicitly to **reduce dependence on labelled data** [ABS] — [arXiv 2007.09493](https://arxiv.org/abs/2007.09493)
- Polar Transformer Networks: polar coordinates give rotation and scale equivariance [ABS] — [arXiv 1709.01889](https://arxiv.org/abs/1709.01889)
- Wafer CNN with a Radon transform, tested on balanced training sets of 100 to 6,400 maps, 7 classes, no none class [FULL via page extraction] — [PMC10199043](https://pmc.ncbi.nlm.nih.gov/articles/PMC10199043/)
- Wafer model combining Radon orientation, density and geometry descriptors with a deep network [ABS] — [IJPRAI 2026](https://doi.org/10.1142/s0218001426500230)
- Taylor-expansion pruning from training gradients [ABS] — [arXiv 1906.10771](https://arxiv.org/abs/1906.10771). Per-class versions of such scores also exist [SNIP] — [arXiv 2502.11439](https://arxiv.org/pdf/2502.11439), [arXiv 2312.05875](https://arxiv.org/pdf/2312.05875v1)
- Hierarchical classification is part of YOLO9000 [ABS; the conditional-probability tree is my background knowledge, not checked here] — [arXiv 1612.08242](https://arxiv.org/abs/1612.08242)
- Wafer work already uses a binary tree-structured classifier for single patterns [SNIP]. The search summary did not give an exact title, so do not cite it until located. A public repository describes a defect-type stage after an upstream normal/defect stage [SNIP; which repository was ambiguous].

**Our own ablation, 5% labels, seed 0, Test Macro** [CODE: `results/sp_wnet_v2_tourney/tourney_summary.md`]

| Model | Parameters | Test Macro |
|---|---:|---:|
| 1-D geometric stem | 56,603 | 0.7551 |
| 2-D geometric stem | 84,311 | 0.7732 |
| + gating and pruning | 147,275 | 0.7931 |
| + curved lines + polar + curvature branch | 167,654 | 0.8289 |
| Small residual CNN added to the stem | 227,506 | 0.8639 |
| **Small residual CNN only, simplified** | **131,033** | **0.8810** |

- The hierarchical head was mixed: 0.8696 with it and 0.8726 without (one setting); 0.8715 with and 0.8659 without (another).

### Inferences
- **Verdict:** 5a and 5b incremental, 5c not new.
- The useful result is negative: removing the geometric factors helped or did no harm. That can support an honest ablation in a paper about small plain CNNs.
- Gradient size alone depends on factor scale and is not a causal explanation. Claims of interpretability would need a deletion test.

### Gaps
- No search found gradient EMA per class used exactly this way. The search was shallow (one query).
- Papers with learnable Radon angles and curvature on wafer maps were not found in two searches.

## 6. Tiny masked residual network without pretraining

### Takeaway
"Tiny wafer model" is not new: published models use 0.014M to 0.17M parameters, and one 0.15M model reports 0.881 macro F1 on the natural 9-class data. What I did not find is a small network trained from scratch compared with a large one **at 5% labels**. Our evidence for that is promising but not yet fair.

### Cited Findings

**Exact definition** [CODE: `wafer/models.py` line 807; preset in `run_spwnet_v2_tournament.py` line 123]
- One 96x96 input channel. Four stages with 24, 40, 56 and 72 channels; the last uses 2 groups; the first stage has no skip connection. Average pooling between later stages.
- The valid-die mask, reduced by max pooling, multiplies the features after each stage. The convolution itself is ordinary: no renormalisation.
- Head: masked global max + average, masked max in three zones, one linear layer per part, 36 numbers, LayerNorm (tournament version), classifier. 131,033 parameters.

**Our numbers, 5% labels (6,919 maps), random stratified 80/10/10 split by wafer** [CODE]

| Model | Val Macro, 3-seed mean | Test Macro, 3-seed mean |
|---|---:|---:|
| 0.13M, mask + zones | 0.8618 | **0.8762** (0.8810 / 0.8724 / 0.8751) |
| Same, no mask | 0.8591 | 0.8667 |
| Same, no zones | 0.8541 | 0.8674 |
| ResNet-18, 11.17M, **seed 0 only** | 0.8270 | 0.8362 |

- The ResNet-18 row used weight decay 1e-4 and no warm-up. The tiny model used 3e-4 and 5 warm-up epochs [CODE: presets `r0_cnn` and `topo_min_avg_nof12`; default arguments]. The "same recipe" description in the script header is therefore not exact for this pair.

**Published small or lightweight models.** Scores are **not comparable across rows**: splits, classes and balancing differ.

| Model | Parameters | Labels | Classes / protocol | Score | Tag |
|---|---:|---|---|---|---|
| [Edge-WaferNet, Zenodo 2026](https://doi.org/10.5281/zenodo.24754715) | 0.0138M | 23,615 train | 9, balanced subset, 80/20 | Acc 83.18%, **weighted** F1 0.840 | ABS |
| [Hybrid descriptors, Sci. Rep. 2026](https://doi.org/10.1038/s41598-026-68884-x) ([preprint read](https://www.researchsquare.com/article/rs-9160636/latest.pdf)) | 0.065M | 100% of a 70/30 split, synthetic data added | 9 incl. none, unbalanced test | Macro F1 0.938 | FULL preprint |
| Two compact models listed in that preprint | 0.040M; 0.114M | not given there | not given there | F1 0.659; 0.943 | second-hand |
| [Light CNN + descriptors, Preprints 2026](https://doi.org/10.20944/preprints202603.1447.v1) | 0.101M; 0.105M fused | 100% of 70/15/15 | 8, **no none** | Macro F1 0.534; 0.655 | FULL |
| [DiffWaferNet, PeerJ CS 2026](https://doi.org/10.7717/peerj-cs.3947) | 0.121M | synthetic balancing | MixedWM38 result in abstract | F1 0.978 on MixedWM38; WM-811K macro F1 not seen | ABS |
| [Distilled small CNN, CVAA 2026](https://doi.org/10.1109/cvaa71532.2026.11782236) | **0.15M** | full benchmark; split unknown | **9, natural imbalance** | **Macro F1 0.881**, Acc 96.2%; teacher 187x larger | ABS |
| [CBAM-CNN, Frontiers 2026](https://www.frontiersin.org/journals/electronics/articles/10.3389/felec.2026.1750707/full) | 0.153M | 14,366 maps, oversampled to 19,707; also 25% and 10% | 9, **balanced after augmentation**, 70/10/20 | Macro F1 0.998; 0.978 at 25%; 0.964 at 10% | FULL |
| Altantawy & Yakout 2025 (cited in the row above) | 0.17M | not given | not given | Acc 98.77% | second-hand |
| [Sparse-convolution network, 2022](https://arxiv.org/pdf/2208.14071) | 0.164M | private data; earlier version on WM-811K | 9 on WM-811K, 10-fold | [2019 version](https://boracchi.faculty.polimi.it/docs/2019_ICIAP_Wafer_Classification_Sparse_CNN.pdf): Scratch recall 87.6%, none 97.9%; no macro F1. Size is for the 2022 model | FULL, partial |
| [WM-PeleeNet, 2022](https://doi.org/10.1049/cit2.12126) | "173.643 KB" (unit unclear) | full, augmented | WM-811K | Average accuracy 95.4% | ABS |
| [RFCNet, 2025](https://doi.org/10.1109/ecce64574.2025.11013081) | 0.257M | full, synthetic balancing | 8 | Acc 98.61% | ABS |
| [Public CNN, GitHub](https://github.com/chad416/wafermap-analytics) | 0.295M | 121,067 | 9, **split by lot** 70/15/15 | Macro F1 0.899 [0.879, 0.913]; Scratch 0.801 | README |
| [ShuffleNetV2 0.5x, Sensors 2023](https://www.mdpi.com/1424-8220/23/4/1926) | 0.4M | 138,360 for train + val | 9, 60/20/20 | F1 0.884; ResNet-18 0.895 | FULL |
| [MobileNetV3-Small, same paper](https://www.mdpi.com/1424-8220/23/4/1926) | 1.5M | same | same | F1 0.895 | FULL |
| [MobileNetV3 + CBAM, ITC-Asia 2026](https://doi.org/10.1109/itc-asia71864.2026.11710917) | 0.974M | 70% | 9, **split by lot** | Macro F1 0.856; ShuffleNetV2 (1.263M) 0.914 | ABS |
| [GSSA-SNN, 2026](https://doi.org/10.1109/icecai72248.2026.11809065) | 2.031M | full; split unknown | 9, 3 seeds | Macro F1 0.863 | ABS |

**Low-label reference points** [NOTE, from `SymTwin 논문 요건 점검/wafer_ssl_prior_work.md`]
- WaFixMatch, ResNet-18 with unlabelled data, 5% labels, 9 classes, 80/10/10 random split: macro F1 0.841. Its supervised ResNet-18 baseline: 0.681 — [IEEE Access](https://doi.org/10.1109/access.2024.3522180)

**Masked and validity-aware convolution**
- Partial convolution masks **and renormalises** each convolution, and updates the mask layer by layer [ABS] — [arXiv 1804.07723](https://arxiv.org/abs/1804.07723). A padding version was tested on ImageNet classification [ABS] — [arXiv 1811.11718](https://arxiv.org/abs/1811.11718)
- **Closest wafer precedent:** the sparse wafer network defines its layer as ordinary convolution **multiplied by the indicator of active sites**, repeated through the network [FULL] — [arXiv 2208.14071](https://arxiv.org/pdf/2208.14071). Active sites are **defect** locations, whereas ours are all valid dies.
- WaferNet masks only the final pooling, with a DenseNet of about 7M parameters [NOTE] — [Atlantis](https://www.atlantis-press.com/article/126022708.pdf)

### Inferences
- **Verdict on masking:** the principle is not new. "Valid-die mask after every stage in a wafer CNN" was not found, but is incremental. Our gain is +0.95 points on Test and only +0.27 on Val over 3 seeds; at seed 0, the no-mask model won on Val. Present it as a design choice.
- **Verdict on size:** not new. Never claim "smallest" or "first lightweight".
- **Verdict on the low-label finding:** possibly new, and the most useful result here. Suggested claim: "with 5% labels, a 0.13M network trained from scratch matches or exceeds a tuned 11M network, with or without self-supervised pretraining". It is an empirical claim, so the comparison must be strong.
- Our 5% result (0.876) is numerically above WaFixMatch (0.841), but the split seed, preprocessing and training differ. Our plain ResNet-18 (0.836) is far above its baseline (0.681), which shows that recipe effects dominate. Do not claim a win without re-running it.
- The CBAM-CNN already reports 10% training data, so "no lightweight wafer paper tests reduced labels" would be **false**. Its 14,366 maps contain one real Donut before augmentation and were balanced to 2,002, so its test is not comparable. Whether 10% was taken before or after balancing was not established.
- The 2026 hybrid preprint's Table 5 does not match its own confusion matrix. For example, Donut recall is 90.0% in one and 83.7% in the other. Treat its 0.938 with caution.

**Minimum work before this can carry a paper**
1. ResNet-18, one published small model (ShuffleNetV2 0.5x or MobileNetV3-Small) and ours, each tuned equally on validation, with at least 5 seeds.
2. Label budgets of 1%, 5%, 10% and 100% to show where the large model catches up.
3. A split by production lot as well as the random split. Our current code splits by wafer.
4. Parameter-matched controls: narrow ResNet-18; no mask; no zones; partial convolution.
5. A re-run of WaFixMatch or another semi-supervised method on the same split.

### Gaps
- One web search aimed at small from-scratch models versus ResNet-18 at 5% labels found no match. The OpenAlex version failed on quota, so 6c is "not found", not "confirmed first".
- Two must-check papers were read only as abstracts: the 0.15M distilled model (split, seeds, label amount) and DiffWaferNet (WM-811K macro F1). An unread contrastive-learning paper with a "lightweight encoder" also needs checking for low-label tests — [J. Intell. Manuf. 2024](https://doi.org/10.1007/s10845-024-02444-w)
- OpenAlex searches for wafer map + partial or masked convolution returned 0; two other forms failed on quota.

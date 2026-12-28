# Self-supervised, semi-supervised and few-label learning for wafer bin maps (WM-811K / MixedWM38), 2019-2026

Evidence tags used throughout:
- **[P]** = number read in the paper's own full text or table image.
- **[P-repro]** = number read in a reproduction (screenshot) of the paper's own table, not in the paper PDF.
- **[A]** = abstract only; full text not read.
- **[2nd]** = quoted by a different paper.

"pp" = absolute percentage points of the metric. All gains in pp were computed here from the cited table cells.

## 1. What are the main published methods, and what do they score at 1 / 5 / 10% labels?

### Takeaway
Only one protocol family is directly comparable across papers: WaPIRL, WaFixMatch and ClimEx (9 classes, 80/10/10 random split of all 172,950 labeled maps, macro F1). In it the published range is about 0.69-0.74 at 1%, 0.79-0.84 at 5% and 0.82-0.86 at 10%. The best published 5% score found is WaFixMatch ResNet-18 at 0.841.

### Cited Findings

**Table 1A. Directly comparable family: 9 classes, 80/10/10 random split, test macro F1, label counts 1,383 / 6,918 / 13,836**

| Method (type) | Venue, year | Backbone | 1% | 5% | 10% | 100% | Repeats | Evidence |
|---|---|---|---|---|---|---|---|---|
| CNN-WDI (supervised, no pretraining) | baseline in WaPIRL Table III | own CNN | 0.630 | 0.790 | 0.839 | 0.877 | median of 10 | [P-repro] (a) |
| Supervised | baseline in WaFixMatch | ResNet-18 | - | 0.659 | 0.681 | 0.877 | not shown | [P] (b) |
| Supervised | baseline in WaFixMatch | ResNet-50 | - | 0.629 | 0.676 | 0.870 | not shown | [P] (b) |
| Supervised | baseline in WaFixMatch | DenseNet-121 | - | 0.714 | 0.786 | 0.849 | not shown | [P] (b) |
| d-CAE (denoising autoencoder pretraining) | baseline in WaPIRL Table III | ResNet-18 | 0.403 | 0.706 | 0.745 | 0.869 | median of 10 | [P-repro] (a) |
| **WaPIRL + crop** (PIRL / NCE contrastive) | IEEE TSM 34(1), 2021 (online 2020) | ResNet-18 | 0.693 | 0.792 | 0.821 | 0.895 | median of 10 | [P-repro] (a) |
| WaPIRL + crop | same | VGG16 | **0.741** | 0.815 | 0.839 | 0.897 | median of 10 | [P-repro] (a), same values in ClimEx [2nd] (c) |
| WaPIRL + crop | same | ResNet-50 | 0.684 | 0.794 | 0.823 | 0.892 | median of 10 | [P-repro] (a) |
| WaPIRL + crop | same | AlexNet | 0.708 | 0.783 | 0.831 | 0.885 | median of 10 | [P-repro] (a) |
| **WaFixMatch** (FixMatch + saliency-guided cutout + rotation) | IEEE Access 13, 2025 | ResNet-18 | not reported | **0.841** (0.004) | **0.856** (0.01) | 0.890 | 5 seeds, SD | [P] (b) |
| WaFixMatch | same | ResNet-50 | - | 0.812 (0.022) | 0.840 (0.017) | 0.884 | 3, SD | [P] (b) |
| WaFixMatch | same | DenseNet-121 | - | 0.793 (0.023) | 0.817 (0.006) | 0.868 | 3, SD | [P] (b) |
| Manivannan ensemble (semi-supervised) | C&IE 2022, re-implemented in WaFixMatch | ResNet-18 | - | 0.766 | 0.815 | 0.720 | - | [2nd] (b) |
| FixMatch | re-run in ClimEx | ResNet-18 | 0.705 (0.021) | 0.803 (0.015) | 0.834 (0.015) | 0.879 | 10 | [P] (c) |
| Adsh | re-run in ClimEx | ResNet-18 | 0.707 (0.042) | 0.806 (0.018) | 0.833 (0.011) | 0.881 | 10 | [P] (c) |
| SSL-Dual-Head (Manivannan, ESWA) | re-run in ClimEx | ResNet-18 | 0.248 (0.241) | 0.689 (0.115) | 0.795 (0.024) | 0.887 | 10 | [2nd] (c) |
| **ClimEx** (FixMatch + momentum per-class thresholds) | IEEE Access 14, 2026 | ResNet-18 | 0.727 (0.020) | 0.823 (0.015) | 0.842 (0.007) | 0.891 | 10 | [P] (c) |
| ClimEx | same | VGG16 | **0.743** (0.006) | 0.820 (0.004) | 0.855 (0.011) | 0.901 | 10 | [P] (c) |

- (a) WaPIRL Table III, reproduced on a slide of a lab seminar deck whose caption reads "We report the median values over ten repeated trials with different random seeds" — [seminar deck, slide 41](https://dmqa.korea.ac.kr/uploads/seminar/20201120_Self_Supervised_Representation_Learning_Seokho.pdf). The deck labels it a preprint. Paper: [WaPIRL, IEEE TSM](https://doi.org/10.1109/TSM.2020.3038165).
- (b) WaFixMatch Tables 3, 5, 6 — [Jo & Kim, IEEE Access](https://doi.org/10.1109/access.2024.3522180).
- (c) ClimEx Tables 3 and 6 — [Jeong et al., IEEE Access](https://doi.org/10.1109/access.2026.3659740). ClimEx calls its parenthesised values "standard errors"; WaFixMatch calls its values standard deviations.
- Small conflict: WaPIRL ResNet-18 at 10% is 0.821 in the preprint table [(a)](https://dmqa.korea.ac.kr/uploads/seminar/20201120_Self_Supervised_Representation_Learning_Seokho.pdf) but 0.827 as quoted by [WaFixMatch](https://doi.org/10.1109/access.2024.3522180).
- Suspicious cell: d-CAE ResNet-50 at 5% is printed as 0.856, higher than its own 10% (0.788) and 25% (0.845) values, so it may be a typo; do not cite it as a strong baseline — [seminar deck, slide 41](https://dmqa.korea.ac.kr/uploads/seminar/20201120_Self_Supervised_Representation_Learning_Seokho.pdf).
- WaFixMatch ablation at 5%: plain FixMatch variant (no KeepCutout, no rotation) 0.765; adding rotation as weak augmentation 0.805; full 0.841. Most of the gain comes from augmentation choices [P] — [WaFixMatch Table 4](https://doi.org/10.1109/access.2024.3522180).
- ClimEx augmentation ablation at 5%: FixMatch ranges from 0.713 (flip + random select) to 0.803 (rotation + cutout + noise) [P] — [ClimEx Table 5](https://doi.org/10.1109/access.2026.3659740).

**Table 1B. Papers with other protocols (NOT comparable with Table 1A)**

| Method | Venue, year | Backbone | Protocol | Low-label result | From-scratch comparison | Seeds | Evidence |
|---|---|---|---|---|---|---|---|
| Hu et al. SimCLR-type + rotation-twist augmentation ("5TCLWMPR") | ITC 2021 | not read | original "training" portion (54,355), as followed by CLLD | balanced acc. 5% 77.41, 10% 83.44 [2nd]; 1% linear probe acc. 74.64 [2nd] | see CLLD row | not found | [CLLD paper](https://par.nsf.gov/servlets/purl/10521458); [thesis](https://github.com/faris-k/self-supervised-wafermaps/blob/master/reports/MS_Thesis_Public.pdf); [abstract](https://doi.org/10.1109/itc50571.2021.00019) |
| CLLD: supervised contrastive + momentum key encoder + inter-wafer synthesis (IW-DA) | ITC 2023 | 3-conv-layer CNN | 54,355 maps, 48,920 train / 5,435 test, 9 classes, balanced accuracy | 5% 81.35, 10% 87.51, 20% 86.34, 50% 90.56 | CNN cross-entropy 66.10 / 66.74 / 77.90 / 74.20; SimCLR 80.22 / 80.19 / 82.42 | none seen in the parts read | [P] [Wang et al.](https://par.nsf.gov/servlets/purl/10521458) |
| MoCo + prototypical few-shot fine-tuning | Applied Sciences 2023 | ResNet-18 | 60/40 split of labeled data, 9 classes, 500k unlabeled | macro **recall** at 10%: 0.68; 15%: 0.73; 20%: 0.782 | no pretraining: 0.650 / 0.650 / 0.751 (+3 pp at 10%) | none reported | [P] [MDPI](https://www.mdpi.com/2076-3417/13/10/5894) |
| Few-shot + self-supervised end-to-end (Geng et al.) | ICCAD 2021 | not read | as re-run in the MoCo paper: 60/40, 100% labels | macro F1 0.788 at 100% [2nd] | - | - | [2nd] [MDPI Table 2](https://www.mdpi.com/2076-3417/13/10/5894); [abstract](https://doi.org/10.1109/iccad51958.2021.9643518) |
| Mean Teacher + SupCon | arXiv 2024 | ResNet-18 | 10% of labels, SMOTE + under-sampling; split not clearly described | F1 83.40 at 10% | ResNet-18 baseline F1 78.87 (+4.5 pp); Mean Teacher alone 81.29 | none reported | [P] [arXiv 2411.18533](https://arxiv.org/abs/2411.18533) |
| TripletMatch (FixMatch + triplet + mixup) | IEEE Access 2024 | - | **8 classes, no "none"**, 26x26, **accuracy** | 10% 84.17; 100% 92.10 | FixMatch at 10%: 83.42; no from-scratch value at 10%; supervised baseline at 100%: 86.73 | none seen | [P] [TripletMatch](https://doi.org/10.1109/access.2024.3510681) |
| SSL benchmark (12+ frameworks incl. Barlow Twins, VICReg, BYOL, DINO, MAE) | MS thesis + code | ResNet-18 / ViT | 62,248-map subset, 60/20/20 stratified | **k-NN using all training labels**, macro F1 on validation: BYOL 78.2, SwAV 75.8, VICReg 73.6 | explicitly omitted | single run per method in the table | [P] [thesis Table 2](https://github.com/faris-k/self-supervised-wafermaps/blob/master/reports/MS_Thesis_Public.pdf) |
| DINOv2 + LoRA (natural-image foundation model) | IEEE Access 2026 | ViT-B | **8 classes, no "none"**, 25,519 maps, 60/20/20 stratified | 10-shot accuracy 86.8, but the projection head was trained on the full labeled split, so this is not a true few-label result; full labels: macro F1 93.47 | ResNet-18 from scratch, macro F1 90.25 at full labels | 5 seeds | [P] [Bejani et al.](https://doi.org/10.1109/access.2026.3722981) |
| SWaCo (label-aware contrastive, OOD-safe) | IEEE TSM 2023 | not read | WM-811K | numbers not in abstract | - | - | [A] [SWaCo](https://doi.org/10.1109/tsm.2023.3280891) |
| WaSSaBi (SSL + active learning) | IEEE TCAS-I 2024 | not read | WM-811K | 97% accuracy with 6% of labels | - | - | [A] [WaSSaBi](https://doi.org/10.1109/tcsi.2024.3357975) |
| SimCLR low-label | ICDCA 2026 | not read | WM-811K | 95.0% accuracy with 20% labels, linear probe | - | - | [A] [ICDCA](https://doi.org/10.1109/icdca69396.2026.11620263) |
| Graph contrastive (GIN) | J. Intell. Manuf. 2026 | GIN | WM-811K, 9 classes | 95.7% accuracy with 25% labels | - | - | [A] [JIM](https://doi.org/10.1007/s10845-026-02906-3) |
| Position-aware SSL | IEEE TIM 2025 | RDConv | 8 classes | 96.41% accuracy | - | - | [A] [TIM](https://doi.org/10.1109/tim.2025.3606012) |
| Ladder network / semi-supervised VAE | IEEE TSM 2020 | - | two real datasets | "consistently and substantially better than the CNN" | - | - | [A] [Kong & Ni](https://doi.org/10.1109/tsm.2020.2964581) |
| Global + local contrastive | Sensors 2025 | - | mixed-type set of 19,000 maps, 80% training subset | overall accuracy 93.57 vs SimCLR 80.41 | not seen | - | [P] [MDPI](https://www.mdpi.com/1424-8220/25/4/1272) |

- On accuracy metrics: the "none" class is about 85% of labeled maps, so high accuracy figures say little about minority classes; WaFixMatch and ClimEx both choose macro F1 for this reason — [WaFixMatch](https://doi.org/10.1109/access.2024.3522180), [ClimEx](https://doi.org/10.1109/access.2026.3659740).
- MAE-based wafer papers exist but only titles/metadata were accessible: [MAE for complex WBM classification, ESWA 2024](https://doi.org/10.1016/j.eswa.2024.123601); [MAE with dynamic multi-loss for few-shot wafer maps, EAAI 2024](https://doi.org/10.1016/j.engappai.2024.109070).
- Other relevant titles found, numbers not accessible: [supervised contrastive learning for wafer maps, EAAI 2023](https://doi.org/10.1016/j.engappai.2023.107154); [CowSSL, open-world contrastive semi-supervised, JIM 2024](https://doi.org/10.1007/s10845-024-02351-0); [auto-augmentation contrastive encoder, JIM 2024](https://doi.org/10.1007/s10845-024-02444-w); [restricted self-supervised + active learning, JIM 2026](https://doi.org/10.1007/s10845-026-02880-w); [WaICL, interpolation contrastive (abstract read), 2024](https://doi.org/10.13088/jiis.2024.30.1.075).

### Inferences
- For a ResNet-18 method at 5% labels, the numbers to be measured against are WaPIRL 0.792, FixMatch 0.803, ClimEx 0.823 and WaFixMatch 0.841. At 1% they are 0.693, 0.705 and 0.727 (WaFixMatch has no 1% result).
- WaPIRL is the only purely self-supervised method with 1/5/10% macro F1 that could be located. The stronger low-label results are semi-supervised, so a pretraining paper will likely be asked to compare with, or combine with, FixMatch-type training.
- The project's `frac=0.05` setting (6,919 labels) nearly matches the 6,918 labels of this family, but the published numbers are only a fair comparison if the split is also 80/10/10 random over all labeled maps and the reported score is test macro F1. Re-running WaPIRL and FixMatch on the project's own split is safer than quoting them.

### Gaps
- The original PDFs of WaPIRL, SWaCo, ITC 2021, ICCAD 2021, the two MAE papers, SupCon (EAAI 2023), CowSSL and the Dual-Head CNN are paywalled; their numbers above are secondhand, reproduced or missing.
- A Czech Technical University thesis that appears to contain WaPIRL results was found but its server reset every connection: [dspace.cvut.cz](https://dspace.cvut.cz/server/api/core/bitstreams/8aca157b-5a43-4254-996c-eac7a783fd8b/content).

## 2. Were from-scratch baselines strong, and which splits were used?

### Takeaway
Generally no: the reported supervised baselines at 5% range from 0.629 to 0.790 macro F1 under the same protocol, so the claimed gain depends mostly on which baseline is chosen. The main few-label papers use random splits; no lot-wise split was found in any self- or semi-supervised few-label paper read here.

### Cited Findings

**Table 2. Gain over supervised training, same protocol family (macro F1)**

| Labels | WaPIRL ResNet-18 vs supervised ResNet-18 (WaFixMatch table) | WaPIRL ResNet-18 vs CNN-WDI | WaPIRL VGG16 vs CNN-WDI | WaFixMatch ResNet-18 vs supervised ResNet-18 |
|---|---|---|---|---|
| 1% | not reported | +6.3 pp | +11.1 pp | not reported |
| 5% | +13.3 pp | **+0.2 pp** | +2.5 pp | +18.2 pp |
| 10% | +14.0 to +14.6 pp | **-1.8 pp** | 0.0 pp | +17.5 pp |

- Computed from [WaPIRL Table III reproduction](https://dmqa.korea.ac.kr/uploads/seminar/20201120_Self_Supervised_Representation_Learning_Seokho.pdf) and [WaFixMatch Table 3](https://doi.org/10.1109/access.2024.3522180).
- Within WaFixMatch, changing only the supervised backbone moves the 5% score from 0.629 (ResNet-50) to 0.714 (DenseNet-121) [P] — [WaFixMatch Tables 3, 5, 6](https://doi.org/10.1109/access.2024.3522180).
- WaFixMatch tuned its own method with Hyperband (70 iterations) and reports SDs only for itself; it states that supervised and WaPIRL results "were consistent with the findings reported in their studies" [P] — [WaFixMatch](https://doi.org/10.1109/access.2024.3522180).
- ClimEx reports **no** supervised from-scratch row; it grid-searches the learning rate, and its WaPIRL comparison row matches the values printed in the WaPIRL table [P] — [ClimEx](https://doi.org/10.1109/access.2026.3659740).
- CLLD's supervised CNN drops from 77.90 at 20% labels to 74.20 at 50% labels, a sign of an unstable baseline [P] — [CLLD Table I](https://par.nsf.gov/servlets/purl/10521458).
- The SSL benchmark thesis explicitly omits linear evaluation and fine-tuning, so it has no from-scratch comparison [P] — [thesis, section 4.1](https://github.com/faris-k/self-supervised-wafermaps/blob/master/reports/MS_Thesis_Public.pdf).

Splits:
- **WaPIRL code**: pools all labeled maps (original train and test flags together) and calls `train_test_split` with class stratification and a fixed random state, 80/10/10. No lot grouping was seen in the split code [P, code] — [process_wm811k.py](https://github.com/hgkahng/WaPIRL/blob/master/process_wm811k.py).
- **ClimEx**: "80% for training, 10% for validation, and 10% for testing" [P] — [ClimEx](https://doi.org/10.1109/access.2026.3659740). **WaFixMatch**: "we adhered to the evaluation protocol presented by" WaPIRL [P] — [WaFixMatch](https://doi.org/10.1109/access.2024.3522180).
- **CLLD**: uses 54,355 labeled maps [P] — [CLLD](https://par.nsf.gov/servlets/purl/10521458); that is the size of the dataset's original "training" set, while the original "test" set has 118,595 [P] — [thesis, section 3.1](https://github.com/faris-k/self-supervised-wafermaps/blob/master/reports/MS_Thesis_Public.pdf).
- The original train and test sets have very different class mixes: "none" is 0.676 of train and 0.933 of test [P] — [thesis Table 1](https://github.com/faris-k/self-supervised-wafermaps/blob/master/reports/MS_Thesis_Public.pdf).
- **Leakage evidence**: a 2026 preprint found the original train/test split is lot-disjoint but that "we found exact wafer maps present in both the test and train sets" [P] — [arXiv 2611.31292](https://arxiv.org/abs/2611.31292).
- **Shortcut evidence**: the same preprint gets macro F1 0.3829 from die layout alone (no defect information) versus 0.8563 from full maps, on 8 defect classes with lot- and duplicate-disjoint folds and 3 seeds [P] — [arXiv 2611.31292](https://arxiv.org/abs/2611.31292).
- A supervised (not SSL) 2026 paper uses a lot-group split because a random split "would allow the model to exploit lot-specific defect patterns shared between training and test samples, inflating apparent test performance" [P] — [arXiv 2605.14255](https://arxiv.org/abs/2605.14255).

### Inferences
- A paper that shows a pretraining gain over a well-tuned from-scratch model, with several seeds and a lot-disjoint split, would be methodologically stronger than every few-label wafer paper read here. That can be a contribution in itself.
- The flip side: a tuned baseline shrinks the visible gain. WaPIRL ResNet-18's gain at 5% is +13.3 pp against one baseline and +0.2 pp against another. A small honest gain over a strong baseline should be presented with this table beside it.
- Reported seed noise is 0.004-0.022 at 5% and up to 0.04 at 1%. Gains under roughly 1-2 pp need many seeds and paired tests.

### Gaps
- No paper was found that reports the same self-supervised method under both random and lot-wise splits, so the size of split inflation for pretraining gains is unknown.
- Tuning effort for the supervised rows in WaPIRL and WaFixMatch could not be verified.

## 3. Has anyone used synthetic defect patterns, or a (same wafer without / with injected defect) pair?

### Takeaway
**No wafer-map paper was found that pairs the same wafer with and without an injected synthetic defect for representation learning.** The nearest threat is CLLD's IW-DA (ITC 2023), which overlays two real wafers and constrains the embedding of the result. Rule-based synthetic wafer patterns themselves are not new (used for supervised training since 2018), so novelty can only rest on the paired use, not on the generator.

### Cited Findings

**Closest prior work, ranked by threat to novelty**

1. **CLLD / IW-DA, ITC 2023 [P]** — synthesized wafers inside contrastive pretraining.
   - "IW-DA is equivalent to a 'logic or' operation that preserves the bad die patterns from both wafer maps." — [CLLD](https://par.nsf.gov/servlets/purl/10521458)
   - "The IW-DA loss ... constrains the representation of the synthesized wafer pattern to the middle point between the two original maps in the feature space". — [CLLD](https://par.nsf.gov/servlets/purl/10521458)
   - It adds negative terms between the synthesized map and "all other instances in the batch". — [CLLD](https://par.nsf.gov/servlets/purl/10521458)
   - Difference from an injected-defect pair: both inputs are real wafers drawn at random from the batch; there is no rule-based generator, no designated clean twin, and the target is a midpoint rather than separating or explaining the added defect.
2. **Procedural synthetic pretraining, Applied Sciences, Nov 2026 [P]** — ImageNet to synthetic to real, tested on three public surface-defect sets and an optical (not bin-map) wafer collection.
   - "synthetic pretraining did not improve the fine-tuned classifier on any collection." — [Kim & Kim](https://doi.org/10.3390/app162311816)
   - "Frozen readouts favored synthetic features on NEU and MVTec-FS without a corresponding fine-tuning gain." — [Kim & Kim](https://doi.org/10.3390/app162311816)
   - This is supervised pretraining on synthetic class labels, not a paired or contrastive method, but it is recent negative evidence that reviewers may raise.
3. **CutPaste, 2021 (not wafer maps)** — trains on normal images versus the same type of image with a pasted patch, for anomaly detection. This is the general-vision origin of "normal versus artificially defected" learning and must be cited — [arXiv 2104.04015](https://arxiv.org/abs/2104.04015).
4. **Nakazawa & Kulkarni, IEEE TSM 2018 [A]** — 28,600 synthetic wafer maps in 22 classes; "by using only synthetic data for network training, real wafer maps can be classified with high accuracy" — [DOI](https://doi.org/10.1109/tsm.2018.2795466).
5. **Nakazawa & Kulkarni, IEEE TSM 2019 [A]** — "Using a defect pattern generation model, we create synthetic wafer maps for 8 basis defect patterns"; models trained only on these "can detect unseen defect patterns from real wafer maps" — [DOI](https://doi.org/10.1109/tsm.2019.2897690).
6. **Alqudah et al., Computers in Industry 2023** — title: "A systemic comparison between using augmented data and synthetic data as means of enhancing wafermap defect classification". Described by a later paper as a "Synthetic source before real data" study using synthetic wafer maps [2nd] — [paper](https://doi.org/10.1016/j.compind.2022.103809), [description in Kim & Kim Table 1](https://doi.org/10.3390/app162311816). **Full text was not accessible; this must be read before claiming to be first at synthetic-to-real pretraining on wafer maps.**
7. **SWED, Intel et al., arXiv 2025 [P]** — 1,800 procedurally drawn maps in the 9 WM-811K classes: "localized circular clusters (disk), ring patterns (defined by radial bounds), scratches (thickened lines via line_aa and binary_dilation)". Used to validate clustering and transfer, not as pretraining pairs — [arXiv 2505.03848](https://arxiv.org/abs/2505.03848).
8. **U-Net on rule-based synthetic maps, JJAP 2026 [A]** — "trained entirely on programmatically generated, rule-based synthetic data", with linear and curved traces; segmentation of unpatterned-wafer inspection maps — [DOI](https://doi.org/10.35848/1347-4065/ae3323).
9. **TDA paper, arXiv 2022 [P]** — simulated five pattern types; scratches are drawn from y = kx^2 with random rotation. Supervised only, simulated data only — [arXiv 2209.08945](https://arxiv.org/abs/2209.08945).
10. **Multisite-probe synthetic training, ITC 2025 [A]** — "a synthetic data augmented training method" for probe-specific patterns, supervised — [DOI](https://doi.org/10.1109/itc58126.2025.00077).
11. **One-shot wafer retrieval, IEEE TSM 2021 [A]** — unknown-pattern wafers "are generated by morphology transformation" to train a similarity model — [DOI](https://doi.org/10.1109/tsm.2021.3123290).

- Learned generators for minority classes are common but are used for oversampling rather than pretraining pairs, e.g. [DCGAN + capsule network, IEEE TSM 2021](https://doi.org/10.1109/tsm.2021.3134625) and [conditional GAN, Applied Sciences 2026](https://www.mdpi.com/2076-3417/17/1/104).

**Search coverage for the paired-injection question.** Web searches combined wafer map / wafer bin map with: synthetic, injected, defect-free or normal wafer, CutPaste, contrastive pair, pretext task, simulated, rule-based, scratch, ring. OpenAlex searches covered "wafer map" + CutPaste, "synthetic defect" + "normal wafer" + contrastive, "hard negative", "defect injection", and simulated-data pretraining. An arXiv listing of wafer-map titles was also scanned. None returned a paired same-wafer injection method; one web summary also stated it "found no direct evidence for an injected-scratch, predict-the-injection pretext task on wafer maps".

### Inferences
- Defensible claim: "to our knowledge, the first wafer-map pretraining that uses pairs of the same unlabeled wafer with and without a rule-based injected defect". Not defensible: "first to use synthetic defect patterns on wafer maps" or "first to synthesize wafers inside contrastive learning".
- If CLLD's second wafer happens to be a nearly clean "none" map, its OR overlay is almost the same operation as injecting a defect into that wafer. A direct ablation against an IW-DA-style midpoint loss would answer this objection.
- Because the 2026 procedural-pretraining paper found frozen-feature gains that vanished after fine-tuning, results should be reported for full fine-tuning, with a control such as shuffled or non-defect-shaped injections.

### Gaps
- Absence of evidence only: paywalled full texts (especially Alqudah 2023, SWaCo, the MAE papers, CowSSL, SupCon EAAI 2023, ITC 2021) could contain a similar trick not visible in titles or abstracts. Chinese- and Korean-language papers and patents were not searched systematically.

## 4. Has anyone used VICReg or Barlow Twins on wafer maps?

### Takeaway
Yes. A 2023 University of Utah MS thesis with public code ran both on WM-811K, so "first VICReg / Barlow Twins on wafer maps" is not a valid claim. No peer-reviewed wafer paper using either was found.

### Cited Findings
- The thesis (repository `self-supervised-wafermaps`) lists "Redundancy Reduction: Barlow Twins, VICReg" among its frameworks, all with ResNet-18, 150 epochs, batch size 64 [P] — [thesis PDF](https://github.com/faris-k/self-supervised-wafermaps/blob/master/reports/MS_Thesis_Public.pdf).
- Its k-NN (k=5) results, max macro accuracy / macro F1 in % [P] — [thesis Table 2](https://github.com/faris-k/self-supervised-wafermaps/blob/master/reports/MS_Thesis_Public.pdf):

| Framework | Backbone | Macro acc. | Macro F1 |
|---|---|---|---|
| BYOL | ResNet-18 | 76.7 | **78.2** |
| SwAV | ResNet-18 | 74.2 | 75.8 |
| MoCo | ResNet-18 | 73.6 | 75.0 |
| DCLW | ResNet-18 | 73.2 | 75.0 |
| **Barlow Twins** | ResNet-18 | 72.3 | 74.8 |
| **VICReg** | ResNet-18 | 72.5 | 73.6 |
| MSN | ViT-S/16 | 71.6 | 72.7 |
| PMSN | ViT-S/16 | 71.1 | 72.2 |
| DINO | ResNet-18 | 70.0 | 71.5 |
| SimCLR | ResNet-18 | 70.1 | 71.0 |
| DINO | ViT-S/16 | 69.0 | 70.7 |
| MAE | ViT-B/32 | 69.7 | 69.4 |
| FastSiam (collapsed) | ResNet-18 | 33.5 | 34.5 |
| SimSiam (collapsed) | ResNet-18 | 31.2 | 31.2 |
| SimMIM (did not learn) | ViT-B/32 | 18.5 | 15.9 |

- Caveats: scores are the maximum over 150 epochs on the validation set, on a 62,248-map subset that keeps only part of the "none" maps, using all training labels for k-NN voting. They cannot be compared with fine-tuned 1-10% results [P] — [thesis, sections 3.1 and 3.3](https://github.com/faris-k/self-supervised-wafermaps/blob/master/reports/MS_Thesis_Public.pdf).
- The thesis reports that SimSiam and FastSiam collapsed on wafer maps and says VICReg-type methods should most consistently avoid collapse [P] — [thesis, section 4.1](https://github.com/faris-k/self-supervised-wafermaps/blob/master/reports/MS_Thesis_Public.pdf).
- OpenAlex full-text searches for "wafer bin map" + VICReg returned nothing, and "wafer map" + "Barlow Twins" returned only general SSL reviews, e.g. [this one](https://doi.org/10.3390/math12050758).

### Inferences
- VICReg should be described as an existing, already-tested component. A paper built on it must show that plain VICReg is beaten under the same conditions.
- BYOL was the strongest framework in that benchmark, so it is a sensible additional baseline.

### Gaps
- The table above was checked by eye against the rendered thesis page. No fine-tuned few-label (1-10%) macro F1 for VICReg or Barlow Twins on wafer maps was found anywhere.

## 5. Which works focus on Scratch?

### Takeaway
Scratch is widely reported as one of the hardest classes, but no self-supervised paper that targets it was found. Scratch-specific work is image processing, capsule reconstruction, or supervised detection on synthetic scratches.

### Cited Findings

**Scratch-specific methods**
- Hidden scratch projection, five-phase image enhancement: higher than 89% recognition for scratch/line patterns [A] — [IEEE TSM 2020](https://doi.org/10.1109/tsm.2020.3040998).
- Scratch reconstruction with the Hough transform, no learned model; states that scratch recognition "is among the lowest in all patterns even if the overall accuracy is high" [A] — [IEEE TSM 2022](https://doi.org/10.1109/tsm.2022.3146857).
- CapsNet with improved scratch reconstruction, tested on a synthesized high-resolution set; F1 98.1% on MixedWM38 with supervision [A] — [IEEE Access 2025](https://doi.org/10.1109/access.2025.3621299).
- YOLO models trained only on domain-randomized synthetic scratches and tested on real optical wafer images (not bin maps); seen in search summaries only — [Springer 2026](https://link.springer.com/article/10.1007/s41060-026-01034-8).

**Scratch results in few-label or self-supervised papers (different metrics, not comparable)**

| Paper | Setting | Scratch result | Evidence |
|---|---|---|---|
| CLLD | 10% labels | class accuracy 88.87 vs 82.33 for Hu et al.; only 54 Scratch test maps | [P] [CLLD Tables II-III](https://par.nsf.gov/servlets/purl/10521458) |
| Mean Teacher paper | 10% labels | F1: baseline 64.72, Mean Teacher 67.27, SupCon 94.55, combined 79.41 | [P] [arXiv 2411.18533](https://arxiv.org/abs/2411.18533) |
| TripletMatch | full labels, no "none" class | class accuracy: autoencoder oversampling 47.3, FixMatch 70.7, TripletMatch 77.9 | [P] [IEEE Access](https://doi.org/10.1109/access.2024.3510681) |
| MoCo few-shot | full labels, 60/40 | F1 0.894 (ICCAD 2021 method 0.565, DAC 2020 method 0.176) | [P] [MDPI Table 2](https://www.mdpi.com/2076-3417/13/10/5894) |
| DINOv2 | Scratch withheld from training | recall 30.6% at 1 shot, 52.1% at 20 shots | [P] [IEEE Access 2026](https://doi.org/10.1109/access.2026.3722981) |

- The SSL benchmark thesis finds Scratch features lie close to Center, Edge-Loc, Loc and None, and lists Edge-Loc, Loc and Scratch as the classes k-NN mislabels most [P] — [thesis, section 4.1](https://github.com/faris-k/self-supervised-wafermaps/blob/master/reports/MS_Thesis_Public.pdf).
- The MoCo paper says Scratch and Loc are often confused because both may appear on one wafer that carries a single label [P] — [MDPI](https://www.mdpi.com/2076-3417/13/10/5894).
- WaPIRL, WaFixMatch and ClimEx: no per-class Scratch F1 at 1-10% labels was seen in the material read — [WaFixMatch](https://doi.org/10.1109/access.2024.3522180), [ClimEx](https://doi.org/10.1109/access.2026.3659740).

### Inferences
- Reporting Scratch F1 together with both error directions (Scratch to none, none to Scratch) at 1-10% labels would fill a real reporting gap.
- The SupCon Scratch F1 of 94.55 in the Mean Teacher paper falls to 79.41 when Mean Teacher is added. With no reported seeds and resampled data, it should not be treated as a target.

### Gaps
- No published Scratch F1 was found under the 80/10/10 macro-F1 protocol at 1, 5 or 10% labels.

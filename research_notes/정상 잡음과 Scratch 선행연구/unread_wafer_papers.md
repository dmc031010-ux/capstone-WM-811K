# Previously unopened wafer-map papers: what they really do (checked 2026-12-27)

Ideas compared: **A** = same-wafer pair, with vs. without a synthetic rule-based defect, pushed apart in pretraining. **B** = line-like benign clutter (short stubs, sparse collinear dots, dashed scan lines) added to NORMAL wafers, with invariance taught. **C** = masked max pooling of a CNN feature map in 3 concentric zones.

Access tags: [FULL] full text read; [CODE] authors' public code read; [ABS] abstract only; [SNIP] search-engine snippet of a page that could not be opened, or a third-party description (weak); [NONE] not accessible.

## 1. Overall: do any of these papers already cover A, B or C?

### Takeaway
No evidence of A, B or C was found in anything readable, but only the graph contrastive paper was read in full; WaPIRL was checked through its code. For the other closed papers the correct status is "unknown", not "no". One correction matters: **SSRN 7011192 is not a wafer-map paper.** It is still relevant to A as a general industrial-inspection method.

### Cited Findings

| Paper | Access | A | B | C | Reported data and score |
|---|---|---|---|---|---|
| SSRN 7011192, Contrastive Patch Learning | [ABS] | **Partly**: synthetic defects help build positive/negative pairs. Same-image pairing not stated | Not mentioned | Not mentioned | MVTec AD, VisA; no wafers |
| Alqudah 2023 | title + [SNIP] | No sign: feature-based classifiers, not contrastive pretraining | Unknown | Unlikely (handcrafted features), not verified | Scores not found |
| PolarGNet 2026 | [ABS] | Not mentioned | Not mentioned | **Related**: radial-angular soft zones on graph nodes; pooling operator unknown | WM-811K, 97.18% acc, 94.93% macro-F1 |
| RDConv 2025 | [ABS] | Not mentioned | Not mentioned | Related motivation, but a convolution module | WM-811K 8 classes, 96.41% acc |
| PolarWaferNet 2026 | [ABS] + README [SNIP] | No: consistency between two subsampled views | No: missing dies, not added clutter | Not indicated: invariant pooling with a mask and gate | WM-811K, MixedWM38; gains only |
| SWaCo 2023 | [ABS] | Not mentioned; negatives are other wafers | Unknown: "proper data augmentation" is not listed | Not mentioned | WM-811K; no number in abstract |
| WaPIRL 2021 | [ABS] + [CODE] + 2 slides showing its Fig. 1, Fig. 2, Table III | **No** | **No**: random per-die noise only | No zone pooling seen in the code read | 5% labels: 0.792 (ResNet-18), 0.815 (VGG16) macro F1 |
| MAE, ESWA 2024 | [SNIP] | No sign: reconstruction | Unknown | Unknown | No score found |
| MAE few-shot, EAAI 2024 | [SNIP] | No sign: reconstruction | Unknown | Unknown | No score found |
| Graph contrastive, JIM 2026 | **[FULL]** + partial [CODE] | **No** | **No** | **No**: global mean pooling | 98.6% acc, 0.975 macro F1, Scratch F1 0.972 (see warnings) |

Sources are given in each paper's section below.

### Inferences
- Idea A is closest to SSRN 7011192 among this list. A claim such as "first to use synthetic defects to form negative pairs" is unsafe across industrial inspection. A wafer-specific, same-wafer counterfactual pair claim is not contradicted by anything read here.
- Idea B has no match found in this list. The nearest is WaPIRL's random die noise, which is a useful control: random noise vs. line-like clutter.
- For idea C, PolarGNet remains the main risk and is still unread.

### Gaps
- PolarGNet, RDConv, SWaCo, Alqudah and both MAE papers have no legal open full text that could be located. OpenAlex marks each as closed access.

## 2. SSRN 7011192: does it make synthetic-defect positive/negative pairs on wafer maps?

### Takeaway
[ABS] It makes such pairs, but on **industrial surface images, not wafer maps**. It is an unsupervised anomaly-detection method. Any earlier note or summary calling it a wafer paper should be corrected.

### Cited Findings
- Title: "Self-Supervised Contrastive Learning for Unsupervised Anomaly Detection in Industrial Surface Inspection", 2026; the method is named Contrastive Patch Learning (CPL) — [Crossref record](https://api.crossref.org/works/10.2139/ssrn.7011192)
- Key sentence: "CPL leverages carefully designed data augmentation strategies tailored for surface textures, including geometric transformations, color jittering, and synthetic defect simulation, to construct positive and negative sample pairs." — [Crossref abstract](https://api.crossref.org/works/10.2139/ssrn.7011192)
- Network: "A dual-encoder architecture with momentum update is employed to learn robust, domain-specific feature representations from normal samples only." It adds "a patch-level contrastive objective". — [Crossref abstract](https://api.crossref.org/works/10.2139/ssrn.7011192)
- Scores on MVTec AD: image AUROC 98.7%, pixel AUROC 97.3%, said to beat CutPaste and CS-Flow. VisA is used as a second dataset. The abstract says ablations exist but gives no numbers — [Crossref abstract](https://api.crossref.org/works/10.2139/ssrn.7011192)

### Inferences
- The wording fits "clean view = positive, synthetic-defect view = negative", which overlaps the principle of A. This reading is likely but not confirmed; the abstract does not say whether the negative comes from the same image.
- Visible differences from A: natural texture images, patch-level loss, anomaly detection rather than low-label classification, normal samples only.
- No sign of B in the abstract: harmless clutter is not mentioned.

### Gaps
- The PDF appears to be free on SSRN (OpenAlex tags it green open access), but SSRN returned 403 to automated access and this was not worked around. **The user can probably download it in a normal browser.**
- To check: which image the defect is pasted on; whether the defect-free twin is the positive; loss formula; synthesis rules; ablation of synthetic defects.

## 3. Alqudah et al. 2023: synthetic vs. augmented wafer maps

### Takeaway
[title + SNIP] It compares synthetic and augmented wafer maps as extra data for classifiers on 59 handcrafted features, mainly an SVM. Nothing points to contrastive pretraining. It is prior art for "rule/model-based synthetic wafer defects", not visibly for A, B or C.

### Cited Findings
- No abstract is available in the open databases checked — [OpenAlex](https://openalex.org/W4309709748), [Semantic Scholar](https://www.semanticscholar.org/paper/205f11907f196cba9a59a4456de250927bc16176)
- Later paper: "Alqudah et al. (2023) have utilized 59 feature bases in total (Density, radon, and geometry-based features)." The same paper names it among studies that "ignored" the "none" class to avoid extra preprocessing [third-party] — [J. Intell. Manuf. 2024](https://doi.org/10.1007/s10845-024-02377-4), text read through Semantic Scholar citation contexts
- Later paper: it "used synthetic data generated through parametric models to improve wafermap defect classification" [third-party] — [IJGI 2025](https://doi.org/10.3390/ijgi14120481)
- Search snippets of the publisher page: an SVM (one-vs-one) identifies the class; 59 features are extracted; synthetic data comes from mathematical models that mimic how defects arise in manufacturing; other classifiers are used to check whether the SVM result generalises [SNIP] — [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0166361522002056)

### Inferences
- If the "none" class was indeed dropped, the paper cannot study none-vs-Scratch confusion, which is the target of B. This rests on one third-party sentence.

### Gaps
- Scores, Scratch results, dataset split, label fractions, the synthesis rules (including how a scratch is drawn) and the final verdict on synthetic vs. augmented data were not found.
- Warning: a search summary attached "28,600 synthetic maps, 22 classes, 98.2%" to this query. It could not be tied to this paper, and 98.2% matches the figure other papers cite for [Nakazawa and Kulkarni 2018](https://repositorio.iscte-iul.pt/handle/10071/37789). Do not cite it for Alqudah.
- A search summary also mentioned a Poisson assumption, but a second search did not confirm it.

## 4. PolarGNet (IEEE GTSD 2026)

### Takeaway
[ABS] The closest work to C in motivation. It pools **graph nodes** into **radial-angular** zones with soft assignment. Whether it uses max, mean or sum is still unknown.

### Cited Findings
- "To capture the polar defect distribution that position-blind pooling discards, we introduce a 2D Soft Polar Readout that aggregates node representations into radial-angular zones, directly encoding cues that separate spatially confusable patterns such as Edge-Ring versus Edge-Loc." — [IEEE DOI, abstract via OpenAlex](https://doi.org/10.1109/gtsd70918.2026.11722454)
- It "models each die as a node with spatial adjacency edges" and adds "Fourier angular node features and domain-specific graph-level descriptors for defect density and spatial entropy" — [same abstract](https://doi.org/10.1109/gtsd70918.2026.11722454)
- WM-811K: 97.18% accuracy, 94.93% macro-F1, "outperforming all evaluated CNN and GNN baselines" — [same abstract](https://doi.org/10.1109/gtsd70918.2026.11722454)
- The first author's page links only to IEEE Xplore; it lists no PDF, preprint, code or slides — [author page](https://thnhdatle.github.io/publications/)

### Inferences
- Neither A nor B is hinted at: the abstract describes no pretraining and no synthetic data.
- Differences of C that hold from the abstract alone: CNN map instead of graph nodes; radial-only instead of radial-angular; hard instead of soft zones. "Max" cannot yet be claimed as a difference.

### Gaps
- Number of radial/angular bins, zone formula, pooling operator, use of a global branch, readout ablation, class count, split and Scratch scores.

## 5. RDConv, position-aware self-supervised learning (IEEE TIM 2025)

### Takeaway
[ABS] A convolution module that uses die coordinates and distances, inside a self-supervised framework. Not zone pooling as far as the abstract says. The pretext task is unknown.

### Cited Findings
- "we designed an RingDistanceConv (RDConv) module to consider the impact of two types of position information—coordinates and distances—on wafer map defect recognition and proposed the position-aware self-supervised learning framework." — [abstract via Semantic Scholar](https://api.semanticscholar.org/graph/v1/paper/DOI:10.1109/TIM.2025.3606012?fields=title,abstract). This confirms the full module name, which earlier notes had only as a snippet.
- "96.41% on the WM-811K dataset with eight defect classes" (accuracy) — [IEEE DOI](https://doi.org/10.1109/TIM.2025.3606012)
- A later paper describes it as "a radial distance convolution (RDConv) operator" with "domain-specific geometric priors without full supervision", and says it resizes WM-811K to 96 × 96 [third-party] — [HierSlimNet, IEEE TIM 2026](https://doi.org/10.1109/TIM.2026.3742081)
- Another later paper says it uses "spatial priors for contrastive learning tasks" [third-party, vague] — [ICDCA 2026](https://doi.org/10.1109/ICDCA69396.2026.11620263)

### Inferences
- It is a required citation for C because it also builds ring/distance awareness into the network, at the same input size.
- Eight classes probably means "none" is excluded, so it likely reports nothing on none-vs-Scratch confusion. Not confirmed.

### Gaps
- Whether RDConv does any ring-wise averaging or max; augmentations and negatives; backbone; label fractions; per-class scores; ablations.

## 6. PolarWaferNet (SSRN 2026)

### Takeaway
[ABS + README SNIP] A rotation/flip-equivariant network for wafer maps with missing dies. Its training pair is two subsampled views of one wafer pulled together. That is not A, B or C.

### Cited Findings
- "The layer evaluates continuous polar kernels under the order-16 dihedral group D8, normalizes aggregation by observed die mass, and uses a reliability-gated invariant readout for incomplete observations." — [Crossref abstract](https://api.crossref.org/works/10.2139/ssrn.7291464)
- "two independently subsampled probe views of the same wafer must produce consistent class distributions and yield estimates" — [Crossref abstract](https://api.crossref.org/works/10.2139/ssrn.7291464)
- Evaluation: "identity-grouped splits, matched training budgets, five fixed random seeds, claim-specific stress tests, and paired bootstrap confidence intervals" — [Crossref abstract](https://api.crossref.org/works/10.2139/ssrn.7291464)
- Gains in macro-F1 on unseen orientations: +4.38 points (WM-811K) and +4.48 points (MixedWM38) over the best matched symmetry baseline; early-yield error down 0.92 points — [Crossref abstract](https://api.crossref.org/works/10.2139/ssrn.7291464)
- README snippets: "mask normalization and reliability-gated invariant pooling", with ablation flags `no_gate` and `no_normalization`; eight radial bands and eight angular sectors define probe **sampling strata** [SNIP] — [GitHub](https://github.com/Hqa77880011/PolarWaferNet)

### Inferences
- Its radial bands seem to control which dies are observed, not how features are pooled. This comes from a snippet and needs checking.
- Its evaluation design (grouped splits, five seeds, paired bootstrap) is a useful model for reviewer expectations.

### Gaps
- The GitHub repository returned 404 and GitHub search found nothing, so it may now be private or deleted. The SSRN PDF is tagged open access but SSRN refused automated access. **The user can probably download it in a browser.**
- Absolute scores, Scratch scores and label fractions are not in the abstract.

## 7. SWaCo (IEEE TSM 2023) and WaPIRL (IEEE TSM 2021)

### Takeaway
WaPIRL does neither A nor B: its negatives are other wafers drawn from a memory bank, and its noise is random die flipping. SWaCo is label-aware contrastive learning; its augmentation list remains unread.

### Cited Findings

**WaPIRL** (paper itself closed; code read)
- Positive pair = plain resized wafer and one augmented version of the same wafer — [dataset code](https://github.com/hgkahng/WaPIRL/blob/master/datasets/wm811k.py)
- Negatives are sampled at random from the memory bank with the current wafers excluded, so a wafer is never its own negative. Default 5,000 negatives in the task class — [task code](https://github.com/hgkahng/WaPIRL/blob/master/tasks/wapirl.py)
- Five augmentations: crop, cutout, noise, rotation, shift, plus pairwise combinations. No synthetic defect or line-drawing transform is present — [transforms code](https://github.com/hgkahng/WaPIRL/blob/master/datasets/transforms.py)
- Noise detail: each on-wafer die is picked independently with probability 0.05, then reset to pass or fail at random. It has no spatial structure and applies to every wafer, not only normal ones — [transforms code, `MaskedBernoulliNoise`](https://github.com/hgkahng/WaPIRL/blob/master/datasets/transforms.py)
- Default recipe: ResNet-18, 96 × 96 input, crop, 100 epochs, batch 256, temperature 0.07 — [README](https://github.com/hgkahng/WaPIRL)
- Macro F1 (median of ten trials) at 1 / 5 / 10 / 25 / 50 / 100% labels: ResNet-18 0.693 / 0.792 / 0.821 / 0.857 / 0.879 / 0.895; VGG16 0.741 / 0.815 / 0.839 / 0.864 / 0.880 / 0.897. The 5% setting is 6,918 labelled maps — [Table III on slide 41 of an open lab seminar deck](https://dmqa.korea.ac.kr/uploads/seminar/20201120_Self_Supervised_Representation_Learning_Seokho.pdf)
- The same slide shows the five augmentations (Fig. 2) and states that crop worked best — [slide 41](https://dmqa.korea.ac.kr/uploads/seminar/20201120_Self_Supervised_Representation_Learning_Seokho.pdf)

**SWaCo** [ABS]
- "We propose a loss function to utilize label information in the pre-training step"; "The negative labeled examples of the same class as the anchor are used for additional positive examples." — [IEEE DOI](https://doi.org/10.1109/TSM.2023.3280891)
- "we investigate proper data augmentation for WBM self-supervised contrastive learning" — no list is given — [IEEE DOI](https://doi.org/10.1109/TSM.2023.3280891)
- Its aim is safety against out-of-distribution unlabelled wafers; WM-811K only; best "when only a small amount of class information is given" — [IEEE DOI](https://doi.org/10.1109/TSM.2023.3280891)
- Third-party reruns, not SWaCo's own numbers: 87.98% "overall score" in a mixed-type zero-shot study — [J. Intell. Manuf. 2026](https://doi.org/10.1007/s10845-025-02775-2); accuracy 0.92 and F1 0.89 [SNIP] — [Scientific Reports 2026](https://www.nature.com/articles/s41598-026-63373-7)
- The author's page has no PDF or code link — [author page](https://min9kwak.github.io/publication/2023-05-29-stacore-6)

### Inferences
- WaPIRL's random noise is a ready-made control for B. It would show whether *line-like* clutter matters or any noise does.
- In SWaCo the "negative" is a different labelled wafer, so the published abstract does not describe A.

### Gaps
- SWaCo augmentation set, backbone, label fractions, macro F1 and per-class results.
- WaPIRL per-class Scratch scores and the full augmentation-by-label-fraction table.
- The full WaPIRL paper text was not read, so arguments made only in its prose may be missed.

## 8. Wafer masked-autoencoder papers

### Takeaway
[SNIP] Both learn by hiding patches and reconstructing them. Nothing found suggests A, B or C, but neither has an open abstract in the databases checked.

### Cited Findings
- **ESWA 2024** (Wang, Ni, Huang, Chen), "A self-supervised learning framework based on masked autoencoder for complex wafer bin map classification": targets complex maps with mixed bin signatures and several failure areas; its pretraining stage has a "patchMC encoder block" and an MAE block; claims to beat other self-supervised methods [SNIP] — [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0957417424004664)
- **EAAI 2024** (Liang, Zhou, Wang), "Masked autoencoder with dynamic multi-loss adaptation mechanism for few shot wafer map pattern recognition": stage 1 reconstructs masked patches with a smooth-L1 loss; stage 2 combines three losses for few-shot transfer to unseen classes [SNIP] — [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0952197624012284)
- Third-party description of the EAAI paper: "employing a masked autoencoder for unsupervised feature learning and a dynamic multi-loss mechanism to enlarge inter-class differences and minimize intra-class variation" — [J. Intell. Manuf. 2026](https://doi.org/10.1007/s10845-025-02775-2)
- Not relevant despite similar titles: the [ECNU/IWAPS 2023 MAE paper](https://pure.ecnu.edu.cn/en/publications/a-masked-autoencoder-based-approach-for-defect-classification-in-/) uses SEM images, and [arXiv 2504.10021](https://arxiv.org/abs/2504.10021) uses acoustic images of LED solder joints.

### Inferences
- The EAAI task (few-shot, unseen classes) differs from fixed 9-class classification with 5% labels, so its scores would not be directly comparable.

### Gaps
- Mask ratio, backbone, dataset split, label fractions, scores, Scratch results and ablations for both papers.

## 9. Wafer graph contrastive learning (J. Intell. Manuf. 2026)

### Takeaway
[FULL] It does none of A, B or C. Pairs are **different wafers** scored by similarity rules. Its very high scores should not be used as a low-label benchmark, because its released code uses labels during pretraining and does not match the paper's sample count.

### Cited Findings
Text source for all paper quotes: [open-access copy, Iscte repository (CC BY)](https://repositorio.iscte-iul.pt/handle/10071/37789); [DOI](https://doi.org/10.1007/s10845-026-02906-3).

- Pairs: "Pairs with S_total > 0.6 are classified as positive pairs ... while pairs with S_total < 0.3 are negative pairs". S_total = 0.4 spatial correlation + 0.3 defect density + 0.2 structure (Fourier descriptors, Hu moments) + 0.1 same lot or within 2 hours — [paper](https://repositorio.iscte-iul.pt/handle/10071/37789)
- Loss: pull/push margin loss on Euclidean distance, margin 2.0 — [paper](https://repositorio.iscte-iul.pt/handle/10071/37789)
- It argues against random graph augmentation: "such random augmentations may disrupt critical defect patterns in semiconductor wafers" — [paper](https://repositorio.iscte-iul.pt/handle/10071/37789)
- Augmentation is only 90/180/270° rotation and flips. There are no synthetic defects or added clutter. Gaussian noise (σ = 0.1) appears only as a test, with a 1.8% accuracy drop — [paper](https://repositorio.iscte-iul.pt/handle/10071/37789)
- Position enters as node features: coordinates, distance from centre, distance from edge, angle, local density — [paper](https://repositorio.iscte-iul.pt/handle/10071/37789)
- Pooling is a global mean per layer, concatenated; no zones — [model code](https://github.com/irjawais/wafer-gnn-contrastive/blob/HEAD/model.py)
- Model and data: 4-layer graph network, 25 × 25 maps, "30% stratified sample (243,437 wafers)", split 60/20/20 stratified by class; no lot-grouped split is described — [paper](https://repositorio.iscte-iul.pt/handle/10071/37789)
- Scores after fine-tuning (5 runs): 98.6% accuracy, macro F1 0.975. **Scratch F1 0.972 ± 0.006, precision 0.968, recall 0.976**; none F1 0.994 — [paper, Table 5](https://repositorio.iscte-iul.pt/handle/10071/37789)
- Label fraction: 95.7% **accuracy** at 25% labels. No macro F1 or Scratch F1 is given there, and no 1-10% results — [paper](https://repositorio.iscte-iul.pt/handle/10071/37789)
- Ablation of pretraining (accuracy): contrastive 98.6%, reconstruction 94.1%, rotation task 91.8%, random initialisation 85.3% — [paper, Table 6](https://repositorio.iscte-iul.pt/handle/10071/37789)
- MixedWM38 transfer is weak: 42.6% exact-match accuracy, 90.86% bit-wise — [paper, Table 13](https://repositorio.iscte-iul.pt/handle/10071/37789)
- Code vs. paper: the loader drops every wafer without a `failureType` label — [data_loader.py](https://github.com/irjawais/wafer-gnn-contrastive/blob/HEAD/data_loader.py). The pretraining batches use a sampler driven by true labels, and the pretraining loss is weighted by true class frequency — [train.py](https://github.com/irjawais/wafer-gnn-contrastive/blob/HEAD/train.py)

### Inferences
- 243,437 is 30% of all 811,457 maps, but only 172,950 maps in WM-811K carry labels (count taken from the earlier project note `wafer_ssl_prior_work.md`). A fully labelled sample of 243,437 is therefore impossible unless unlabelled maps were counted as "none" or the number is wrong. The paper does not explain this.
- The pretraining is not fully label-free as coded, so "self-supervised" is loose here.
- Accuracy in a mostly "none" set is a weak measure: always answering "none" would already score about 91.5% at the paper's stated 91.5% normal share.

### Gaps
- The code was only searched for pooling, labels, noise and synthesis; it was not run.

## 10. PDFs the user should fetch

### Takeaway
Two SSRN papers are probably free in a normal browser. Seven need a university account; PolarGNet comes first for C, SWaCo and RDConv next.

### Cited Findings

| Priority | Paper | Where | What to check |
|---|---|---|---|
| 1 | SSRN 7011192 (CPL) | **Free, browser**: [SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7011192) | Is the negative the same image plus a synthetic defect? Loss and ablation (A) |
| 2 | PolarGNet | University: [IEEE](https://ieeexplore.ieee.org/document/11722454) | Zone counts, soft weights, max/mean/sum, readout ablation (C) |
| 3 | SWaCo | University: [IEEE](https://ieeexplore.ieee.org/abstract/document/10138110) | Augmentation list and study (B); label fractions; macro F1 |
| 4 | RDConv | University: [DOI](https://doi.org/10.1109/TIM.2025.3606012) | RingDistanceConv formula (C); pretext task and negatives (A) |
| 5 | Alqudah 2023 | University: [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0166361522002056) | How synthetic scratches and background noise are drawn (A, B); "none" class use |
| 6 | WaPIRL | University: [DOI](https://doi.org/10.1109/TSM.2020.3038165) | Noise vs. crop table; Scratch scores |
| 7 | MAE, EAAI 2024 and ESWA 2024 | University: [EAAI](https://www.sciencedirect.com/science/article/abs/pii/S0952197624012284), [ESWA](https://www.sciencedirect.com/science/article/abs/pii/S0957417424004664) | Baseline settings and scores |
| 8 | PolarWaferNet | **Free, browser**: [SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7291464) | Whether the readout uses radial bands (C) |

### Inferences
- Until items 1-5 are read, novelty wording should say "to our knowledge" and name CPL (for A) and PolarGNet and RDConv (for C).

### Gaps
- Springer and Nature article pages returned 503 and ScienceDirect and SSRN returned 403 during this check, so third-party descriptions of closed papers come from citation contexts and search snippets, not from reading those pages.
- Semantic Scholar had no citation-context text from the closed papers' own bodies.

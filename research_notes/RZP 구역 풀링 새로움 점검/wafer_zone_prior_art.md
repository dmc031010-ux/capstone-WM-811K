# Prior art in wafer-map analysis for concentric-zone / radial / polar feature extraction and pooling

Access tags: **[full text]** = paper, README or code text was opened and read in the relevant parts; **[abstract]** = only the abstract; **[snippet]** = only a search summary or a description by another paper. Search date: 2026-12-27.

"Our layer" below = 3 fixed concentric zones on the final CNN map, valid-die mask, max pooling per zone, whole-wafer max + average, separate small linear projection per pooled vector, concatenation.

## Q1. Which wafer-map works are closest, and what is the same or different?

### Takeaway
No wafer paper found does exactly our layer. Two 2026 papers together cover most of the idea: **PolarGNet** pools learned features into radial-angular zones (on a graph network), and **WaferNet** does valid-die-masked max + average pooling on a CNN map at 96x96. A broad claim such as "first to pool learned wafer features by radial zone" is not safe.

### Cited Findings

**Ranked list (closest first)**

| Rank | Work | Access | Same as our layer | Different |
|---|---|---|---|---|
| 1 | PolarGNet (IEEE GTSD, July 2026) | abstract | Learned features aggregated by zone at readout; radial zones; motivated by position-blind pooling; WM-811K | Graph network on dies, not a CNN map; zones are radial **and angular**; "soft" assignment, not fixed hard zones. Pool operator, zone count, mask, projections unknown |
| 2 | WaferNet, "Channel-Attentive DenseNet and Dual Pooling" (ICAISDA 2025 proceedings, published 2026) | full text | Final CNN map; valid-die mask downsampled to map size; masked max + masked average, concatenated; 96x96; 9 classes | No zones; DenseNet-121 (about 7M parameters); one linear classifier, no per-branch projection |
| 3 | Handcrafted descriptors + light CNN (Preprints.org, March 2026, not peer reviewed) | full text | Core/mid/edge radial bands; small CNN (101k); zone information fused with a global CNN vector before the classifier | Zones applied to **raw failing dies**, not CNN features; fail fractions, not max pooling; one shared MLP for all descriptors |
| 4 | Hybrid deep + handcrafted (Scientific Reports 2026; preprint read) | full text of preprint; abstract of final | Concentric rings plus deep features fused; limited-label motivation; compact (64,967 trainable parameters) | 10 equal-area rings on the raw map; density, not max; CNN features not pooled by ring |
| 5 | Position-aware SSL with RDConv (IEEE TIM 2025) | abstract | Learned network made aware of distance and coordinates; self-supervised | Convolution module, not zone pooling |
| 6 | CN122200106A (filed 2026-03-12, published 2026-06-12, pending) | machine-translated full text | Distance-to-centre prior applied to the high-level CNN feature map | Continuous radial attention weight, then strip pooling; no discrete zones |
| 7 | Rotation-invariant features with polar masks (Wang & Chen, IEEE TSM 2019) | abstract | Fixed concentric-pattern masks used for feature extraction | Handcrafted features from the wafer map; also line and arc masks; no CNN map |
| 8 | Fuzzy inference system (Electronics, online Dec 2025) | full text | Three zones centre/donut/edge, normalised by **valid dies** | Raw-die densities and rules |
| 9 | Polar CNNs (Wang 2020; Kim & Kim 2024) | abstract; full text | Radius made explicit to a CNN | Polar change of the **input**, not pooling of the output |
| 10 | Geometry-aware CNN-Mamba (GitHub, student project) | code partly read | Radius/angle encoding and geometry-masked global average pooling of tokens | Radial scan order, no zone pooling |

**Details checked in the sources**

- PolarGNet abstract, verbatim: "To capture the polar defect distribution that position-blind pooling discards, we introduce a 2D Soft Polar Readout that aggregates node representations into radial-angular zones, directly encoding cues that separate spatially confusable patterns such as Edge-Ring versus Edge-Loc." It treats each die as a node and reports 97.18% accuracy and 94.93% macro-F1 on WM-811K. [abstract] — [PolarGNet, IEEE](https://doi.org/10.1109/gtsd70918.2026.11722454), [author publication list](https://thnhdatle.github.io/publications/)
- WaferNet: the binary mask is "down sampled to the feature map resolution using nearest-neighbour interpolation"; masked average divides by the mask sum; masked max sets padded cells to a large negative value; the two are concatenated to 2048 dimensions and passed to one linear layer. The final map is 1024x3x3. [full text] — [WaferNet](https://www.atlantis-press.com/article/126022708.pdf)
- WaferNet's stated reason for adding max: thin defects such as Scratch are sparse, and max "preserves peak evidence that GAP would dilute". This is the same argument we would use. [full text] — [WaferNet](https://www.atlantis-press.com/article/126022708.pdf)
- Handcrafted + light CNN: "zone_core/mid/edge: fraction of failing dies falling in equal-width radial bands", with radius normalised to the wafer. The 8 descriptors go through one MLP to 32 dimensions and are concatenated with a 128-dimensional global-average CNN vector. [full text] — [preprint](https://www.preprints.org/frontend/manuscript/58294126b4c147190b7572b89d2b396a/download_pub)
- Hybrid paper: "The wafer is divided into Nr concentric rings with equal area", Nr = 10, plus 12 angular sectors; edge region is the ring with radius > 0.8R. [full text of preprint] — [Research Square preprint](https://www.researchsquare.com/article/rs-9160636/latest.pdf), [final version, abstract](https://doi.org/10.1038/s41598-026-68884-x)
- RDConv considers "two types of position information - coordinates and distances". [abstract] — [IEEE TIM 2025](https://doi.org/10.1109/TIM.2025.3606012)
- CN122200106A builds a "radial weight map" from the normalised distance of each pixel to the wafer centre, fuses it with a local contrast map into spatial attention, and later uses horizontal/vertical strip pooling. Zones and masks are not mentioned. [full text, machine translation] — [Google Patents](https://patents.google.com/patent/CN122200106A/en), [Patsnap](https://eureka.patsnap.com/patent/CN122200106A)
- Polar masks "aim to extract features of concentric patterns, while line and arc masks are designed to mainly deal with eccentric patterns like scratches". [abstract] — [Wang & Chen 2019](https://doi.org/10.1109/TSM.2019.2944181)
- The GitHub CNN-Mamba project pools as (tokens x mask).sum / mask.sum, i.e. masked average over a circular geometry mask. [code] — [repository](https://github.com/zhiling-00/wafer-defect-classification)

### Inferences
- PolarGNet is the most dangerous comparison because its motivation (position-blind pooling loses radial location) matches ours. A reviewer could call our layer "a CNN, radial-only, hard-zone version of the Soft Polar Readout".
- Our layer drops the angular split. That is a real difference (it keeps zone statistics unchanged under ideal rotation about the centre), but the PolarGNet full text is needed before arguing it.

### Gaps
- **PolarGNet full text is paywalled and was not read.** Must be obtained before any novelty sentence is written: radial/angular bin counts, soft assignment formula, sum/mean/max, global branch, readout ablation.
- RDConv full text not read: it could contain ring-wise operations. The module is called "RingDistanceConv" only in a [search snippet](https://ui.adsabs.harvard.edu/abs/2025ITIM...74T6012Y/abstract); the abstract says "RDConv".
- PolarWaferNet (SSRN 2026, "dihedral-equivariant neural fields") exists, but the download was blocked. A [search summary of its GitHub page](https://github.com/Hqa77880011/PolarWaferNet) mentions polar encoding and a group field; no pooling detail could be confirmed. [snippet] — [SSRN](https://doi.org/10.2139/ssrn.7291464)

## Q2. How do handcrafted zonal features define their regions?

### Takeaway
Splitting a wafer into concentric zones is old, standard practice (patents, yield tools, handcrafted features). The well-known 13-region WM-811K feature, however, is **not** concentric in the public code: it is a 5x5-style grid with 9 inner blocks and 4 edge strips.

### Cited Findings
- 13 regions, secondary description: "divided into 9 central areas and 4 peripheral (or edge) areas". [full text of the citing paper] — [arXiv 2411.11029](https://arxiv.org/pdf/2411.11029)
- 13 regions, second description: "dividing the wafer map into 13 not-overlapped regions and then computing fail density of each region", with 40 Radon and 6 geometry features (59 in total). [full text] — [CEUR Vol-3923](https://ceur-ws.org/Vol-3923/Paper_2.pdf)
- 13 regions, public code: rows and columns are cut in fifths; reg1-reg4 are the full top, right, bottom and left strips; reg5-reg13 are the 3x3 inner blocks. In this code the four strips overlap at the corners, and density is divided by the whole rectangle size, not by valid dies. [code] — [preprocess.py](https://github.com/DMkelllog/Wafer_map_pattern_classification_with_MFE_and_CNN)
- Wu, Jang & Chen 2015 itself: the abstract only says "a set of novel rotation- and scale-invariant features". [abstract] — [IEEE TSM](https://doi.org/10.1109/TSM.2014.2364237)
- Voting ensemble (Saqlain et al. 2019) uses density, geometry and Radon features. [abstract] — [IEEE TSM](https://doi.org/10.1109/TSM.2019.2904306)
- US7211450: four ways of zoning a wafer, including "four ring zones 401 to 404", with yield calculated per zone. [full text] — [Google Patents](https://patents.google.com/patent/US7211450B2/en)
- US7415386 suggests concentric rings for near-circular fail patterns. [snippet] — [USPTO](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/7415386)
- A 2012 paper uses a "zone ratio approach" with Hough transforms to separate solid-circle and ring-like clusters. [abstract] — [IEEE TCPMT](https://doi.org/10.1109/tcpmt.2012.2215327)
- Fuzzy system 2025: centre zone radius <= 4, donut zone 3 < radius <= 8, edge zone 10 < radius <= 14 (die units), each as defective dies over valid dies. The bands overlap slightly and leave a gap at 8-10. [full text] — [Electronics 15(1):130](https://doi.org/10.3390/electronics15010130)
- Morphology-aware ambiguity paper 2026: ten equal-width radial bins, twelve 30-degree edge sectors, plus shape scalars. [full text] — [arXiv 2609.21866](https://arxiv.org/pdf/2609.21866)
- Kang & Kang 2021 stack a handcrafted-feature model with a CNN, combining their **probability outputs**, not feature maps. [README] — [code](https://github.com/DMkelllog/WMPC_Stacking_TF2), [paper](https://doi.org/10.1016/j.compind.2021.103450)

### Inferences
- We should not write that the 13-region features are "concentric zones". "Fixed zonal densities on the raw map" is accurate.
- No source found uses our exact cut points (0.45, 0.75). These are design choices that need a sensitivity check, not a novelty point.

### Gaps
- The 2015 paper's own region figure was not accessible, so the 9 + 4 layout rests on secondary text and third-party code.
- 1990s yield-analysis papers were not opened; the pre-2010 evidence here is one patent read in full text and one seen only as a snippet.

## Q3. Does any deep wafer paper pool a CNN feature map by concentric annulus?

### Takeaway
**None found that does this on a CNN feature map.** The nearest are PolarGNet (graph node features, radial-angular zones) and WaferNet (CNN map, mask, no zones). This is absence of evidence from open sources, not proof.

### Cited Findings
- Polar input, Wang 2020: uses "polar mapping before the training of CNN to transform the circular wafer map into a matrix", with rotation augmentation. [abstract] — [QREI](https://doi.org/10.1002/qre.2627)
- Polar input, Kim & Kim 2024: counts defective dies in 7 angular x 7 radial blocks (radius 0-14 in steps of 2) and feeds the 7x7 array to a CNN; the zoning is before the network. [full text] — [Electronics 13(7):1360](https://www.mdpi.com/2079-9292/13/7/1360)
- Rotation/flip invariance through a Radon transform plus kernel flip, not radial pooling. [abstract/search text] — [Scientific Reports 2023](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10199043/)
- Kang 2020 "rotation-invariant" CNN is based on rotation augmentation, not a polar layer. [abstract] — [IEEE Access](https://doi.org/10.1109/ACCESS.2020.3024603)
- Radial input channels: a repository linked to a journal submission uses 7 channels, including normalised radial distance, cos/sin of azimuth and "ring-level failure density (16 radial bins)". Its ResNeXt-50 backbone ends in ordinary **global average pooling**. [README] — [repository](https://github.com/chengy233400/wafer-map-defect-recognition)
- Position attention: a "feature-map-specific direction mapping module" amplifies defect-cluster position. [abstract] — [Machines 2022](https://doi.org/10.3390/machines10020146)
- Spatial pyramid pooling has been used on wafer maps (multi-scale fusion + attention SPP). [title only] — [J. Intell. Manuf. 2023](https://doi.org/10.1007/s10845-023-02231-z)
- Valid-die mask, other uses: a 2026 paper builds topological features only on the mask and gives a CNN a two-channel input (mask + defects). [full text, relevant parts] — [Mathematics 14(22):4139](https://www.mdpi.com/2227-7390/14/22/4139)

**Searches that found nothing relevant**
- Web: "ring / radial / annular / zone / concentric pooling" with wafer bin map CNN; "wafer transformer polar / ring / radial tokens"; "CoordConv wafer map"; graph network with radial-zone readout (did not even surface PolarGNet's text); Chinese query on ring pooling / radial partition of feature maps; Korean query on concentric-zone / polar pooling.
- OpenAlex: "wafer map" with "ring pooling" (1 irrelevant hit), "radial pooling" (0), "zone pooling" (0), "CoordConv" (1 irrelevant hit), "concentric zones" + convolutional (1 irrelevant hit). "Masked pooling" gave WaferNet and the hybrid paper.
- arXiv: abstracts with wafer + map + radial/polar/zone/annular gave only the two 2026 papers cited here (2611.31292, 2609.21866).
- GitHub code search: wafer with ring_pool / zone_pool / radial_pool / RadialPool / ZonePool, "radial_mask", and WM-811K with ring/zone/radial/annular pooling returned no relevant code.

### Inferences
- PolarGNet was missed by 15+ web searches and surfaced only through an OpenAlex title/abstract filter, so similar small-venue papers may exist.

### Gaps
- Paywalled papers whose abstracts do not mention zoning cannot be excluded. The attention-SPP paper's pooling regions were not checked.

## Q4. What gains do these components report?

### Takeaway
Reported gains support radial information and handcrafted-deep fusion, but no source isolates concentric pooling of CNN features. WaferNet explicitly says aggregate scores barely change with its pooling head.

### Cited Findings
- Radial information itself: on 25,513 defect maps, macro-F1 rose 0.5803 to 0.7439 when failures were restored to the correct one of 8 radial bands (+0.1636, 95% CI 0.1551-0.1731), then to 0.8563 with exact positions (+0.1123). The authors chose flattening over global average pooling to keep centre-versus-edge position. [full text] — [Hidden Clues in WM-811K](https://arxiv.org/pdf/2611.31292)
- Handcrafted zones + CNN: all 8 descriptors raised accuracy 59.95% to 72.70% and macro-F1 0.5338 to 0.6545, but each zone descriptor **alone hurt** (macro-F1: edge 0.3887, core 0.4254, mid 0.3834). One seed, weak baseline. [full text] — [preprint](https://www.preprints.org/frontend/manuscript/58294126b4c147190b7572b89d2b396a/download_pub)
- Handcrafted + deep fusion: macro-F1 85.40% to 89.50% without augmentation. The gain is for all five feature groups, not the radial profile alone. These are preprint numbers; the final version reports 94.41% macro-F1 against 93.80% in the preprint. [full text of preprint] — [preprint](https://www.researchsquare.com/article/rs-9160636/latest.pdf), [final abstract](https://doi.org/10.1038/s41598-026-68884-x)
- WaferNet: "aggregate accuracy and macro-F1 of a plain DenseNet-121 are close to those of our head variants". It claims better recall and macro-F1 for low-area wafers and fewer confusions into "none", but no numeric ablation was found in the extracted text (result figures were not inspected). [full text] — [WaferNet](https://www.atlantis-press.com/article/126022708.pdf)
- Polar block-count input: 91.3% accuracy; a [search summary](https://www.mdpi.com/2079-9292/13/7/1360) puts this 4.8 points above the image-input CNN. Tested on small 26x26 maps. [full text for 91.3%] — [Electronics 13(7):1360](https://www.mdpi.com/2079-9292/13/7/1360)
- PolarGNet: 97.18% accuracy, 94.93% macro-F1; the abstract gives no readout ablation. [abstract] — [IEEE](https://doi.org/10.1109/gtsd70918.2026.11722454)

### Inferences
- These numbers use different splits, class sets and label amounts, so they cannot be compared with each other or with our results.
- An ablation separating (a) masked global max + average, (b) + zones, (c) + separate projections would provide evidence that none of these papers gives.

### Gaps
- No reported gain was found for concentric max pooling of CNN features on wafer maps.

## Q5. Novelty verdict per element (wafer-map field only)

### Takeaway
Each part is known or nearly known on its own. What remains is the **specific combination and its low-label, tiny-model evidence**. This is a modest, defensible design contribution, not a new principle.

### Cited Findings

| Element | Verdict | Basis |
|---|---|---|
| Concentric zones on wafers | **Not new** | [US7211450 ring zones](https://patents.google.com/patent/US7211450B2/en); [core/mid/edge bands](https://www.preprints.org/frontend/manuscript/58294126b4c147190b7572b89d2b396a/download_pub) |
| Learned features pooled by zone | **Not new as an idea; not found for a CNN map** | [PolarGNet](https://doi.org/10.1109/gtsd70918.2026.11722454) pools learned node features into radial-angular zones |
| Max pooling per zone | **Not found**, but a small step | Masked global max exists in [WaferNet](https://www.atlantis-press.com/article/126022708.pdf); PolarGNet's operator is unknown |
| Valid-die mask in pooling | **Not new** | [WaferNet](https://www.atlantis-press.com/article/126022708.pdf) |
| Whole-wafer max + average | **Not new** | [WaferNet](https://www.atlantis-press.com/article/126022708.pdf) |
| Zone-specific projections | **Not found** in wafer papers | Search result only; a common pattern in other fields may exist (outside this scope) |
| Global + zone fusion | **Partly known** | Handcrafted zones + global CNN vector: [preprint](https://www.preprints.org/frontend/manuscript/58294126b4c147190b7572b89d2b396a/download_pub), [hybrid paper](https://doi.org/10.1038/s41598-026-68884-x) |
| Tiny model | **Not new** | [101k-parameter CNN](https://www.preprints.org/frontend/manuscript/58294126b4c147190b7572b89d2b396a/download_pub); [64,967 parameters](https://doi.org/10.1038/s41598-026-68884-x) |
| Zone pooling tested with few labels | **Not found** | No paper opened here tests zone pooling at a small label fraction |
| Whole combination | **Not found** | See the searches listed in Q3 |

### Inferences
- Defensible wording: "To our knowledge, no prior wafer-map study pools a CNN feature map with per-zone masked max over fixed concentric zones combined with global pooling, and evaluates it under scarce labels." Cite PolarGNet and WaferNet directly beside it.
- Avoid: "first zone-aware pooling for wafer maps", "first mask-aware pooling", "first to use radial position in a deep wafer model".
- Baselines a reviewer is likely to ask for: WaferNet-style masked max + average without zones; radial distance input channel; handcrafted zone densities concatenated; radial-angular zones (PolarGNet style); a random or non-concentric 3-way split of equal size.

### Gaps
- This verdict covers wafer maps only. Annular or part-based pooling in other fields was outside this assignment.
- The verdict on "learned features pooled by zone" and "max per zone" may worsen after reading PolarGNet and RDConv in full.

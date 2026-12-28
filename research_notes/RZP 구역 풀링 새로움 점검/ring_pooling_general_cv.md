# Ring / concentric / fixed-region pooling of CNN features: prior art outside wafer maps

Checked 2026-12-27. Evidence tags: **[full text]** = paper text opened and the relevant passages read; **[code]** = official repository code read; **[abstract]**; **[snippet]** = search result only.
"The method" = 3 fixed concentric zones by distance from the centre + valid-area mask + masked max per zone + global masked max and average + a separate linear projection per descriptor + concatenation before the classifier.

## Q1. Ring / annular / concentric / radial / polar pooling of CNN features

### Takeaway
Pooling a CNN's last feature map over fixed concentric rings, as a replacement for global pooling in image classification, was published in 2018 (CCP-net). Ring pooling with a separate FC per ring was published in 2020 (LPN), and its official code already has a max-pooling option. Concentric zones by themselves are not novel.

### Cited Findings

**1. CCP-net: Concentric Circle Pooling (Qi et al., Remote Sensing 2018) [full text]. Closest work on task and layer position.**
- Partition: "It partitions the image into a series of annular subregions and aggregates the local features found inside each annular subregion." The authors replace pool5 with the CCP layer. — [CCP-net](https://www.mdpi.com/2072-4292/10/6/934)
- Rings are **square**, an approximation chosen for efficiency: "we adopt the square kernels in our proposed network architecture." — [CCP-net](https://www.mdpi.com/2072-4292/10/6/934)
- Pooling: "In each annular subregion, we pool the response of each filter with max/average pooling." Ring outputs are concatenated (r × K dimensions) and go to a fully connected softmax layer. — [CCP-net](https://www.mdpi.com/2072-4292/10/6/934)
- Priority claim made by the authors: "concentric circle pooling has not been considered in the context of CNNs for remote sensing images." They credit earlier non-CNN concentric partitions (colour/texture, bag of visual words, Fisher vectors). — [CCP-net](https://www.mdpi.com/2072-4292/10/6/934)
- Global pooling is their one-ring baseline. They report "considerable improvement over the global pooling baselines", shown only in a plot (Fig. 8) with no number in the text. Accuracy saturates at 4 rings on UC Merced and is best at 5 on WHU-RS. — [CCP-net](https://www.mdpi.com/2072-4292/10/6/934)
- **Average beat max there**: "Generally, the average pooling method is prior to the max pooling method for each VGG-VD model"; the final model uses average. — [CCP-net](https://www.mdpi.com/2072-4292/10/6/934)
- Table 1, VGG-VD16: CCP 94.93 ± 0.95 vs best SPP 93.81 ± 1.39 (UC Merced); CCP 97.13 ± 0.78 vs best SPP 95.21 ± 1.44 (WHU-RS). — [CCP-net](https://www.mdpi.com/2072-4292/10/6/934)
- Not described in the text read: a valid-area mask, a per-ring projection layer, or fusion with a global descriptor.

**2. LPN: "Each Part Matters" (Wang et al., 2020) [full text + code]. Closest work on ring-specific layers.**
- Partition: "we separate images into four parts according to the distance to the image center" (square rings on the feature map; default n = 4). — [LPN paper](https://arxiv.org/pdf/2008.11646)
- Paper uses average pooling: "we apply the average pooling layer to transform each part ... into a 2048-dim part feature." — [LPN paper](https://arxiv.org/pdf/2008.11646)
- Each part goes through a classifier module: FC, batch norm, dropout, then a classification layer. — [LPN paper](https://arxiv.org/pdf/2008.11646)
- **Code: weights are separate per ring.** A loop creates `'classifier'+str(i)` for each ring, each a `ClassBlock` with its own `nn.Linear(input_dim, 512)`. — [LPN model.py](https://github.com/wtyhub/LPN/blob/main/model.py)
- **Code: max is already an option.** `get_part_pool(self, x, pool='avg', no_overlap=True)` accepts `'max'`, and the forward pass supports `'avg+max'`. The paper sections read do not report results for these options. — [LPN model.py](https://github.com/wtyhub/LPN/blob/main/model.py)
- Ablation: with n = 1 the model reduces to global average pooling; going to 4 gives "a significant improvement" (Fig. 5), and gains slow or slightly degrade at 6 or 8. — [LPN paper](https://arxiv.org/pdf/2008.11646)
- At inference (Table VI, drone to satellite R@1): single ring 70.75 to 71.97; rings 1+2 74.85; 1+2+3 75.74; all four 75.93. — [LPN paper](https://arxiv.org/pdf/2008.11646)
- Differences: retrieval task, per-part classification losses instead of one classifier on a joint vector, no global branch, no valid-area mask.

**3. MSBA (Zhuang et al., Remote Sensing 2021) [full text, partly garbled PDF text]. Ring parts + global max branch.**
- Extends LPN: "the model was divided into global and local branches, which were trained together to combine the whole and parts." — [MSBA](https://www.mdpi.com/2072-4292/13/19/3979)
- Local branch: six blocks from a modified square-ring strategy, average pooled, then block attention. Global branch: "the max pooling operation is applied after layers 3 and 4." Features are concatenated for distance computation at test time. — [MSBA](https://www.mdpi.com/2072-4292/13/19/3979)
- All additions together over their LPN baseline: +6.16% R@1 and +5.58% AP (drone to satellite). The isolated global-branch row could not be read reliably. — [MSBA](https://www.mdpi.com/2072-4292/13/19/3979)
- So max and average are both present, but assigned the other way round: average on parts, max on global.

**4. SDPL (Chen et al., 2024) [full text]. Dense recombination of square-ring parts with an explicit global part.**
- "DPS explicitly preserves global features"; GeM pooling "is applied to compress each part"; every part then goes to an FC + BN + dropout + classification module. — [SDPL](https://arxiv.org/pdf/2403.04172)
- States that MSBA and MBF also retain global features on top of ring-type partitions. — [SDPL](https://arxiv.org/pdf/2403.04172)
- Ablation (Table VI, drone to satellite R@1): no partition 57.62; square-ring 81.59; dense partition with global part 85.08. — [SDPL](https://arxiv.org/pdf/2403.04172)

**5. Concentric crops of a feature map for cell classification (Genentech, US 2025/0046063 A1) [full text of description, keyword passages; a patent application, not peer reviewed].**
- "generating a feature map for an input image, generating a plurality of concentric crops of the feature map, and generating an output vector" from them. The number of crops "may be three, four, five, or more". — [US20250046063A1](https://patents.google.com/patent/US20250046063A1/en)
- Each crop is reduced by global average **or** global max pooling; doing both and concatenating is also described. — [US20250046063A1](https://patents.google.com/patent/US20250046063A1/en)
- Aggregation uses a **shared** model or convolution over neighbouring radii, or a trained weighted sum. — [US20250046063A1](https://patents.google.com/patent/US20250046063A1/en)
- Differences: nested crops (discs), not disjoint rings; the largest crop in the example is the full map, so it acts as a global descriptor; shared rather than zone-specific weights. The hard-coded "importance mask" described there weights by distance from the centre, it does not mark valid area.

**6. Polycentric Circle Pooling (Qi et al., IEEE JSTARS 2020) [abstract].** Uses "multiple concentric circle centers to generate more robust rotation-invariant information"; claims better scene classification and better detection than RoI pooling. Pooling type and numbers not verified. — [PCP, DOAJ](https://doaj.org/article/340f33282d69472f8b10b1c850171dd1)

**7. Multi-level improved circle pooling (Qi et al., Neurocomputing 2021) [snippet].** Annular subregions without padding, pooled at several levels and fused. The levels may include a global one; this was not verified. — [bibliographic record](https://researchr.org/publication/QiYHZGS21/bibtex)

**8. A-CNN (Komarichev et al., 2019), point clouds [full text].** Rings around each query point: "we aggregate the convolved features across all neighbors on each ring separately. We apply the max-pooling strategy." Ring features are then concatenated. This is per-ring **max**, but local neighbourhoods in 3D, not image-centred zones. — [A-CNN](https://arxiv.org/pdf/1904.08017)

**9. Log-polar space pooling (LPSC, 2021) [full text, method section].** A precomputed region-index mask assigns positions in a local window to log-polar bins, with mean pooling by default. It is a local operator inside convolution, not a global readout. — [LPSC](https://arxiv.org/pdf/2107.11943)

**10. HSQ-VLM / ETDRS-style fundus work [snippet].** The ETDRS grid is a fovea-centred zone layout used to average retinal thickness; that is measurement, not learned feature pooling. — [ReLayNet](https://arxiv.org/pdf/1704.02161)

### Inferences
- CCP-net is the reference a reviewer is most likely to raise. It must be cited, and ideally run as a baseline (ring max and ring average, no global, no per-zone projection).
- CCP-net's result that average beats max is counter-evidence on natural aerial scenes. A claim for max should be tied to sparse, small targets and tested directly.
- True Euclidean circles instead of square rings is a small difference. CCP-net itself describes circular kernels and drops them for efficiency.

### Gaps
- PCP and the 2021 circle pooling paper: full text not reachable (IEEE page returned empty; no open copy found for the 2021 paper).
- PAAN and MBF, further square-ring follow-ups, were not opened.
- OpenAlex lists 54 citations of CCP-net. Only the titles were scanned; only the two follow-ups by the same group were obviously ring pooling.
- Searches that returned **no** matching ring or annular readout: "annular pooling" for medical images; concentric pooling in histopathology, dermoscopy and mammography; ETDRS/fovea concentric feature pooling; galaxy, radar and iris annuli pooling; polar or log-polar per-ring max pooling. One or two queries each, so this is weak evidence of absence.
- A GitHub code search for ring/annular pooling returned nothing; the query syntax may have been too strict.

## Q2. Region pooling with part-specific projections, max+avg fusion, masked pooling

### Takeaway
The full head pattern (fixed regions + max pooling + a non-shared projection per region + global descriptor + concatenation) is standard in person re-identification since 2018 (MGN, HPM). Valid-area masked pooling before the classifier is also published (2019, circular field of view).

### Cited Findings

**MGN (Wang et al., ACM MM 2018) [full text]. Closest work on head structure.**
- Partition: feature maps "uniformly split into several stripes in horizontal orientation". Global branch: global **max** pooling, then 1×1 convolution with BN and ReLU from 2048 to 256; stripes get the "same following operations". — [MGN](https://arxiv.org/pdf/1804.01438)
- Separate weights, stated explicitly: "the 1 × 1 convolutions for dimension reduction and fully connected layers for identity prediction in each branch DO NOT share weights with each other." — [MGN](https://arxiv.org/pdf/1804.01438)
- Fusion: all 256-dim features are concatenated at test time, "combining both the global and local information". — [MGN](https://arxiv.org/pdf/1804.01438)
- Ablation (Table 5, Market-1501 Rank-1 / mAP): global-only ResNet-50 + triplet loss 88.7 / 71.4; full MGN 95.7 / 86.9. This gain also includes extra branches with their own res5 blocks. — [MGN](https://arxiv.org/pdf/1804.01438)

**HPM (Fu et al., AAAI 2019) [full text].**
- Horizontal bins at pyramid scales 1, 2, 4, 8 (scale 1 is global). Each bin: `G = avgpool(F) + maxpool(F)`, then a convolution from 2048 to 256; parts are classified independently and concatenated at test time. — [HPM](https://arxiv.org/pdf/1804.05275)
- Ablation, Market-1501 mAP at 4 scales: average 79.5, **max 81.6**, max+average 82.7. On CUHK03: 53.4, 57.4, 57.5. One scale (global) with average: 71.2 on Market-1501. — [HPM](https://arxiv.org/pdf/1804.05275)

**PCB (Sun et al., ECCV 2018) [full text].**
- Horizontal stripes, average pooling, one classifier per stripe. — [PCB](https://arxiv.org/pdf/1711.09349)
- Gain from **not sharing** the per-part FC: "PCB is higher than Variant 2 by 2.4%, 3.3%, and 7.4% on the three datasets." This is the best published support for part-specific weights. — [PCB](https://arxiv.org/pdf/1711.09349)

**SPP-net (He et al., 2014) [CCP-net's description used].** Grid pyramid pooling including a 1×1 global level, used by CCP-net as baseline. Not rotation-tolerant. — [SPP](https://arxiv.org/pdf/1406.4729); [CCP-net](https://www.mdpi.com/2072-4292/10/6/934)

**R-MAC (Tolias et al., ICLR 2016) [full text, method section].** Regional **max** over square regions at several scales, each normalised and PCA-whitened, then **summed**, not concatenated. — [R-MAC](https://arxiv.org/pdf/1511.05879)

**Masked pooling**
- **Circular valid-area mask before the classifier [full text]**: Aubreville et al. (endomicroscopy with a round field of view) "limit the networks attention to the area inside of the circle" with a masked **average** pooling, where the mask is a step function of radius from the image centre. This is the same idea as a disc-shaped valid mask. No with/without-mask ablation was found in the passages read. — [CLE paper](https://arxiv.org/pdf/1902.08985)
- **CasCVS-Net (2026) [full text, method + ablation]**: per-region masked **max** (`e_c = max over R_c`, zero if the region is empty) + a global attention-pooled summary + concatenation + FC. Regions are predicted anatomy, not rings. Removing the mask-to-classifier coupling drops the score from 67.2 to 55.8 mAP. — [CasCVS-Net](https://arxiv.org/pdf/2609.27681)
- **ORACLE-CT (2026) [full text, method + table]**: attention pooling restricted to organ masks, with a support-specific scorer and classifier. Macro-AUROC GAP to masked: 0.8380 to 0.8576 (DINOv3), 0.8288 to 0.8482 (I3D-ResNet-121). — [ORACLE-CT](https://arxiv.org/pdf/2606.05460)
- **Region-Based Representations Revisited (2024) [full text, relevant passages]**: max and average pooling inside masks were both tried; average was better. — [paper](https://arxiv.org/pdf/2402.02352)

### Inferences
- Evidence on max vs average is mixed: max wins in HPM; average wins in CCP-net and Region-Based Representations. "Max is better" cannot be cited as settled.
- If the three zones tile the whole valid area, the global masked max equals the element-wise maximum of the three zone maxima. It then adds no new information, only a different parameterisation. The global masked average does add information. An ablation without the global max is advisable.
- If the per-zone projections are purely linear with no normalisation or nonlinearity before a linear classifier, projection + classifier collapses to one linear layer on the concatenated features (rank limited by the projection width). In that case the claimed difference from CCP-net's "concatenate then FC" is weak. This needs checking against the actual implementation.

### Gaps
- GeM's original paper and few-shot masked average pooling papers were not opened. Masked pooling is covered by the sources above.
- No source was found that measures the benefit of a valid-area mask alone against the same model without it.

## Q3. Does the full combination already appear? Ranked list and verdict

### Takeaway
No opened source contains all the elements together. But every element is published, most in pairs or triples, and LPN's code plus MGN's head cover nearly everything except the mask. The combination is an incremental, application-driven design, not a new pooling principle.

### Cited Findings

Y = present, N = not found in the parts read, ~ = partial.

| Rank | Work | Fixed concentric zones | Max per zone | Valid mask | Separate projection per zone | Global fused | Task |
|---|---|---|---|---|---|---|---|
| 1 | [CCP-net 2018](https://www.mdpi.com/2072-4292/10/6/934) | Y (square) | Y (option; average chosen) | N | N (one FC after concatenation) | N | image classification |
| 2 | [LPN 2020](https://arxiv.org/pdf/2008.11646) + [code](https://github.com/wtyhub/LPN/blob/main/model.py) | Y (square) | ~ (code option; paper uses average) | N | Y | N | retrieval |
| 3 | [MSBA 2021](https://www.mdpi.com/2072-4292/13/19/3979) | ~ (modified square ring) | N (average) | N | not verified | Y (global max) | retrieval |
| 4 | [SDPL 2024](https://arxiv.org/pdf/2403.04172) | ~ (recombined square rings) | ~ (GeM) | N | not verified | Y | retrieval |
| 5 | [MGN 2018](https://arxiv.org/pdf/1804.01438) | N (stripes) | Y | N | Y | Y (global max) | re-identification |
| 6 | [HPM 2019](https://arxiv.org/pdf/1804.05275) | N (stripes) | Y (max + average) | N | ~ (conv per bin; sharing not verified) | Y (scale 1) | re-identification |
| 7 | [US20250046063A1](https://patents.google.com/patent/US20250046063A1/en) | ~ (nested crops) | Y (option) | N | N (shared) | ~ (largest crop is the full map) | cell classification |
| 8 | [CasCVS-Net 2026](https://arxiv.org/pdf/2609.27681) | N (anatomy masks) | Y | ~ (region masks) | N (FC after concatenation) | Y (attention) | surgical image classification |
| 9 | [CLE masked GAP 2019](https://arxiv.org/pdf/1902.08985) | N | N | Y (circular) | N | global only | image classification |

### Inferences

**Novelty verdict per element (outside wafer maps)**

| Element | Verdict | Main prior art |
|---|---|---|
| Fixed concentric zones on a CNN feature map | Not novel | CCP-net, LPN |
| Max pooling per zone | Not novel | CCP-net (tested), LPN code, A-CNN (per ring, point clouds) |
| Valid-area mask in pooling | Not novel | CLE masked GAP (average); CasCVS-Net (masked max per region) |
| Separate projection per zone | Not novel | LPN code (rings), MGN and PCB (stripes) |
| Global max/average fusion with regions | Not novel | MGN, HPM, MSBA, SDPL |
| Concentric zones + separate projections | Not novel | LPN |
| Concentric zones + global fusion | Not novel | MSBA, SDPL |
| Concentric zones + valid-area mask (cells outside the object never enter a zone) | No match found; a small, obvious extension | none found |
| All elements together | No match found; incremental novelty only | CCP-net + LPN + MGN head + CLE mask |

- **Safe claim**: "To our knowledge, this exact combination has not been reported; we adapt concentric-zone pooling to circular objects with a valid-area mask and max pooling for sparse small patterns." This holds only for the general imaging literature searched here; wafer-map work is covered separately.
- **Unsafe claims**: "we propose ring/zone pooling", "first concentric pooling in CNNs", "first zone-specific projection".
- **What could carry the contribution** is evidence, not architecture: why it helps with few labels and small sparse patterns, and ablations separating (a) zones vs no zones, (b) max vs average, (c) mask vs no mask, (d) shared vs separate projection, (e) with vs without global. PCB and HPM provide the template for (b) and (d).
- **Suggested baselines**: CCP-net pooling (ring average and ring max, concatenation, single FC), an LPN-style head, SPP, and a stripe or random partition with the same parameter count.

### Gaps
- "No match found" rests on about 20 web queries plus the opened papers. It is not a systematic review; IEEE Xplore, Scopus and non-English literature were not searched directly.
- Not checked: whether MSBA and SDPL share classifier weights between parts, and the claims section and legal status of US20250046063A1.
- The patent application is relevant if commercial use is planned; this note is not a legal opinion.

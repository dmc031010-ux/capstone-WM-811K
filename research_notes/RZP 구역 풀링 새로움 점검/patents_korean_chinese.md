# Patents and Korean/Chinese-language prior art on zonal, radial or polar features for wafer map classification

Checked 2026-12-27. Not legal advice; no infringement or validity opinion is given.

**Method being checked (M):** final CNN feature map -> 3 fixed concentric zones by distance from wafer centre, valid dies only -> max pooling per zone + global max/avg pooling -> separate projection each -> concatenation -> classifier.

**Evidence tags**
- `[FT-search]` = the full document text was downloaded; the claims and/or every passage matching zone/radial/polar keywords were read, not every line.
- `[FT-part]` = full page accessed, relevant sections read.
- `[Abstract]` = abstract or landing page only.
- `[Snippet]` = search-result text only; do not cite without opening.

## Overall verdict and ranked list

### Takeaway
No patent or Korean/Chinese work found here pools a CNN's internal feature map over concentric wafer zones, so nothing found discloses M as a whole. However, concentric zones on wafer maps are old (patented by about 2000), and combining zone statistics with a CNN is already published (PDF Solutions 2021; a March 2026 preprint). A claim of "first to use radial zones for wafer maps" or "first to combine zones with a CNN" is not defensible; a narrow claim about where and how the pooling is done survives this search.

### Cited Findings

Ranked by closeness to M:

| # | Item | Same as M | Different from M | Evidence |
|---|---|---|---|---|
| 1 | Prabhu & Madhuvairy, "Fusing Handcrafted Spatial Descriptors with a Lightweight CNN", preprint, 18 Mar 2026, not peer reviewed (English; found through these searches) — [Preprints.org](https://www.preprints.org/frontend/manuscript/58294126b4c147190b7572b89d2b396a/download_pub) | WM-811K; **exactly 3 radial bands (core/mid/edge)**; radius normalised to wafer; global-pooled CNN vector + separate MLP branch, concatenated before classifier | Bands computed on the **raw map** as "fraction of failing dies falling in equal-width radial bands", i.e. 3 scalars, not on feature maps; no max pooling per zone; one shared MLP for all descriptors | `[FT-part]` |
| 2 | PDF Solutions US20210142122A1 (filed 2020-10, pub. 2021-05) — [Google Patents](https://patents.google.com/patent/US20210142122A1/en) | ML wafer classification; lists CNN-convolved bin map **and** "a zonal summary, namely, for each zone (center, outer, top right, etc.)" as inputs | Zonal summary is a z-transformed bin count from the raw map; no feature-map pooling; **claims do not mention zones** (description only) | `[FT-search]` |
| 3 | Chu & Chung (Korea University), arXiv 2609.21866, 18 Sep 2026 — [arXiv](https://arxiv.org/pdf/2609.21866) | WM-811K; ten concentric regions; normalised by valid wafer locations per bin; used together with a neural classifier | Ten bins on the raw map; used to build a class-level ambiguity matrix that guides training, not as a feature branch in the network | `[FT-part]` |
| 4 | Kim & Kim (Catholic University of Korea), Electronics 13(7):1360, 2024 — [MDPI](https://www.mdpi.com/2079-9292/13/7/1360) | CNN; radial structure used deliberately; also tests a zone model | Polar binning at the **input** (7 radius x 7 angle defect counts); the zone model uses 13 non-concentric zones | `[FT-part]` + Figure 11 viewed |
| 5 | AMD US6507933B1 (filed 1999, granted 2003) — [Google Patents](https://patents.google.com/patent/US6507933B1/en) | Claims distance-from-centre zones for wafer defect signatures | Per-zone defect counts; no CNN | `[FT-search]` |
| 6 | Samsung SDS US11587222B2, US11816579B2, CN112102226A (filed 2020 onward) — [US11587222B2](https://patents.google.com/patent/US11587222B2/en), [US11816579B2](https://patents.google.com/patent/US11816579B2/en), [CN112102226A](https://patents.google.com/patent/CN112102226A/zh) | Claims polar-coordinate distribution of defective chips; CN claim 13 covers density at each radius from wafer centre | Continuous density estimate, no fixed zones; unsupervised clustering | `[FT-search]` |
| 7 | CXMT US11995543B2 (filed 2021, granted 2024) — [Google Patents](https://patents.google.com/patent/US11995543B2/en) | Claims partitioning a wafer into areas, one value per area, then CNN with max pooling | Area value is the most frequent die rating on the raw map; claims do not say concentric; purpose is matching wafers for stacking | `[FT-search]` |
| 8 | ProMOS US6392434B1 (filed 2000, granted 2002) — [Google Patents](https://patents.google.com/patent/US6392434B1/en) | Claims dividing the wafer into concentric regions | Failure-percentage statistics; no classifier | `[FT-search]` |
| 9 | SK Siltron US20220237771A1 (pub. 2022) — [Google Patents](https://patents.google.com/patent/US20220237771A1/en) | Claims AI scores for an edge region and a centre region; centre = within a preset distance from the wafer centre | Copper-haze crystal quality maps, not bin maps; 2 regions; no feature-map pooling | `[FT-search]` |
| 10 | KLA-Tencor WO2018217232A1 (pub. 2018) — [Google Patents](https://patents.google.com/patent/WO2018217232A1/en) | Claims concentric zones | Metrology recipe setup, not defect-pattern classification | `[FT-search]` |

### Inferences
- **Not anticipated by anything found here:** (a) zones applied to the learned feature map; (b) max pooling inside each zone; (c) masking that pooling to valid dies; (d) a separate projection per zone plus global max/avg, all concatenated.
- **Already known:** concentric or 3-band zones, distance normalised to wafer radius, per-zone normalisation by valid die locations, joining a zone branch to a CNN vector by concatenation.
- The step from item 1 to M is "move the same 3 bands from raw die counts to the feature map". Reviewers may call this incremental, so item 1 should be cited and ideally used as a baseline (raw-map core/mid/edge densities + same CNN). That control directly shows whether pooling learned features adds anything.
- Suggested safe wording: "To our knowledge, prior wafer-map work computes radial-zone statistics on the raw map; we instead pool the learned feature map within fixed concentric zones restricted to valid dies." Avoid "first zone-based" or "first to combine zones and CNN".
- This verdict covers only patents and Korean/Chinese sources. Ring-shaped pooling of CNN features in other fields (outside this scope) could weaken the claim further.

### Gaps
- KIPRIS, Espacenet, CNKI, Wanfang, RISS and DBpia were not queried directly; only web search and Google Patents pages were used. Absence here is weak evidence, especially for theses and for Korean/Chinese full texts behind logins.
- Unpublished applications (normally about 18 months) cannot be seen.

## Patents claiming zonal or annular division of wafer maps or feature maps

### Takeaway
Several patents claim zones on the wafer or raw map. None found claims annular division of a neural network's feature map.

### Cited Findings

**Claims that do recite zones, regions or polar features (verbatim)**
- AMD US6507933B1, claim 13: "…calculating at least one defect grouping … further comprises: assigning at least one defect into a radius zone." The description defines it: "a radius zone describes the defects location with respect to its distance from the center of the wafer". Status shown: Expired - Fee Related. `[FT-search]` — [Google Patents](https://patents.google.com/patent/US6507933B1/en)
- ProMOS US6392434B1, claim 2: "…dividing the wafer into a plurality of concentric regions, and step (b) includes the step of dividing each concentric region into a plurality of sub-regions." The embodiment has five concentric regions, each cut into quarters. Status shown: Expired - Fee Related. `[FT-search]` — [Google Patents](https://patents.google.com/patent/US6392434B1/en)
- KLA-Tencor WO2018217232A1, claim 9: "…the zonal analysis is carried out with respect to concentric zones configured to distinguish at least a wafer center from wafer edges." Subject is metrology recipe setup. Status shown: Ceased. `[FT-search]` — [Google Patents](https://patents.google.com/patent/WO2018217232A1/en)
- Samsung SDS US11587222B2, claim 1 includes: "a distribution feature based on a polar coordinate system calculated on a basis of on a measurement distribution pattern obtained as a result of density estimation based on the polar coordinate system of a defective chip", within "unsupervised learning for generating a defect pattern clustering model". Status shown: Active. `[FT-search]` — [Google Patents](https://patents.google.com/patent/US11587222B2/en)
- Samsung SDS CN112102226A, claim 13: "包含对于从上述晶圆的中心点的各不同半径的缺陷芯片密度的分布图案的第1特征及对于上述晶圆的圆周上各不同角度的缺陷芯片密度的分布图案的第2特征" (first feature: defective-chip density at each radius from the wafer centre; second: density at each angle). `[FT-search]` — [Google Patents](https://patents.google.com/patent/CN112102226A/zh)
- CXMT US11995543B2, claim 1: "partitioning a target wafer into one or more pre-divided areas, each pre-divided area having a plurality of dies; determining, based on test data of the dies in each pre-divided area, an area rating for each pre-divided area; and feeding the area ratings to a trained classification model to determine a classification category of the target wafer". Claim 8 makes the model a CNN with three convolution + max-pooling layers. No concentric or radial wording in the claims. `[FT-search]` — [Google Patents](https://patents.google.com/patent/US11995543B2/en)
- Samsung US20070211932A1 (pub. 2007), claim 1: "…divide each wafer map into a plurality of defect analysis regions and to generate feature vectors representing the semiconductor wafers". Regions are user-definable; the figure uses two regions, A and B; claims do not say concentric. Analysis is statistical/clustering, to find faulty facilities. `[FT-search]` — [Google Patents](https://patents.google.com/patent/US20070211932A1/en)
- SK Siltron US20220237771A1, claim 6: "calculating copper-haze scores for an edge region and a center region of each of the BP region and BSW region, respectively using the artificial intelligence model". `[FT-search]` — [Google Patents](https://patents.google.com/patent/US20220237771A1/en)
- PDF Solutions US11763446B2 (granted 2023), claim 12: "calculating zonal bin deltas for the prior patterns of the plurality of prior wafer bin maps". Used for distance to earlier wafers with known root cause. `[FT-search]` — [Google Patents](https://patents.google.com/patent/US11763446B2/en)
- Dongbu HiTek KR20090070235A (pub. 2009), independent claim on regions: "특정 영역을 지정하여 특정 영역내에서 발생된 불량 발생율 별로 복수개의 웨어퍼 맵 샘플들을 저장하는 단계" (store sample maps by failure rate within a designated region), then match new maps to samples. No concentric wording, no learning. Status shown: Ceased. `[FT-search]` — [Google Patents](https://patents.google.com/patent/KR20090070235A/ko)

**Zones only in the description, not the claims**
- PDF Solutions US20210142122A1: inputs "can include: (1) the BinMap … can be transformed using convolution in a Convolution Neural Network; (2) a zonal summary, namely, for each zone (center, outer, top right, etc.), compute the count of wafers for each Bin that have been transformed using z-transformation". This is the closest patent text to "CNN + zone features". `[FT-search]` — [Google Patents](https://patents.google.com/patent/US20210142122A1/en)
- Mentor US9443051B2 describes "a center zone, a middle zone and an outer zone" as an existing zonal analysis method; the claims read are about layout-aware diagnosis, not zones. `[FT-search]` — [Google Patents](https://patents.google.com/patent/US9443051B2/en)
- Hitachi US7084968B2 builds ring-shaped template patterns by dividing a circle into concentric rings and sectors (example: 5 radial x 8 angular); claim 3 covers "a ring pattern and a lump pattern". Template matching, no CNN. `[FT-search]` — [Google Patents](https://patents.google.com/patent/US7084968B2/en)
- BISTel KR101542558B1 describes cutting the radius into 20 slices ("반지름을 20등분") to compute clustering distances; not in the claim text read. `[FT-search]` — [Google Patents](https://patents.google.com/patent/KR101542558B1/ko)

**Neural-network wafer map patents checked, with no zone, radial or concentric term in the claims**
- KLA [US11967060B2](https://patents.google.com/patent/US11967060B2/en), Lam Research [US20200226742A1](https://patents.google.com/patent/US20200226742A1/en), STMicroelectronics [US11200659B2](https://patents.google.com/patent/US11200659B2/en), Samsung [US20190096659A1](https://patents.google.com/patent/US20190096659A1/en), [US20200175665A1](https://patents.google.com/patent/US20200175665A1/en) and [US20190188840A1](https://patents.google.com/patent/US20190188840A1/en). `[FT-search]`
- Samsung [US11688050B2](https://patents.google.com/patent/US11688050B2/en) claims auto-encoding multi-channel wafer maps followed by unsupervised clustering; no zone/radial wording was found by keyword search. `[FT-search]`
- Beijing University of Technology [CN113362320B](https://patents.google.com/patent/CN113362320B/zh) (granted 2024) is the closest Chinese patent on position-aware CNN pooling. It averages the feature map **horizontally and vertically** ("分别在横向和纵向取平均值") as spatial attention in ResNet-18, then uses global average pooling. Directional, not radial. `[FT-search]`
- SK hynix / Hanyang University [KR20230033445A](https://patents.google.com/patent/KR20230033445A/ko) sorts failures by whether they concentrate at the wafer centre or edge and mentions CNN, but the passages read contain no zone pooling. `[FT-search]`
- [CN110286126A](https://patents.google.com/patent/CN110286126A/zh) (Zhejiang University) splits a wafer surface photograph into outer contour, oxide film and die areas and inspects each separately; these are functional areas, not bin-map zones. `[FT-search]`

### Inferences
- The patent record puts concentric zoning of wafer data in the public domain long before M; it is background, not a contribution.
- CXMT's claim is the closest *structure* (area -> one value -> CNN), but the order is reversed: it pools before the CNN, M pools after it.
- KR101802096B1 appears in searches but concerns sensor time-series data, so it is not relevant ([Google Patents](https://patents.google.com/patent/KR101802096B1/ko)).

### Gaps
- Samsung US application 17/714,494 (AI wafer-map defect classification; refusal upheld by the PTAB as obvious, per [The Biz](http://www.the-biz.co.kr/news/articleView.html?idxno=728103), news source) could not be located as a published document, so its claims were not checked. The article mentions extracting and combining defect-pattern features but no zones.
- AIBIZ (Korea) has a registered wafer-map pattern classification patent. The [news report](https://v.daum.net/v/F1nTaUFY1F) describes clustering defect points by position and shape and gives no patent number; the claims were not checked.
- No TSMC patent with zonal claims surfaced; TSMC was only searched together with other assignees, not by an assignee filter. Applied Materials' [US6466895B1](https://patents.google.com/patent/US6466895B1/en) surfaced; only its first claims were read and they do not mention zones.
- Google Patents text is partly machine-processed; confirm quotations against the official PDF before formal use.

## Korean- and Chinese-language search terms: what they returned

### Takeaway
Korean and Chinese searches returned polar or radial features computed on the raw map or input, but no item with zone-wise pooling of CNN features.

### Cited Findings
- Jeong & Jung (Korea University), Korean Journal of Applied Statistics 35(3), 2022, in Korean: converts die positions to polar coordinates and uses moments and quantiles of x, y, radius and angle (32 of 36 features) with random forest/SVM on WM-811K. No CNN, no zones. `[FT-part]` — [KoreaScience](https://koreascience.or.kr/article/JAKO202220860167749.pdf)
- KAIST et al., 지능정보연구 31(4), 2025, "극좌표 활용 MIL 기반 Ring Beam 웨이퍼 결함 검출": polar transform + ResNet50 patches + TransMIL on 7,000 optical images of non-patterned wafers; reports over 99% accuracy. Optical inspection, not bin maps; no polar-vs-Cartesian gain is given in the abstract. `[Abstract]` — [KCI](https://www.kci.go.kr/kciportal/mobile/ci/sereArticleSearch/ciSereArtiView.kci?sereArticleSearchBean.artiId=ART003286182)
- "회전 합 이미지 특질 결합 방법론을 활용한 웨이퍼 맵 불량 패턴 분류" (Korean Institute of Industrial Engineers autumn conference, 2020): the title suggests combining rotation-summed image features, which may be radially related. The page has no abstract, so the content is **unverified**. `[Title only]` — [Korea University](https://scholar.korea.ac.kr/handle/2021.sw.korea/4493)
- Kyungpook National University, JKAIS 25(5), 2024 (transfer learning, WM-811K) and Kangwon National University et al., ACK 2025 (YOLOv11n): no zone or polar method. A keyword search of the first found none; only the abstract and introduction of the second were read. — [JKAIS](https://kais99.org/jkais/journal/Vol25no05/Vol25no05p68.pdf), [KIPS](https://www.manuscriptlink.com/society/kips/conference/ack2025/file/downloadSoConfManuscript/abs/KIPS_C2025B0031F)
- Chinese journal paper "数据驱动的晶圆图缺陷模式识别方法" (2019): Radon transform to remove angle dependence, resampled to a 1x40 feature vector, then a categorical GAN. Not concentric zones. `[FT-part]` — [中国机械工程](https://www.cmemo.org.cn/fileup/HTML/20190215.shtml)

**Searches that found nothing matching M** (generic terms only were used)
- Korean: 동심원 영역 분할 + 구역별 특징; 극좌표 변환 + 방사형 + 합성곱 신경망; 방사 거리 구역 특징; 특징맵 분할 + 중심부/가장자리 (Google Patents); 환형 영역 + 극좌표 + 딥러닝.
- Chinese: 环形 分区 池化 极坐标 同心圆; 径向 环形区域 (Google Patents); 极坐标 变换 卷积 旋转不变 (Google Patents); 特征图 按半径 划分 同心圆环 池化 拼接 (Google Patents); 同心环/环带 + 径向注意力; Traditional Chinese 同心圓 分區 極座標 碩士論文.
- Japanese: 同心円 領域 分割 特徴量 ニューラルネットワーク.
- English: feature map + concentric ring + pooling + concatenate (Google Patents) returned only general CNN patents.

### Inferences
- The consistent pattern across languages is radial information added before the network or beside it. That supports the narrow distinction for M, subject to the database limits above.

### Gaps
- Korean paper full texts on DBpia and Chinese theses on CNKI were not accessible or not queried.

## Theses or papers combining a CNN with zone features or polar coordinates, and reported gains

### Takeaway
Two papers report gains over their own CNN baselines (+4.8 and +12.7 accuracy points), but both use weak baselines and neither isolates the effect of zones. No Korean, Chinese or Taiwanese thesis combining a CNN with zone features was found.

### Cited Findings
- **Kim & Kim 2024 (Catholic University of Korea):** polar-input CNN 91.3% vs image CNN 86.5% accuracy; F1 0.91 vs 0.85. 2,000 augmented samples, 8 classes, 26x26 maps. — [MDPI](https://www.mdpi.com/2079-9292/13/7/1360)
- **Same paper, zone model:** counting defects in 13 zones gave 82%, i.e. **worse** than the 86.5% image CNN. Figure 11 shows a 3x3 grid inside the wafer plus four outer segments, so these are not concentric rings. — [MDPI](https://www.mdpi.com/2079-9292/13/7/1360)
- **Prabhu & Madhuvairy 2026 (preprint):** all eight descriptors together 72.7% vs 60.0% accuracy, weighted F1 0.728 vs 0.615. Donut F1 0.207 -> 0.493, Edge-Loc 0.384 -> 0.672, Center 0.579 -> 0.760. — [Preprints.org](https://www.preprints.org/frontend/manuscript/58294126b4c147190b7572b89d2b396a/download_pub)
- **Same preprint, zones alone:** single zone features did not help; the mid zone alone gave the worst model (36.4%). The three zones were not tested together as a group, and the authors list multi-seed evaluation as future work. — [Preprints.org](https://www.preprints.org/frontend/manuscript/58294126b4c147190b7572b89d2b396a/download_pub)
- **Chu & Chung 2026 (Korea University):** ten concentric regions "record the defective-die density within each region", divided by the number of wafer locations in each bin; descriptors build an ambiguity matrix before training. No zone-only gain was identified in the parts read. — [arXiv](https://arxiv.org/pdf/2609.21866)
- **Taiwan thesis (National Chiao Tung University):** neural network recognition of ring, half-ring, scratch and edge-ring patterns using cluster indices; the PDF could not be opened. `[Snippet]` — [NYCU repository](https://ir.lib.nycu.edu.tw/bitstream/11536/79489/1/352801.pdf)

### Inferences
- These gains are not comparable with M: different splits, class sets, sample sizes and much weaker baselines.
- The negative zone results (13 zones; single bands) are useful motivation: raw per-zone counts are too coarse, which is a reason to pool learned features instead. This is an argument to be tested, not something the papers show.

### Gaps
- One secondary search summary mentions an earlier polar-mapping CNN paper (Quality and Reliability Engineering International, 2020, [Wiley](https://onlinelibrary.wiley.com/doi/abs/10.1002/qre.2627)); it is `[Snippet]` only here and belongs to the English-literature scope.
- A 2018 Korea University master's thesis, "합성곱 신경망을 이용한 웨이퍼 맵 기반 불량 탐지", is cited in [KR20230033445A](https://patents.google.com/patent/KR20230033445A/ko); its text was not obtained, so whether it uses zones is unknown.

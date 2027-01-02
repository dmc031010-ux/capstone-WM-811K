# Physical and process causes of spatial failure patterns on wafer bin maps

Research date: 2026-12-30. Web research only; no code was run on the dataset.

**Access labels**
- **[FT]** full text opened and the relevant passage read directly.
- **[FT-r]** full page opened through an automated reader that returned quotes and paraphrase. Check wording before quoting.
- **[SN]** search-result snippet or abstract excerpt only.
- **[CALC]** my own arithmetic; formula shown.

**Evidence types:** measured data > practitioner survey > patent (engineer's assertion, often one tool) > ML paper introduction (repeated, rarely tested) > vendor blog.

## Q1. Which process mechanisms are documented for each WM-811K class, and how strong is the evidence?

### Takeaway
The labels describe shape, not cause. Geometry is well supported (rotationally symmetric tools give discs and rings; mechanical contact gives lines), but the one-class-one-cause tables common in ML papers disagree with each other. Only Edge-Ring/Edge-Loc and Scratch have reasonably strong independent support.

### Class-by-class summary

| Class | Documented mechanisms | Evidence | Main ambiguity |
|---|---|---|---|
| Center | RF irregularity, liquid flow/pressure, deposition, chemical stain, equipment fault, dispense/spin | Pattern: moderate (fab survey). Any single cause: weak | At least five competing causes |
| Donut | Photoresist-cleaning residue; resin spheres from developing; out-gassing, voids, calibration; "tooling" | Moderate that several causes exist; weak for one | Unrelated chemistry and equipment causes |
| Edge-Loc | Wafer off-centre in etch chamber, local handling contact, anneal or load-lock, uneven diffusion heating, uneven polishing, film peeling | Moderate; one quantified crescent case | Same causes as Edge-Ring, but asymmetric |
| Edge-Ring | Film-thickness roll-off, etch edge discontinuity, CMP, lithography at edge, RTP temperature, edge bead removal, delamination | Strong that the edge fails; weak for one step | Nearly every module can do it |
| Loc | Slit-valve leak, pump, vibration (ML table); lithography, etch, watermark or particle stain (patent) | Weak | Residual shape class |
| Scratch | Manual handling, robots, CMP | Strong for mechanical contact; moderate for the tool | Handling versus CMP |
| Random | Background particles; also "abnormal vacuum, gas or fluid eruption" | Strong for baseline particles; weak for the class label | A high baseline and a particle excursion look alike |
| Near-full | Gross mis-processing; also "photoresist rupture" in implant | Reasoning strong, direct sources weak | Failure is saturated, so shape information is lost |
| none | No pattern; not "no failures" | Strong (yield theory) | Contains baseline loss and mild edge loss |

### Cited Findings

**The best practitioner evidence: a five-company fab survey**
- A 2002–2003 study sponsored by International Sematech surveyed fabs at five companies (one in Asia, two in Europe, two in the USA). Edge loss was "the dominant systematic mechanism across all participants", and it needed "tuning of photo, etch, deposition and CMP recipes". [FT] — [Leachman, Yield Modeling and Analysis, UC Berkeley 2014](https://fog.misty.com/perry/cod/references/yield_models.pdf)
- The survey attributes edge loss to incomplete films near the edge and to backside films prone to delamination, and says it "may involve deficiencies in lithography, etch, CMP and/or film deposition". [FT] — [Leachman](https://fog.misty.com/perry/cod/references/yield_models.pdf)
- Other signatures it lists: edge loss heavier at certain angles ("beards", "bananas"), exposure-field "checkerboards", photo loss rising toward the edge, whole failed rows from test, "stalactites" and "fingers" from lifting films, centre loss ("bull's eye"), and doughnuts or concentric rings. [FT] — [Leachman](https://fog.misty.com/perry/cod/references/yield_models.pdf)
- It says doughnuts sometimes result "from out-gassing or voids" and sometimes "from improper equipment calibration". It gives no cause for centre loss. [FT] — [Leachman](https://fog.misty.com/perry/cod/references/yield_models.pdf)

**Pattern-to-cause tables in ML papers, which conflict**
- One 2026 preprint table (adapted from Shin et al. 2024) gives: Center = irregular RF operation or unusual liquid flow; Donut = residue left by photoresist cleaning; Edge-Loc = irregular anneal temperature or load-lock valve impurities; Edge-Ring = abnormal temperature regulation in RTP or a cold process; Loc = slit-valve leaks, poor pumping or vibration; Near-full = photoresist rupture from electron overcharge in plasma ion implant; Scratch = transfer robots, handling or CMP; Random = abnormal vacuum, gas or fluid eruption. [FT for the preprint; Shin et al. not read] — [arXiv 2607.00961](https://arxiv.org/pdf/2607.00961)
- A different paper ties Center to thin-film deposition failure, Edge-Ring mainly to abnormal etching, and Edge-Loc to uneven heating in diffusion (citing Hansen et al. 1997). [SN; publisher blocked access] — [ScienceDirect S0957417423010461](https://www.sciencedirect.com/science/article/abs/pii/S0957417423010461)
- A third says Center comes from abnormal liquid flow or pressure and Edge-Loc from pollution. [FT] — [ASP-DAC 2023 Mixwafer](https://www.cse.cuhk.edu.hk/~byu/papers/C154-ASPDAC2023-Mixwafer.pdf)
- A fourth says centre discs "often" correspond to chemical stains or mechanical equipment faults, edge zones to uneven polishing or edge-die effects, and donuts to "possible tooling problems". [FT] — [Ezzat, Liu, Hochbaum, arXiv 2006.13824](https://arxiv.org/pdf/2006.13824)
- A vendor blog gives Center = dispense/spin or chamber centre; Donut = resist redeposition; Edge-Ring = deposition and etch edge effects; straight scratches = handling, arcs = CMP; Near-full = wrong recipe or skipped step. [FT-r; low authority] — [Averroes](https://averroes.ai/blog/wafer-defect-map-analysis)

**Edge-Ring and Edge-Loc**
- Film thickness is often well controlled in the middle of the wafer but poorly near the edge, causing "wholesale die yield losses near the edge". [FT] — [Leachman](https://fog.misty.com/perry/cod/references/yield_models.pdf)
- An SK hynix/KLA-Tencor paper (ASMC 2016) lists edge defects by module: photo (defocus, overlay and CD variation, edge-bead-removal traces), etch (bevel particles and residue), deposition (wafer centring, abnormal coating), cleaning (particles, peeling), CMP (bevel chipping, deep scratches, peeling). Vendor co-authored. [FT-r] — [Semiconductor Engineering reprint](https://semiengineering.com/criticality-of-wafer-edge-inspection-and-metrology-data-to-all-surface-defectivity-root-cause-and-yield-analysis)
- Quantified case: in a deep-trench silicon etch on 200 mm wafers, a placement error above 0.05 mm gave a crescent-shaped defect area on one edge. Loss grew through the maintenance cycle when wafers were off-centre. Single-tool patent. [FT-r] — [US7214552B2](https://patents.google.com/patent/US7214552B2/en)
- Etch edge-ring patents state that electrical and thermal discontinuities between the wafer edge and the edge ring cause processing variation at the wafer edge. [SN] — [US11232933](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11232933)
- In RTP, an abrupt thermal-load change at the edge support can create slip; one patent says as little as 3°C can do so in some models. Regions beside support pins also showed more defects. [SN] — [US8107800](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/8107800), [US8186661](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/8186661) (the snippets did not say which patent made which statement)
- Edge defects also arise from chamber centring errors, handling, and backside particles that move over the edge. [FT-r] — [Semiconductor Engineering](https://semiengineering.com/defect-challenges-grow-at-the-wafer-edge)

**Scratch**
- Manual removal of wafers from a boat gives random, irregular scratches. Equipment tends to give straight or arc-shaped scratches in the same area. [FT-r; journalist's narration] — [Semiconductor Engineering](https://semiengineering.com/detecting-slips-scratches-and-cracks-in-wafers-and-dies-becoming-harder/)
- In CMP, diamonds that crack or detach from the pad conditioner can lodge between wafer and pad and scratch the wafer. [SN] — [US11213927](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11213927) (one of several conditioner patents returned; exact patent unconfirmed)
- A spatial-signature patent separates handler scratches from "fine micro-scratching" from CMP, which it treats as a micro-structure signature. [FT-r] — [US5982920](https://patents.google.com/patent/US5982920A/en)

**Donut, Center and Loc**
- A 300 mm resist study reports a yield-reducing "doughnut-type" defect that lands on the wafer as a hollow resin sphere, and links resist-thickness fluctuation to yield. The "doughnut" here appears to be the shape of the individual defect, not a wafer-scale ring. [SN] — [SPIE JM3 4(1) 013006](https://www.spiedigitallibrary.org/journals/journal-of-micro-nanolithography-mems-and-moems/volume-4/issue-01/013006/Selected-implications-of-photoresist-processing-in-300-mm-manufacturing/10.1117/1.1856929.full)
- US5982920 attributes amorphous clusters to "lithography, etch, watermarks, or particle stains", and curvilinear or radial clusters to wafer-spinning processes and mechanical damage. [FT-r] — [US5982920](https://patents.google.com/patent/US5982920A/en)

### Inferences
- **Symmetry is the physically reliable signal.** Rotating or axisymmetric steps (spin, CMP, showerhead, chuck, RTP) can produce only radial patterns unless centring or symmetry breaks. Edge-Ring versus Edge-Loc is therefore roughly "symmetric edge effect" versus "same family plus broken symmetry". Standard physics reasoning; US7214552B2 is one supporting example.
- **Commonly repeated but weakly sourced:** Center = deposition; Donut = photoresist residue; Edge-Ring = RTP *or* etch; Near-full = implant resist rupture; Loc = slit-valve leak. I found no wafer-level failure-analysis data behind any of them.
- **Citation caution:** Hansen et al. (1997) is cited for Edge-Loc temperature or diffusion causes. In a related patent (which the search results attribute to the same three authors), the furnace and ion-etcher electrode appear only as examples of shared equipment position, not as a mapping to an edge class. The 1997 paper itself was not read.
- **"Loc" and "Random" are residual categories** in physical terms: any off-centre blob, or any high scattered density.

### Gaps
- The original dataset paper (Wu, Jang, Chen 2015) could not be opened, so I cannot say what causes, if any, its authors assigned. I found no evidence that the public labels were confirmed by failure analysis.
- No source gave the share of each class due to each process step.
- A search snippet links central circular patterns to CMP uniformity, but its source could not be identified. Treat as unsourced.
- The full text of the main CMP scratch review ([Kwon et al. 2013](https://link.springer.com/article/10.1007/s40544-013-0026-y)) was not accessible to the tools, so scratch length, width and depth are missing.

## Q2. Random versus systematic: why do failures cluster, and why do normal wafers fail more at the edge and sometimes the centre?

### Takeaway
Independent random defects predict a Poisson map with no spatial correlation, and real maps violate this. Defect density varies between chips, wafers and lots, and a systematic layer with a repeatable spatial signature sits on top. Edge loss belongs to the chronic baseline, not only to abnormal wafers.

### Cited Findings

**Models**
- Poisson: Y = exp(−A·D0). Real defect densities vary "from chip to chip, from wafer to wafer, and even from lot to lot", and defects "tend to cluster together", so Poisson underestimates yield for large die or more than one expected defect per die. [FT] — [Leachman](https://fog.misty.com/perry/cod/references/yield_models.pdf)
- Negative binomial: Y = (1 + A·D0/α)^(−α), obtained by letting defect density follow a gamma distribution. α = 1 gives the Seeds model, α ≈ 5 approximates Murphy, and α ≥ about 10 is essentially Poisson. Smaller α means stronger clustering. [FT] — [Leachman](https://fog.misty.com/perry/cod/references/yield_models.pdf)
- A practical range of α = 0.3 to 5.0 is reported, attributed to Stapper. [FT-r; secondary source] — [GlobalSino](https://www.globalsino.com/ICsAndMaterials/page4304.html)
- Stapper (1986) found that α depends on the area of the counting window, with maximum clustering at certain areas. [SN, abstract] — [Stapper 1986 record](https://www.bohrium.com/paper-details/on-yield-fault-distributions-and-clustering-of-particles/811797991462535170-2701)
- Critical area is the layout area where a defect of a given size causes a fault. Patents commonly use a defect-size density proportional to 1/r³. [SN] — [US6317859](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/6317859), [US6178539](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/6178539)
- Not every defect kills: in a 1994 inspection study, 44% of die with an in-line defect failed final sort. [FT] — [Wallace, ISSM 1994](https://bbp.kla.com/wp-content/themes/pint/assets/bbp/pdf/1994-issm-2130-wallace-development-of-an-optimal-sampling-strategy-for-wafer-inspection.pdf)

**Why failures cluster**
- Clusters arise when process steps are improperly executed. Example: an oxide grown too thick makes many contiguous circuits fail for the same reason. [FT-r] — [US5240866](https://patents.google.com/patent/US5240866A/en)

**How large the systematic part is**
- In the Sematech survey, once particle excursions are counted as systematic, systematic losses exceeded baseline random losses in every case except one 350 nm process, even for mature technologies. [FT] — [Leachman, Table 3](https://fog.misty.com/perry/cod/references/yield_models.pdf)
- Overall yield divided by mid-wafer yield ranged from 85% to 99% across the surveyed devices, so edge loss differs a lot between products and fabs. [FT] — [Leachman, Table 3](https://fog.misty.com/perry/cod/references/yield_models.pdf)

**Edge and centre on ordinary wafers**
- A 1987 study of several products, two technologies and two wafer sizes found a pronounced radial dependence, with a knee about 10 mm from the periphery and a steep drop in the final 5 mm. [SN, abstract] — [Ferris-Prabhu et al., catalogue record](https://katalog.lib.cas.cz/KNAV/EdsRecord/edsair,edsair.doi...........e43334cfa2b9d110f1ae04b718569512)
- Its authors concluded that edge loss is of a gross nature and not caused by design, technology, wafer size or random defects. [SN, abstract] — [Scilit record](https://scilit.com/publications/74c8e034fc9fe331fdd68c374ad16107)
- One patent puts edge-yield loss at "typically 10 to 40%" relative to centre die on 300 mm wafers. Background assertion with no data. [SN] — [US9857312](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/9857312)
- Leachman's example composite yield map shows poor edge yield and poor yield "in the dead center", which he calls "clearly systematic problems". [FT] — [Leachman](https://fog.misty.com/perry/cod/references/yield_models.pdf)

### Inferences
- **Worked example [CALC]:** with one expected fault per die, Poisson gives exp(−1) = 36.8% yield; negative binomial with α = 0.5 gives (1+2)^(−0.5) = 57.7%. The same average defect count can leave very different maps.
- **"none" is a mixture:** baseline random failures plus mild chronic edge or centre loss. The boundary between "none" and Edge-Ring, Edge-Loc or Center is one of degree and labelling judgement, not a physical switch.
- **Why the centre can fail:** it is the singular point of every rotating or axisymmetric step (zero surface speed in spinning, dispense point, gas-inlet axis). Reasoning from geometry; no source read measured its frequency.
- α is not a constant of nature. It depends on window size, so fitted values from different die sizes are not directly comparable.
- Random defects can form chance clusters, so a small cluster alone does not prove an assignable cause.

### Gaps
- No modern (300 mm, below 28 nm) public dataset of failure rate by radius was found.
- The original Stapper and Koren papers were not read in full.

## Q3. How do die size, wafer diameter, edge exclusion, node and design change the appearance of the same defect?

### Takeaway
The defect lives in millimetres and the map lives in dies. Die pitch sets how many cells a defect covers, while layout, layer and node set whether each covered die actually fails. A fixed-size image of a map discards the physical scale.

### Cited Findings
- For a 300 mm wafer, a 150 mm scratch could include 6 dies on a 90-die wafer and 53 dies on a 2,446-die wafer. [FT-r; journalist's example] — [Semiconductor Engineering](https://semiengineering.com/detecting-slips-scratches-and-cracks-in-wafers-and-dies-becoming-harder/)
- Edge losses are larger on wafers with larger die, so part of edge loss gets absorbed into fitted D0. [FT] — [Leachman](https://fog.misty.com/perry/cod/references/yield_models.pdf)
- Smaller edge exclusion gives more die per wafer but makes edge-die yield more critical. The same paper ties worsening edge problems at 2x nm and beyond to stress from multi-film stacking. [FT-r] — [SK hynix/KLA ASMC 2016](https://semiengineering.com/criticality-of-wafer-edge-inspection-and-metrology-data-to-all-surface-defectivity-root-cause-and-yield-analysis)
- In the Sematech survey, back-end and photo-related losses grew from 0.35 µm to 0.18 µm. Front-end systematic problems dominated early production; back-end problems dominated later in process life. [FT] — [Leachman](https://fog.misty.com/perry/cod/references/yield_models.pdf)
- Missing patterns in photo shots were prominent for large die such as microprocessors; voids and poisoned vias for low-power wireless devices. So the mechanism mix depends on product. [FT] — [Leachman](https://fog.misty.com/perry/cod/references/yield_models.pdf)
- Survey yields for SRAM and flash were counted after repair. [FT] — [Leachman](https://fog.misty.com/perry/cod/references/yield_models.pdf)
- WM-811K reportedly has 632 distinct map sizes, from (6, 21) to (300, 202). One author's tally. [SN] — [NYC Data Science blog](https://nycdatascience.com/blog/student-works/capstone/capstone/)
- One common WM-811K map size is 27 × 25 with 518 dies. [SN] — [waferCNN repository](https://github.com/abuebayyeh/waferCNN) (the snippet did not separate this from the authors' [paper](https://bura.brunel.ac.uk/bitstream/2438/23723/5/FullText.pdf))

### Inferences

**Dies touched by a scratch [CALC]**
- A thin straight scratch of length L at angle θ on dies of width w and height h crosses about 1 + L(|cos θ|/w + |sin θ|/h) dies. For square die of pitch p averaged over angle, this is about 1 + 1.27·L/p.
- Check on the published example: 90 dies on 300 mm implies p ≈ 28 mm, giving 6–9 dies, which matches "6". For 2,446 dies, p ≈ 5.4 mm gives about 29–40 dies for square die. The quoted 53 would need strongly elongated die, a wide or curved scratch, or another assumption. **Use the example for direction, not as a constant.**
- This counts *touched* dies. Failed dies are fewer: some touched die survive, so the line has gaps. The 44% figure above covers all in-line defect types and must not be used as a scratch kill rate.

**Share of wafer area in the outer band [CALC: 1 − ((R−b)/R)²]**

| Diameter | Outer 3 mm | Outer 5 mm | Outer 10 mm |
|---|---|---|---|
| 150 mm | 7.8% | 12.9% | 24.9% |
| 200 mm | 5.9% | 9.8% | 19.0% |
| 300 mm | 4.0% | 6.6% | 12.9% |

- A band of fixed millimetre width is a smaller *fraction* of a larger wafer. With large die it occupies less than one die ring and may appear broken; with small die it becomes several solid rings.
- The same tool fault can therefore be labelled Edge-Ring on one product, and Edge-Loc or none on another.
- With few dies, Center, Donut and Loc also become hard to separate: a donut hole smaller than about one die disappears.
- Repair or redundancy in memory hides defects that would fail a logic die.
- Resizing maps to one grid makes a one-die-wide scratch thicker or thinner depending on original die count. Die count or pitch is physically meaningful context, although it can also act as a product or lot shortcut.

### Gaps
- WM-811K sources found here do not state wafer diameter, node, product type, test programme or edge exclusion, so physical millimetres cannot be recovered with certainty.
- No measured kill probability per die for wafer-scale scratches was found.

## Q4. How do lot, slot, chamber, and process history shape patterns?

### Takeaway
A finished map is the overlay of hundreds of steps. Wafers that shared a tool position share patterns, so similarity follows equipment history (lot, chamber, slot parity, batch position). Maps in one lot are not independent samples.

### Cited Findings
- Wafers exposed to the same end of a furnace or the same ion-etcher electrode may share a pattern. [FT-r] — [US5240866](https://patents.google.com/patent/US5240866A/en)
- With a two-chamber tool, a bad first chamber makes odd-slot wafers yield lower than even-slot wafers. If slot order never changes through the line, slot and chamber become correlated, making the faulty tool "difficult, if not impossible" to identify without randomising wafer order. [FT-r] — [US8015040B2](https://patents.google.com/patent/US8015040B2/en)
- Processing order matters too: yield rising steadily with wafer sequence indicates a warm-up effect. Whole-wafer averages miss problems that repeat at the same location on every wafer. [SN] — [US5716856](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/5716856), [US6389366](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/6389366)
- The Sematech survey lists lower yield on the first wafer in a lot, sometimes from excess particles. [FT] — [Leachman](https://fog.misty.com/perry/cod/references/yield_models.pdf)
- Slot-specific example: a dummy wafer reused in slot 25 of SiGe deposition built up film on its edge; peeling particles contaminated product wafers and caused "serious edge yield loss". [FT-r] — [SK hynix/KLA ASMC 2016](https://semiengineering.com/criticality-of-wafer-edge-inspection-and-metrology-data-to-all-surface-defectivity-root-cause-and-yield-analysis)
- That paper also traces edge defects to the crossover of edge-bead-removal lines from successive steps, a genuine multi-step cause. [FT-r] — [same source](https://semiengineering.com/criticality-of-wafer-edge-inspection-and-metrology-data-to-all-surface-defectivity-root-cause-and-yield-analysis)
- Stacking maps within or across lots reveals signatures too subtle on one wafer. [FT-r] — [US5982920](https://patents.google.com/patent/US5982920A/en)
- Reticle-correlated yield loss follows the exposure-field layout and is treated as separate from fab-wide systematic loss. [SN] — [US6768961](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/6768961). Finding the repeated position can identify the reticle and stepper. [SN] — [US8312395](https://patents.google.com/patent/US8312395)
- Mixed patterns are commonly explained by defects from different layers accumulating on one wafer. Stated as researchers' belief. [FT] — [ASP-DAC 2023](https://www.cse.cuhk.edu.hk/~byu/papers/C154-ASPDAC2023-Mixwafer.pdf)
- Different equipment, settings, resists or solvents between development and production fabs caused systematic yield loss, and small changes in water or solvents caused yield crashes. [FT] — [Leachman](https://fog.misty.com/perry/cod/references/yield_models.pdf)
- WM-811K covers 811,457 maps from about 46,000 lots. Sources disagree: 46,293 versus 46,393. [SN] — [arXiv 2411.19422](https://arxiv.org/pdf/2411.19422), [NSF PAR 10568511](https://par.nsf.gov/servlets/purl/10568511) (snippets did not tie each count firmly to one URL; verify from the data)

### Inferences
- **Average lot size [CALC]:** 811,457 / 46,293 ≈ 17.5 maps per lot. Many lots are therefore incomplete relative to a conventional 25-wafer lot, which limits slot analysis.
- Random train/test splits that place wafers of one lot on both sides probably overstate performance on a new fab, product or period. Lot-, product- or time-based splits match the physics better.
- Reticle repeaters have no class of their own in WM-811K; such maps could sit in none, Random or Loc. This is a gap in the label set.
- Notch orientation matters for handler, slit-valve and furnace-boat causes. If orientation is preserved, angle carries information about cause even when the shape class does not need it. Rotation augmentation is reasonable for shape labels but discards this.

### Gaps
- No public source quantified within-lot versus between-lot map similarity.
- The public labels have no chamber or tool history, so these mechanisms cannot be verified on WM-811K.

## Q5. What can a pass/fail map not tell us?

### Takeaway
The map records where dies failed, not which layer, step, tool, time or electrical mode was involved. It can narrow the *symmetry and type of contact* behind a failure, but naming a process step needs bin codes, in-line inspection, metrology or equipment history.

### Cited Findings
- Wafer maps show pass/fail but do not by themselves reveal which yield mechanism is responsible. [SN] — [US6768961](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/6768961)
- Root-cause patents attach causes supplied by an expert, output a *probability* that an earlier cause applies, and use the wafer's equipment history. [SN] — [US12229945](https://patents.google.com/patent/US12229945), [US11763446](https://patents.google.com/patent/US11763446)
- The conflicting cause tables in Q1 are direct evidence that one shape maps to many causes. — [arXiv 2607.00961](https://arxiv.org/pdf/2607.00961), [arXiv 2006.13824](https://arxiv.org/pdf/2006.13824), [ASP-DAC 2023](https://www.cse.cuhk.edu.hk/~byu/papers/C154-ASPDAC2023-Mixwafer.pdf)
- Whole failed rows can come from the test itself rather than the wafer process. [FT] — [Leachman](https://fog.misty.com/perry/cod/references/yield_models.pdf)
- Parametric tests and in-line inspection are usually sampled and exclude edge die, so edge loss often first appears at die sort. [FT] — [Leachman](https://fog.misty.com/perry/cod/references/yield_models.pdf)

### Inferences

**Pairs that a binary map generally cannot separate**

| Look the same | Why | Evidence that would separate them |
|---|---|---|
| Edge ring from etch, deposition, CMP, RTP or lithography | All depend on radius | Film and CD metrology, bin codes, chamber history |
| Centre disc from dispense, RF/plasma, gas flow or CMP | Same axis of symmetry | Tool commonality, thickness maps |
| Handling scratch versus CMP scratch when short or broken | Few dies, curvature not measurable | Optical inspection, layer of defect |
| Particle burst versus high random baseline | Both scattered | Time trend, in-line particle counts |
| Two overlaid mild faults versus one complex fault | Layers are collapsed into one map | Layer-by-layer inspection |
| Real wafer fault versus probe or tester fault | Both give failed dies | Retest, probe-card position |
| Any cause of Near-full | Failure saturates, shape is lost | Process log, parametric test |

**Universal versus specific**

| Likely transfers across fabs and eras | Specific to fab, product or era |
|---|---|
| Circular symmetry gives discs and rings; contact gives lines and arcs | Which tool or step causes a shape |
| Edge is the weakest zone | Width and severity of edge loss |
| Failures cluster; Poisson is only a baseline | α, D0 and critical area |
| Shared equipment position gives shared patterns | Lot routing, chamber count, slot policy |
| Dies hit scales with defect length / die pitch | Die count, aspect ratio, exposure-field layout |
| One shape has many causes | Class frequencies and the label threshold for "none" |

- The left column is physics and geometry supported by the sources above, but no source tested transfer between fabs directly. The split is my synthesis.
- Consequence for classifiers: a WM-811K model learns a *shape vocabulary*. That may transfer. A claim that it performs root-cause diagnosis is not supported by the dataset alone.

### Gaps
- No study was found that measures how often experts name the correct root cause from the binary map alone.
- No controlled cross-fab comparison of the same defect mechanism was found.
- WM-811K's reduction of test bins to pass/fail removes electrical mode information; how much this costs is not quantified in the sources read.

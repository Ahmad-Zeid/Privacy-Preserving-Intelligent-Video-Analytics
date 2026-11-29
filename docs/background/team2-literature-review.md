# Team 2 literature review

Peer-reviewed sources for Team 2 (actions, ownership, events), current to 2026. Compiled Nov 29, 2026.

**Legend:** **[J]** peer-reviewed journal · **[C]** peer-reviewed conference (cited only where it introduced a method we use) · **[W]** workshop · **[P]** preprint or technical report (not peer-reviewed) · **[R]** evaluation plan or report. Year = issue year. Titles, venues and identifiers were checked by web search on Nov 29, 2026. **†** = a detail is unconfirmed (stated next to it); check the DOI before it goes into the report. Audited on Nov 29, 2026 (see `docs/p1/audit-report.md` §4).

### 1. Surveys that frame the whole project
- **[J]** Sun, Ke, Rahmani, Bennamoun, Wang, Liu. *Human Action Recognition From Various Data Modalities: A Review.* **IEEE TPAMI** 45(3):3200–3225, 2023. [IEEE Xplore](https://ieeexplore.ieee.org/document/9795869). Covers RGB vs. skeleton vs. fusion, which is exactly our keypoint-vs-RGB-vs-fusion table.
- **[J]†** Liu et al. *A Systematic Review of Skeleton-Based Action Recognition: Methods, Challenges, and Future Directions.* **IEEE TNNLS** 37(5):2046–2065, 2026. DOI 10.1109/TNNLS.2025.3632689. († PubMed lists the first author as Liu; one citing paper says Li.) [PubMed](https://pubmed.ncbi.nlm.nih.gov/41359741/). Most recent skeleton review; flags low-label and few-shot classes, which is our MEVA situation.
- **[J]** Liu, Y. et al. *Privacy-Preserving Video Anomaly Detection: A Survey.* **IEEE TNNLS**, 2025. [IEEE Xplore](https://ieeexplore.ieee.org/document/11147183/) · [arXiv:2411.14565](https://arxiv.org/abs/2411.14565). Taxonomy of privacy-preserving surveillance analytics, including skeleton-based pipelines. → framing for the whole project.

### 2. Pose-only action recognition (P1)
- **[J]†** Myung, Su, Xue, Wang. *DeGCN: Deformable Graph Convolutional Networks for Skeleton-Based Action Recognition.* **IEEE TIP**, 2024. DOI 10.1109/TIP.2024.3378886. († Volume and pages: a citing paper gives 33:2477–2490, the author copy says vol. 32. Cite by DOI.) [author copy](https://discovery.ucl.ac.uk/10189813/1/WoominMyung-TIP-2024.pdf). A current strong GCN, and a candidate upgrade.
- **[C]** Yan, Xiong, Lin. *Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action Recognition (ST-GCN).* AAAI 2018. [arXiv:1801.07455](https://arxiv.org/abs/1801.07455). → our architecture. Note: we use its single "uniform" adjacency partition (an ablation in the paper), not the 3-subset spatial partitioning, which keeps the model small for MEVA-sized data.
- **[C]** Duan et al. *Revisiting Skeleton-based Action Recognition (PoseC3D).* CVPR 2022. [arXiv:2104.13586](https://arxiv.org/abs/2104.13586). Reports that its heatmap-based model is more robust to pose-estimation noise than GCNs. → motivates the person-size ablation; also has an RGB+pose fusion reference design.
- **[P]** Jiang et al. *RTMPose: Real-Time Multi-Person Pose Estimation based on MMPose.* Technical report, 2023. [arXiv:2303.07399](https://arxiv.org/abs/2303.07399). → keypoint extractor (tool citation, same model as Team 1).
- **[P]** **Skeleton + object** (preprints; we found no peer-reviewed version): Wen et al. 2025 ([arXiv:2501.05066](https://arxiv.org/abs/2501.05066)) add object nodes to the skeleton graph; an assembly-task study ([arXiv:2306.05844](https://arxiv.org/abs/2306.05844)) shows pure skeletons do badly on object interactions. → motivates the **Pose + Object extension**. The required model stays pose-only (17 joints); the extension is reported separately.

### 3. RGB / VLM baselines (P2) and fusion
- **[J]** Sun et al., TPAMI 2023 (above): fusion vs. co-learning of RGB and skeleton.
- **[C]** Li et al. *MViTv2.* CVPR 2022. [arXiv:2112.01526](https://arxiv.org/abs/2112.01526).
- **[J]†** Zhang, Huang, Jin, Lu. *Vision-Language Models for Vision Tasks: A Survey.* IEEE TPAMI, 2024. [arXiv:2304.00685](https://arxiv.org/abs/2304.00685). → zero-shot framing. († Search confirmed the paper and a journal listing, but not the TPAMI venue and year.)
- **[P]** Qwen Team. *Qwen3-VL Technical Report*, 2025. [arXiv:2511.21631](https://arxiv.org/abs/2511.21631). Tool citation.

### 4. Privacy claims
- **[J]** Wu, Wang, Wang, Jin, Wang. *Privacy-Preserving Deep Action Recognition: An Adversarial Learning Framework and a New Dataset.* **IEEE TPAMI**, 2022 (online 2020). DOI 10.1109/TPAMI.2020.3026709. [arXiv:1906.05675](https://arxiv.org/abs/1906.05675). The standard privacy-vs-utility protocol (PA-HMDB51). → how to frame the blur ablation.
- **[J]** Liu et al., TNNLS 2025 (above).
- **[C]** Moon et al. *Anonymization for Skeleton Action Recognition.* AAAI 2023. [arXiv:2111.15129](https://arxiv.org/abs/2111.15129). Their baseline classifiers re-identify people from skeletons ~80% of the time and predict gender ~87% (NTU60 / ETRI). → our privacy claim is "no faces or appearance", not "anonymous": stated as a limitation.
- **[C]** Dave, Chen, Shah. *SPAct.* CVPR 2022. [arXiv:2203.15205](https://arxiv.org/abs/2203.15205).

### 5. Ownership and abandoned objects (P3, and P1's event rules)
- **[J]** Kim, Ahn, Jo, Park, Lee, Kim. *A Foundational Research Framework for Real-World Abandoned Object Detection: Train-Free Baseline and a Standardized Benchmark.* **Expert Systems with Applications** 303, 2026. DOI 10.1016/j.eswa.2025.130658. [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0957417425042733). The newest owner-identification baseline (spatio-temporal owner assignment + TOAST benchmark). → closest prior work to our rules baseline.
- **[J]†** *A System for Real-Time Detection of Abandoned Luggage.* **Sensors** 25(9):2872, 2025. († Authors not checked.) [MDPI](https://www.mdpi.com/1424-8220/25/9/2872). YOLOv11 + ByteTrack + ownership inference, similar to our pipeline.
- **[J]** Luna et al. *Abandoned Object Detection in Video-Surveillance: Survey and Comparison.* **Sensors** 18(12):4290, 2018. [MDPI](https://www.mdpi.com/1424-8220/18/12/4290). Defines the stages: owner, unattended, abandoned.
- **[J]†** Jiang et al. († first author from a secondary summary) *A Survey of Deep Learning-Based Pedestrian Trajectory Prediction: Challenges and Solutions.* **Sensors** 25(3):957, 2025. [MDPI](https://www.mdpi.com/1424-8220/25/3/957); and *A Review of Pedestrian Trajectory Prediction Methods Based on Deep Learning Technology*, **Sensors** 25:7360, 2025. [DOI](https://doi.org/10.3390/s25237360). Interaction modelling with RNN → GCN → Transformer. → justifies the GRU-per-pair → pair-transformer progression.
- **[C]** Salzmann et al. *Trajectron++*, ECCV 2020 ([arXiv:2001.03093](https://arxiv.org/abs/2001.03093)); Yuan et al. *AgentFormer*, ICCV 2021 ([arXiv:2103.14023](https://arxiv.org/abs/2103.14023)). Attention across agents is the template for the pair transformer.
- **[W]** Benchmark origin: Smith, Quelhas, Gatica-Perez, *Detecting Abandoned Luggage Items in a Public Space*, PETS 2006 workshop ([PDF](https://infoscience.epfl.ch/record/146293/files/smith-PETS-2006.pdf)), PETS defines attended within 2 m and abandoned beyond 3 m with a 30 s alarm. These are the sources of our 2 m / 3 m thresholds; we start at 10 s for short demo scenes.

### 6. Data and event scoring
- **[C]** Corona et al. *MEVA.* WACV 2021. [arXiv:2012.00914](https://arxiv.org/abs/2012.00914).
- **[R]** NIST *TRECVID ActEV evaluation plan* ([PDF](https://actev.nist.gov/pub/TRECVID_ActEV_2021_EvaluationPlan.pdf)): Pmiss vs. false alarms per minute on MEVA. → we report event P/R/F1 (±2 s) **and** false alarms per minute.

### Gaps (worth saying in the report)
- In our search we found **no peer-reviewed paper that learns ownership as a sequence model over person–object pairs**; the newest journal work we found (Kim et al., ESWA 2026) is train-free. This is likely, but not proven, to be Team 2's novelty.
- Skeleton + object interaction has only preprints so far.

### How this shapes our plan
1. P1 trains the **required pose-only ST-GCN** (17 joints) and, separately, a **Pose + Object extension** (2 object-box nodes chosen without the label). They use the same split, classes and settings, and are reported side by side.
2. ST-GCN baseline, with DeGCN (TIP 2024) as the "current" model if week 2 has room.
3. Person-height ablation (PoseC3D's argument about noisy 2D pose).
4. Event scoring adds false alarms per minute (ActEV).
5. The privacy section cites the TPAMI/TNNLS work, and Moon et al. as a limitation.

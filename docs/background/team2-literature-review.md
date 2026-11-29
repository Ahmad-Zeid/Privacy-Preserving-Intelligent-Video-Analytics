# Team 2 literature review

Peer-reviewed sources for Team 2 (actions, ownership, events), current to 2026. Compiled Nov 29, 2026.

**Legend:** **[J]** = peer-reviewed journal, **[C]** = peer-reviewed top conference (cited only where it introduced a method we actually use), year = issue year. Everything was checked by web search unless marked †. † means cited from memory, so confirm the DOI before it goes into the report.

### 1. Surveys that frame the whole project
- **[J]** Sun, Ke, Rahmani, Bennamoun, Wang, Liu. *Human Action Recognition From Various Data Modalities: A Review.* **IEEE TPAMI** 45(3):3200–3225, 2023. [IEEE Xplore](https://ieeexplore.ieee.org/document/9795869). Covers RGB vs. skeleton vs. fusion, which is exactly our keypoint-vs-RGB-vs-fusion table.
- **[J]** Liu et al. *A Systematic Review of Skeleton-Based Action Recognition: Methods, Challenges, and Future Directions.* **IEEE TNNLS** 37(5):2046–2065, 2026. DOI 10.1109/TNNLS.2025.3632689. [PubMed](https://pubmed.ncbi.nlm.nih.gov/41359741/). Most recent skeleton review; flags low-label and few-shot classes, which is our MEVA situation.
- **[J]** Liu, Y. et al. *Privacy-Preserving Video Anomaly Detection: A Survey.* **IEEE TNNLS**, 2025. [IEEE Xplore](https://ieeexplore.ieee.org/document/11147183/) · [arXiv:2411.14565](https://arxiv.org/abs/2411.14565). Taxonomy of privacy-preserving surveillance analytics, including skeleton-based pipelines. → framing for the whole project.

### 2. Pose-only action recognition (P1)
- **[J]** Myung, Su, Xue, Wang. *DeGCN: Deformable Graph Convolutional Networks for Skeleton-Based Action Recognition.* **IEEE TIP** 33:2477–2490, 2024. DOI 10.1109/TIP.2024.3378886. [author copy](https://discovery.ucl.ac.uk/10189813/1/WoominMyung-TIP-2024.pdf). A current strong GCN, and a candidate upgrade.
- **[C]** Yan, Xiong, Lin. *ST-GCN.* AAAI 2018. [arXiv:1801.07455](https://arxiv.org/abs/1801.07455). → our baseline architecture.
- **[C]** Duan et al. *Revisiting Skeleton-based Action Recognition (PoseC3D).* CVPR 2022. [arXiv:2104.13586](https://arxiv.org/abs/2104.13586). GCNs are fragile to noisy 2D pose. → motivates the person-height ablation; also has an RGB+pose fusion reference design.
- **[C]** Jiang et al. *RTMPose.* 2023 (tech report). [arXiv:2303.07399](https://arxiv.org/abs/2303.07399). → keypoint extractor (tool citation, not peer-reviewed).
- **Skeleton + object** (no journal version found yet; preprints): Wen et al. 2025 ([arXiv:2501.05066](https://arxiv.org/abs/2501.05066)) add object nodes to the skeleton graph; an assembly-task study ([arXiv:2306.05844](https://arxiv.org/abs/2306.05844)) shows pure skeletons do badly on object interactions. → our object-node design. These are cited as preprints.

### 3. RGB / VLM baselines (P2) and fusion
- **[J]** Sun et al., TPAMI 2023 (above): fusion vs. co-learning of RGB and skeleton.
- **[C]** Li et al. *MViTv2.* CVPR 2022. [arXiv:2112.01526](https://arxiv.org/abs/2112.01526).
- **[J]†** Zhang, Huang, Jin, Lu. *Vision-Language Models for Vision Tasks: A Survey.* IEEE TPAMI, 2024. [arXiv:2304.00685](https://arxiv.org/abs/2304.00685). → zero-shot framing. Search confirmed the paper but not the venue.
- Qwen Team. *Qwen3-VL Technical Report*, 2025. [arXiv:2511.21631](https://arxiv.org/abs/2511.21631). Tool citation.

### 4. Privacy claims
- **[J]** Wu, Wang, Wang, Jin, Wang. *Privacy-Preserving Deep Action Recognition: An Adversarial Learning Framework and a New Dataset.* **IEEE TPAMI**, 2022 (online 2020). DOI 10.1109/TPAMI.2020.3026709. [arXiv:1906.05675](https://arxiv.org/abs/1906.05675). The standard privacy-vs-utility protocol (PA-HMDB51). → how to frame the blur ablation.
- **[J]** Liu et al., TNNLS 2025 (above).
- **[C]** Moon et al. *Anonymization for Skeleton Action Recognition.* AAAI 2023. [arXiv:2111.15129](https://arxiv.org/abs/2111.15129). People can still be re-identified from skeletons. → stated as a limitation in the report.
- **[C]** Dave, Chen, Shah. *SPAct.* CVPR 2022. [arXiv:2203.15205](https://arxiv.org/abs/2203.15205).

### 5. Ownership and abandoned objects (P3, and P1's event rules)
- **[J]** Kim, Ahn, Jo, Park, Lee, Kim. *A Foundational Research Framework for Real-World Abandoned Object Detection: Train-Free Baseline and a Standardized Benchmark.* **Expert Systems with Applications** 303, 2026. DOI 10.1016/j.eswa.2025.130658. [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0957417425042733). The newest owner-identification baseline (spatio-temporal owner assignment + TOAST benchmark). → closest prior work to our rules baseline.
- **[J]** *A System for Real-Time Detection of Abandoned Luggage.* **Sensors** 25(9):2872, 2025. [MDPI](https://www.mdpi.com/1424-8220/25/9/2872). YOLOv11 + ByteTrack + ownership inference, similar to our pipeline.
- **[J]** Luna et al. *Abandoned Object Detection in Video-Surveillance: Survey and Comparison.* **Sensors** 18(12):4290, 2018. [MDPI](https://www.mdpi.com/1424-8220/18/12/4290). Defines the stages: owner, unattended, abandoned.
- **[J]** Jiang et al. *A Survey of Deep Learning-Based Pedestrian Trajectory Prediction: Challenges and Solutions.* **Sensors** 25(3):957, 2025. [MDPI](https://www.mdpi.com/1424-8220/25/3/957); and *A Review of Pedestrian Trajectory Prediction Methods Based on Deep Learning Technology*, **Sensors** 25:7360, 2025. [DOI](https://doi.org/10.3390/s25237360). Interaction modelling with RNN → GCN → Transformer. → justifies the GRU-per-pair → pair-transformer progression.
- **[C]** Salzmann et al. *Trajectron++*, ECCV 2020 ([arXiv:2001.03093](https://arxiv.org/abs/2001.03093)); Yuan et al. *AgentFormer*, ICCV 2021 ([arXiv:2103.14023](https://arxiv.org/abs/2103.14023)). Attention across agents is the template for the pair transformer.
- Benchmark origin: Smith et al., PETS 2006 workshop ([PDF](https://infoscience.epfl.ch/record/146293/files/smith-PETS-2006.pdf)), the source of the 2 m / 3 m thresholds.

### 6. Data and event scoring
- **[C]** Corona et al. *MEVA.* WACV 2021. [arXiv:2012.00914](https://arxiv.org/abs/2012.00914).
- NIST *TRECVID ActEV evaluation plan* ([PDF](https://actev.nist.gov/pub/TRECVID_ActEV_2021_EvaluationPlan.pdf)): Pmiss vs. false alarms per minute on MEVA. → we report event P/R/F1 (±2 s) **and** false alarms per minute.

### Gaps (worth saying in the report)
- No journal paper does **ownership as learned sequence modelling over person–object pairs**. The newest journal work (Kim et al., ESWA 2026) is still rule/train-free. This is Team 2's novelty.
- Skeleton + object interaction has only preprints so far.

### How this shapes our plan
1. P1's keypoint model gets **object-box nodes**.
2. ST-GCN baseline, with DeGCN (TIP 2024) as the "current" model if week 2 has room.
3. Person-height ablation (PoseC3D's argument about noisy 2D pose).
4. Event scoring adds false alarms per minute (ActEV).
5. The privacy section cites the TPAMI/TNNLS work, and Moon et al. as a limitation.

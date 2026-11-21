# Team split and scope proposal

Drafted Nov 10, 2026. Status: **agreed by the team** (recorded in `docs/decisions/0001-pipeline-team-split.md`). Team members are listed in `AGENTS.md`. It replaces sections 2 and 5 of `docs/background/planning-notes-2026-11-10.md` (the Custody / Behavior split and the repo layout). Everything else in that file (datasets, tools, compute, recording day, privacy rules) still stands unless noted in section 8 below.

## 1. Decision in brief

- **Keep the coordinator's two team titles**, and split along the pipeline, not by event type.
  - **Team 1, Video AI & System Integration (4 people):** turns raw video into face-blind tracks, and ships the system. Owns the annotation pipeline, detector, tracking, head blurring, re-identification, API on AWS and dashboard.
  - **Team 2, Behavioral AI & Pattern Recognition (3 people):** turns tracks into meaning. Owns object-to-owner linking, action recognition and the configurable event/indicator engine.
- **One repository**, with one folder per team and a small shared `contracts/` folder.
- **One interface between the teams:** Team 1 writes `tracks.jsonl`; Team 2 reads it and writes `ownership.jsonl` and `events.jsonl`; Team 1's API and dashboard display them.
- The split maps onto the four components of the Airbus brief two-and-two: annotation pipeline + AWS deployment (Team 1), owner linking + behavior/event recognition (Team 2).

## 1b. Joint project scope

**Goal:** a working, face-blind video analytics proof of concept that implements the Airbus brief end to end. It should be ready to demo to Airbus in late December on footage the system has never seen.

**What the system does.** It takes a recorded video clip (uploaded through the API) and returns:
- an anonymized annotated video, with heads blurred, tracked people and objects, and owner links drawn;
- an ownership timeline: for each object, who owns it over time and its state (carried, attended, unattended, abandoned);
- an event list with times, people, objects, confidence and the evidence behind each event;
- a dashboard showing the video next to the event timeline.

**Core indicators (7):** unattended object, abandoned object, handoff, object taken by a non-owner, object left in a zone, restricted-zone entry, loitering. All thresholds and zones live in `configs/indicators.yaml`, so Airbus can plug in their own indicators without code changes.

**Joint work (both teams):**
- data contracts between the teams (`tracks`, `ownership`, `events`), frozen Thu Nov 12;
- staged recording day (Wed Nov 18) and the held-out test set;
- the end-to-end pipeline, with a full run every Friday;
- end-to-end evaluation: event precision / recall / F1 on the staged test set and on MEVA clips, plus throughput and cost per video-minute;
- the privacy, bias and responsible-use section;
- the Airbus demo and a backup demo video.

**Constraints:**
- No facial recognition and no facial features; heads are blurred before any downstream model sees a frame.
- No real CCTV. Only public datasets collected with consent (MEVA, MEVID) and our own staged footage.
- IDs are scoped to one video and never linked across days; uploads are deleted after 7 days.
- No emotion, nervousness, demographic or appearance-based indicators.
- Permissively licensed models only (no AGPL YOLO, no non-commercial weights).

**Out of scope:** live streaming (we process recorded clips), real CCTV, cross-day identity, production GPU deployment, Airbus's actual indicators (to be plugged in via config once known). Cross-camera tracking is stretch.

**Done by Wed Dec 16 means:**
1. One API call processes an unseen clip end to end and returns events, ownership and the annotated video.
2. Event results measured on the held-out staged test set and on MEVA.
3. Each team's model comparisons are complete.
4. The privacy claims are backed by measurements: re-ID with heads blurred vs not, and keypoint-only vs RGB action recognition.

**Dec 17 → Airbus visit:** fresh footage, a walk-through of plugging in new indicators via config, and stretch features if time allows.

## 2. Why this split and not the earlier one

Three options were compared.

| | A. Pipeline split (recommended) | B. Custody / Behavior (earlier plan) | C. Two repos, two separate systems |
|---|---|---|---|
| Matches coordinator's titles | Yes, as given | No, needs renaming and justification | Either |
| Matches the brief's 4 components | 2 + 2, no overlap | Each team rebuilds parts of all 4 | Duplicates all 4 |
| Annotation pipelines to build | 1 | 2 (spatial and temporal) | 2 |
| Action models to train | 1 (objects and person-only classes together) | 2 (interaction model and behavior model) | 2 |
| Shared code with no owner | None: perception belongs to Team 1 | `platform/` built by all 7, counts for neither team | None, but everything is built twice |
| Cross-team dependency | Team 2 needs Team 1's tracks | Both teams need the shared platform | None |
| Combined Airbus demo | One pipeline, one dashboard | One pipeline, one dashboard | Two demos to merge late |

Reasons option A wins:

1. **Less to build in five weeks.** Option B asks each team for its own annotation pipeline and active-learning loop, and trains two separate action models. Option A needs one of each, which frees roughly one person's worth of work for evaluation and the demo.
2. **Every folder has an owner.** In option B the detect/track/pose/blur layer is built by everyone in week 1 and then graded for nobody. In option A it is Team 1's core deliverable.
3. **The dependency is manageable, and option B has it too.** In both options, ownership and events are only as good as the tracks. Option A handles it with three measures:
   - Team 1 delivers **tracks v0 from off-the-shelf models by Fri Nov 13**, so Team 2 is never waiting. Later improvements are drop-in behind the frozen schema.
   - Team 2 trains its action models on **MEVA's own ground-truth tracks**, which need nothing from Team 1.
   - Team 2 reports every result twice: on **hand-corrected tracks** (isolates Team 2's models) and on **Team 1's system tracks** (end-to-end). Neither team's grade depends on the other's quality, and the gap between the two numbers is a result both posters can use.
4. **Two distinct posters.** Each team has its own research question, its own trained models and its own metrics (section 3).

What option B did better: each poster told a complete vertical story ("who left this bag?"). Option A keeps that story for the joint Airbus demo, where it belongs.

## 3. Team scopes

### Team 1: Video AI & System Integration (4 people)

**Research question:** how little human labeling, and how little identity information, does it take to get reliable tracks of people and objects in a new scene?

**Deep learning component 1: label-efficient detection by distilling a foundation model.**
SAM 3 is the teacher, RF-DETR is the student. Three training regimes are compared on the same test set:
1. COCO-pretrained RF-DETR, no training (baseline);
2. RF-DETR trained on raw SAM 3 pseudo-labels, no human input;
3. RF-DETR trained on human-corrected frames chosen by active learning, with three selection strategies (random, least-confident, teacher–student disagreement), three rounds, three seeds each.

That is roughly 30 training runs. RF-DETR's docs put a run on about 1,500 images at 10–25 minutes on a T4, so the experiment grid is affordable. Results: mAP vs number of human-labeled frames, per class and by object size.

**Deep learning component 2: face-free video re-identification, used inside the tracker.**
Trained on MEVID. Three models: frozen DINOv2 features (baseline), OSNet trained end to end (CNN), DINOv2 ViT fine-tuned (transformer). Two ablations: heads blurred vs not; same outfit vs changed outfit. The best model's embeddings then go into the tracker, comparing motion-only ByteTrack against appearance-aware tracking on IDF1 / HOTA.

**Supporting work (not deep learning, kept small):** the SAM 3 → CVAT correction loop and labeling-time measurement, head blurring, the API on AWS and a minimal dashboard. Writes `tracks.jsonl`.

**Poster headline:** label-efficient, face-blind perception: how few labels and how little identity information good tracks need.

### Team 2: Behavioral AI & Pattern Recognition (3 people)

**Research question:** given face-blind tracks, can we tell who owns what and what is happening from motion, pose and interaction alone?

**Deep learning component 1: action recognition without appearance.**
One track-centred clip classifier covering object interactions (pick up, put down, carry, transfer) and person-only actions, trained on MEVA using MEVA's own ground-truth tracks. Four models on the same split:
1. keypoint-only spatio-temporal model trained from scratch on pose sequences (sees no pixels);
2. RGB video model, MViTv2-S fine-tuned from Kinetics;
3. zero-shot vision-language model (Qwen3-VL) with prompt variants (baseline, no training);
4. late fusion of 1 and 2.

Ablations: heads blurred vs not for the RGB model; accuracy by person height in pixels; accuracy by number of training examples per class. "Keypoint-only ≈ RGB" is the privacy headline.

**Deep learning component 2: learned object-to-owner linking.**
Ownership as a sequence problem over person–object pairs (hand contact, co-motion, floor distance, relative pose). Three models: hand-written rules (baseline), a GRU per pair, and a transformer that attends across all pairs in the scene. Training data: person–object pairs from MEVA object activities, plus the staged training takes, plus synthetic trajectories for pretraining if real pairs are too few. Results: owner accuracy and time-to-correct-owner, on hand-corrected tracks and on system tracks.

**Supporting work (not deep learning, kept small):** the config-driven event engine (`configs/indicators.yaml`), script-sheet ground truth and event scoring. Writes `ownership.jsonl` and `events.jsonl`.

**Poster headline:** who owns what, and what happened, without faces or appearance.

### Independent grading check

| Test | Team 1 | Team 2 |
|---|---|---|
| Trained deep models | RF-DETR (about 30 runs), OSNet, DINOv2 ViT | Keypoint model from scratch, MViTv2-S, fusion, GRU, pair transformer |
| Model families compared | 3 detection regimes + 3 selection strategies; 3 re-ID models | 4 action models; 3 ownership models |
| Own data and test set | MEVA frames, MEVID, staged test boxes and tracks | MEVA activity clips, staged script-sheet ground truth |
| Complete if the other team delivered nothing | Yes: detection, re-ID and tracking are scored without ownership or events | Yes: actions train on MEVA ground-truth tracks; ownership is scored on hand-corrected tracks, with off-the-shelf detector and tracker as fallback input |
| Non-deep-learning work | API, dashboard, head blur: a small share of the team's effort | Event rules and scoring: a small share of the team's effort |

Honest weak point: Team 2's ownership model depends on how many usable person–object pairs MEVA yields. If the count is low, action recognition carries Team 2's deep learning weight and ownership is reported as rules vs a model pretrained on synthetic trajectories.

### Joint (all 7)

- Schemas in `contracts/`, frozen **Thu Nov 12**. Changes after that need one reviewer from each team.
- Recording day **Wed Nov 18**. Team 2 writes the scene scripts and the script sheet (event and ownership ground truth). Team 1 runs the cameras and labels the test-set boxes and tracks with its own annotation pipeline, which doubles as the labeling-time measurement.
- Privacy, bias and responsible-use section, shared by both reports.
- The Airbus demo.

## 4. Core and stretch

Core is what must work at the Nov 27 end-to-end gate. Stretch is attempted only after the core is measured.

| | Core | Stretch |
|---|---|---|
| Team 1 | tracks v0; three detection regimes with 3 active-learning rounds × 3 strategies × 3 seeds; re-ID with 3 models and blur / outfit ablations; re-ID inside the tracker; head blur; API on CPU; minimal dashboard (video + event timeline) | VLM clip pre-tagging for action labels; GPU worker; cross-camera hand-off; richer dashboard |
| Team 2 | 4 action models with ablations; ownership rules + GRU + pair transformer; events: unattended, abandoned, handoff, taken by non-owner, zone entry, loitering, object left in zone | synthetic-trajectory pretraining (core if MEVA pairs are few); repeat visits; tailgating; running; bag swap; VLM incident summaries |

To pay for the deeper model work, the dashboard is cut to a minimum, the event list is capped at seven rule-based indicators, and everything else that is not a trained model moves to stretch.

## 5. Repository: one repo

```
repo/
├── contracts/     # JOINT   schemas, validators, sample fixtures for tracks / ownership / events
├── configs/       # JOINT   indicators.yaml, zones/, model configs
├── perception/    # TEAM 1  labeling/ detector/ tracking/ privacy/ reid/   → tracks.jsonl
├── serving/       # TEAM 1  api/ dashboard/ pipeline/ (end-to-end runner)
├── behavior/      # TEAM 2  ownership/ actions/ events/                    → ownership.jsonl, events.jsonl
├── eval/          # one subfolder per team, shared matching utilities
├── data/          # download and selection scripts only, never data
├── docs/
└── CODEOWNERS
```

Why one repo:

- **One copy of the schemas.** Two repos need a third shared one, or copies that drift. Five weeks is too short to manage version skew.
- **CI can run the whole pipeline** on a sample clip on every merge, so integration breaks show up the same day.
- **Authorship stays provable.** `CODEOWNERS` assigns each folder to one team, and `git log -- perception/` or `-- behavior/` shows who did what.
- **Airbus sees one system.**

If the professor needs a separate submission per team, `git subtree split --prefix=behavior` (or `perception`) exports that folder with its full history into its own repo on submission day. No need to work in two repos to get there.

Rules: feature branches → pull request → one review → `main`. `contracts/` and `configs/` need a reviewer from each team. No videos, datasets or weights in git. Full end-to-end run every Friday.

Note: the earlier layout had a top-level `platform/` folder. As a Python package that name shadows the standard-library `platform` module when code runs from the repo root, so this layout avoids it.

## 6. Timeline

| Dates | Team 1 | Team 2 | Gate |
|---|---|---|---|
| Wk 1, Nov 10–15 | Accounts (HPC, SAM 3 access, AWS). Tracks v0 from off-the-shelf models | Count MEVA examples per activity and fix the class list. Scene scripts. Ownership rules on v0 tracks | **Thu Nov 12:** schemas frozen. **Fri Nov 13:** v0 runs on 3 MEVA clips |
| Wk 2, Nov 16–22 | Record Nov 18. CVAT up; SAM 3 pre-labels; correct the test set | Record Nov 18. Script-sheet ground truth. Pose extraction on MEVA clips | **Fri Nov 20:** test labels frozen |
| Wk 3, Nov 23–29 | Pseudo-label regime + active-learning rounds 1–2. OSNet and DINOv2 re-ID training. API skeleton on AWS | GRU ownership. Keypoint and RGB action models. Event engine | **Fri Nov 27:** v1 end to end |
| Wk 4, Nov 30–Dec 6 | Active-learning round 3 and seeds. Re-ID in tracker. Minimal dashboard | Pair transformer. VLM baseline and fusion. Corrected-vs-system-track comparison. Event scoring | **Sun Dec 6:** feature freeze |
| Wk 5, Dec 7–13 | Report + poster; backup demo video | Report + poster | Two rehearsals |
| Dec 14–16 | Buffer | Buffer | **Wed Dec 16:** course deliverable |

## 7. Risks specific to this split

| Risk | Mitigation |
|---|---|
| Team 2 blocked by Team 1 | Tracks v0 by Nov 13; MEVA ground-truth tracks for action training; schema frozen Nov 12 |
| Poor tracks drag down Team 2's numbers | Report on corrected tracks and on system tracks |
| Team 1's work reads as "plumbing" | Two deep learning components with about 30 detector runs and three re-ID models; systems work is kept to a small share of the team's effort |
| Too little data to train the ownership models | Rules are the dependable baseline. Train on person–object pairs from MEVA object activities plus the staged training takes, with synthetic-trajectory pretraining as backup; if the learned models do not beat the rules, that is still a reportable result, and action recognition carries Team 2's deep learning weight |
| Deeper scope does not fit in five weeks | Each component has a baseline that needs no training, so a result exists from week 3; extra seeds and the fusion model are the first things to drop |
| 4 / 3 imbalance | Both teams carry two deep learning components; Team 1's fourth person covers the system work (API, dashboard). Recording, schemas and the demo are shared |

## 8. What the research changed in the earlier plan

Checked on Nov 10, 2026.

1. **Drop "re-ID across outfit changes".** The MEVID paper's best method (CAL) reaches 27.1% mAP overall, 39.0% when clothes match and **4.3% when they differ**. Re-ID is scoped to reconnecting a person within one video in the same outfit. This also fits the privacy rule that IDs never link across days. "Repeat visits" becomes stretch.
2. **Run SAM 3 offline and import into CVAT.** CVAT has integrated SAM 3 with click and text prompts for images; its SAM 3 video tracking was announced as a later stage and I found no evidence it has shipped. **SAM 3.1** (Mar 27, 2026) is a drop-in replacement that tracks up to 16 objects per forward pass and is reported to need less GPU memory; use it if it runs on the available GPUs. Measure memory on a V100 or T4 before relying on it.
3. **Keypoint models are fragile on small people.** Published work reports large accuracy drops on noisy skeletons from low-resolution surveillance video. The MEVA paper's own example shows one actor at 89–301 px tall across four views. Report keypoint-model accuracy by person height, and expect it to do better on the staged footage (cameras at 2.5 m) than on MEVA.
4. **MEVA per-class counts are still unknown.** The paper gives only a range of 5–750 instances per activity in the released annotations. The count from the annotation repo is still the first Team 2 task; any class under about 50 examples becomes rule-only.
5. **Ownership has almost no public benchmark.** Published abandoned-luggage work evaluates on PETS 2006, AVSS 2007 and ABODA, mostly with rules; one paper reports 65.1% ownership accuracy. The staged footage with script-sheet ground truth is therefore necessary, not optional, and a learned ownership model is a real contribution if it works.
6. **VLM memory is unmeasured on our GPUs.** Third-party guides put Qwen3-VL 8B at roughly 18–19 GB in 16-bit and 5–6 GB at 4-bit, before video frames. Plan on the 4B model or a 4-bit 8B on a 16 GB card, and measure.

Sources:
- MEVA paper: https://arxiv.org/abs/2012.00914 · MEVA KF1 readme: https://mevadata.org/resources/README-meva-kf1-data.html
- MEVID paper: https://arxiv.org/abs/2211.04656
- CVAT SAM 3: https://www.cvat.ai/resources/blog/sam-3-image-segmentation · https://www.cvat.ai/resources/changelog/sam3-text-prompts
- SAM 3.1: https://gigazine.net/gsc_news/en/20260331-meta-releasing-sam-3-1 · https://www.labellerr.com/blog/sam-3-vs-sam-3-1-performance-comparison/
- Noisy skeletons: https://arxiv.org/abs/2404.18206 · https://arxiv.org/abs/2201.05739 · https://arxiv.org/abs/2011.05358
- Abandoned-object and ownership prior work: https://arxiv.org/abs/1810.11348 · https://ph01.tci-thaijo.org/index.php/TNIJournal/article/view/244454
- RF-DETR fine-tuning: https://rfdetr.roboflow.com/latest/cookbooks/fine-tune_detection/
- Qwen3-VL memory: https://ghost.codersera.com/blog/qwen3-vl-4b-vs-qwen3-vl-8b-benchmarks-vram-guide

## 9. Still open

- Who is on which team, and who does what within each team (deliberately left open for now).
- Professor: is one shared repo, shared schemas and a shared recording day acceptable for two separately graded teams?
- Coordinator: IRB for the staged recording; HPC sponsorship; which Airbus division; visit date and format.
- MEVA per-activity counts (Team 2, this week).

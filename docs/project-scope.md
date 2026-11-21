# Privacy-Preserving Intelligent Video Analytics: Scope and Team Split

Airbus industry project (proof of concept) · Advanced Machine Learning, AUB · Fall 2026

## 1. Summary

- We implement the Airbus brief end to end as a proof of concept, without facial recognition.
- We keep the two proposed team titles and split along the pipeline:
    - **Team 1, Video AI & System Integration (4 students):** turns raw video into face-blind tracks of people and objects, and deploys the system.
    - **Team 2, Behavioral AI & Pattern Recognition (3 students):** turns those tracks into ownership and events.
- Each team trains and evaluates its own deep learning models on its own data, so the two can be graded independently.
- The brief's four components divide two and two: annotation pipeline and AWS deployment (Team 1); owner linking and behavior/event recognition (Team 2).

## 2. Joint project scope

**Goal:** a working, face-blind video analytics system that implements the Airbus brief end to end, ready to demo to Airbus on footage it has never seen.

**What the system does.** It takes a recorded video clip, uploaded through an API, and returns:

- an anonymized annotated video, with heads blurred, people and objects tracked, and owner links drawn;
- an ownership timeline: for each object, who owns it over time and its state (carried, attended, unattended, abandoned);
- an event list with times, people, objects, confidence and the evidence behind each event;
- a dashboard showing the video next to the event timeline.

**Core indicators (7):** unattended object, abandoned object, handoff, object taken by a non-owner, object left in a zone, restricted-zone entry, loitering. All thresholds and zones live in a configuration file, so Airbus can plug in their own indicators without code changes.

**Joint work (both teams):**

- the data formats passed between the teams (tracks, ownership, events);
- the end-to-end pipeline, with a full integration run every week;
- end-to-end evaluation: event precision, recall and F1, plus throughput and cost per video-minute;
- the privacy, bias and responsible-use discussion;
- the Airbus demo.

**Done by the course deadline (Dec 16) means:**

1. One API call processes an unseen clip end to end and returns events, ownership and the annotated video.
2. Event results are measured on a held-out test set.
3. Each team's model comparisons are complete.
4. The privacy claims are backed by measurements: re-identification with heads blurred vs not, and pose-only vs RGB action recognition.

## 3. Team 1: Video AI & System Integration (4 students)

**Research question:** how little human labeling, and how little identity information, does it take to get reliable tracks of people and objects in a new scene?

**Deep learning component 1: label-efficient detection by distilling a foundation model.**
SAM 3 is the teacher and RF-DETR the student. Three training regimes are compared on the same test set:

1. COCO-pretrained RF-DETR with no further training (baseline);
2. RF-DETR trained on raw SAM 3 pseudo-labels, with no human input;
3. RF-DETR trained on human-corrected frames chosen by active learning, comparing three selection strategies (random, least-confident, teacher–student disagreement) over three rounds and three seeds.

Results: detection accuracy (mAP) against the number of human-labeled frames, per class and by object size, and human labeling time saved.

**Deep learning component 2: face-free video re-identification, used inside the tracker.**
Trained on MEVID. Three models: frozen DINOv2 features (baseline), OSNet trained end to end (CNN), and a fine-tuned DINOv2 vision transformer. Ablations: heads blurred vs not, and same outfit vs changed outfit. The best model's embeddings are then used in the tracker, comparing motion-only tracking against appearance-aware tracking (IDF1, HOTA).

**Supporting work:** the SAM 3 → CVAT correction loop, head blurring, the API on AWS and a minimal dashboard.

**Poster headline:** label-efficient, face-blind perception: how few labels and how little identity information good tracks need.

## 4. Team 2: Behavioral AI & Pattern Recognition (3 students)

**Research question:** given face-blind tracks, can we tell who owns what and what is happening from motion, pose and interaction alone?

**Deep learning component 1: action recognition without appearance.**
One track-centred clip classifier covering object interactions (pick up, put down, carry, transfer) and person-only actions, trained on MEVA. Four models on the same split:

1. a keypoint-only spatio-temporal model trained from scratch on pose sequences (sees no pixels);
2. an RGB video model (MViTv2-S) fine-tuned from Kinetics;
3. a zero-shot vision-language model (Qwen3-VL) with prompt variants (baseline);
4. a late fusion of models 1 and 2.

Ablations: heads blurred vs not for the RGB model; accuracy by person size in pixels; accuracy by number of training examples per class. If the keypoint-only model comes close to the RGB model, that is the privacy headline: appearance is not needed.

**Deep learning component 2: learned object-to-owner linking.**
Ownership is modelled as a sequence problem over person–object pairs, using hand contact, co-motion, distance and relative pose. Three models: hand-written rules (baseline), a GRU per pair, and a transformer that attends across all pairs in the scene. Training data comes from person–object pairs in MEVA object activities, with synthetic trajectories for pretraining. Results: owner accuracy and time until the correct owner is found, measured on hand-corrected tracks (isolating this team's models) and on Team 1's tracks (end to end).

**Supporting work:** the configurable event engine and event scoring.

**Poster headline:** who owns what, and what happened, without faces or appearance.

## 5. Core and stretch goals

| | Core | Stretch |
|---|---|---|
| Team 1 | Three detection regimes with active learning; three re-ID models with blur and outfit ablations; re-ID inside the tracker; head blurring; API on AWS (CPU); minimal dashboard | VLM pre-tagging of clips for action labels; GPU worker; cross-camera hand-off; richer dashboard |
| Team 2 | Four action models with ablations; ownership rules, GRU and pair transformer; the seven core indicators | Repeat visits; tailgating; running; bag swap; VLM incident summaries |

## 6. Working together

- **Interface:** Team 1 produces tracks; Team 2 reads them and produces ownership and events; Team 1's API and dashboard display them. Each step uses one agreed data format, fixed early and changed only with a reviewer from each team.
- **No waiting:** Team 1 provides tracks from off-the-shelf models in the first week, and Team 2 trains its action models on MEVA's own ground-truth tracks, so neither team is blocked by the other.

**Repository: one shared repository.**

```
repo/
├── contracts/     # joint: data formats, validators, sample files
├── configs/       # joint: indicator thresholds, zones, model configs
├── perception/    # Team 1: labeling, detection, tracking, blurring, re-ID
├── serving/       # Team 1: API, dashboard, end-to-end runner
├── behavior/      # Team 2: ownership, actions, events
├── eval/          # one folder per team, shared matching utilities
├── data/          # download scripts only, never data
└── docs/
```

- One copy of the data formats, instead of copies that drift across repositories.
- The full pipeline can be tested on every change, so integration problems show up early.
- Each folder is owned by one team, and its history shows that team's contribution.
- Airbus sees one system.

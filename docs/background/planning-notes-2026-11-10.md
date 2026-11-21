> **Archived planning notes (Nov 9–10, 2026).** Kept for the verified facts: datasets, licenses,
> models, compute, AWS, recording plan, event rules, evaluation. **Superseded:** §2 (team structure)
> and §5 (repo layout) — the agreed split is in `docs/team-split-plan.md` and
> `docs/decisions/0001-pipeline-team-split.md`; the repo layout is in `AGENTS.md`. "Custody" now maps
> to Team 2's ownership work plus Team 1's detector/labeling; "Behavior" re-ID moved to Team 1.
> Dates in §11 are the original plan; current milestones are on GitHub.

# Face-Blind Video Analytics PoC (Airbus × AUB Advanced ML)

Context file for Claude Code. It records every decision, verified fact and open question from the planning phase (Nov 9–10, 2026). Read it fully before writing code. Where this file and older notes disagree, this file wins (older notes include the first plan doc, which described one 7-person team).

---

## 1. What we are building and why

**Original brief (Airbus industry project, AUB Advanced Machine Learning, Fall 2026):**
- Build a video analytics pipeline for surveillance-style video that:
  - detects objects,
  - links each object to the person who carries or leaves it,
  - recognizes behaviors and events based on indicators defined by Airbus.
- **Hard constraint:** no facial recognition. Use clothing, body appearance, motion and person–object interaction over time.
- **Brief components:**
  1. Video annotation pipeline: foundation models + active learning to tag video with predefined labels and metadata.
  2. Object-to-owner linking across frames.
  3. Behavior/event recognition module.
  4. Deployment of the full pipeline as an API on AWS.
- Start from public datasets.
- The report must discuss privacy, bias and responsible use.

**Situation:**
- Airbus only visits AUB in late December. The course ends with a deliverable on **Dec 16, 2026**.
- So we build a **proof of concept on our own** and showcase it to a senior Airbus technology visitor.
- The course coordinator suggested detecting smoking on AUB CCTV; we rejected it:
  - the event is too rare,
  - it drops the object–owner core of the brief,
  - real CCTV conflicts with the privacy framing.
- Decision: implement the **original brief as closely as possible**. Airbus's indicators are unknown, so all event thresholds and indicator definitions live in a **config file** that Airbus could swap for their own.

**Pitch to Airbus:** a working end-to-end system on footage it has never seen. It shows an event timeline with who owned what, plus measured results, and shows how their indicators plug in via config.

---

## 2. Team structure (FINAL split)

The professor requires **two teams** for grading. Seven people total. Same project and scope, split so that:
- each half is a complete project as heavy as the other course projects (own research question, ≥2 trained DL models with a 3-way comparison, own annotation pipeline, own test set, own analysis, a working system piece);
- the two halves combine into one strong Airbus PoC.

**Rule for which team owns an event:** if the event involves an object, it belongs to Object Custody. Otherwise it belongs to Person Behavior.

### Shared platform (built by all 7 in week 1, then owned by Custody's systems person)
- Off-the-shelf person/object detector, tracker, pose model and head blurring.
- Video I/O at 10 fps sampling, data schemas + validators, config loader, API shell.
- **No training here.** It is plumbing and counts toward neither team's research.

### Team 1: Object Custody, "Who left this bag?" (4 people)
| Part | Content |
|---|---|
| Annotation pipeline (spatial: boxes/tracks) | SAM 3 text-prompted pre-labels for bags/tools/people → human correction in CVAT → active learning picks the next frames. Compare 3 frame-selection strategies: random vs least-confident vs teacher–student disagreement |
| DL model 1 | Bag/tool/person detector (RF-DETR) trained on corrected pseudo-labels; accuracy vs number of human-labeled frames |
| DL model 2 | Ownership: hand-written rules vs learned sequence model (GRU over per-pair features) vs transformer over all person–object pairs |
| DL model 3 | Object-interaction actions: pick up, put down, carry, transfer (trained on MEVA) |
| Indicators | unattended warning, abandoned, handoff, taken by non-owner, object left in zone (FOD / tool left near aircraft), stretch: bag swap |
| Analysis | human labeling time saved; ownership accuracy under imperfect tracking; errors by bag type, crowding, lighting |
| System | AWS deployment + dashboard (one person) |

Suggested roles:
- C1: SAM 3 labeling + active learning
- C2: detector + tracking integration
- C3: ownership models + interaction actions
- C4: AWS/API/dashboard + end-to-end pipeline (integration lead)

### Team 2: Person Behavior, "Face-free behavior recognition" (3 people)
| Part | Content |
|---|---|
| Annotation pipeline (temporal: clip labels) | Vision-language model (Qwen3-VL) pre-tags short clips with predefined behavior labels + metadata; active learning picks which clips humans verify |
| DL model 1 | Behavior recognition, 3-way comparison: keypoint-only model (sees no appearance; small graph/transformer on pose sequences, trained from scratch) vs RGB video model (MViTv2-S) vs zero-shot VLM. Headline privacy result if keypoint-only ≈ RGB |
| DL model 2 | Face-free re-identification (OSNet on MEVID): heads blurred vs not, across outfit changes. Used for "same person returns" and cross-camera linking |
| Indicators | restricted-zone entry, loitering, repeated visits by same person (hostile-reconnaissance sign), tailgating at doors, running |
| Analysis | accuracy cost of removing appearance; errors by clothing style; time saved by VLM pre-tags |

Suggested roles:
- B1: VLM pre-tagging + active learning + test labels
- B2: behavior models (keypoint / RGB / VLM)
- B3: re-ID + person-level indicators

**Cross-team link (optional):** Custody may use Behavior's re-ID model to stop owners losing their ID through occlusion. The tracker alone is the default until then.

**Professor check still pending:** confirm that sharing the platform, the schemas and the recording day between teams is acceptable, given that models, experiments, reports and posters are separate.

---

## 3. Architecture (runtime)

1. **Ingest:** video → S3, sampled at **10 fps**. Events last seconds; this cuts compute ~3× vs 30 fps.
2. **Detect:** people + bags/tools (RF-DETR; COCO classes person/backpack/handbag/suitcase to start).
3. **Pose, then blur:** RTMPose keypoints. Head region (nose/eyes/ears keypoints + YuNet faces) is blurred. **Every downstream model sees only blurred frames. No step computes facial features.**
4. **Track:** ByteTrack. Re-ID (OSNet) reconnects IDs after occlusion. **IDs are scoped to one video, never linked across days.**
5. **Custody branch:** per person–object pair, per frame, compute:
   - hand contact (wrist keypoint within a small distance of the object box),
   - co-motion (moving together),
   - floor distance.

   The scores accumulate with slow decay; owner = person with the highest score.
   - Floor distance in metres: MEVA ships camera models. For staged footage, tape 4 floor points of known spacing and compute a homography.
6. **Behavior branch:** pose sequences + clips → behavior models; tracks + zones → loitering/zone/tailgating; re-ID → repeat visits.
7. **Events:** rules read the ownership state, action outputs and behavior outputs, with thresholds from `configs/indicators.yaml`.
8. **Output:** events JSON + annotated video via API; dashboard with event timeline and person–object ownership lines.

**Offline labeling loops:**
- Custody (spatial): SAM 3 → CVAT correction → train detector → pick next frames.
- Behavior (temporal): VLM pre-tag clips → human verify → train models → pick next clips.

### Starting event rules (all configurable)
| Event | Rule | Start values |
|---|---|---|
| Unattended warning | object still; owner > D1 away for > T1 | D1 = 2 m, T1 = 10 s demo (PETS uses 30 s) |
| Abandoned | object still; owner > D2 away or out of view for > T2; earlier put-down action strengthens | D2 = 3 m, T2 = 10 s demo / 30 s PETS |
| Handoff | ownership A→B while both present and both touching in overlapping window | overlap ≥ 0.5 s |
| Taken by non-owner | non-owner picks up and moves object without handoff from owner | contact + co-motion ≥ 1 s |
| Object left in zone | abandoned/unattended rule restricted to a polygon zone | per-zone |
| Zone entry | tracked person's foot point enters restricted polygon | immediate |
| Loitering | person stays in zone > T | 60 s |
| Repeat visit | same re-ID identity enters zone ≥ N times within window | N = 3 |
| Tailgating (stretch) | ≥ 2 people cross a door line within one door-open window | ≤ 3 s apart |
| Running | foot-point speed > threshold (m/s) | ~3 m/s |

PETS 2006 definitions, for reference:
- attended = within 2 m;
- unattended = owner > 2 m (warning after 30 s);
- abandoned = owner > 3 m (alarm after 30 s).

---

## 4. Data schemas (PROPOSAL — freeze by Nov 12)

All files are JSON Lines, one record per sampled frame unless noted. Pixel boxes are `[x1, y1, x2, y2]` in original resolution. `t` is seconds from video start.

```jsonc
// tracks.jsonl  (platform output; consumed by both teams)
{"video_id": "...", "frame": 120, "t": 12.0,
 "tracks": [{"track_id": 7, "cls": "person", "bbox": [..], "score": 0.91,
             "kpts": [[x, y, conf] x17],          // persons only, COCO-17 order
             "head_bbox": [..],                   // region that was blurred
             "floor_xy": [x_m, y_m] | null}]}     // via homography / camera model

// ownership.jsonl  (Custody)
{"video_id": "...", "t": 12.0,
 "objects": [{"object_track_id": 3, "owner_track_id": 7 | null, "owner_score": 0.82,
              "state": "carried|attended|unattended|abandoned|unknown"}]}

// events.jsonl  (both teams; one record per event)
{"event_id": "uuid", "video_id": "...", "type": "abandoned", "team": "custody|behavior",
 "t_start": 30.2, "t_end": 45.0, "persons": [7], "objects": [3], "zone": "zone_a" | null,
 "confidence": 0.77, "evidence": {"rule": "...", "values": {...}, "model_scores": {...}}}
```

Config: `configs/indicators.yaml` has two top-level sections, `custody:` and `behavior:`, one entry per indicator (enabled flag + thresholds + zones). Zones are polygons per camera in `configs/zones/<camera>.yaml`.

---

## 5. Repository layout and rules

```
repo/
├── platform/            # video I/O, off-the-shelf detect/track/pose, head blur, schemas, validators, config loader
├── team-custody/
│   ├── labeling/        # SAM 3 pre-labels, CVAT import/export, active learning
│   ├── detector/        # RF-DETR training/eval
│   ├── ownership/       # rules, GRU, pair transformer
│   ├── interactions/    # pick up / put down / carry / transfer model
│   └── events/          # custody indicators
├── team-behavior/
│   ├── temporal_labeling/  # VLM pre-tagging + active learning
│   ├── models/          # keypoint model, MViTv2-S, VLM zero-shot
│   ├── reid/            # OSNet on MEVID, blur + outfit ablations
│   └── events/          # person indicators
├── api/                 # FastAPI + worker + Dockerfile (Custody C4)
├── dashboard/
├── pipeline/            # end-to-end runner: platform → custody + behavior → events
├── configs/             # indicators.yaml, zones/, model configs
├── data/                # download/selection SCRIPTS only, never data
├── docs/
└── CODEOWNERS           # platform/* + configs/* need one reviewer from EACH team
```

Rules:
- **One repo.** It keeps a single copy of the schemas, keeps the end-to-end runner simple, and lets CODEOWNERS plus folder history prove each team's work.
- **No videos, datasets or weights in git.** Use a shared drive or S3; keep paths in config.
- Feature branches → PR → one review → `main`.
- CI on `main` validates sample outputs against the schemas.
- Full end-to-end run every Friday (integration lead).

---

## 6. Datasets (verified Nov 9, 2026)

| Dataset | Use | License / access | Caveats |
|---|---|---|---|
| **MEVA** (Kitware/IARPA) | actions, events, realistic test video | **CC BY 4.0**, credit required. Public S3 `s3://mevadata-public-01` (us-east-1), `--no-sign-request`. Annotations: gitlab.kitware.com/meva/meva-data-repo | Only people **involved in an activity** get boxes, so it can't train/score a general tracker. Bag tracks rare (0.15% of tracks; "other" 4.51%). 5–750 examples per activity in the public release. ~184 h annotated. Clips are 5 min, ~110 MB each (`drops-123-r13`: 3956 clips, 444 GB). Download only selected clips (~150 clips ≈ 17 GB). **Do not use `drop-4-hadcv22`** (reserved for a NIST leaderboard). Actors signed consent under IRB |
| **MEVID** | re-ID with clothing changes | Annotation layer on MEVA (no separate license in repo); github.com/Kitware/mevid | 158 identities, ~4 outfits each, 33 viewpoints. Train crops 30.5 GB, test 13 GB. Hard: best published 27.1% mAP (CAL) |
| **Own staged footage** | main test set, demo, fine-tuning | ours; signed consent forms | small and acted, so also report on MEVA |
| COCO (via pretrained weights) | detector init | annotations CC BY 4.0 | — |
| i-LIDS AVSS 2007 | optional abandoned-bag benchmark | free for research/education, cite | 7 sequences, 720×576 |
| PETS 2006 | optional benchmark | **unverified**: site blocks automated access; try by hand | skip if download fails |
| Market-1501, MSMT17, DukeMTMC | **do not use** | Duke withdrawn; others collected without consent | keeps all identity models consent-only |
| VIRAT, AVA, ABODA | **do not use** | — | MEVA supersedes VIRAT; AVA needs dead YouTube links; ABODA has no license or GT docs |

**MEVA activities:**
- Custody uses: `person_picks_up_object`, `person_puts_down_object`, `person_carries_heavy_object`, `person_transfers_object`, `person_abandons_package`, `person_steals_object`.
- Behavior uses the person-only ones: `person_enters_scene_through_structure`, `person_exits_scene_through_structure`, `person_opens_facility_door`, `person_closes_facility_door`, `person_sits_down`, `person_stands_up`, `person_talks_to_person`, `person_talks_on_phone`, `person_texts_on_phone`, `person_embraces_person`, `hand_interacts_with_person`, `person_reads_document`, `person_interacts_with_laptop`.
- **Day-2 task:** count examples per class from the annotation repo. If abandon/steal have < ~50 examples, make them rule-only events.

Annotation format: per-video KPF YAML (types / geom / activities). Activities reference actor track IDs + timespan. `vipy` has a MEVA KF1 parser (treats video as 30 Hz).

---

## 7. Models and tools (licenses verified)

| Job | Choice | License | Notes / fallback |
|---|---|---|---|
| Spatial pre-labeling | **SAM 3** (848M params, text-prompted detect + track; also in HF Transformers as `Sam3VideoModel`, `facebook/sam3`) | SAM License (use/modify OK; bans military/ITAR; credit) | **Gated** on HF: each downloader requests access. Needs Python ≥3.12, PyTorch ≥2.7, CUDA ≥12.6. Video mode is memory-heavy: run short chunks, lower resolution (e.g. 560–728 instead of 1008), keep frames on CPU. Fallback: Grounding DINO + SAM 2.1 (both Apache 2.0) |
| Detector | **RF-DETR Small/Medium** | Apache 2.0 (N–L only; **XL/2XL are PML 1.0, avoid**) | COCO mAP 53.0 / 54.8. Nano for CPU |
| Tracker | ByteTrack via `supervision` | MIT | BoT-SORT fallback |
| Pose | RTMPose via **rtmlib** | Apache 2.0 | no mmcv needed; CPU/CUDA/MPS |
| Face finder for blur | YuNet (OpenCV zoo) | MIT | faces ~10–300 px |
| Re-ID | OSNet via `torchreid` | MIT | train on MEVID with heads blurred; compare DINOv2/CLIP features |
| RGB action model | **MViTv2-S** (torchvision, Kinetics-400) | BSD-3 code | 34.5M params, 80.8% K400 top-1. Fallback R(2+1)D-18 |
| Keypoint model | small ST-GCN-style or transformer on pose sequences | ours | train from scratch on RTMPose keypoints from MEVA + staged |
| VLM | **Qwen3-VL 4B/8B Instruct** | Apache 2.0 | temporal pre-tagging (Behavior), zero-shot baseline, incident summaries (stretch) |
| Labeling tool | **CVAT self-hosted** (Docker) | MIT | min 2 CPU / 4 GB RAM / 50 GB disk. **CVAT Online free plan unusable** (no video, 3 tasks) |
| Metrics | TrackEval (HOTA, IDF1) | MIT | — |
| Serving | FastAPI, Docker, ONNX Runtime | — | — |

**Traps avoided on purpose:**
- **Ultralytics YOLO is AGPL-3.0.** Commercial use needs a paid license, and Airbus is the audience. Don't use it.
- **VideoMAE weights are CC BY-NC 4.0** (non-commercial). Don't use them.
- **AUB V100s (sm_70):** install PyTorch **CUDA 12.6** wheels. CUDA 12.8 builds of recent PyTorch dropped Volta, and 12.6 wheels stop being published from PyTorch 2.15.
- **Kaggle P100:** newer CUDA 12.8+ builds drop Pascal. Pick T4.

---

## 8. Compute and AWS

**Training compute, in order of preference:**
1. **AUB HPC "Octopus":**
   - 11× V100. The `cmps-ai` partition has 2 V100 nodes with 3-day jobs; the general `gpu` V100 partition has 6-h jobs.
   - Access via the AUB service desk research request; ask the instructor to sponsor.
   - Student eligibility is unconfirmed. Run `nvidia-smi` first to check the driver supports CUDA 12.6.
2. **Kaggle:**
   - T4, 12-h sessions.
   - Weekly quota shown in account settings (commonly ~30 h, not official).
   - One account per person.
3. **AWS GPU:**
   - g4dn.xlarge (1× T4 16 GB): $0.526/h on-demand, ~$0.22–0.27/h spot (us-east-1).
   - Default "Running On-Demand G and VT instances" quota is **0**. A request may take days or be refused.

**AWS account facts (accounts created after Jul 15, 2025):**
- $100 credit at sign-up + up to $100 more.
- The free plan lasts 6 months or until the credits run out.
- The free plan only allows: t3.micro, t3.small, t4g.micro, t4g.small, c7i-flex.large, m7i-flex.large.
- GPU needs the **paid plan**. Remaining credits carry over on upgrade.
- The FAQ gives credit expiry as both 6 and 12 months; check the date in the Billing console.

**Deployment:**
- **m7i-flex.large** (2 vCPU, 8 GB) running FastAPI + worker in Docker, with S3 for videos/results.
- Upload via presigned URL. Async jobs, with endpoints `/jobs`, `/jobs/{id}`, `/jobs/{id}/events` and `/jobs/{id}/video`.
- Measure CPU throughput in week 2; don't assume it. If too slow: short clips, or a g4dn worker if the quota is granted.

**Guardrails:**
- $20 budget alarm on day 1.
- Stop instances when not in use.
- S3 lifecycle rule deletes uploads after 7 days (also supports the privacy story).

---

## 9. Staged recording

**Why we need it:**
- MEVA can't score ownership: only people mid-activity are boxed, and bags are rare.
- Scripted scenes give the true owner and event times straight from the script sheet.
- It gives a fresh demo and avoids real CCTV.

**Plan:**
- **When and where:** Wed **Nov 18** (backup Thu Nov 19), ~3 hours, booked hallway/lobby with no bystanders in view.
- **Cameras:** 3 phones mounted ~2.5 m high, 1080p @ 30 fps, overlapping views. Tape 4 floor markers of known spacing per view for the homography.
- **Scenes:**
  - Custody scripts ~12 object scenes: drop and leave, handoff, someone else takes the bag, bag swap, tool left in zone.
  - Behavior scripts ~10 person scenes: zone entry, loitering, repeated passes, tailgating through a door, running.
  - 2–3 takes each, with jackets/bags swapped between takes. Total ~60–90 min of video.
- **Script sheet CSV:** take_id, t, person, object, action. This is the event and ownership ground truth.
- **Test split:** split takes the same day. One-third is held out as a test set nobody tunes on.
- **Consent:** forms covering course, Airbus demo and possible publication.
- **Open question:** does AUB IRB need to review this? Ask the coordinator.

---

## 10. Evaluation

| Team | What | Metric | Data |
|---|---|---|---|
| Custody | detector | mAP@50, mAP@50:95 vs # human-labeled frames, per selection strategy | staged test, labeled MEVA frames |
| Custody | labeling pipeline | human seconds per labeled frame, SAM 3 + correction vs from scratch | 3 one-minute clips labeled both ways |
| Custody | tracking | IDF1, HOTA | staged test |
| Custody | ownership | % objects with correct owner; seconds until correct; rules vs GRU vs transformer | staged test (script sheet) |
| Custody | events | precision / recall / F1 per type (match within ±2 s); alert delay | staged test, MEVA abandon/steal clips |
| Behavior | temporal labeling | human verification time saved; VLM pre-tag accuracy | staged + MEVA clips |
| Behavior | behavior models | per-class accuracy/AP: keypoint vs RGB vs zero-shot VLM | MEVA held-out, staged test |
| Behavior | re-ID | mAP, Rank-1; heads blurred vs not; across outfit change | MEVID test |
| Behavior | person indicators | precision / recall / F1 (±2 s) | staged test |
| System | API | frames/s processed, cost per video-minute | deployed API |

The blurred-vs-not re-ID result backs the "no faces" claim. The keypoint-vs-RGB result backs "no appearance needed".

---

## 11. Timeline (today: Nov 10, 2026)

| Dates | All / platform | Custody | Behavior | Gate |
|---|---|---|---|---|
| Wk 1, Nov 9–15 | accounts (HPC, HF SAM 3, Kaggle, AWS paid + GPU quota), IRB question, book space; platform v0 (off-the-shelf detect → track → pose → blur); **schemas frozen Nov 12** | MEVA clip selection + download; scene scripts | MEVA person-only clip list; scene scripts; consent forms | **Fri Nov 13:** rough pipeline runs on 3 MEVA clips |
| Wk 2, Nov 16–22 | **record Wed Nov 18**; split test set | CVAT up; SAM 3 pre-labels; correction round 1 | VLM pre-tagging; re-ID training starts; pose extraction on MEVA | **Fri Nov 20:** test labels frozen |
| Wk 3, Nov 23–29 | API skeleton on AWS (CPU) | detector fine-tune + active learning round 1; ownership rules + GRU; interaction model | keypoint + MViTv2-S models; VLM baseline; person indicators | **Fri Nov 27:** v1 end to end |
| Wk 4, Nov 30–Dec 6 | dashboard; full eval runs | AL round 2; pair transformer; eval | comparisons; re-ID ablations; eval | **Sun Dec 6:** feature freeze |
| Wk 5, Dec 7–13 | backup demo video; 2 rehearsals | report + poster | report + poster | — |
| Dec 14–15 | buffer | | | **Wed Dec 16:** course deliverable |
| Dec 17 → visit | fresh footage; VLM incident summaries; config walk-through; stretch cross-camera hand-off | | | Airbus demo |

---

## 12. Privacy, ethics, credit
- No real AUB CCTV, ever.
- Heads blurred before any identity-capable model; no facial features computed.
- Identity models trained only on consenting actors (MEVID).
- IDs scoped to one video. Uploads auto-deleted after 7 days. No appearance embeddings kept after a job.
- Bias analysis by clothing style (e.g. long robes vs fitted), lighting, crowding. Note the small sample.
- Report includes a dual-use discussion: clothing re-ID can still follow people. State the limits built in and what a deployment would need (access control, audit logs, retention rules).
- Credit MEVA (CC BY 4.0) and SAM 3 in the report and demo.
- EU AI Act Article 5 (applies since Feb 2, 2025) bans emotion inference at work and sensitive biometric categorisation, and restricts real-time remote biometric identification. So **never build emotion, "nervousness", or appearance/demographic indicators.** UK NPSA and IATA guidance likewise say to judge behaviour, not appearance.

---

## 13. Likely Airbus indicators (research-based guess)
Evidence:
- Airbus's 2021 smart cabin surveillance concept: theft, problem/prohibited objects, boarding counts, lavatory queues.
- A 2023 Airbus patent on seat occupancy / standing in the aisle.
- Airbus Defence & Space added access control and video surveillance at its own sites.
- Airbus's heavy focus on FOD/tool control: 40k tracked assets, zero FOD on the production floor.
- UK i-LIDS benchmark scenarios: abandoned baggage, sterile zone, doorway surveillance, parked vehicle, multi-camera tracking.
- UK NPSA hostile-reconnaissance indicators (loitering, unusual interest in security features).

| # | Indicator | Confidence | Team |
|---|---|---|---|
| 1 | Unattended / abandoned object | High | Custody |
| 2 | Object taken by non-owner (theft / swap) | High | Custody |
| 3 | Object handoff | High | Custody |
| 4 | Restricted-zone entry | Medium | Behavior |
| 5 | Loitering near sensitive area | Medium | Behavior |
| 6 | Object left in a specific zone (tool / FOD) | Medium | Custody |
| 7 | Tailgating at access-controlled door | Medium-low | Behavior |
| 8 | Crowding / queues / counting | Low | — |
| 9 | Falls / running | Low | Behavior (running) |

Likely setting, in order: secure site/hangar > production floor > aircraft cabin. **Ask the coordinator which Airbus division is involved.**

---

## 14. Risks and fallbacks
| Risk | Fallback |
|---|---|
| No AUB GPU by Nov 16 | Kaggle T4s across 7 accounts; RF-DETR-S and MViTv2-S should fine-tune on 16 GB with small batches + mixed precision |
| SAM 3 won't run (access/driver/memory) | Grounding DINO + SAM 2.1; key frames at 2 fps |
| AWS GPU quota refused | CPU deployment, 10 fps sampling, short clips |
| Too few MEVA abandon/steal examples | rule-only events; actions keep pick up / put down / carry / transfer |
| Tracker ID swaps break ownership | re-ID reconnect; slow score decay |
| Recording slips | classroom after hours; backup Nov 19 |
| IRB requires review | record after approval; develop on MEVA meanwhile |
| Late integration failures | schemas frozen Nov 12; Friday full runs; freeze Dec 6 |
| PETS 2006 unavailable | optional; use i-LIDS or skip |

---

## 15. Open items (by Fri Nov 13)
- [ ] Instructor sponsors AUB HPC access; check `nvidia-smi`
- [ ] Each SAM 3 user requests HF access
- [ ] One AWS account → paid plan, $20 budget alarm, G-instance quota request (4 vCPU, us-east-1)
- [ ] Coordinator: IRB for staged recording? recording space? which Airbus division/setting? visit date and format? department AWS credits?
- [ ] Professor: OK to share platform, schemas and recording day between the two teams?
- [ ] Count MEVA examples per target activity
- [ ] Try PETS 2006 download by hand
- [ ] Assign people to Custody (4) and Behavior (3); name the integration lead

---

## 16. References
- MEVA: https://mevadata.org · https://registry.opendata.aws/mevadata/ · http://mevadata.org/resources/README-meva-kf1-data.html · paper arXiv 2012.00914
- MEVID: arXiv 2211.04656 · github.com/Kitware/mevid
- SAM 3: https://github.com/facebookresearch/sam3 · HF Transformers `sam3_video` docs
- RF-DETR vs YOLO licenses: https://playground.roboflow.com/models/compare/rf-detr-vs-yolo11
- rtmlib: https://github.com/Tau-J/rtmlib · YuNet: https://huggingface.co/opencv/face_detection_yunet
- CVAT pricing: https://cvat.ai/pricing/cloud
- PyTorch Volta notice: https://dev-discuss.pytorch.org/t/dropping-volta-support-from-cuda-12-8-binaries-for-release-2-11/3290
- AWS free tier: https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-free-tier-usage.html · https://aws.amazon.com/free/free-tier-faqs/
- AUB HPC: https://hpc-aub-users-guide.readthedocs.io/en/latest/octopus/overview.html
- PETS 2006 rules: https://infoscience.epfl.ch/record/146491/files/smith-idiap-rr-06-39.pdf
- i-LIDS: https://www.gov.uk/guidance/imagery-library-for-intelligent-detection-systems
- Original single-team plan doc (superseded by this file's team split): https://claude.ai/artifact/1JP8ktN57HCbQVX7N8Sszo

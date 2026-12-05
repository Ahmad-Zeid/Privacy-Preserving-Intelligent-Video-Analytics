# Labeling guide: golden detection frames (A)

For whoever labels the 100 golden detection frames in CVAT. Read it once in full before the
practice round. Why these frames were chosen: [decision 0008](../decisions/0008-golden-test-set-sampling.md).

Each rule says where it comes from:

- **[VOC]**, **[Caltech]**, **[CityPersons]**, **[WiderPerson]**, **[Open Images]**, **[Berzak]**,
  **[COCO]**: taken from the source listed in [References](#references).
- **[Project]**: our own choice for this project.

> **Quick rules** (details and sources in §2–§4)
>
> - Box **every** person and bag of the four classes (`person`, `backpack`, `handbag`,
>   `suitcase`) that you can recognize, **however small**.
> - Tight box around the **visible** part. Truncated or occluded objects are still boxed.
> - One box per object. A person carrying a bag gets two boxes, one for each.
> - Clearly a bag but unsure of the kind: pick the most likely kind. Unattended bags must be boxed.
> - Not bags: coats, boxes, carts, strollers, wallets, phones.
> - `ignore` only for: something you can't identify, a dense group where people can't be told
>   apart, and fake humans (posters, screens, statues, mannequins, cardboard figures, reflections).

## 1. What you get

| CVAT task | Frames (`label_order`) | Starts with | Why |
|---|---|---|---|
| `practice` | 5 practice frames, from `images_practice.zip` | empty frames, later SAM 3 drafts (§5) | practice round, not scored **[Project]** |
| `golden-scratch` | 1–10, from `images_scratch.zip` | empty frames | timing baseline and anchoring check (§5) **[Project]** |
| `golden-drafts` | 11–100, from `images.zip` + `prelabels_coco.json` | SAM 3 draft boxes | faster labeling, corrected by you **[Project]** |

- All tasks are in the CVAT project `goldent_detection_frames`.
- The practice frames come from a validation clip (`practice_<n>_<clip>.jpg`), never a test clip.
- The project has five rectangle labels: `person`, `backpack`, `handbag`, `suitcase`, `ignore`.
- Frames are 1280 px wide. Label them in file-name order (`001_…`, `002_…`).
- The files are made by `perception/labeling/golden_prelabels.py` (notebook
  `notebooks/team1/ns-golden-prelabels.ipynb`) and live only on the shared Drive, in
  `faceblind-va/data/labels/golden_A/` ([decision 0003](../decisions/0003-data-and-experiment-storage.md)), never in git.

## 2. The five labels

These classes are the pipeline's classes. Their names match COCO's categories, so a COCO-trained
detector's classes line up **[COCO]**. The one-line definitions are ours **[Project]**.

- **person**: any human, standing, sitting or walking, including people seen through glass.
  Every person is labeled and scored, sitting or not, as in COCO **[COCO]**. CityPersons doesn't
  score sitting persons **[CityPersons]**. We do, because sitting people are common in MEVA scenes
  **[Project]**.
- **backpack**: a bag built to be worn on the back with shoulder straps. It stays a backpack when
  worn on one shoulder, carried by hand, or set on the floor.
- **handbag**: any other bag carried by hand, on the shoulder or across the body: purse, tote,
  shoulder or messenger bag, briefcase, duffel or sports bag, laptop bag, shopping bag.
- **suitcase**: luggage made for travel: a hard or soft case, usually with wheels or a pull-up handle,
  whether rolled or carried.
- **ignore**: a region that is not scored (§4).

Edge cases **[Project]**:

- Clearly a bag, but you can't tell which kind: pick the most likely of the three. Every object
  gets its best class **[VOC]**.
- A bag on the floor or a bench with no one near it **must** be boxed. Unattended objects are
  what the system is for.
- Not bags: coats, boxes, carts, strollers, wallets, phones, and bags only seen on a poster.
- Not people: people on posters or screens, statues, mannequins, cardboard figures, reflections.
  They get an `ignore` box (§4), not a `person` box **[CityPersons]**.

## 3. Box rules

1. **Label every object of the four classes in the frame**, not only the clear ones. A frame is
   done only when every object is boxed **[VOC]**.
2. **No size cutoff.** Every person and bag you can recognize gets a box, however small, as in
   COCO **[COCO]**. See §4 for why we don't use the pedestrian benchmarks' cutoff.
3. **Tight box around the visible part** of the object, not its guessed full extent **[VOC]**.
   CityPersons boxes the full body of an occluded pedestrian instead. We follow VOC, because SAM 3
   drafts and RF-DETR both outline what is visible **[Project]**.
4. **Truncated** objects (cut by the image edge) and **occluded** objects (partly hidden) are still
   boxed, around the part you can see **[VOC]**. If you can tell it is a person or a bag, box it
   **[Project]**.
5. A person carrying a bag gets two boxes: one `person` box that includes the bag where it is
   held against the body, and one box for the bag **[Project]**.
6. One box per object. Never one box for two people **[Project]**. For a dense group where people
   can't be told apart, see §4.

## 4. Ignore regions

A detector is not scored inside an `ignore` box: a detection there is neither a hit nor a false
alarm, and a person there is never counted as missed. Pedestrian benchmarks mark hard regions this
way instead of forcing a guess **[Caltech]** **[CityPersons]**. VOC's "difficult" flag plays the same
role **[VOC]**.

Draw one `ignore` box around each of these, and nothing else:

- **an object you can't identify**: even after zooming in, you can't tell whether it is a person,
  a bag, or something else, for example a coat, fire equipment, or a shape merged with a blurry
  background **[Project]**.
- **dense groups where individual people can't be told apart**: one `ignore` box over the group.
  Still box every clearly separable person in or near it. CityPersons (Sec. 2) uses ignore regions
  for areas where the annotator cannot tell whether a person is present **[CityPersons]**. Caltech
  labels large groups "People" **[Caltech]**, and WiderPerson has a crowd label **[WiderPerson]**.
- **fake humans**: people on posters or screens, statues, mannequins, cardboard figures,
  reflections in mirrors or windows. CityPersons (Sec. 3.1) asks annotators to mark these as ignore **[CityPersons]**.

For single objects `ignore` stays a **last resort [Project]**. Every other object gets a box with its
best class, even when it is hard to label **[VOC]**.

**Small people are not ignored [COCO] [Project].** Size alone is never a reason for `ignore`: a
small person or bag you can recognize gets its class, as in COCO **[COCO]**.

- *Context.* Caltech and CityPersons only score people above a height: 20 px in Caltech's 640×480
  frames and 50 px in CityPersons' 2048×1024 frames, about 4–5% of the frame height **[Caltech]**
  **[CityPersons]**. Labels of very small people are less reliable. These benchmarks apply their
  height cutoffs **at evaluation time**: CityPersons' protocol ignores people under 50 px when
  scoring, and doesn't remove them from the labels **[CityPersons]**. That is why we label
  everything and can filter when scoring.
- *Why we don't follow them [Project].* In MEVA's frames (1280×715 to 1280×720 here, shrunk from
  1920×1072 or 1920×1080) small people are still clearly recognizable, so that reason doesn't
  apply. And labeling everything keeps both options open: a pedestrian-style score can still be
  computed later by dropping boxes under ~4% of the frame height (~30 px) at scoring time. Ignore
  boxes drawn now could never be turned back into people.

**Small objects get smaller still [Project].** RF-DETR looks at the frame shrunk to 576–832 px
wide. A 30 px person in our 1280-px frame is only about 14–20 px tall to the model. So results are
reported by object size, using COCO's small (< 32² px area), medium (32²–96²) and large (> 96²)
groups, measured in the 1280-px frames **[COCO]**. A low score on small objects should not hide a
good score on the large ones, and the reverse.

**Scoring [Project]:** CVAT exports `ignore` as a fifth class.
`perception/labeling/golden_truth.py` turns each `ignore` box into a COCO crowd region
(`iscrowd: 1`) for each of the four classes and drops the `ignore` class **[COCO]**. COCO scoring then
skips detections inside the region. `evaluation/team1/detection_map.py` already scores mAP this way;
its confidence interval on the fine-tuning gain still needs a small fix (owner: P1).

## 5. How to work

**Practice round first [Open Images].** Open Images trained its annotators before they did the real
work. We do the same with the 5 practice frames from a **validation** clip (never a golden frame):

- Compare with another labeler or with this guide, discuss each disagreement, and fix the guide if
  a rule was unclear.
- Practice time is not logged **[Project]**.

**What actually happened for the 100 frames of A [Project].** The practice clip turned out to show
an empty scene, so the practice round was reduced to learning CVAT. Nobody else labeled A: one
labeler did all 100 frames, so there is no second labeler to compare with, and no inter-labeler
agreement to report.

**Order [Project].** Seeing SAM 3's drafts before the scratch frames would anchor the scratch
baseline too **[Berzak]**, so the practice is split around them:

1. Practice A: task `practice` from `images_practice.zip`, **without** drafts.
2. `golden-scratch` (1–10).
3. Practice B: a second task, `practice-drafts`, from the same zip plus
   `prelabels_practice_coco.json`. Practice the correction rule below on it.
4. `golden-drafts` (11–100), in order.

**Correction rule for drafts [Berzak].** People who correct automatic pre-annotations tend to keep
them even when they are wrong (anchoring), and this inflates agreement with the tool. So, for every
draft frame **[Project]**:

- **Check every region of the image**: the edges, the background, the floor, behind people.
- **Zoom into every crowd and every small object.** Missed small bags and far-away people are the
  most likely misses.
- **Never assume a draft is right.** Each draft box is confirmed (class right, box tight), fixed,
  or deleted.
- **Add what is missing**, then check once more for small bags on the floor.
- The drafts carry no confidence score in CVAT on purpose: judge the box, not a number.

**Anchoring check [Project].**

- SAM 3 also labeled frames 1–10, but those drafts are never shown. They stay in Drive under
  `golden_A/frames/`.
- After labeling, compare how far the human boxes are from SAM 3 on frames labeled from scratch
  (1–10) and on corrected frames (11–100). Two signs of anchoring:
  - corrected frames agree with SAM 3 much more than scratch frames do;
  - fewer missed objects are added per frame on corrected frames than scratch frames would predict.
- 10 frames give only a rough signal. Say so in the report.

## 6. Timing log

Log every session **[Project]**:

- Use a stopwatch and record **active** minutes only: pause it for breaks and interruptions.
- Log one row per block of up to 10 frames.
- Keep the log as a sheet on Drive, never in git. For A it is `Golden_A_timing_log.xlsx`.

| date | labeler | CVAT task | label_order from–to | frames | minutes | drafts (yes/no) | notes |
|---|---|---|---|---|---|---|---|
| YYYY-MM-DD | name | golden-scratch or golden-drafts | e.g. 1–10 | e.g. 10 | active minutes | yes or no | interruptions, unclear rules |
| | | | | | | | |

Report minutes per frame with and without drafts. The labeling-time claim in the paper rests on this
table.

**Frames 1–10 [Project].** The 31 minutes logged for `golden-scratch` (1–10) include learning the
tool, and the relabel of those frames under the final size rule (§4). So they are not a clean
measure of labeling from scratch. Report them with this caveat.

## 7. When you're done

- In CVAT, export `golden-scratch` and `golden-drafts` as **COCO 1.0** ("Save images" off). From each
  zip take `annotations/instances_default.json` and save it as `golden_A/cvat/golden-scratch.json`
  and `golden_A/cvat/golden-drafts.json`.
- Build the ground truth (notebook, last cell): `golden_truth.build(...)` merges both exports,
  turns `ignore` boxes into crowd regions and writes the layout the evaluation reads, in
  `golden_A/ground_truth/test/`.
- Write in the timing log who labeled which frames.
- These are test clips: never train on them, and never pick a model with them.

## 8. Scoring other models on golden A

- **Golden A has labels for the 4 classes only** (`person`, `backpack`, `handbag`, `suitcase`):
  SAM 3 drafted it with these 4 classes on 2026-12-05, and they are the pipeline's classes
  (`configs/perception.yaml`). The settings it was made with are frozen in
  `configs/labeling/golden_A_prelabels.yaml` **[Project]**.
- When a model with more classes is scored on it (for example P1's 13-class SAM 3 pseudo-labels or
  a detector trained on them), the classes without labels get **no score**, not zero. COCO scoring
  marks them "no labels" and leaves them out of the mean **[COCO]**.
- **Map `briefcase` and `shopping bag` predictions to `handbag` before scoring.** Our `handbag`
  definition includes them (§2). Unmapped, a correct briefcase box would count as a missed handbag
  **[Project]**.

## References

- **[VOC]** M. Everingham, L. Van Gool, C. K. I. Williams, J. Winn, A. Zisserman. *The PASCAL Visual
  Object Classes (VOC) Challenge.* IJCV 88(2):303–338, 2010.
- **[Caltech]** P. Dollár, C. Wojek, B. Schiele, P. Perona. *Pedestrian Detection: An Evaluation of
  the State of the Art.* IEEE TPAMI 34(4):743–761, 2012.
- **[CityPersons]** S. Zhang, R. Benenson, B. Schiele. *CityPersons: A Diverse Dataset for
  Pedestrian Detection.* CVPR 2017, 3213–3221.
- **[WiderPerson]** S. Zhang, Y. Xie, J. Wan, H. Xia, S. Z. Li, G. Guo. *WiderPerson: A Diverse
  Dataset for Dense Pedestrian Detection in the Wild.* IEEE Transactions on Multimedia, 2019
  (arXiv:1909.12118).
- **[Open Images]** A. Kuznetsova et al. *The Open Images Dataset V4: Unified image classification,
  object detection, and visual relationship detection at scale.* IJCV 128:1956–1981, 2020.
- **[Berzak]** Y. Berzak, Y. Huang, A. Barbu, A. Korhonen, B. Katz. *Anchoring and Agreement in
  Syntactic Annotations.* EMNLP 2016, 2215–2224.
- **[COCO]** T.-Y. Lin et al. *Microsoft COCO: Common Objects in Context.* ECCV 2014. (Class names,
  and the `iscrowd` regions that COCO scoring ignores.)

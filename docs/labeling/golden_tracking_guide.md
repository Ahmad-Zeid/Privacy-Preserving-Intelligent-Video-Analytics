# Labeling guide: golden tracking windows (B)

For whoever labels the 6 golden tracking windows in CVAT: boxes **and identities** across each
window. Why these windows: [decision 0008](../decisions/0008-golden-test-set-sampling.md). This guide
only adds the tracking rules: **classes, box rules and ignore rules are those of the
[golden detection guide](golden_detection_guide.md) §2–§4**. Read that one first.

Each rule says where it comes from:

- **[MOT16]**: the MOT16 annotation protocol (section numbers of the arXiv PDF, see
  [References](#references)). **[Caltech]**: the Caltech pedestrian evaluation.
- **[Project]**: our own choice for this project, with the reason. Where it departs from MOT16, it
  says so.

> **Quick rules** (details in §2)
>
> - Same objects, boxes and `ignore` cases as golden A (detection guide §2–§4).
> - **One track per object** for the whole window; the ID number itself doesn't matter.
> - Start the track on the first frame the object can be placed, end it on the last.
> - Hidden for a moment, or out of the frame and back: **same track** (Outside on, then off).
> - Hidden so long that you can't tell who comes back: a new track.
> - People sitting or standing still are tracked. Bags keep their track when handed over.

## 1. What you get

- 6 windows of 10 s, sampled at 5 fps: **50 frames per window, 300 in total**, 1280 px wide
  ([`data/splits/golden_tracking_windows.csv`](../../data/splits/golden_tracking_windows.csv)).
- One CVAT task per window, named after its window id `<n>_<clip>` (e.g.
  `4_2018-03-13.15-55-00.16-00-00.school.G299`), with the window's `images.zip` and draft tracks
  `drafts_cvat.xml`: SAM 3 boxes (golden A's settings) linked into tracks by the pipeline's ByteTrack
  **[Project]**. You fix the drafts, mostly the IDs, instead of drawing every box and ID.
- The files are made by `perception/labeling/golden_tracking.py` (notebook
  `notebooks/team1/ns-golden-tracking.ipynb`) and live only on the shared Drive, in
  `faceblind-va/data/labels/golden_B/`, never in git
  ([decision 0003](../decisions/0003-data-and-experiment-storage.md)).

## 2. Track rules

1. **One ID per object for the whole window.** Each object is one trajectory with its own ID
   **[MOT16 §3.3]**. In CVAT: one track per object. The numbers CVAT shows don't matter; the
   ground truth renumbers them 1..N.
2. **Start early, end late.** A track starts as soon as the object's location and extent can be
   determined, and ends when they no longer can **[MOT16 §2.3, Table 1]**.
3. **Short occlusions keep the ID.** An object hidden for a short time, whose path is clear
   (e.g. it walks behind a pillar at a steady pace), keeps its track **[MOT16 §2.5, Table 1]**.
   Partly hidden: box the visible part (rule 6). Fully hidden: mark the track Outside on those
   frames and switch it back on, on the same track, when the object reappears **[Project]**, because
   a fully hidden object has no visible part to box.
4. **Long, unclear occlusions: new ID.** If an object is hidden so long that its path can't be
   worked out and you can't tell it is the same object when it reappears, it gets a new track
   **[MOT16 §2.5, Table 1]**.
5. **Leaving and re-entering the frame keeps the ID [Project].** If the same person (or bag)
   clearly comes back within the window, it is the same track. MOT16 gives a new ID instead
   **[MOT16 §2.3]**. We depart from it because our tracker re-identifies people who come back
   (P3/P4's re-ID), and MOT16's rule would count a correct re-identification as an identity error.
   Confirmed by Ahmad (P4), who scores B. If you are not sure it is the same object, use a new track.
6. **Boxes around the visible part [Project].** As in golden A (detection guide §3): a tight box
   around what you can see. MOT16 boxes the whole object, estimating occluded or cropped parts
   **[MOT16 §2.2, §2.3]**. We keep A's rule so the detector, golden A and golden B all measure the
   same kind of box.
7. **People sitting or standing still are tracked [Project].** MOT16 makes people who are not
   upright (sitting, lying) "distractors" that are neither scored nor penalized
   **[MOT16 §2.1, §4.1.3]**. We track them, as golden A boxes them, because our scenes are waiting
   areas (bus, hospital) where a bag's owner is often seated, and the ownership events need them.
8. **Bags get tracks too, and keep them [Project].** MOT16 only tracks people **[MOT16 §2.1]**.
   A bag keeps one track for the whole window, also when it is put down, picked up, or handed to
   someone else. Handoffs and "taken by a non-owner" are events about the *same* bag changing hands,
   so the bag's ID must not change with its carrier. One class per track: if the kind of bag is
   unclear, pick the most likely one for the whole track (detection guide §2).
9. **Ignore in tracking.** The same cases as golden A (detection guide §4), drawn as an `ignore`
   track over the frames where they apply. Example: in window 3 (hospital) a distant pair under
   30 px can't be separated for most of the window, so it is one `ignore` track (a dense group,
   detection guide §4). At scoring time a tracker box mostly inside an ignore box counts neither as
   a hit nor as a false positive: intersection over the tracker box's own area > 0.5, and several
   tracker boxes may fall in one ignore box **[Caltech §3.1–3.2]**. MOT16 treats its distractors
   the same way, with one tracker box per distractor **[MOT16 §4.1.3]**; how B encodes this for
   TrackEval: §5.

## 3. How to work in CVAT

1. **Project labels:** five rectangle labels, `person`, `backpack`, `handbag`, `suitcase`, `ignore`
   (as golden A).
2. **Task:** one per window, named after the window id, images from that window's `images.zip`.
   Under *Advanced*, keep **Sorting method: Lexicographical**, so CVAT frame k is window frame k.
3. **Import the drafts:** *Actions → Upload annotations*, format **CVAT 1.1**, file
   `drafts_cvat.xml` of the same window. The boxes appear as tracks.
4. **Object gone:** press **Outside (O)** on the **first frame the object is gone**, not on its last
   visible frame (CVAT hides the box from the frame where Outside is set).
5. **Object back:** go to the frame where it reappears, select the **same track** and switch Outside
   off; adjust the box.
6. **Broken or late-starting tracks:** **Merge (M)**: click the pieces of the same object in turn,
   then M again. One object split into several tracks is the most common draft error.
7. **Wrong label:** change a track's label (e.g. `person` → `ignore`) in the objects panel on the
   right.
8. Missed object: draw a new track. Boxes between two keyframes are interpolated; check them.
9. **Export:** *Actions → Export task dataset*, format **CVAT for video 1.1**, *without images*.
   Rename the file `<window_id>.xml` and put it in `golden_B/cvat/` on Drive. These files are the
   original labels: never edit them afterwards.
10. **A deleted task** can be rebuilt: create the task again (step 2) and import its export with
    **CVAT 1.1** (step 3).

Log the active minutes per window as for golden A (detection guide §6), in
`golden_B/Golden_B_timing_log.xlsx`.

## 4. What happened in B

- Labeled by one person (Nour) in about **83 min** for the 300 frames: windows 1–6 took 1, 10, 46,
  10, 6 and 10 min, labeled in the order 1, 2, 5, 6, 3, 4. Window 3 (hospital) took **55 %** of
  the time: the drafts split a distant pair into 3 person tracks and a flickering suitcase (the
  pair rolls a suitcase), all merged by hand, and the pair became one `ignore` track (§2 rule 9).
- B has **one ignore region** (window 3).

## 5. Ground truth and scoring

`perception/labeling/golden_tracking_truth.py` (notebook cell 6) turns the exports into TrackEval's
MOTChallenge format in `golden_B/ground_truth/`, one set for people and one for bags. Each window has
`gt/gt.txt`, `seqinfo.ini` and its 50 frames in `img1/` **[Project]**:

- `gt.txt` rows: `frame, id, x, y, w, h, flag, class, visibility`. Frames 1–50 (CVAT frame 0 → 1);
  pixel boxes in the 1280-px frames, **0-based** as in CVAT; IDs 1..N per window and set, in order of
  first appearance; visibility 1 (not recorded).
- Every object is class 1, flag 1: TrackEval's MOTChallenge loader only scores class 1
  ("pedestrian"). In the **bag set**, backpack, handbag and suitcase are merged into one bag class
  written as class 1: the tracker treats bags as one group, and IDF1/HOTA score identities, not kinds.
- Each `ignore` box goes into **both** sets as flag 0, class 8 ("distractor"), with IDs after N.
  TrackEval removes a tracker box matched to a distractor (IoU ≥ 0.5) instead of counting it as a
  false positive, but only one per distractor box. So before TrackEval, run
  `drop_ignored(tracker_rows, gt_rows)` from the same module: it drops every tracker box whose
  intersection with an ignore box is more than 0.5 of the tracker box's own area **[Caltech §3.2]**.

Where the files are, the run settings and the checksums: [data/README.md](../../data/README.md).

## References

- **[MOT16]** A. Milan, L. Leal-Taixé, I. Reid, S. Roth, K. Schindler. *MOT16: A Benchmark for
  Multi-Object Tracking.* arXiv:1603.00831, 2016. Sections as numbered in the arXiv PDF: §2.1 Target
  class, §2.2 Bounding box alignment, §2.3 Start and end of trajectories, §2.5 Occlusions, §3.3 Data
  format, §4.1.3 Target-like annotations, Table 1 (instructions obeyed during annotation).
- **[Caltech]** P. Dollár, C. Wojek, B. Schiele, P. Perona. *Pedestrian Detection: An Evaluation of
  the State of the Art.* IEEE TPAMI 34(4):743–761, 2012. §3.1 Full Image Evaluation (overlap must
  exceed 50 %, Eqn. 1), §3.2 Filtering Ground Truth (ignore regions, Eqn. 2). CityPersons
  (Zhang et al., CVPR 2017, §3.3) follows the same protocol.

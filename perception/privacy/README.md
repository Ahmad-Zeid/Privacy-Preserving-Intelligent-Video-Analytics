# privacy/ — head blur and how often it misses (P3)

`head_blur.py` blurs every detected person's head before any other model sees the frame (box from
RTMPose head joints, `head_box.py`; no head joint found → the top 30% of the person box).
`blur_crop_head` blurs the top of a person crop the same way, for the re-ID ablation (`../reid/`).

## Missed-head rate

**Question:** on frames the system has never seen, how often is a real head left visible?

- **A head counts as blurred** when at least 80% of its area lies inside the blurred regions of its
  frame (`min_coverage`, `configs/privacy/missed_heads.yaml`). Also reported at 50% and 95%, so the
  cut-off's effect is visible.
- **Missed-head rate** = heads not blurred / all labeled heads, with a 95% Wilson interval (the sample
  is small), and per head size: under 10 px tall, 10–20 px, 20 px and over (golden A heads are
  small: the median proxy head is ~10 px).
- **Ground truth:** "head" boxes drawn by hand in CVAT on the golden detection frames, one per visible
  head (back of the head included). Without them, a weaker proxy: the top 15% of each labeled person
  box, which assumes people stand upright. Ignore regions (crowd boxes) are
  skipped.
- **Whose fault:** misses are split into "person found by the detector" (IoU >= 0.5 with a detection,
  so the blur missed) and "person never found" (the detector missed).
- **What runs:** exactly the pipeline's steps before tracking (RF-DETR → RTMPose → blur), with
  `configs/perception.yaml`. A miss can come from a person the detector didn't find, or from a head box
  in the wrong place.

```
python -m perception.privacy.eval_missed_heads --config configs/privacy/missed_heads.yaml \
    --dataset-dir <CVAT COCO export> --split test --out-dir <Drive>/runs/missed-heads --examples 10
```

Writes `metrics.json` (commit, configs, dataset hash, scores) and, with `--examples`, the worst misses
as images for the failure-case review. Golden frames are MEVA (CC BY 4.0); staged footage never
leaves the private Drive.

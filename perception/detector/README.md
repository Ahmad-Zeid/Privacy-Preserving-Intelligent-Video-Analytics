# RF-DETR on SAM 3 pseudo-labels (P1)

**Question:** how good does our person and bag detector get with no human labels at all? SAM 3 labels
the frames, RF-DETR learns from them. P2 trains the same model on human-corrected frames to compare.

## What is here

| File | What |
|---|---|
| `../labeling/sam3_labels.py` | Downloads MEVA clips, labels one frame every 3 s with SAM 3, writes a COCO dataset |
| `train.py` | Fine-tunes RF-DETR on a COCO dataset. **Shared with P2** |
| `rfdetr_detector.py` | The detector the pipeline uses today (COCO weights, no training) |
| `../../configs/labeling/`, `../../configs/detector/` | Clips, words, thresholds; model size and training settings |
| `../../notebooks/team1/wh-rfdetr-pseudolabel.ipynb` | Colab: label, look at the labels, train |

## Status (Dec 4, 2026)

- **Done:** both scripts, with tests. `train.py` did a real practice run on a Mac with RF-DETR Medium:
  it trained, continued after being killed, and the saved model loaded with the right class names.
- **Not run yet:** the real SAM 3 weights, anything on Colab, RF-DETR Small. **No results yet.**
- **Missing:** the golden test set and its scoring command, so there is nothing to score against yet.
  The pipeline's `Detector` cannot load a fine-tuned model yet.

## Using `train.py` with your own labels (P2)

1. Export COCO format to `<data_root>/<dataset>/train/` and `valid/`, each with its images and an
   `_annotations.coco.json`. Name the classes as in `configs/perception.yaml`.
2. Copy `configs/detector/rfdetr_s_pseudolabel.yaml`; change `name` and `dataset`.
3. `pip install "rfdetr[train]"`, then call `train(config=..., data_root=..., seed=0)`.

`run.json` in the run folder records the commit, config, seed, dataset hash and best validation mAP.

## Choices and known limits

- **Golden clips:** list them in `data/splits/golden_clips.txt`, one clip ID per line
  (`2018-03-15.15-15-00.15-20-00.bus.G331`). Labeling refuses to use them. The file does not exist yet,
  so the 16 clips in the config are **not checked against the golden set**.
- Clips come from the train and val hours of Team 2's provisional split (branch `mariam/meva-split`).
- `valid/` is labeled by SAM 3 too. Its mAP says how well RF-DETR copies SAM 3, not how correct it is.
- One bag found under two names (backpack and handbag) keeps only the surer box.
- Every label keeps its SAM 3 `score`, for trying stricter thresholds later.

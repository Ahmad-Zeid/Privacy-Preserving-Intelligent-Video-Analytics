# RF-DETR on SAM 3 pseudo-labels (P1)

**Question:** how good does our person and bag detector get with no human labels at all? SAM 3 labels
the frames, RF-DETR learns from them. P2 trains the same model on human-corrected frames to compare.

## What is here

| File | What |
|---|---|
| `../labeling/sam3_labels.py` | Downloads 584 MEVA clips (324 train, 149 valid, 111 test), labels about 24,000 frames with SAM 3, writes a COCO dataset |
| `search.py` | Hyperparameter search over `train.py` |
| `run_all.py` | Everything in one command on a rented GPU machine: label, train, search, score. Uses every GPU (`../gpus.py`) |
| `train.py` | Fine-tunes RF-DETR on a COCO dataset. **Shared with P2** |
| `../../evaluation/team1/detection_map.py` | mAP per class: ready-made RF-DETR next to the fine-tuned one |
| `rfdetr_detector.py` | The detector the pipeline uses today (COCO weights, no training) |
| `../../configs/labeling/`, `../../configs/detector/` | Clips, words, thresholds; model size and training settings |
| `../../notebooks/team1/wh-rfdetr-pseudolabel.ipynb` | Colab: label, look at the labels, score the original, train, compare |

## Status (Dec 4, 2026)

- **Done:** both scripts, with tests. `train.py` did a real practice run on a Mac with RF-DETR Medium:
  it trained, continued after being killed, and the saved model loaded with the right class names.
- **Not run yet:** the real SAM 3 weights, anything on Colab, RF-DETR Small. **No results yet.**
- **Missing:** the human-labeled golden test set, so there is no fair final score yet. The pipeline's
  `Detector` cannot load a fine-tuned model yet.

## Experiments (one seed first)

| Config | What |
|---|---|
| `rfdetr_m_pseudolabel.yaml` | standard settings, the whole model learns: the first result |
| `search.yaml` | 30 settings drawn at random from 11 options: size, full / frozen backbone / LoRA, picture size, learning rates, how sure SAM 3's labels must be. The best 8 get more time, the best 2 a full training |
| `rfdetr_m_frozen_pseudolabel.yaml`, `rfdetr_m_lora_pseudolabel.yaml`, `rfdetr_m_clean_pseudolabel.yaml` | standard settings with one change (tuning type, or no damaged pictures): clean comparisons for the report |

How we know a gain is real:
- **Damaged pictures** (`damage.py`): 40% of training and validation pictures are made blurry, noisy, dark,
  low-res or badly compressed, and every model is also scored on damaged pictures only.
- **Untouched test videos:** 111 clips for the final score. SAM 3 labels them until the golden set exists.
- **95% range** of the gain, from redrawing whole test videos (`gain_range`). Above 0 means not luck.
- **Repeat runs** (`repeat`): the winner's settings with other seeds.

`leaderboard(runs_dir)` ranks runs by validation mAP. Pick the winner there, then report its score on the
golden set: never pick on the golden set itself.

## Using `train.py` with your own labels (P2)

1. Export COCO format to `<data_root>/<dataset>/train/` and `valid/`, each with its images and an
   `_annotations.coco.json`. Name the classes as in `configs/perception.yaml`.
2. Copy `configs/detector/rfdetr_s_pseudolabel.yaml`; change `name` and `dataset`.
3. `pip install "rfdetr[train]"`, then call `train(config=..., data_root=..., seed=0)`.

`run.json` in the run folder records the commit, config, seed, dataset hash and best validation mAP.

## Choices and known limits

- **Golden clips:** pick them from `data/splits/detector_test.txt` (111 clips). Labeling refuses those and
  any clip listed in `data/splits/golden_clips.txt`, one ID per line.
- The split is Team 2's provisional one (branch `mariam/meva-split`), by date and hour: no train clip
  films the same moment as a valid or test clip.
- `valid/` is labeled by SAM 3 too. Its mAP says how well RF-DETR copies SAM 3, not how correct it is.
- One bag found under two names (backpack and handbag) keeps only the surer box.
- Every label keeps its SAM 3 `score`, for trying stricter thresholds later.


## Final Colab candidate (Dec 7, 2026)

`wh-rfdetr-pseudolabel.ipynb` now runs one four-class candidate using
`configs/detector/rfdetr_m_pipeline_final.yaml`, driven by `final_run.py`.
It targets the current pipeline's person/backpack/handbag/suitcase classes. Briefcase and shopping bag
are mapped to handbag, consistently with golden A; cached source labels stay unchanged.

The candidate uses all training/validation clips, clean 704px inputs, horizontal flips, no synthetic
damage, no multi-scale or crop jitter, explicit learning rates, one warmup epoch, cosine decay,
EMA and up to 40 epochs with patience 10. These are a predeclared experiment, not a guarantee of a gain.
The notebook pins RF-DETR 1.12.1 and Transformers 5.24.0 and records runtime versions and the code commit.
Data guards check complete/disjoint splits, image dimensions, valid boxes and per-class coverage;
a validation-only initialization check compares the original and remapped model before training.
Coverage thresholds are basic sanity checks, not proof of sufficient diversity or label correctness.

Training runs in a separate process, stops on errors, resumes from Drive, logs per-class validation
metrics to W&B (offline on Drive if no key), and records a checkpoint artifact. Checkpoints are selected
on validation only. Test clips are labeled only during final scoring. The original and trained model
are scored at the same 704px resolution on clean/damaged images, then on golden A if available.
The notebook does not train the other pipeline models or deploy the detector. Human-label and
end-to-end checks remain necessary before replacing the original deployment.

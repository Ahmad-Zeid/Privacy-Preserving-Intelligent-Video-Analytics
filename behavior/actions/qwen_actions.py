"""P2 zero-shot baseline: Qwen3-VL scores P2's MEVA person clips (split v2) on the 8 action classes.

No training. For each clip the model sees the same window as MViTv2-S (P1's 32 points at 10 fps,
centred), thinned to --frames frames, head-blurred like the deployed pipeline (--blur team1), and a
multiple-choice question with one letter per class. Its next-token scores for the 8 letters, after a
softmax, are the class probabilities: one forward pass per clip, no text generation.

    python behavior/actions/qwen_actions.py --clips CLIPS --out RUN --split val --per-class 50
    python behavior/actions/qwen_actions.py --clips CLIPS --out RUN --split test --per-class 50

Outputs in RUN (same format as mvit_train.py, read by final_eval / val_compare / fusion):
<split>_probs.npz (sample_id, label, probs, classes), <split>_predictions.csv (sample_id,
label, pred: the subset to evaluate other models on) and <split>_metrics.json.
Restart-safe: finished clips are saved to <split>_partial.npz every --save-every clips; rerunning
the same command continues from there. --limit N scores only N clips (to time a run first).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time

import numpy as np

from behavior.actions.mvit_train import (
    CLASSES,
    blur_crop_head,
    cache_locally,
    macro_f1,
    per_class,
    pick_window,
    read_clip,
    read_index,
    top_confusions,
)

LETTERS = "ABCDEFGH"
DESCRIPTIONS = {
    "pick_up": "picks up an object",
    "put_down": "puts down an object",
    "carry": "carries an object while moving",
    "transfer": "hands an object to another person, or receives one",
    "enter": "enters (a building, a room or a vehicle)",
    "exit": "exits (a building, a room or a vehicle)",
    "sit_down": "sits down",
    "stand_up": "stands up",
}
PROMPT = (
    "These frames, in time order, show the person in the centre of a security-camera video "
    "(faces are blurred). Which action does this person do?\n"
    + "\n".join(f"{LETTERS[i]}. {DESCRIPTIONS[c]}" for i, c in enumerate(CLASSES))
    + "\nAnswer with the letter only."
)


def balanced_sample(rows, per_class_n, seed=0):
    """Up to per_class_n rows of every class (all rows if per_class_n <= 0), sorted by sample_id."""
    if per_class_n <= 0:
        return sorted(rows, key=lambda r: r["sample_id"])
    rng = random.Random(seed)
    out = []
    for c in CLASSES:
        rc = sorted((r for r in rows if r["label"] == c), key=lambda r: r["sample_id"])
        out += rng.sample(rc, min(per_class_n, len(rc)))
    return sorted(out, key=lambda r: r["sample_id"])


def clip_frames(path, n_frames, blur):
    """The centred evaluation window (as MViTv2-S sees it), thinned to n_frames, RGB uint8."""
    frames = read_clip(path) or [np.zeros((224, 224, 3), np.uint8)]
    idx = pick_window(len(frames), False, random.Random(0))  # 16 frames
    keep = np.linspace(0, len(idx) - 1, n_frames).round().astype(int)
    picked = [frames[idx[k]] for k in keep]
    return [blur_crop_head(f) for f in picked] if blur == "team1" else picked


def letter_probs(last_logits, letter_ids):
    """Softmax over the 8 answer letters only: [batch, vocab] logits -> [batch, 8] probabilities."""
    x = np.asarray(last_logits, dtype=np.float64)[:, letter_ids]
    x = np.exp(x - x.max(1, keepdims=True))
    return (x / x.sum(1, keepdims=True)).astype(np.float32)


def load_qwen(name, dtype):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    proc = AutoProcessor.from_pretrained(name)
    proc.tokenizer.padding_side = "left"  # last position = next token for every row
    model = AutoModelForImageTextToText.from_pretrained(
        name, torch_dtype=getattr(torch, dtype), device_map="auto"
    ).eval()
    ids = [proc.tokenizer.encode(x, add_special_tokens=False) for x in LETTERS]
    if any(len(i) != 1 for i in ids):
        raise SystemExit(f"answer letters are not single tokens: {ids}")
    return model, proc, [i[0] for i in ids]


def score_batch(model, proc, letter_ids, batch_frames):
    import torch
    from PIL import Image

    texts, images = [], []
    for frames in batch_frames:
        content = [{"type": "image"} for _ in frames] + [{"type": "text", "text": PROMPT}]
        msg = [{"role": "user", "content": content}]
        texts.append(proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))
        images.append([Image.fromarray(f) for f in frames])
    inputs = proc(text=texts, images=images, padding=True, return_tensors="pt").to(model.device)
    with torch.no_grad():
        logits = model(**inputs).logits[:, -1, :].float().cpu().numpy()
    return letter_probs(logits, letter_ids)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--clips", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--split", required=True, choices=["val", "test"])
    p.add_argument("--per-class", type=int, default=50, help="0 = every clip of the split")
    p.add_argument("--frames", type=int, default=8)
    p.add_argument("--blur", default="team1", choices=["off", "team1"])
    p.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    p.add_argument("--dtype", default="float16", help="float16 on a T4, bfloat16 on newer GPUs")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--limit", type=int, default=0, help="score only this many clips (timing)")
    p.add_argument("--cache", default="/kaggle/temp/clips_cache")
    a = p.parse_args(argv)

    os.makedirs(a.out, exist_ok=True)
    rows = balanced_sample(read_index(a.clips, a.split, a.cache), a.per_class)
    rows = cache_locally(rows)
    if a.limit:
        rows = rows[: a.limit]
    part = os.path.join(a.out, f"{a.split}_partial.npz")
    done = {}
    if os.path.exists(part):
        z = np.load(part)
        done = dict(zip(z["sample_id"].astype(str).tolist(), z["probs"], strict=True))
    todo = [r for r in rows if r["sample_id"] not in done]
    print(f"{a.split}: {len(rows)} clips ({a.per_class or 'all'} per class), {len(done)} done")

    def save(path, ids):
        np.savez(path, sample_id=ids, probs=np.stack([done[s] for s in ids]))

    if todo:
        model, proc, letter_ids = load_qwen(a.model, a.dtype)
        t0, n0 = time.time(), len(done)
        for i in range(0, len(todo), a.batch_size):
            batch = todo[i : i + a.batch_size]
            probs = score_batch(
                model, proc, letter_ids, [clip_frames(r["local"], a.frames, a.blur) for r in batch]
            )
            done.update(zip((r["sample_id"] for r in batch), probs, strict=True))
            n = len(done) - n0
            if n % a.save_every < a.batch_size or i + a.batch_size >= len(todo):
                save(part, list(done))
                rate = (time.time() - t0) / n
                left = (len(todo) - n) * rate / 60
                print(f"  {len(done)}/{len(rows)}  {rate:.2f} s/clip  ~{left:.0f} min left")

    ids = [r["sample_id"] for r in rows]
    probs = np.stack([done[s] for s in ids])
    labels = [CLASSES.index(r["label"]) for r in rows]
    preds = probs.argmax(1).tolist()
    np.savez(
        os.path.join(a.out, f"{a.split}_probs.npz"),
        sample_id=ids,
        label=np.array(labels),
        probs=probs,
        classes=np.array(CLASSES),
    )
    with open(os.path.join(a.out, f"{a.split}_predictions.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "label", "pred"])
        w.writerows((s, CLASSES[y], CLASSES[k]) for s, y, k in zip(ids, labels, preds, strict=True))
    out = {
        "model": a.model,
        "zero_shot": True,
        "split": a.split,
        "per_class_sample": a.per_class,
        "frames": a.frames,
        "blur": a.blur,
        "n": len(rows),
        "macro_f1": round(macro_f1(labels, preds), 4),
        "acc": round(float(np.mean(np.array(preds) == np.array(labels))), 4),
        "per_class": per_class(labels, preds),
        "top_confusions": top_confusions(labels, preds),
    }
    with open(os.path.join(a.out, f"{a.split}_metrics.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(
        f"{a.split.upper()} macro-F1 {out['macro_f1']:.3f}  acc {out['acc']:.3f}  (n={len(rows)})"
    )
    for c, r in out["per_class"].items():
        print(f"  {c:<9}{r['n']:>5}  F1 {r['f1']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

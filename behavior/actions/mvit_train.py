"""
mvit_train.py - fine-tune MViTv2-S (Kinetics-400 pretrained) on P2's MEVA person clips.

Follows P1's train.py recipe so the keypoint vs RGB comparison is fair:
  * fitted on `train` only; the checkpoint is the epoch with the best `val` macro-F1
  * class-weighted cross-entropy (inverse frequency, from train only)
  * AdamW + cosine schedule, fixed seed
  * same time window as P1: 32 grid points at 10 fps (3.1 s), random inside the clip in training,
    centred in evaluation; every 2nd point is kept -> 16 frames for MViTv2-S
  * resumable: rerunning with the same --out continues from last.pt; a different config, seed or
    training set refuses to resume (use a new --out)
  * outputs: best.pt, last.pt, history.csv, metrics.json, val_probs.npz (sample_id, label, probs,
    classes) for late fusion

Input: the clips written by data/scripts/extract_clips.py (<clips>/index_<split>.csv + .mp4 files).

Head blur (--blur team1): Team 1's own crop-level blur, copied from perception/privacy/head_blur.py
(blur_region / blur_crop_head) with configs/perception.yaml settings: pixelate to 4x4 blocks, then a
Gaussian blur with sigma 6, over the top part of the person. It is the pipeline's fallback when no
head joint is found (fallback_top_fraction 0.3 of the person box), so it over-blurs, never
under-blurs. The clips are padded by 20% of the box on each side (extract_clips.py), so the top 30%
of the person box is the top (0.2 + 0.3) / 1.4 = 0.36 of the clip. --blur off = the unblurred arm
of the blur ablation.

Test evaluation (once, at the end, on the chosen model only):
  python mvit_train.py --clips CLIPS --out RUN_DIR --eval-test
  loads RUN_DIR/best.pt (blur setting from its config), scores <clips>/index_test.csv, and writes
  test_metrics.json (macro-F1, accuracy, per-class P/R/F1, top confusions) and test_probs.npz.

Usage (Colab, GPU runtime):
  python mvit_train.py --clips /content/drive/MyDrive/meva_clips \
      --out /content/drive/MyDrive/meva_runs/mvit-blur-s0 --blur team1 --epochs 6
"""

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

# Same order as data/scripts/make_split.py CLASSES and P1's stgcn_pose.yaml (late fusion).
CLASSES = ["pick_up", "put_down", "carry", "transfer", "enter", "exit", "sit_down", "stand_up"]
GRID = 32  # P1's window: 32 points at 10 fps
STEP = 2  # keep every 2nd point -> 16 frames
MEAN, STD = 0.45, 0.225  # torchvision Kinetics video normalisation
# Team 1's blur settings (configs/perception.yaml: privacy.blur and head_box.fallback_top_fraction)
BLUR_CFG = {"pixelate_blocks": 4, "gaussian_sigma": 6}
CLIP_PAD = 0.2  # extract_clips.py PAD
TOP_FRACTION = (CLIP_PAD + 0.3) / (1 + 2 * CLIP_PAD)  # = 0.357 of the padded clip


def blur_region(img, box, cfg):
    """Copied from Team 1's perception/privacy/head_blur.py: pixelate, then heavy Gaussian blur."""
    x1, y1, x2, y2 = np.round(box).astype(int)
    roi = img[y1:y2, x1:x2]
    if roi.shape[0] < 2 or roi.shape[1] < 2:
        return
    n = cfg["pixelate_blocks"]
    small = cv2.resize(roi, (n, n), interpolation=cv2.INTER_AREA)
    big = cv2.resize(small, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_LINEAR)
    roi[:] = cv2.GaussianBlur(big, (0, 0), cfg["gaussian_sigma"])


def blur_crop_head(crop, top_fraction=TOP_FRACTION, blur_cfg=BLUR_CFG):
    """Copied from Team 1's head_blur.py: blur the top `top_fraction` of a person crop (copy)."""
    out = crop.copy()
    h, w = out.shape[:2]
    blur_region(out, np.array([0, 0, w, max(2, round(top_fraction * h))]), blur_cfg)
    return out


# ---------------------------------------------------------------- data
def read_index(clips_root, split, cache_root):
    path = os.path.join(clips_root, f"index_{split}.csv")
    rows, seen = [], set()
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["sample_id"] in seen or r["label"] not in CLASSES:
                continue
            seen.add(r["sample_id"])
            r["src"] = os.path.join(clips_root, r["path"])
            r["local"] = os.path.join(cache_root, r["path"])
            rows.append(r)
    return rows


def cache_locally(rows, workers=16):
    """Copy clips from Drive to the local disk once: reading many small files from Drive is slow."""

    def copy(r):
        if os.path.exists(r["local"]):
            return True
        if not os.path.exists(r["src"]):
            return False
        os.makedirs(os.path.dirname(r["local"]), exist_ok=True)
        shutil.copyfile(r["src"], r["local"] + ".tmp")
        os.replace(r["local"] + ".tmp", r["local"])
        return True

    with ThreadPoolExecutor(workers) as ex:
        ok = list(ex.map(copy, rows))
    return [r for r, k in zip(rows, ok, strict=True) if k]


def read_clip(path):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def pick_window(n, train, rng):
    """Indices of the 32-point window (P1's length), then every 2nd one -> 16 frames."""
    if n >= GRID:
        start = rng.randint(0, n - GRID) if train else (n - GRID) // 2
        idx = list(range(start, start + GRID))
    else:  # short clip: pad by repeating the last frame
        idx = list(range(n)) + [n - 1] * (GRID - n)
    return idx[::STEP]


class Clips(Dataset):
    def __init__(self, rows, train, seed=0, blur="off"):
        self.rows, self.train, self.blur = rows, train, blur
        self.labels = [CLASSES.index(r["label"]) for r in rows]
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        frames = read_clip(self.rows[i]["local"])
        if not frames:
            frames = [np.zeros((224, 224, 3), np.uint8)]
        picked = [frames[j] for j in pick_window(len(frames), self.train, self.rng)]
        if self.blur == "team1":
            picked = [blur_crop_head(f) for f in picked]
        x = np.stack(picked)
        if self.train and self.rng.random() < 0.5:
            x = x[:, :, ::-1]  # horizontal flip (actions here are left/right symmetric)
        x = torch.from_numpy(np.ascontiguousarray(x)).float().div(255.0)
        x = (x - MEAN) / STD
        return x.permute(3, 0, 1, 2), self.labels[i]  # [C, T, H, W]


def class_weights(labels, k):
    counts = np.bincount(labels, minlength=k).astype(float)
    w = np.where(counts > 0, counts.sum() / (k * np.maximum(counts, 1)), 0.0)
    return torch.tensor(w, dtype=torch.float32)


# ---------------------------------------------------------------- model + metrics
def build_model(pretrained):
    from torchvision.models.video import MViT_V2_S_Weights, mvit_v2_s

    model = mvit_v2_s(weights=MViT_V2_S_Weights.KINETICS400_V1 if pretrained else None)
    last = model.head[-1]
    model.head[-1] = nn.Linear(last.in_features, len(CLASSES))
    return model


def macro_f1(y_true, y_pred):
    """Macro-F1 over the classes in y_true ∪ y_pred (as P1's metrics / scikit-learn)."""
    f1s = []
    for c in sorted(set(y_true) | set(y_pred)):
        tp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == c and p != c)
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return float(np.mean(f1s)) if f1s else 0.0


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs, labels = [], []
    for x, y in loader:
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
            logits = model(x.to(device, non_blocking=True))
        probs.append(torch.softmax(logits.float(), 1).cpu().numpy())
        labels.extend(y.tolist())
    return np.concatenate(probs), labels


# ---------------------------------------------------------------- test evaluation
def per_class(labels, preds):
    rows = {}
    for i, c in enumerate(CLASSES):
        tp = sum(1 for t, p in zip(labels, preds, strict=True) if t == i and p == i)
        npred = sum(1 for p in preds if p == i)
        n = sum(1 for t in labels if t == i)
        pr, rc = (tp / npred if npred else 0.0), (tp / n if n else 0.0)
        rows[c] = {
            "n": n,
            "precision": round(pr, 3),
            "recall": round(rc, 3),
            "f1": round(2 * pr * rc / (pr + rc), 3) if pr + rc else 0.0,
        }
    return rows


def top_confusions(labels, preds, k=6):
    pairs = {}
    for t, p in zip(labels, preds, strict=True):
        if t != p:
            pairs[(CLASSES[t], CLASSES[p])] = pairs.get((CLASSES[t], CLASSES[p]), 0) + 1
    return [
        {"true": a, "pred": b, "n": n}
        for (a, b), n in sorted(pairs.items(), key=lambda x: -x[1])[:k]
    ]


def eval_test(a, device):
    ckpt = torch.load(os.path.join(a.out, "best.pt"), map_location=device, weights_only=False)
    if list(ckpt["classes"]) != CLASSES:
        raise SystemExit("best.pt was trained with a different class list.")
    blur = ckpt["config"]["blur"]
    rows = cache_locally(read_index(a.clips, "test", a.cache))
    print(
        f"Test: {len(rows)} clips, blur={blur}, best epoch {ckpt['epoch']} "
        f"(val macro-F1 {ckpt['val_macro_f1']:.3f})"
    )
    ds = Clips(rows, False, blur=blur)
    dl = DataLoader(
        ds, a.batch_size, shuffle=False, num_workers=a.num_workers, pin_memory=device == "cuda"
    )
    model = build_model(False).to(device)
    model.load_state_dict(ckpt["model"])
    probs, labels = predict(model, dl, device)
    preds = probs.argmax(1).tolist()
    out = {
        "model": "mvit_v2_s",
        "blur": blur,
        "split": "test",
        "n": len(rows),
        "best_epoch": ckpt["epoch"],
        "val_macro_f1": round(ckpt["val_macro_f1"], 4),
        "test_macro_f1": round(macro_f1(labels, preds), 4),
        "test_acc": round(float(np.mean(np.array(preds) == np.array(labels))), 4),
        "per_class": per_class(labels, preds),
        "top_confusions": top_confusions(labels, preds),
    }
    with open(os.path.join(a.out, "test_metrics.json"), "w") as f:
        json.dump(out, f, indent=2)
    np.savez(
        os.path.join(a.out, "test_probs.npz"),
        sample_id=[r["sample_id"] for r in rows],
        label=np.array(labels),
        probs=probs,
        classes=np.array(CLASSES),
    )
    print(f"TEST macro-F1 {out['test_macro_f1']:.3f}  acc {out['test_acc']:.3f}")
    print(f"{'class':<9}{'n':>6}{'prec':>7}{'recall':>8}{'F1':>7}")
    for c, r in out["per_class"].items():
        print(f"{c:<9}{r['n']:>6}{r['precision']:>7.2f}{r['recall']:>8.2f}{r['f1']:>7.2f}")
    print(
        "Top confusions:",
        ", ".join(f"{x['true']}->{x['pred']} {x['n']}" for x in out["top_confusions"]),
    )


# ---------------------------------------------------------------- train
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clips", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--cache", default="/content/clips_cache")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--train-fraction", type=float, default=1.0)
    p.add_argument("--blur", default="off", choices=["off", "team1"])
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument(
        "--eval-test", action="store_true", help="score best.pt on the test split (once)"
    )
    a = p.parse_args()

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.eval_test:
        return eval_test(a, device)
    os.makedirs(a.out, exist_ok=True)

    print("Indexing and copying clips to the local disk ...")
    # The clip list is frozen at the first start (clips may still be extracting), so a restarted
    # run trains on exactly the same clips and can resume.
    ids_path = os.path.join(a.out, "clip_ids.json")
    frozen = json.load(open(ids_path)) if os.path.exists(ids_path) else None
    rows = {}
    for s in ("train", "val"):
        r = read_index(a.clips, s, a.cache)
        if frozen:
            keep = set(frozen[s])
            r = [x for x in r if x["sample_id"] in keep]
        rows[s] = cache_locally(r)
        if frozen and len(rows[s]) != len(frozen[s]):
            raise SystemExit(f"{len(frozen[s]) - len(rows[s])} {s} clips of this run are missing.")
    rows["train"].sort(key=lambda r: r["sample_id"])
    if a.train_fraction < 1.0 and not frozen:
        rng = random.Random(a.seed)
        rows["train"] = sorted(
            rng.sample(rows["train"], int(len(rows["train"]) * a.train_fraction)),
            key=lambda r: r["sample_id"],
        )
    for s in ("train", "val"):
        counts = np.bincount([CLASSES.index(r["label"]) for r in rows[s]], minlength=len(CLASSES))
        print(
            f"  {s}: {len(rows[s])} clips  "
            + " ".join(f"{c}={n}" for c, n in zip(CLASSES, counts, strict=True))
        )

    if not frozen:
        with open(ids_path, "w") as f:
            json.dump({s: [r["sample_id"] for r in rows[s]] for s in ("train", "val")}, f)
    cfg = {
        k: v
        for k, v in vars(a).items()
        if k not in ("clips", "out", "cache", "num_workers", "log_every")
    }
    train_ids = "".join(r["sample_id"] for r in rows["train"]).encode()
    fingerprint = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode() + train_ids).hexdigest()[
        :16
    ]

    ds_tr = Clips(rows["train"], True, a.seed, a.blur)
    ds_va = Clips(
        rows["val"], False, blur=a.blur
    )  # val is blurred the same way: matches deployment
    g = torch.Generator().manual_seed(a.seed)
    dl_tr = DataLoader(
        ds_tr,
        a.batch_size,
        shuffle=True,
        num_workers=a.num_workers,
        drop_last=True,
        generator=g,
        pin_memory=device == "cuda",
        persistent_workers=a.num_workers > 0,
    )
    dl_va = DataLoader(
        ds_va, a.batch_size, shuffle=False, num_workers=a.num_workers, pin_memory=device == "cuda"
    )

    model = build_model(not a.no_pretrained).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(ds_tr.labels, len(CLASSES)).to(device))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    start, best_f1, best_epoch = 0, -1.0, -1
    last_path = os.path.join(a.out, "last.pt")
    if os.path.exists(last_path):
        s = torch.load(last_path, map_location=device, weights_only=False)
        if s["fingerprint"] != fingerprint:
            raise SystemExit(
                f"{a.out} was trained with a different config/seed/training set. "
                "Use a new --out (or delete the folder to start over)."
            )
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        sched.load_state_dict(s["sched"])
        scaler.load_state_dict(s["scaler"])
        start, best_f1, best_epoch = s["epoch"] + 1, s["best_f1"], s["best_epoch"]
        print(
            f"Resuming after epoch {s['epoch']} "
            f"(best val macro-F1 {best_f1:.3f} at epoch {best_epoch})"
        )

    hist_path = os.path.join(a.out, "history.csv")
    if not os.path.exists(hist_path):
        with open(hist_path, "w", newline="") as f:
            csv.writer(f).writerow(
                ["epoch", "train_loss", "val_macro_f1", "val_acc", "lr", "minutes"]
            )

    for epoch in range(start, a.epochs):
        model.train()
        t0, total, n = time.time(), 0.0, 0
        for b, (x, y) in enumerate(dl_tr, 1):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total, n = total + loss.item() * len(y), n + len(y)
            if b == 1:
                lr_used = opt.param_groups[0]["lr"]
            if b % a.log_every == 0:
                print(
                    f"  epoch {epoch} batch {b}/{len(dl_tr)} loss {total / n:.3f} "
                    f"({(time.time() - t0) / 60:.1f} min)",
                    flush=True,
                )
        sched.step()

        probs, labels = predict(model, dl_va, device)
        preds = probs.argmax(1).tolist()
        f1 = macro_f1(labels, preds)
        acc = float(np.mean(np.array(preds) == np.array(labels)))
        mins = (time.time() - t0) / 60
        print(
            f"epoch {epoch}: train loss {total / max(n, 1):.3f}  val macro-F1 {f1:.3f}  "
            f"val acc {acc:.3f}  ({mins:.1f} min)",
            flush=True,
        )
        with open(hist_path, "a", newline="") as f:
            csv.writer(f).writerow(
                [
                    epoch,
                    round(total / max(n, 1), 4),
                    round(f1, 4),
                    round(acc, 4),
                    lr_used,
                    round(mins, 1),
                ]
            )

        if f1 > best_f1:
            best_f1, best_epoch = f1, epoch
            torch.save(
                {
                    "model": model.state_dict(),
                    "classes": CLASSES,
                    "config": cfg,
                    "epoch": epoch,
                    "val_macro_f1": f1,
                },
                os.path.join(a.out, "best.pt"),
            )
            np.savez(
                os.path.join(a.out, "val_probs.npz"),
                sample_id=[r["sample_id"] for r in rows["val"]],
                label=np.array(labels),
                probs=probs,
                classes=np.array(CLASSES),
            )
        torch.save(
            {
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch": epoch,
                "best_f1": best_f1,
                "best_epoch": best_epoch,
                "fingerprint": fingerprint,
            },
            last_path + ".tmp",
        )
        os.replace(last_path + ".tmp", last_path)

    metrics = {
        "model": "mvit_v2_s",
        "blur": a.blur,
        "best_epoch": best_epoch,
        "val_macro_f1": round(best_f1, 4),
        "n_train": len(rows["train"]),
        "n_val": len(rows["val"]),
        "config": cfg,
        "fingerprint": fingerprint,
        "classes": CLASSES,
    }
    with open(os.path.join(a.out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

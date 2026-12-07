"""Train and/or evaluate OSNet on MEVID (P3). All settings come from a YAML config + seed.

    python -m perception.reid.train_osnet --config configs/reid/osnet_mevid.yaml \
        --data-root /content/mevid --out-dir /content/drive/MyDrive/faceblind-va/runs/osnet-s0

`train.epochs: 0` evaluates the ImageNet-pretrained OSNet with no MEVID training (frozen baseline).
Writes to --out-dir: metrics.json (git commit, config, seed, dataset summary, scores per mode), and
model.pth after training. Experiment logging is a local JSON for now (W&B is blocked from Lebanon).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler

from evaluation.team1.reid_metrics import MODES, cosine_distmat, evaluate
from perception.privacy.head_blur import blur_crop_head
from perception.reid.embedder import OSNetEmbedder, to_tensor
from perception.reid.mevid import Tracklet, load_mevid, subsample_frames
from perception.reid.osnet import build_osnet, load_pretrained

REPO = Path(__file__).resolve().parents[2]
PRIVACY_CFG = REPO / "configs" / "perception.yaml"


def git_commit() -> str:
    out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    return out.stdout.strip() or "unknown"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class CropReader:
    """Reads a crop from disk and applies the head blur when the config asks for it."""

    def __init__(self, cfg: dict):
        self.blur = cfg["blur_heads"]["enabled"]
        self.top_fraction = cfg["blur_heads"]["top_fraction"]
        self.blur_cfg = yaml.safe_load(PRIVACY_CFG.read_text())["privacy"]["blur"]

    def __call__(self, path: Path) -> np.ndarray:
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(path)
        return blur_crop_head(img, self.top_fraction, self.blur_cfg) if self.blur else img


class TrainImages(Dataset):
    """Up to `frames_per_tracklet` evenly spaced frames from every training tracklet."""

    def __init__(self, tracklets: list[Tracklet], cfg: dict, reader: CropReader):
        pids = sorted({t.pid for t in tracklets})
        self.label_of = {p: i for i, p in enumerate(pids)}
        k = cfg["data"]["train_frames_per_tracklet"]
        self.items = [
            (t.img_paths[j], self.label_of[t.pid])
            for t in tracklets
            for j in subsample_frames(len(t.img_paths), k)
        ]
        self.h, self.w = cfg["data"]["image_size"]
        self.reader = reader

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        path, label = self.items[i]
        img = self.reader(path)
        if random.random() < 0.5:
            img = img[:, ::-1]
        return to_tensor([np.ascontiguousarray(img)], self.h, self.w)[0], label


class PKSampler(Sampler[int]):
    """Batches of P identities x K images each, which the triplet loss needs.

    One epoch uses every training image about once (torchreid's RandomIdentitySampler): each
    identity's images are shuffled and cut into chunks of K, then batches take one chunk from each
    of P identities that still have chunks left.
    """

    def __init__(self, labels: list[int], p: int, k: int):
        self.by_label = defaultdict(list)
        for i, lab in enumerate(labels):
            self.by_label[lab].append(i)
        self.p, self.k = p, k

    def __iter__(self):
        chunks = {}
        for lab, idx in self.by_label.items():
            idx = list(idx) if len(idx) >= self.k else random.choices(idx, k=self.k)
            random.shuffle(idx)
            chunks[lab] = [idx[i : i + self.k] for i in range(0, len(idx) - self.k + 1, self.k)]
        available = [lab for lab in chunks if chunks[lab]]
        while len(available) >= self.p:
            for lab in random.sample(available, self.p):
                yield from chunks[lab].pop()
                if not chunks[lab]:
                    available.remove(lab)

    def __len__(self) -> int:  # upper bound: the last few chunks are dropped when < P ids remain
        return sum(max(len(v), self.k) // self.k * self.k for v in self.by_label.values())


def batch_hard_triplet(feats: torch.Tensor, labels: torch.Tensor, margin: float) -> torch.Tensor:
    dist = torch.cdist(feats, feats)
    same = labels[:, None] == labels[None, :]
    hardest_pos = (dist * same).max(1).values
    hardest_neg = (dist + same * 1e6).min(1).values
    return torch.relu(hardest_pos - hardest_neg + margin).mean()


def lr_factor(epoch: int, warmup: int, total: int) -> float:
    """Linear warm-up over `warmup` epochs, then cosine decay to 0 at `total`."""
    if epoch < warmup:
        return (epoch + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (epoch - warmup) / max(total - warmup, 1)))


def train(
    model: nn.Module,
    split,
    cfg: dict,
    reader: CropReader,
    device: str,
    checkpoint: Path | None = None,
) -> list[dict]:
    """Train in place. With `checkpoint`, saves after every epoch and resumes from it if present."""
    t = cfg["train"]
    ds = TrainImages(split.train, cfg, reader)
    model.classifier = nn.Linear(model.feature_dim, len(ds.label_of))
    model.to(device)
    sampler = PKSampler([lab for _, lab in ds.items], t["ids_per_batch"], t["imgs_per_id"])
    loader = DataLoader(
        ds,
        batch_size=t["ids_per_batch"] * t["imgs_per_id"],
        sampler=sampler,
        num_workers=cfg["data"]["num_workers"],
        drop_last=True,
        pin_memory=device == "cuda",
    )
    # A model can ask for its own learning rates per part (DINOv2ReID: slower pretrained blocks,
    # faster new classifier); OSNet trains everything at `lr` as before.
    params = model.param_groups(t) if hasattr(model, "param_groups") else model.parameters()
    opt = torch.optim.Adam(params, lr=t["lr"], weight_decay=t["weight_decay"], amsgrad=True)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda e: lr_factor(e, t["warmup_epochs"], t["epochs"])
    )
    ce = nn.CrossEntropyLoss(label_smoothing=t["label_smoothing"])
    history, first, low = [], 0, 0
    if checkpoint is not None and checkpoint.exists():  # resume after a Colab disconnect
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        if state.get("config") == cfg:
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["opt"])
            sched.load_state_dict(state["sched"])
            history, first = state["history"], state["epoch"]
            print(f"resumed from {checkpoint} after epoch {first}", flush=True)
        else:  # a checkpoint from other settings must not be continued
            print(f"{checkpoint} was made with a different config: starting fresh", flush=True)

    for epoch in range(first, t["epochs"]):
        model.train()
        t0, total, n = time.perf_counter(), 0.0, 0
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits, feats = model(x)
            loss = ce(logits, y)
            if t["triplet_weight"] > 0:
                loss = loss + t["triplet_weight"] * batch_hard_triplet(
                    feats, y, t["triplet_margin"]
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total, n = total + loss.item(), n + 1
            if n % t["log_every"] == 0:  # progress inside the epoch, so a slow run is visible
                sec = time.perf_counter() - t0
                left = (len(loader) - n) * sec / n
                prog = {"epoch": epoch + 1, "batch": n, "of": len(loader), "loss": total / n}
                prog |= {
                    # spread of the features across the batch: near 0 = collapsed model
                    "feat_std": round(float(feats.detach().std(0).mean()), 4),
                    "lr": opt.param_groups[0]["lr"],
                    "img_per_s": round(n * x.shape[0] / sec),
                    "epoch_min_left": round(left / 60, 1),
                }
                print(json.dumps(prog), flush=True)
                low = low + 1 if prog["feat_std"] < t["collapse_feat_std"] else 0
                if low >= t["collapse_patience"]:  # stop early instead of wasting the GPU session
                    raise RuntimeError(
                        f"model collapsed: feat_std < {t['collapse_feat_std']} for {low} progress "
                        "lines in a row (every crop gets the same embedding). Stopping."
                    )
        sched.step()
        row = {"epoch": epoch + 1, "loss": total / max(n, 1), "sec": time.perf_counter() - t0}
        if t["eval_every"] and (epoch + 1) % t["eval_every"] == 0 and epoch + 1 < t["epochs"]:
            h, w = cfg["data"]["image_size"]
            s = score(
                OSNetEmbedder(model=model, image_size=(h, w), device=device), split, cfg, reader
            )
            row |= {
                "test_mAP": round(s["standard"]["mAP"], 4),
                "test_rank1": round(s["standard"]["rank1"], 4),
                "test_same_outfit_mAP": round(s["same_outfit"]["mAP"], 4),
            }
        history.append(row)
        print(json.dumps(row), flush=True)
        if checkpoint is not None:  # survive a Colab disconnect: keep everything needed to resume
            state = {"model": model.state_dict(), "opt": opt.state_dict(), "config": cfg}
            state |= {"sched": sched.state_dict(), "history": history, "epoch": epoch + 1}
            torch.save(state, checkpoint)
    return history


def tracklet_features(
    embedder: OSNetEmbedder, tracklets: list[Tracklet], k: int, reader: CropReader
) -> np.ndarray:
    """One feature per tracklet: mean of k evenly spaced frame embeddings, L2-normalised."""
    out = np.zeros((len(tracklets), embedder.dim), dtype=np.float32)
    for i, t in enumerate(tracklets):
        crops = [reader(t.img_paths[j]) for j in subsample_frames(len(t.img_paths), k)]
        f = embedder.embed(crops).mean(0)
        out[i] = f / max(np.linalg.norm(f), 1e-12)
    return out


def score(embedder: OSNetEmbedder, split, cfg: dict, reader: CropReader) -> dict:
    k = cfg["data"]["eval_frames_per_tracklet"]
    qf = tracklet_features(embedder, split.query, k, reader)
    gf = tracklet_features(embedder, split.gallery, k, reader)
    dist = cosine_distmat(qf, gf)

    def arr(ts, attr):
        return np.array([getattr(t, attr) for t in ts])

    q = {a: arr(split.query, a) for a in ("pid", "camid", "outfit")}
    g = {a: arr(split.gallery, a) for a in ("pid", "camid", "outfit")}
    return {
        mode: evaluate(
            dist, q["pid"], g["pid"], q["camid"], g["camid"], q["outfit"], g["outfit"], mode
        )
        for mode in MODES
    }


def limit_ids(split, n: int | None, seed: int):
    """Keep only n training identities (quick debug runs). Test split is never touched."""
    if not n:
        return split
    pids = sorted({t.pid for t in split.train})
    keep = set(random.Random(seed).sample(pids, min(n, len(pids))))
    return type(split)([t for t in split.train if t.pid in keep], split.query, split.gallery)


def run(
    config: Path, data_root: Path, out_dir: Path, seed: int, limit_train_ids: int | None = None
):
    cfg = yaml.safe_load(config.read_text())
    seed_everything(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir.mkdir(parents=True, exist_ok=True)

    split = limit_ids(load_mevid(data_root), limit_train_ids, seed)
    reader = CropReader(cfg)
    model = build_osnet(cfg["model"]["name"])
    weights = cfg["model"].get("imagenet_weights")
    if weights:
        loaded, _ = load_pretrained(model, Path(weights).expanduser())
        print(f"loaded {len(loaded)} ImageNet tensors from {weights}")

    history = []
    if cfg["train"]["epochs"] > 0:
        history = train(model, split, cfg, reader, device, out_dir / "checkpoint.pth")
        torch.save(model.state_dict(), out_dir / "model.pth")

    h, w = cfg["data"]["image_size"]
    embedder = OSNetEmbedder(model=model, image_size=(h, w), device=device)
    t0 = time.perf_counter()
    scores = score(embedder, split, cfg, reader)
    result = {
        "run_name": out_dir.name,
        "git_commit": git_commit(),
        "config_path": str(config),
        "config": cfg,
        "seed": seed,
        "dataset": {"name": "MEVID v1", "summary": split.summary()},
        "device": device,
        "train_history": history,
        "eval_sec": round(time.perf_counter() - t0, 1),
        "scores": scores,
    }
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(scores, indent=2))
    return result


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True, help="folder with MEVID files")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit-train-ids", type=int, help="debug: train on this many identities only")
    a = p.parse_args(argv)
    run(a.config, a.data_root, a.out_dir, a.seed, a.limit_train_ids)


if __name__ == "__main__":
    main()

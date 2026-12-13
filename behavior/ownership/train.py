"""Train a learned ownership model: MLP, GRU or LSTM per pair, or the pair transformer.

    python -m behavior.ownership.train --kind gru \\
        --meva-train outputs/meva_pairs/train --meva-val outputs/meva_pairs/val [--wandb]

Training data: synthetic scenes (seed `data.synthetic_train_seed`, generator settings
`data.synthetic_config`) with exact owners on every frame, plus MEVA train pairs (who interacted
with the object; labeled frames per `data.meva_label`). With `train.meva_share`, MEVA episodes are
weighted so that MEVA carries that share of the total loss (otherwise each weighs
`train.meva_weight`). Validation: synthetic scenes of configs/ownership/eval.yaml's val seed and
MEVA val pairs. The epoch with the lowest mean validation loss is kept (`train.select: loss`;
accuracy at one threshold moves in steps and is noisier). Never test or golden data.

Writes <out_dir>/<name>/model.pt and run.json (git commit, config, data, seed, metrics per epoch).
Episodes are cached in `data.cache_dir` and rebuilt when their settings change.
Settings: configs/ownership/learned.yaml (features: configs/ownership/rules.yaml).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml

from behavior.ownership import episodes as ep
from behavior.ownership.learned import KINDS, OwnershipNet, save_checkpoint
from behavior.ownership.pair_inputs import feature_names, n_features
from contracts.schemas import TracksFrame

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"


def load_configs() -> tuple[dict, dict, dict]:
    """(learned.yaml, rules.yaml, eval.yaml)."""
    own = CONFIGS / "ownership"
    return tuple(yaml.safe_load((own / f).read_text())
                 for f in ("learned.yaml", "rules.yaml", "eval.yaml"))  # fmt: skip


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _cached(path: Path, meta: dict, build) -> list[ep.Episode]:
    """Episodes from the cache file for these settings (the name carries a hash of them)."""
    meta = json.loads(json.dumps(meta))  # as it comes back from the file (tuples -> lists)
    key = hashlib.sha1(json.dumps(meta, sort_keys=True).encode()).hexdigest()[:8]
    path = path.with_name(f"{path.stem}-{key}{path.suffix}")
    if path.exists():
        episodes, old = ep.load(path)
        if old == meta:
            return episodes
    t0 = time.time()
    episodes = build()
    ep.save(episodes, path, meta)
    print(f"built {path.name}: {len(episodes)} episodes in {time.time() - t0:.0f} s")
    return episodes


def _inputs_meta(cfg: dict, rules_cfg: dict) -> dict:
    return {"features": rules_cfg["features"], "person_height_m": rules_cfg["person_height_m"],
            "clip": cfg["features_clip"], "inputs": feature_names(cfg),
            "extra_features": cfg.get("extra_features")}  # fmt: skip


def synthetic_data(
    seed: int, n: int, cfg: dict, rules_cfg: dict, syn_config: str | None = None
) -> list[ep.Episode]:
    """Episodes of synthetic scenes (seed, n), generator settings `syn_config` (default:
    data.synthetic_config)."""
    from behavior.ownership.synthetic import generate_scene
    from behavior.ownership.synthetic import load_config as load_synthetic

    syn_cfg, indicators = load_synthetic(syn_config or cfg["data"]["synthetic_config"])
    meta = {"source": "synthetic", "seed": seed, "n": n, "synthetic": syn_cfg,
            **_inputs_meta(cfg, rules_cfg)}  # fmt: skip

    def build():
        out = []
        for i in range(n):
            s = generate_scene(seed, i, syn_cfg, indicators)
            out += ep.synthetic_episodes(s.tracks, s.ownership, rules_cfg, cfg)
        return out

    path = ROOT / cfg["data"]["cache_dir"] / f"synthetic-s{seed}-n{n}.npz"
    return _cached(path, meta, build)


def meva_data(meva_dir: Path, cfg: dict, rules_cfg: dict) -> list[ep.Episode]:
    summary = json.loads((meva_dir / "summary.json").read_text())
    if summary["split"] == "test":
        raise SystemExit("MEVA test pairs are for the final score only, never for training.")
    meta = {"source": "meva", "split": summary["split"], "pairs": summary["counts"],
            "context_s": cfg["data"]["meva_context_s"], "label": cfg["data"]["meva_label"],
            **_inputs_meta(cfg, rules_cfg)}  # fmt: skip

    def build():
        by_video = defaultdict(list)
        for line in (meva_dir / "pairs.jsonl").open():
            p = json.loads(line)
            by_video[p["video_id"]].append(p)
        out = []
        for video, pairs in sorted(by_video.items()):
            frames = [TracksFrame.model_validate_json(x)
                      for x in (meva_dir / video / "tracks.jsonl").open() if x.strip()]  # fmt: skip
            out += ep.meva_episodes(frames, pairs, rules_cfg, cfg)
        return out

    path = ROOT / cfg["data"]["cache_dir"] / f"meva-{summary['split']}.npz"
    return _cached(path, meta, build)


def collate(batch: list[ep.Episode], weights: list[float]) -> dict[str, torch.Tensor]:
    """Pad episodes to [B, T, P, ...]. Padding is never visible, seen or labeled."""
    n_t = max(len(e.t) for e in batch)
    n_p = max(max(len(e.person_ids) for e in batch), 1)
    b = len(batch)
    out = {
        "x": torch.zeros(b, n_t, n_p, batch[0].x.shape[-1]),
        "vis": torch.zeros(b, n_t, n_p, dtype=torch.bool),
        "gap": torch.zeros(b, n_t, n_p),
        "seen": torch.zeros(b, n_t, n_p, dtype=torch.bool),
        "y": torch.zeros(b, n_t, n_p),
        "labeled": torch.zeros(b, n_t, dtype=torch.bool),
        "w": torch.tensor(weights, dtype=torch.float32),
    }
    for i, e in enumerate(batch):
        t, p = e.x.shape[:2]
        if p == 0:
            continue
        for k in ("x", "vis", "gap", "seen", "y"):
            out[k][i, :t, :p] = torch.from_numpy(getattr(e, k))
        out["labeled"][i, :t] = torch.from_numpy(e.labeled)
    return out


def forward(
    model: OwnershipNet, d: dict, max_attn: int | None = None
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Logits at the labeled frames: (logits [N, P(+1)], seen [N, P], index of each frame's
    episode [N]). With `max_attn`, the scores are computed for at most max_attn / (P + 1)^2
    labeled frames at a time, recomputed in the backward pass instead of kept (the same numbers,
    bounded memory: one crowded MEVA episode can have ~1000 labeled frames x 200 people)."""
    b, n_t, n_p, f = d["x"].shape
    h = torch.zeros(b * n_p, model.state_size)
    hs = []
    for t in range(n_t):
        h = model.step(d["x"][:, t].reshape(-1, f), d["vis"][:, t].reshape(-1), h)
        hs.append(h.view(b, n_p, -1))
    hs = torch.stack(hs, 1)  # [B, T, P, H]
    lab = d["labeled"]
    sel = {k: d[k][lab] for k in ("vis", "gap", "seen", "y")}
    if not lab.any():  # nothing to score (the transformer's attention can't take 0 rows)
        return torch.zeros(0, n_p + (model.kind == "transformer")), lab.nonzero()[:, 0], sel
    args = (hs[lab], sel["vis"], sel["gap"], sel["seen"])
    rows = len(args[0]) if max_attn is None else max(1, max_attn // (n_p + 1) ** 2)
    if rows >= len(args[0]):
        logits = model.scores(*args)
    else:
        from torch.utils.checkpoint import checkpoint

        parts = []
        for i in range(0, len(args[0]), rows):
            chunk = [a[i : i + rows] for a in args]
            if torch.is_grad_enabled():
                parts.append(checkpoint(model.scores, *chunk, use_reentrant=False))
            else:
                parts.append(model.scores(*chunk))
        logits = torch.cat(parts)
    return logits, lab.nonzero()[:, 0], sel


def loss_fn(model, logits, episode, sel, w, norm: float | None = None) -> torch.Tensor:
    """Mean loss per episode (so a long synthetic episode and a one-frame MEVA episode count the
    same), weighted by w: sum(w * loss) / norm (default: / sum(w), a weighted mean). Training
    divides by the batch size instead, so that weights count across batches (a batch holds one
    source, where a weighted mean would cancel them). Per-pair models (mlp, gru, lstm): BCE per
    seen pair. Transformer: -log P(one of the right answers)."""
    seen, y = sel["seen"], sel["y"]
    if model.kind != "transformer":
        per = torch.nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none")
        per = (per * seen).sum(1) / seen.sum(1).clamp(min=1)
    else:
        cand = torch.cat([seen, torch.ones_like(seen[:, :1])], 1)
        target = torch.cat([y > 0, (y.sum(1) == 0)[:, None]], 1) & cand
        neg = float("-inf")
        per = torch.logsumexp(logits.masked_fill(~cand, neg), 1) - torch.logsumexp(
            logits.masked_fill(~target, neg), 1
        )
    n = torch.zeros(len(w)).index_add_(0, episode, torch.ones_like(per))
    s = torch.zeros(len(w)).index_add_(0, episode, per)
    has = n > 0
    total = (w[has] * s[has] / n[has]).sum()
    return total / (w[has].sum().clamp(min=1e-9) if norm is None else norm)


def source_weights(n_syn: int, n_meva: int, tc: dict) -> float:
    """Weight of one MEVA episode (a synthetic one weighs 1): MEVA gets `meva_share` of the total
    weight, or each episode weighs `meva_weight` when meva_share is null."""
    share = tc.get("meva_share")
    if share is None or n_meva == 0:
        return tc["meva_weight"]
    if not 0 <= share < 1:
        raise SystemExit(f"train.meva_share must be in [0, 1), not {share}")
    return share / (1 - share) * n_syn / n_meva


def accuracy(model, logits, sel, min_prob: float) -> tuple[int, int]:
    """Labeled frames where the picked owner (or "no owner") is a right answer."""
    p = model.probs(logits, sel["seen"])
    best = p.argmax(1)
    pick = torch.where(p.max(1).values >= min_prob, best, -1)
    y = sel["y"] > 0
    right = torch.where(pick >= 0, y.gather(1, pick.clamp(min=0)[:, None])[:, 0], ~y.any(1))
    return int(right.sum()), len(right)


def batches(
    data: list[tuple[ep.Episode, float]], size: int, max_cells: int, rng: random.Random | None,
    max_attn: int | None = None,
):  # fmt: skip
    """Batches of at most `size` episodes of one source (synthetic or MEVA) and similar length, and
    at most `max_cells` padded frames x people (bounds memory: crowded MEVA episodes have up to
    ~200 people). With `max_attn` (the transformer), also at most that many labeled frames x
    (people + 1)^2: its attention runs at every labeled frame. A bigger episode gets a batch of its
    own. Shuffled when rng is given."""

    def key(i):
        e = data[i][0]
        return (e.video_id.startswith("syn-"), len(e.t), len(e.person_ids))

    chunks, cur, cur_t, cur_p, cur_lab, cur_src = [], [], 0, 0, 0, None
    for i in sorted(range(len(data)), key=key):
        e = data[i][0]
        src, n_t, n_p = key(i)[0], max(cur_t, len(e.t)), max(cur_p, len(e.person_ids), 1)
        n_lab = cur_lab + int(e.labeled.sum())
        too_big = (len(cur) + 1) * n_t * n_p > max_cells or (
            max_attn is not None and n_lab * (n_p + 1) ** 2 > max_attn
        )
        if cur and (src != cur_src or len(cur) == size or too_big):
            chunks.append(cur)
            cur, n_t, n_p = [], len(e.t), max(len(e.person_ids), 1)
            n_lab = int(e.labeled.sum())
        cur, cur_t, cur_p, cur_lab, cur_src = cur + [i], n_t, n_p, n_lab, src
    if cur:
        chunks.append(cur)
    if rng is not None:
        rng.shuffle(chunks)
    for c in chunks:
        yield collate([data[i][0] for i in c], [data[i][1] for i in c])


@torch.no_grad()
def evaluate(
    model, data, size: int, max_cells: int, min_prob: float, max_attn: int | None = None
) -> dict:
    model.eval()
    right = n = 0
    loss_sum = loss_n = 0.0
    for d in batches([(e, 1.0) for e in data], size, max_cells, None, max_attn):
        logits, episode, sel = forward(model, d, max_attn)
        if len(episode) == 0:
            continue
        loss_sum += loss_fn(model, logits, episode, sel, d["w"]).item() * len(d["w"])
        loss_n += len(d["w"])
        r, k = accuracy(model, logits, sel, min_prob)
        right, n = right + r, n + k
    return {"loss": round(loss_sum / max(loss_n, 1), 4), "accuracy": round(right / max(n, 1), 4),
            "n_frames": n}  # fmt: skip


def epoch_score(res: dict, select: str) -> float:
    """Lower is better: the mean validation loss (select "loss") or 1 - mean accuracy."""
    if select == "loss":
        return res["val_loss"]
    if select == "accuracy":
        return 1 - res["val_accuracy"]
    raise SystemExit(f"train.select must be loss or accuracy, not {select!r}")


def apply_override(cfg: dict, item: str) -> None:
    """ "section.key=value" (nested keys with more dots) -> cfg, value parsed as YAML. Only
    existing keys, so a typo fails instead of being silently ignored."""
    path, sep, raw = item.partition("=")
    if not sep:
        raise SystemExit(f"--set needs SECTION.KEY=VALUE, got {item!r}")
    *parents, key = path.split(".")
    sec = cfg
    for p in parents:
        if not isinstance(sec.get(p), dict):
            raise SystemExit(f"--set: no section {p!r} in learned.yaml ({item!r})")
        sec = sec[p]
    if key not in sec:
        raise SystemExit(f"--set: no setting {path!r} in learned.yaml")
    sec[key] = yaml.safe_load(raw)


def training_data(a, cfg: dict, rules_cfg: dict, eval_cfg: dict):
    """(train [(episode, weight)], val {"synthetic": ..., "meva": ...}). `a`: parsed arguments with
    meva_train / meva_val."""
    tc, dc, syn = cfg["train"], cfg["data"], eval_cfg["synthetic"]
    if syn["val_seed"] == dc["synthetic_train_seed"]:
        raise SystemExit("synthetic train and val scenes use the same seed")
    if syn["config"] != dc["synthetic_config"]:
        raise SystemExit("train and validate on the same synthetic settings: "
                         f"{dc['synthetic_config']} vs eval.yaml {syn['config']}")  # fmt: skip
    syn_train = synthetic_data(dc["synthetic_train_seed"], dc["synthetic_train_n"], cfg, rules_cfg)
    train = [(e, 1.0) for e in syn_train]
    if a.meva_train and (tc.get("meva_share") or tc["meva_weight"] > 0):
        meva = meva_data(a.meva_train, cfg, rules_cfg)
        w = source_weights(len(syn_train), len(meva), tc)
        train += [(e, w) for e in meva]
    val = {"synthetic": synthetic_data(syn["val_seed"], syn["val_n"], cfg, rules_cfg)}
    if a.meva_val:
        val["meva"] = meva_data(a.meva_val, cfg, rules_cfg)
    return train, val


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--kind", choices=KINDS, required=True)
    ap.add_argument("--meva-train", type=Path, help="meva_pairs output of the train split")
    ap.add_argument("--meva-val", type=Path, help="meva_pairs output of the val split")
    ap.add_argument("--name", help="run folder name (default: <kind>-s<seed>)")
    ap.add_argument("--epochs", type=int, help="override train.epochs")
    ap.add_argument("--synthetic-n", type=int, help="override data.synthetic_train_n")
    ap.add_argument("--meva-weight", type=float, help="override train.meva_weight")
    ap.add_argument("--seed", type=int, help="override train.seed")
    ap.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE",
                    help="override any learned.yaml setting, e.g. --set train.meva_share=0.3 "
                    "(repeatable; recorded in run.json)")  # fmt: skip
    ap.add_argument("--wandb", action="store_true", help="log to W&B project faceblind-va")
    a = ap.parse_args(argv)
    cfg, rules_cfg, eval_cfg = load_configs()
    for item in a.set:
        apply_override(cfg, item)
    tc, dc = cfg["train"], cfg["data"]
    for key, sec, val in (("epochs", tc, a.epochs), ("synthetic_train_n", dc, a.synthetic_n),
                          ("meva_weight", tc, a.meva_weight), ("seed", tc, a.seed)):  # fmt: skip
        if val is not None:
            sec[key] = val
    random.seed(tc["seed"])
    np.random.seed(tc["seed"])
    torch.manual_seed(tc["seed"])

    train, val = training_data(a, cfg, rules_cfg, eval_cfg)

    model = OwnershipNet(a.kind, cfg["model"], n_features(cfg))
    max_attn = tc["max_attn_cells"] if a.kind == "transformer" else None
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, tc["epochs"])
    name = a.name or f"{a.kind}-s{tc['seed']}"
    out_dir = ROOT / tc["out_dir"] / name
    meva_w = next((w for e, w in train if not e.video_id.startswith("syn-")), None)
    run = {"kind": a.kind, "git_commit": git_commit(), "config": cfg,
           "data": {"train_episodes": len(train), "meva_train": str(a.meva_train),
                    "meva_episode_weight": meva_w,
                    "meva_val": str(a.meva_val),
                    "val_episodes": {k: len(v) for k, v in val.items()}},
           "n_params": sum(p.numel() for p in model.parameters()), "epochs": []}  # fmt: skip
    wb = None
    if a.wandb:
        import wandb

        wb = wandb.init(project="faceblind-va", job_type="ownership-train", name=name, config=run)
    print(f"{a.kind}: {run['n_params']} parameters, {len(train)} training episodes")
    select = tc["select"]
    rng, best = random.Random(tc["seed"]), float("inf")
    for epoch in range(1, tc["epochs"] + 1):
        model.train()
        t0, loss_sum, steps = time.time(), 0.0, 0
        for d in batches(train, tc["batch_size"], tc["max_cells"], rng, max_attn):
            logits, episode, sel = forward(model, d, max_attn)
            if len(episode) == 0:
                continue
            loss = loss_fn(model, logits, episode, sel, d["w"], norm=tc["batch_size"])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
            opt.step()
            loss_sum, steps = loss_sum + loss.item(), steps + 1
        sched.step()
        res = {"epoch": epoch, "train_loss": round(loss_sum / max(steps, 1), 4),
               "seconds": round(time.time() - t0, 1)}  # fmt: skip
        for k, v in val.items():
            res[k] = evaluate(model, v, tc["batch_size"], tc["max_cells"],
                              cfg["inference"]["min_prob"], max_attn)  # fmt: skip
        res["val_loss"] = round(float(np.mean([res[k]["loss"] for k in val])), 4)
        res["val_accuracy"] = round(float(np.mean([res[k]["accuracy"] for k in val])), 4)
        score = epoch_score(res, select)
        run["epochs"].append(res)
        print(json.dumps(res))
        if wb:
            per_set = {f"{k}/{m}": res[k][m] for k in val for m in ("loss", "accuracy")}
            wb.log({"train_loss": res["train_loss"], "val_loss": res["val_loss"],
                    "val_accuracy": res["val_accuracy"], **per_set})  # fmt: skip
        if score < best:
            best, run["best_epoch"], run["selected_by"] = score, epoch, select
            save_checkpoint(out_dir / "model.pt", model, cfg, {"epoch": epoch, "name": name})
        (out_dir / "run.json").parent.mkdir(parents=True, exist_ok=True)
        (out_dir / "run.json").write_text(json.dumps(run, indent=2))
    b = run["epochs"][run["best_epoch"] - 1]
    print(
        f"best epoch {run['best_epoch']} by val {select} (loss {b['val_loss']:.4f}, "
        f"accuracy {b['val_accuracy']:.4f}) -> {out_dir / 'model.pt'}"
    )
    if wb:
        wb.summary.update(
            {
                "best_epoch": run["best_epoch"],
                "best_val_loss": b["val_loss"],
                "best_val_accuracy": b["val_accuracy"],
            }
        )
        wb.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

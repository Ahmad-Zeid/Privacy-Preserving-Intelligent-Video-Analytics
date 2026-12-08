"""Learned ownership models: a GRU per (person, object) pair, and a pair transformer on top of it.

Both read the pair features of behavior/ownership/features.py (the rules baseline uses the same).
- **GRU per pair** ("gru"): one GRU cell runs over each pair's frames. It updates only while the
  person is in the frame with the object and is frozen while they are away (as the rules' evidence
  is), so an owner who leaves keeps the bag. Each pair gets its own owner probability (sigmoid);
  the object's owner is the most probable person if that reaches `inference.min_prob`.
- **Pair transformer** ("transformer"): the same pair GRU, then at every frame a transformer over
  all the people seen with the object (token = GRU state, in view or not, seconds since last seen)
  plus a "no owner" token. A softmax over the tokens picks the owner, so people compete for the
  object instead of being scored alone.

The state (carried / attended / unattended / abandoned) is computed from the chosen owner exactly
as in the rules baseline (behavior/ownership/rules.py), so models differ only in who they pick.
Settings in configs/ownership/learned.yaml.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from behavior.ownership.episodes import clip_features
from behavior.ownership.features import PairFeatureExtractor
from behavior.ownership.rules import _Object, _state
from contracts.schemas import ObjectOwnership, OwnershipFrame, TracksFrame

N_FEATURES = 7
KINDS = ("gru", "transformer")


class OwnershipNet(nn.Module):
    def __init__(self, kind: str, mcfg: dict, n_features: int = N_FEATURES):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"unknown model kind {kind!r}")
        self.kind, self.hidden = kind, mcfg["hidden"]
        self.cell = nn.GRUCell(n_features, self.hidden)
        if kind == "gru":
            self.head = nn.Linear(self.hidden, 1)
        else:
            d = mcfg["d_model"]
            self.token = nn.Linear(self.hidden + 2, d)
            self.none = nn.Parameter(torch.zeros(1, 1, d))
            layer = nn.TransformerEncoderLayer(d, mcfg["heads"], 2 * d, mcfg["dropout"],
                                               batch_first=True)  # fmt: skip
            self.encoder = nn.TransformerEncoder(layer, mcfg["layers"], enable_nested_tensor=False)
            self.head = nn.Linear(d, 1)

    def step(self, x: torch.Tensor, vis: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """One frame. x [N, F], vis [N] bool, h [N, H] -> new h (unchanged where not visible)."""
        return torch.where(vis[:, None], self.cell(x, h), h)

    def scores(self, h, vis, gap, seen) -> torch.Tensor:
        """h [N, P, H], vis/gap/seen [N, P] -> logits [N, P] ("gru") or [N, P + 1] with the
        "no owner" option last ("transformer"). Columns not `seen` are not candidates."""
        if self.kind == "gru":
            return self.head(h).squeeze(-1)
        tok = self.token(torch.cat([h, vis[..., None].float(), torch.log1p(gap)[..., None]], -1))
        tok = torch.cat([tok, self.none.expand(len(tok), 1, -1)], 1)
        pad = torch.cat([~seen, torch.zeros_like(seen[:, :1])], 1)
        return self.head(self.encoder(tok, src_key_padding_mask=pad)).squeeze(-1)

    def probs(self, logits: torch.Tensor, seen: torch.Tensor) -> torch.Tensor:
        """Owner probability per column [N, P] (not-seen columns get 0)."""
        if self.kind == "gru":
            p = torch.sigmoid(logits)
        else:
            m = torch.cat([seen, torch.ones_like(seen[:, :1])], 1)
            p = torch.softmax(logits.masked_fill(~m, float("-inf")), -1)[:, :-1]
        return p * seen


def save_checkpoint(path: Path, model: OwnershipNet, cfg: dict, info: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"kind": model.kind, "state_dict": model.state_dict(), "config": cfg,
                "info": info}, path)  # fmt: skip


def load_checkpoint(path: Path) -> tuple[OwnershipNet, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = OwnershipNet(ck["kind"], ck["config"]["model"])
    model.load_state_dict(ck["state_dict"])
    return model.eval(), ck["config"]


class _Pairs:
    """Per object: GRU state, last time and box of every person seen with it."""

    def __init__(self, hidden: int):
        self.hidden = hidden
        self.ids: list[int] = []
        self.h = torch.zeros(0, hidden)
        self.last_t: list[float] = []
        self.last_box: list[tuple] = []

    def col(self, pid: int) -> int:
        if pid not in self.ids:
            self.ids.append(pid)
            self.h = torch.cat([self.h, torch.zeros(1, self.hidden)])
            self.last_t.append(0.0)
            self.last_box.append(None)
        return self.ids.index(pid)


@torch.no_grad()
def compute_ownership(
    frames: list[TracksFrame],
    model: OwnershipNet,
    cfg: dict[str, Any],
    rules_cfg: dict[str, Any],
    indicators: dict[str, Any],
) -> list[OwnershipFrame]:
    """One OwnershipFrame per tracks frame of one video, frame by frame (online).
    `cfg` = learned.yaml, `rules_cfg` = rules.yaml (features, state settings),
    `indicators` = the `indicators` section of configs/indicators.yaml."""
    r, h_m = rules_cfg["rules"], rules_cfg["person_height_m"]
    near_m = indicators["unattended_object"]["owner_distance_m"]
    far_m = indicators["abandoned_object"]["owner_distance_m"]
    min_s = indicators["abandoned_object"]["min_duration_s"]
    clip, min_prob = cfg["features_clip"], cfg["inference"]["min_prob"]
    extract = PairFeatureExtractor(rules_cfg)
    pairs: dict[int, _Pairs] = {}
    objs: dict[int, _Object] = {}
    out = []
    for fr in frames:
        persons, objects, feats = extract(fr)
        records = []
        for oid, obj in objects.items():
            pp = pairs.setdefault(oid, _Pairs(model.hidden))
            st = objs.setdefault(oid, _Object())
            cols = [pp.col(pid) for pid in persons]
            if cols:
                x = torch.tensor([clip_features(feats[(oid, pid)].vector(), clip)
                                  for pid in persons])  # fmt: skip
                pp.h[cols] = model.step(x, torch.ones(len(cols), dtype=torch.bool), pp.h[cols])
                for c, pid in zip(cols, persons, strict=True):
                    pp.last_t[c], pp.last_box[c] = fr.t, persons[pid].bbox
            owner, prob = None, 0.0
            if pp.ids:
                vis = torch.zeros(1, len(pp.ids), dtype=torch.bool)
                vis[0, cols] = True
                gap = torch.tensor([[fr.t - lt for lt in pp.last_t]])
                seen = torch.ones_like(vis)
                p = model.probs(model.scores(pp.h[None], vis, gap, seen), seen)[0]
                best = int(p.argmax())
                if float(p[best]) >= min_prob:
                    owner, prob = pp.ids[best], float(p[best])
            if owner is None:
                st.owner = None
                records.append(ObjectOwnership(object_track_id=oid, owner_track_id=None,
                                               owner_score=0.0, state="unknown"))  # fmt: skip
                continue
            c = pp.ids.index(owner)
            if owner != st.owner:
                st.owner, st.away_since, st.state = owner, None, "unknown"
            st.owner_box, st.owner_last_t = pp.last_box[c], pp.last_t[c]
            if owner in persons or fr.t - st.owner_last_t > r["owner_grace_s"]:
                st.state = _state(
                    st, obj.bbox, feats.get((oid, owner)), fr.t, r, h_m, near_m, far_m, min_s
                )
            records.append(ObjectOwnership(object_track_id=oid, owner_track_id=owner,
                                           owner_score=round(min(max(prob, 0.0), 1.0), 3),
                                           state=st.state))  # fmt: skip
        out.append(OwnershipFrame(video_id=fr.video_id, t=fr.t, objects=records))
    return out

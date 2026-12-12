"""Learned ownership models over (person, object) pairs: MLP, GRU, LSTM and pair transformer.

All read the pair features of behavior/ownership/features.py (the rules baseline uses the same).
Every pair has a state that updates only while the person is in the frame with the object and is
frozen while they are away (as the rules' evidence is), so an owner who leaves keeps the bag.
- **MLP per frame** ("mlp"): the state is an MLP encoding of the pair's latest frame only: no
  memory of anything earlier. The "does memory matter?" ablation.
- **GRU per pair** ("gru") / **LSTM per pair** ("lstm"): a GRU or LSTM cell runs over each pair's
  frames. The recurrent models.
  mlp, gru, lstm score each pair alone (sigmoid, binary cross-entropy); the object's owner is the
  most probable person if that reaches `inference.min_prob`.
- **Pair transformer** ("transformer"): the pair GRU, then at every frame a transformer over all
  the people seen with the object (token = GRU state, in view or not, seconds since last seen) plus
  a "no owner" token. A softmax over the tokens picks the owner, so people compete for the object.

The state (carried / attended / unattended / abandoned) is computed from the chosen owner exactly
as in the rules baseline (behavior/ownership/rules.py), so models differ only in who they pick.
`compute_ownership` also runs the classic baselines (behavior/ownership/classic.py), which plug in
through the same scorer interface. Settings in configs/ownership/learned.yaml.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from behavior.ownership.pair_inputs import PairInputs, n_features
from behavior.ownership.rules import _Object, _state
from contracts.schemas import ObjectOwnership, OwnershipFrame, TracksFrame

N_FEATURES = 7  # without extra_features (pair_inputs.n_features gives a config's count)
KINDS = ("mlp", "gru", "lstm", "transformer")


class OwnershipNet(nn.Module):
    def __init__(self, kind: str, mcfg: dict, n_features: int = N_FEATURES):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"unknown model kind {kind!r}")
        self.kind, self.hidden = kind, mcfg["hidden"]
        self.state_size = 2 * self.hidden if kind == "lstm" else self.hidden  # LSTM: [h, c]
        if kind == "mlp":
            self.enc = nn.Sequential(
                nn.Linear(n_features, self.hidden), nn.ReLU(),
                nn.Linear(self.hidden, self.hidden), nn.ReLU(),
            )  # fmt: skip
        elif kind == "lstm":
            self.cell = nn.LSTMCell(n_features, self.hidden)
        else:
            self.cell = nn.GRUCell(n_features, self.hidden)
        if kind != "transformer":
            self.head = nn.Linear(self.hidden, 1)
        else:
            d = mcfg["d_model"]
            self.token = nn.Linear(self.hidden + 2, d)
            self.none = nn.Parameter(torch.zeros(1, 1, d))
            layer = nn.TransformerEncoderLayer(d, mcfg["heads"], 2 * d, mcfg["dropout"],
                                               batch_first=True)  # fmt: skip
            self.encoder = nn.TransformerEncoder(layer, mcfg["layers"], enable_nested_tensor=False)
            self.head = nn.Linear(d, 1)

    def step(self, x: torch.Tensor, vis: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        """One frame. x [N, F], vis [N] bool, s [N, state_size] -> new state (unchanged where not
        visible)."""
        if self.kind == "mlp":
            new = self.enc(x)
        elif self.kind == "lstm":
            h, c = self.cell(x, (s[:, : self.hidden], s[:, self.hidden :]))
            new = torch.cat([h, c], 1)
        else:
            new = self.cell(x, s)
        return torch.where(vis[:, None], new, s)

    def scores(self, s, vis, gap, seen) -> torch.Tensor:
        """s [N, P, state_size], vis/gap/seen [N, P] -> logits [N, P] (per-pair models) or
        [N, P + 1] with the "no owner" option last ("transformer"). Columns not `seen` are not
        candidates."""
        h = s[..., : self.hidden]
        if self.kind != "transformer":
            return self.head(h).squeeze(-1)
        tok = self.token(torch.cat([h, vis[..., None].float(), torch.log1p(gap)[..., None]], -1))
        tok = torch.cat([tok, self.none.expand(len(tok), 1, -1)], 1)
        pad = torch.cat([~seen, torch.zeros_like(seen[:, :1])], 1)
        return self.head(self.encoder(tok, src_key_padding_mask=pad)).squeeze(-1)

    def probs(self, logits: torch.Tensor, seen: torch.Tensor) -> torch.Tensor:
        """Owner probability per column [N, P] (not-seen columns get 0)."""
        if self.kind != "transformer":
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
    model = OwnershipNet(ck["kind"], ck["config"]["model"], n_features(ck["config"]))
    model.load_state_dict(ck["state_dict"])
    return model.eval(), ck["config"]


def load_scorer(path: Path) -> tuple[Any, dict]:
    """Any trained ownership model and its learned.yaml config, ready for compute_ownership:
    a .joblib file is a classic model (classic.py), anything else a torch checkpoint."""
    if Path(path).suffix == ".joblib":
        from behavior.ownership import classic  # needs scikit-learn only for classic models

        return classic.load(path)
    return load_checkpoint(path)


class NetScorer:
    """Scorer interface of compute_ownership for an OwnershipNet. Per object it keeps the state of
    every person seen with it. Another scorer (classic.py) only needs new / update / probs."""

    def __init__(self, model: OwnershipNet):
        self.model = model

    def new(self) -> dict:
        return {"s": torch.zeros(0, self.model.state_size), "last_t": []}

    def update(self, st: dict, cols: list[int], x: np.ndarray, t: float) -> None:
        """Person columns `cols` are in the frame with the object, with features x [len(cols), F].
        Columns are numbered in order of first sighting; a new column comes with its first frame."""
        new = max(cols, default=-1) + 1 - len(st["s"])
        if new > 0:
            st["s"] = torch.cat([st["s"], torch.zeros(new, self.model.state_size)])
            st["last_t"] += [t] * new
        if cols:
            vis = torch.ones(len(cols), dtype=torch.bool)
            st["s"][cols] = self.model.step(torch.as_tensor(x, dtype=torch.float32), vis,
                                            st["s"][cols])  # fmt: skip
            for c in cols:
                st["last_t"][c] = t

    def probs(self, st: dict, cols: list[int], t: float) -> np.ndarray:
        """Owner probability of every column seen so far; `cols` are the ones in view now."""
        n = len(st["s"])
        vis = torch.zeros(1, n, dtype=torch.bool)
        vis[0, cols] = True
        gap = torch.tensor([[t - lt for lt in st["last_t"]]])
        seen = torch.ones_like(vis)
        return self.model.probs(self.model.scores(st["s"][None], vis, gap, seen), seen)[0].numpy()


def _held_column(hd: dict, ids: list[int], best: int, t: float, hold_s: float) -> int:
    """Column of the owner to report. The top person `best` is reported at once when there is no
    earlier owner, when it is that owner, or with no hold. A different person must stay on top for
    `hold_s` first; until then the earlier owner is kept, so a short wobble of the model is not an
    owner switch (and not a handoff in the event engine). `hd` keeps held / cand / since."""
    top = ids[best]
    if hold_s <= 0 or hd["held"] in (None, top):
        hd["held"], hd["cand"] = top, None
        return best
    if hd["cand"] != top:
        hd["cand"], hd["since"] = top, t
    if t - hd["since"] >= hold_s:
        hd["held"], hd["cand"] = top, None
        return best
    return ids.index(hd["held"])


@torch.no_grad()
def compute_ownership(
    frames: list[TracksFrame],
    scorer: OwnershipNet | Any,
    cfg: dict[str, Any],
    rules_cfg: dict[str, Any],
    indicators: dict[str, Any],
    thresholds: list[float] | None = None,
) -> list[OwnershipFrame] | dict[float, list[OwnershipFrame]]:
    """One OwnershipFrame per tracks frame of one video, frame by frame (online).
    `scorer` = an OwnershipNet or any object with new / update / probs (see NetScorer).
    `cfg` = learned.yaml, `rules_cfg` = rules.yaml (features, state settings),
    `indicators` = the `indicators` section of configs/indicators.yaml.
    With `thresholds`, the model runs once and each threshold (in place of `inference.min_prob`)
    gets its own owners and states: returns {threshold: frames}. Used to tune the threshold.
    `inference.switch_hold_s` (default 0: no hold): a new top person replaces an earlier owner only
    after staying on top for that long; until then the earlier owner is kept (see _held_column)."""
    if isinstance(scorer, OwnershipNet):
        scorer = NetScorer(scorer)
    r, h_m = rules_cfg["rules"], rules_cfg["person_height_m"]
    near_m = indicators["unattended_object"]["owner_distance_m"]
    far_m = indicators["abandoned_object"]["owner_distance_m"]
    min_s = indicators["abandoned_object"]["min_duration_s"]
    ths = [cfg["inference"]["min_prob"]] if thresholds is None else list(thresholds)
    inputs, n_f = PairInputs(rules_cfg, cfg), n_features(cfg)
    pairs: dict[int, dict] = {}  # object -> {"ids", "last_t", "last_box", "scorer": state}
    objs: list[dict[int, _Object]] = [{} for _ in ths]  # per threshold
    hold_s = float(cfg["inference"].get("switch_hold_s", 0.0))
    holds: list[dict[int, dict]] = [{} for _ in ths]  # per threshold: object -> switch hold state
    out: list[list[OwnershipFrame]] = [[] for _ in ths]
    for fr in frames:
        persons, objects, feats, xs = inputs(fr)
        records: list[list[ObjectOwnership]] = [[] for _ in ths]
        for oid, obj in objects.items():
            pp = pairs.setdefault(oid, {"ids": [], "last_t": [], "last_box": [],
                                        "scorer": scorer.new()})  # fmt: skip
            cols = []
            for pid in persons:
                if pid not in pp["ids"]:
                    pp["ids"].append(pid)
                    pp["last_t"].append(fr.t)
                    pp["last_box"].append(None)
                c = pp["ids"].index(pid)
                pp["last_t"][c], pp["last_box"][c] = fr.t, persons[pid].bbox
                cols.append(c)
            x = np.array([xs[(oid, pid)] for pid in persons],
                         dtype=np.float32).reshape(len(cols), n_f)  # fmt: skip
            scorer.update(pp["scorer"], cols, x, fr.t)
            best, p_best = None, 0.0
            if pp["ids"]:
                p = scorer.probs(pp["scorer"], cols, fr.t)
                best = int(np.argmax(p))
                p_best = float(p[best])
            for k, th in enumerate(ths):
                st = objs[k].setdefault(oid, _Object())
                hd = holds[k].setdefault(oid, {"held": None, "cand": None, "since": 0.0})
                if best is None or p_best < th:
                    st.owner, hd["cand"] = None, None
                    rec = ObjectOwnership(object_track_id=oid, owner_track_id=None,
                                          owner_score=0.0, state="unknown")  # fmt: skip
                    records[k].append(rec)
                    continue
                c = _held_column(hd, pp["ids"], best, fr.t, hold_s)
                owner = pp["ids"][c]
                if owner != st.owner:
                    st.owner, st.away_since, st.state = owner, None, "unknown"
                st.owner_box, st.owner_last_t = pp["last_box"][c], pp["last_t"][c]
                if owner in persons or fr.t - st.owner_last_t > r["owner_grace_s"]:
                    st.state = _state(
                        st, obj.bbox, feats.get((oid, owner)), fr.t, r, h_m, near_m, far_m, min_s
                    )
                score = round(min(max(float(p[c]), 0.0), 1.0), 3)
                records[k].append(ObjectOwnership(object_track_id=oid, owner_track_id=owner,
                                                  owner_score=score, state=st.state))  # fmt: skip
        for k in range(len(ths)):
            out[k].append(OwnershipFrame(video_id=fr.video_id, t=fr.t, objects=records[k]))
    return out[0] if thresholds is None else dict(zip(ths, out, strict=True))

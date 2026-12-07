"""Match predicted events to true events in time, and count hits and misses per indicator.

Shared by Team 2's scoring command and the end-to-end evaluation, so every event number in the
report is computed the same way.

A predicted event matches a true event when both have the same `video_id` and `type`, and their
start times differ by at most `tolerance_s` (configs/indicators.yaml:
`defaults.event_match_tolerance_s`, 2 s). Each event matches at most once: a second prediction of
the same true event is a false positive.

Matching uses start times only, so for matched events the end-time error is reported separately: an
alert that keeps running after the owner came back still matches, but shows a large end error.

Track IDs are deliberately not compared. Predictions made on Team 1's tracks number people and
objects differently from the hand labels, so comparing IDs would need a box-level ID mapping first.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field

from contracts.schemas import Event


@dataclass
class Matching:
    pairs: list[tuple[Event, Event]] = field(default_factory=list)  # (predicted, true)
    false_positives: list[Event] = field(default_factory=list)  # predicted, no true event
    false_negatives: list[Event] = field(default_factory=list)  # true, never predicted


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    offsets_s: list[float] = field(default_factory=list)  # predicted t_start - true t_start
    end_offsets_s: list[float] = field(default_factory=list)  # predicted t_end - true t_end

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    @property
    def mean_delay_s(self) -> float | None:
        """Mean of predicted minus true start over matches; positive = the alert came late."""
        return sum(self.offsets_s) / len(self.offsets_s) if self.offsets_s else None

    @property
    def mean_end_error_s(self) -> float | None:
        """Mean absolute difference between predicted and true end, over matches."""
        e = self.end_offsets_s
        return sum(abs(x) for x in e) / len(e) if e else None

    def as_dict(self) -> dict:
        delay, end_err = self.mean_delay_s, self.mean_end_error_s
        return {
            "n_true": self.tp + self.fn,
            "n_pred": self.tp + self.fp,
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "mean_delay_s": None if delay is None else round(delay, 3),
            "mean_end_error_s": None if end_err is None else round(end_err, 3),
        }


def match_events(pred: Iterable[Event], true: Iterable[Event], tolerance_s: float) -> Matching:
    """One-to-one matching that finds the largest possible number of matches.

    Within one (video, type), both lists are sorted by start time and each true event takes the
    earliest unmatched prediction inside its window. For windows of equal width on a line this
    greedy choice is optimal: no other assignment matches more events.
    """
    groups: dict[tuple[str, str], tuple[list[Event], list[Event]]] = defaultdict(lambda: ([], []))
    for e in pred:
        groups[(e.video_id, e.type)][0].append(e)
    for e in true:
        groups[(e.video_id, e.type)][1].append(e)

    m = Matching()
    for key in sorted(groups):
        p_list, t_list = (sorted(x, key=lambda e: e.t_start) for x in groups[key])
        i = 0  # predictions before i are matched or too early for every later true event
        for t_ev in t_list:
            while i < len(p_list) and p_list[i].t_start < t_ev.t_start - tolerance_s:
                m.false_positives.append(p_list[i])
                i += 1
            if i < len(p_list) and p_list[i].t_start <= t_ev.t_start + tolerance_s:
                m.pairs.append((p_list[i], t_ev))
                i += 1
            else:
                m.false_negatives.append(t_ev)
        m.false_positives.extend(p_list[i:])
    return m


def counts_by_type(m: Matching) -> dict[str, Counts]:
    out: dict[str, Counts] = defaultdict(Counts)
    for p, t in m.pairs:
        c = out[t.type]
        c.tp += 1
        c.offsets_s.append(p.t_start - t.t_start)
        c.end_offsets_s.append(p.t_end - t.t_end)
    for e in m.false_positives:
        out[e.type].fp += 1
    for e in m.false_negatives:
        out[e.type].fn += 1
    return dict(sorted(out.items()))


def summarize(by_type: dict[str, Counts]) -> dict:
    """Micro totals (all events pooled) and macro F1 (mean over every type seen in either list)."""
    total = Counts()
    for c in by_type.values():
        total.tp, total.fp, total.fn = total.tp + c.tp, total.fp + c.fp, total.fn + c.fn
        total.offsets_s += c.offsets_s
        total.end_offsets_s += c.end_offsets_s
    macro = sum(c.f1 for c in by_type.values()) / len(by_type) if by_type else 0.0
    return {"micro": total.as_dict(), "macro_f1": round(macro, 4), "n_types": len(by_type)}

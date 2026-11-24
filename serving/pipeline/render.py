"""Draw tracks, ownership and events on the head-blurred video.

Input video must be perception's head-blurred output (never the raw video): this module only draws.

python -m serving.pipeline.render --video blurred.mp4 --dir outputs/ --out annotated.mp4
(reads tracks.jsonl, ownership.jsonl, events.jsonl from --dir)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from contracts.validate import iter_records

# BGR colours per ownership state
STATE_COLOURS = {
    "carried": (255, 160, 0),
    "attended": (60, 200, 60),
    "unattended": (0, 165, 255),
    "abandoned": (0, 0, 255),
    "unknown": (160, 160, 160),
}
PERSON_COLOUR = (230, 200, 120)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _label(img, text, x, y, colour, scale=0.7):
    (tw, th), _ = cv2.getTextSize(text, FONT, scale, 2)
    y = max(y, th + 6)
    cv2.rectangle(img, (x, y - th - 6), (x + tw + 6, y), colour, -1)
    cv2.putText(img, text, (x + 3, y - 4), FONT, scale, (255, 255, 255), 2, cv2.LINE_AA)


def _centre(b):
    return int((b[0] + b[2]) / 2), int((b[1] + b[3]) / 2)


def render(video: Path, out_dir: Path, out: Path) -> int:
    tracks = list(iter_records("tracks", out_dir / "tracks.jsonl"))
    ownership = list(iter_records("ownership", out_dir / "ownership.jsonl"))
    events = list(iter_records("events", out_dir / "events.jsonl"))
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    n = 0
    for tf, of in zip(tracks, ownership, strict=True):  # one record each per sampled frame
        ok, img = cap.read()
        if not ok:
            break
        boxes = {t.track_id: t.bbox for t in tf.tracks}
        own = {o.object_track_id: o for o in of.objects}

        for t in tf.tracks:
            x1, y1, x2, y2 = (int(v) for v in t.bbox)
            if t.cls == "person":
                cv2.rectangle(img, (x1, y1), (x2, y2), PERSON_COLOUR, 2)
                _label(img, f"person #{t.track_id}", x1, y1, PERSON_COLOUR, 0.6)
                continue
            o = own.get(t.track_id)
            state = o.state if o else "unknown"
            colour = STATE_COLOURS[state]
            cv2.rectangle(img, (x1, y1), (x2, y2), colour, 4)
            owner = f" of #{o.owner_track_id}" if o and o.owner_track_id is not None else ""
            _label(img, f"bag #{t.track_id}{owner}: {state}", x1, y2 + 28, colour)
            if o and o.owner_track_id in boxes:  # ownership line to a visible owner
                cv2.line(img, _centre(t.bbox), _centre(boxes[o.owner_track_id]), colour, 3)

        active = [e for e in events if e.t_start <= tf.t <= e.t_end]
        for i, e in enumerate(active):
            who = ", ".join(f"#{p}" for p in e.persons) or "unknown"
            what = ", ".join(f"#{o}" for o in e.objects)
            text = f"EVENT {e.type.upper()}: bag {what} (owner {who}) for {tf.t - e.t_start:.0f}s"
            _label(img, text, 20, 120 + 50 * i, STATE_COLOURS["abandoned"], 1.1)
        m, s = divmod(tf.t, 60)
        _label(img, f"{int(m)}:{s:04.1f}", 20, 50, (40, 40, 40), 1.1)
        writer.write(img)
        n += 1
    writer.release()
    print(f"{n} frames -> {out}")
    return n


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--video", type=Path, required=True, help="head-blurred video from perception")
    p.add_argument("--dir", type=Path, required=True, help="folder with the three .jsonl files")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    render(a.video, a.dir, a.out)


if __name__ == "__main__":
    main()

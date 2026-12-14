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

# Dark labels with bright BGR accents stay legible on both sunny and shaded footage.
INK = (34, 24, 15)
WHITE = (247, 245, 238)
PERSON = (255, 212, 99)
RETURN = (255, 169, 218)
ALERT = (84, 99, 255)
STATE_COLOURS = {
    "carried": (227, 225, 82),
    "attended": (158, 233, 80),
    "unattended": (66, 194, 255),
    "abandoned": ALERT,
    "unknown": (193, 181, 164),
}
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _badge(img, text, box, colour, scale, occupied, below):
    """Stay inside the image. Try both ends of the box before covering another label."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    weight = max(1, round(2 * scale))
    pad = max(3, round(scale * 6))
    (tw, th), _ = cv2.getTextSize(text, FONT, scale, weight)
    bw, bh = tw + 3 * pad, th + 2 * pad
    ys = (y2, y1 - bh, y2 - bh, y1) if below else (y1 - bh, y1, y2, y2 - bh)
    options = []
    for top in ys:
        for left in (x1, x2 - bw):
            x, y = max(0, min(w - bw, left)), max(0, min(h - bh, top))
            overlap = sum(
                max(0, min(x + bw, r) - max(x, x0)) * max(0, min(y + bh, b) - max(y, t))
                for x0, t, r, b in occupied
            )
            options.append((overlap, x, y))
            if not overlap:
                break
        if not overlap:
            break
    _, x, y = min(options, key=lambda item: item[0])
    occupied.append((x, y, x + bw, y + bh))
    cv2.rectangle(img, (x, y), (x + bw, y + bh), INK, -1)
    cv2.rectangle(img, (x, y), (x + pad // 2, y + bh), colour, -1)
    cv2.putText(img, text, (x + pad * 2, y + th + pad), FONT, scale, WHITE, weight, cv2.LINE_AA)


def _event_text(event):
    # In particular, a handoff can involve multiple people and a zone event has no bag.
    ids = [f"P{i}" for i in event.persons] + [f"B{i}" for i in event.objects]
    if event.zone:
        ids.append(event.zone)
    return "   ".join([event.type.replace("_", " ").upper(), *ids])


def _draw(img, tf, of, events, last_seen, returns, gap_s, start, end, footer):
    h, w = img.shape[:2]
    scale = min(w / 1920, h / 1080)
    own = {o.object_track_id: o for o in of.objects}
    labels = []
    for t in tf.tracks:
        tid = t.track_id
        person = t.cls == "person"
        if person:
            gap = tf.t - last_seen.get(tid, tf.t)
            if gap_s and gap > gap_s:
                returns[tid] = (tf.t, gap)
            last_seen[tid] = tf.t
            text, colour = f"P{tid}", PERSON
            if tid in returns and tf.t - returns[tid][0] < gap_s:
                text += f"  BACK AFTER {returns[tid][1]:.1f}s"
                colour = RETURN
        else:
            o = own.get(tid)
            state = o.state if o else "unknown"
            owner = f" / P{o.owner_track_id}" if o and o.owner_track_id is not None else ""
            text, colour = f"B{tid}{owner}  {state.upper()}", STATE_COLOURS[state]

        box = tuple(round(v) for v in t.bbox)
        x1, y1, x2, y2 = box
        stroke = max(1, round((2 if person else 3) * scale))
        cv2.rectangle(img, (x1, y1), (x2, y2), INK, stroke + 2)
        cv2.rectangle(img, (x1, y1), (x2, y2), colour, stroke)
        labels.append((person, tid, text, box, colour))

    occupied = []
    for person, _, text, box, colour in sorted(labels):
        _badge(img, text, box, colour, min(max(0.35, 0.72 * scale), w / 600), occupied, not person)

    # Put the event timeline outside the camera view. Keep the original image coordinates.
    img = cv2.copyMakeBorder(img, 0, footer, 0, 0, cv2.BORDER_CONSTANT, value=INK)
    active = [e for e in events if e.t_start <= tf.t <= e.t_end]
    m, s = divmod(tf.t, 60)
    count = sum(t.cls == "person" for t in tf.tracks)
    people = "PERSON" if count == 1 else "PEOPLE"
    bags = "BAG" if len(tf.tracks) - count == 1 else "BAGS"
    clock = f"{int(m):02}:{s:04.1f}    {count} {people}    {len(tf.tracks) - count} {bags}"
    status = "P  PERSON     B  BAG / OWNER"
    if active:
        status = f"{_event_text(active[0])}    {tf.t - active[0].t_start:.1f}s"
        if len(active) > 1:
            status += f"    +{len(active) - 1} MORE"
    weight = max(1, round(2 * scale))
    margin = round(w * 0.018)
    y = h + round(footer * 0.68)
    for text, right, colour in [(clock, False, WHITE), (status, True, ALERT if active else PERSON)]:
        width = cv2.getTextSize(text, FONT, 1, weight)[0][0]
        size = min(scale * 0.9, (w / 2 - 2 * margin) / width)
        x = w - margin - cv2.getTextSize(text, FONT, size, weight)[0][0] if right else margin
        cv2.putText(img, text, (x, y), FONT, size, colour, weight, cv2.LINE_AA)

    def pos(t):
        return round((w - 1) * (t - start) / (end - start)) if end > start else 0

    bar = max(2, footer // 15)
    cv2.rectangle(img, (0, h), (pos(tf.t), h + bar), PERSON, -1)
    for e in events:
        cv2.rectangle(img, (pos(e.t_start), h), (pos(e.t_end), h + bar), ALERT, -1)
    cv2.circle(img, (pos(tf.t), h + bar // 2), bar, WHITE, -1, cv2.LINE_AA)
    return img


def render(video: Path, out_dir: Path, out: Path, gap_s: float | None = None) -> int:
    """Return cues show time between sightings of the same video-local ID, including occlusions."""
    tracks = list(iter_records("tracks", out_dir / "tracks.jsonl"))
    ownership = list(iter_records("ownership", out_dir / "ownership.jsonl"))
    events = list(iter_records("events", out_dir / "events.jsonl"))
    if tracks and any(e.video_id != tracks[0].video_id for e in events):
        raise ValueError("Events belong to a different video")
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    footer = 2 * round(min(w / 48, h / 27))
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h + footer))
    last_seen, returns = {}, {}
    n = 0
    try:
        if not cap.isOpened() or not writer.isOpened():
            raise RuntimeError(f"Cannot read {video} or write {out}")
        for tf, of in zip(tracks, ownership, strict=True):
            ok, img = cap.read()
            if not ok:
                raise ValueError(f"Blurred video ended before track frame {tf.frame}")
            if tf.video_id != tracks[0].video_id or tf.video_id != of.video_id or tf.t != of.t:
                raise ValueError(f"Ownership does not match track frame {tf.frame}")
            img = _draw(
                img, tf, of, events, last_seen, returns, gap_s, tracks[0].t, tracks[-1].t, footer
            )
            writer.write(img)
            n += 1
    finally:
        cap.release()
        writer.release()
    print(f"{n} frames -> {out}")
    return n


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--video", type=Path, required=True, help="head-blurred video from perception")
    p.add_argument("--dir", type=Path, required=True, help="folder with the three .jsonl files")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gap-s", type=float, help="mark IDs returning after this many seconds")
    a = p.parse_args(argv)
    render(a.video, a.dir, a.out, a.gap_s)


if __name__ == "__main__":
    main()

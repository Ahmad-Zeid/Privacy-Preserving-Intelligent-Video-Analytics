# P1 presentation brief (2026-12-14)

Owner: @HananZ29. A short version of [p1-final-results.md](p1-final-results.md) for the talk. Every
number is from that document or [p1-golden-events.md](p1-golden-events.md). **No test-split number
exists yet**: all action numbers below are on val, and the event numbers are on the held-out golden clips.

## Story in five slides

1. **Question.** Can we recognise what people do from body keypoints alone, with no pixels, and what
   does that privacy cost against an RGB model on head-blurred video?
2. **Answer on val.**
   - Keypoints reach 0.72 macro-F1.
   - Blurred RGB reaches 0.84.
   - A fixed 50/50 fusion reaches 0.86: better than either, and best on object transfer.
3. **Where the gap is.**
   - Almost all of it is in small people. Under 50 px, keypoints score 0.24 against 0.60 for RGB.
   - At 200 px or more, the gap shrinks to 0.08.
   - So camera placement matters more than model choice.
4. **The caveat we found ourselves.** On MEVA, the keypoint model partly learns *when* pose is
   present inside a labelled span. When every frame is filled with pose, val drops from 0.72 to 0.40.
   Live accuracy will be lower than the val number.
5. **End to end on held-out clips.**
   - On Team 1's real tracks, the event engine finds 1 of 11 labelled events, with 70 false alarms
     (rules). The learned owner model finds 0, with 170 false alarms.
   - The bottleneck is ownership on fragmented object tracks in crowded scenes, not action recognition.

## Consolidated results

**Action recognition, val** (5,120 windows, 265 clips; 95 % clip-bootstrap CI; seed SD over 3 seeds):

| Model | Pixels seen | Macro-F1 | Accuracy |
|---|---|---|---|
| ST-GCN keypoints (W32) | none | 0.724 ± 0.003 (s0 CI 0.683–0.743) | 0.734 |
| MViTv2-S, heads blurred (P2) | blurred RGB | 0.840 (0.816–0.853) | 0.871 |
| Late fusion, w = 0.5 frozen | both | 0.857 ± 0.001 | 0.884 |
| Qwen3-VL-4B zero-shot | blurred RGB | 400-window balanced sample only: 0.264 (keypoint 0.725, RGB 0.860, fusion 0.874 on the same sample) | 0.273 |

**Paired differences, val:**
- RGB − keypoint: +0.118 (0.102–0.141).
- Fusion − RGB: +0.017 (0.007–0.026), out of fold.
- Qwen − keypoint: −0.469 (−0.534 to −0.382).

**Ablations** (all val):

| Factor | Effect on macro-F1 | Source |
|---|---|---|
| Temporal window (keypoint) | W8 0.608 → W16 0.694 → W32 0.724 | thinning study, 2–3 seeds |
| Person-centred crop (keypoint) | never helps (W32: 0.712 crop vs 0.724 base) | thinning study |
| Person height (keypoint / RGB / fusion) | < 50 px: 0.24 / 0.60 / 0.61; ≥ 200 px: 0.78 / 0.86 / 0.87 | bins fixed on train |
| Head blur (RGB, 4 epochs) | 0.863 → 0.837 (−0.026, one seed each, no CI) | P2's runs |
| Training data 35 % vs 100 % (RGB, 4 epochs) | 0.800 vs 0.837 (−0.037) | P2's runs, P1 check |
| Temporal shortcut probe (keypoint) | 0.724 → 0.399 with pose in every frame | `pad_full` probe |
| Team 1 tracks instead of annotated boxes (keypoint) | −0.24 on the windows a track follows; 40 % of labelled people not detected | 9 val clips |

**Events, golden (held out, run once, 8 clips, 11 labels, ±2 s):**

| Ownership model | TP | FP | FN | Micro F1 |
|---|---|---|---|---|
| Rules | 1 | 70 | 10 | 0.024 |
| Pair transformer | 0 | 170 | 11 | 0.000 |
| Either, with RGB-fused action evidence | same | same | same | same |

## What we can defend

- On val, the privacy cost of dropping pixels for skeletons is about 0.12 macro-F1. The paired
  interval excludes zero, and the cost is concentrated in people under 100 px tall.
- Face blur alone costs RGB much less: 0.026, one seed per arm, so it is indicative only.
- Fusion beats the best single model on val. The weight was chosen out of fold and frozen before any
  test data was touched.
- Zero-shot Qwen3-VL-4B is far below every trained model on the same 400 windows.
- The integrated pipeline runs end to end on real tracks, contract-valid, at 15× real time for the
  behaviour stage. On held-out clips its event precision is very low, and we report that unchanged.
- No test or golden result was used to choose anything. Test is not scored yet; golden was scored
  once per configuration.

## What we cannot claim

- **Any test-split number** until `final-eval-independent` has run. Even then, it is P1's independent
  evaluation: decision 0010 is still Proposed, so it is not the team's approved joint evaluation.
- That keypoints are "almost as good" as RGB. They are not on MEVA, except for large people and the
  transfer class.
- That val accuracy is what a live system gets: the shortcut probe says it is lower.
- Event recall. With 11 labels, the intervals span roughly 0 to 0.8.
- That RGB fusion improves event detection. Events do not read action scores. On the one true
  positive, the fused put_down score is lower (0.11 vs 0.21).
- That the learned owner model beats rules. On golden it is worse: 0 TP, and more than twice the
  false alarms.
- Anything about the staged Airbus footage. None of it was evaluated here.

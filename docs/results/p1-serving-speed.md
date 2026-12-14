# P1 results: serving speed and cost on AWS

Owner: Ward (P1). Measured Dec 5-6 and Dec 14, 2026. Source for the "End-to-end system" numbers in the final report.

## Setup

- Server: AWS `eu-central-1` (Frankfurt), on demand. Deployment: `serving/deploy/` (OpenTofu, Docker
  Compose, Caddy). The full pipeline runs per upload: RF-DETR-M detection, RTMPose head finding and
  blur, ByteTrack, Team 2's ownership and events, rendering.
- Code: release `HEAD-4f8e1b3`, merged into `main` as `5508686` (PR #23). Detector: the COCO-pretrained
  RF-DETR-M (the fine-tuned weights were not deployed when these were measured).
- Clip: 15 s of MEVA bus-stop footage, about 12 people per frame, sampled at 10 frames/s (170 frames).
  Times are the API's own job timings (`run.json` of each job), second run of each setting (the first
  includes model loading and GPU warm-up).
- Prices: AWS price list for Frankfurt, Linux, on demand, checked 2026-12-06.

## Results

| Server | Instance | Price/h | Frames/s | Minutes per video-minute | $ per video-minute |
|---|---|---|---|---|---|
| CPU | `m7i-flex.large` (2 vCPU) | - | 0.87 | about 11.5 | - |
| GPU, head finding on CPU | `g4dn.xlarge` (NVIDIA T4) | $0.658 | 1.89-2.02 | about 5 | about $0.06 |
| **GPU, head finding on GPU** | **`g4dn.xlarge` (NVIDIA T4)** | **$0.658** | **4.77** | **about 3.2** (15 s clip in 48 s) | **about $0.035** |

Per-frame profile on the T4 before the fix: RF-DETR 36 ms, pose + blur 319 ms (RTMPose on the CPU,
one person at a time), video decoding 4 ms. `onnxruntime-gpu` 1.32 needs CUDA 13 and silently fell back
to the CPU next to PyTorch cu126; pinning `onnxruntime-gpu==1.22.0` (CUDA 12) moved pose to the GPU:
320 → 96 ms per frame, so the whole pipeline became 2.5× faster (101 s → 48 s for the 15 s clip).

## Deployed system with all trained models (Dec 14)

- Release `HEAD-aba1226` (`main` at `aba1226`, PR #78), same `g4dn.xlarge` (NVIDIA T4), $0.658/h.
- Models loaded from S3 and recorded in each job's `run.json` with their SHA-256: detector
  `5c7b1b2d…` (fine-tuned RF-DETR-M, 704 px), re-ID `accab199…` (fine-tuned DINOv2), ownership
  `cc3e8fd1…` (pair transformer), actions `4e99f121…` (keypoint model W32-s0).
- Clip: 20 s of MEVA `2018-03-15.15-15-00.15-20-00.bus.G331` (195-215 s, a validation clip), 200 frames
  at 10 frames/s. Two runs through the dashboard API:

| Run | Total | Perception | Behavior | Render | Frames/s |
|---|---|---|---|---|---|
| 1 (warm-up) | 81 s | 59.3 s | 4.6 s | 3.9 s | 2.95 |
| **2** | **70 s** | 47.1 s | 4.5 s | 4.0 s | **3.6** |

So a minute of video takes about 3.5 minutes on the T4 and costs about $0.04 (compute only). Slower
than the 4.8 frames/s above because the fine-tuned detector runs at 704 px and the action and
ownership models now run too.

## Limits

- The Dec 6 numbers above used the COCO detector only; the Dec 14 numbers use all trained models.
  GPU capacity in Frankfurt was unavailable for several days in between (`InsufficientInstanceCapacity`
  on T4, L4, A10G and L40S).
- One clip, one seed-free run; crowded scenes are slower because pose runs once per person.
- Cost covers GPU compute only; disks (EBS), S3 and data transfer are billed separately.

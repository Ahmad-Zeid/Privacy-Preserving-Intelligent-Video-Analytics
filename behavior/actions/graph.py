"""Skeleton graphs for the keypoint action models.

- Pose (the required model): the 17 COCO joints only.
- Pose + Object (extension): 17 joints + 2 object nodes, the top-left and bottom-right corners
  of the selected nearby object's box (no pixels), linked to both wrists. Skeleton-only models do
  badly on object interactions (docs/background/team2-literature-review.md section 2); this
  extension tests whether object geometry, without appearance, closes that gap.
"""

from __future__ import annotations

import numpy as np

NUM_JOINTS = 17  # COCO order, as in contracts/schemas.py NUM_KEYPOINTS
OBJ_TL, OBJ_BR = 17, 18
NUM_NODES_WITH_OBJECT = 19
L_WRIST, R_WRIST = 9, 10
L_HIP, R_HIP = 11, 12

COCO_EDGES = [
    (15, 13),
    (13, 11),
    (16, 14),
    (14, 12),
    (11, 12),
    (5, 11),
    (6, 12),
    (5, 6),
    (5, 7),
    (6, 8),
    (7, 9),
    (8, 10),
    (1, 2),
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (3, 5),
    (4, 6),
]
OBJECT_EDGES = [
    (OBJ_TL, OBJ_BR),
    (OBJ_TL, L_WRIST),
    (OBJ_TL, R_WRIST),
    (OBJ_BR, L_WRIST),
    (OBJ_BR, R_WRIST),
]

# Left/right joint pairs, swapped by the horizontal-flip augmentation.
FLIP_PAIRS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]


def num_nodes(object_nodes: bool) -> int:
    return NUM_NODES_WITH_OBJECT if object_nodes else NUM_JOINTS


def edges(object_nodes: bool) -> list[tuple[int, int]]:
    return COCO_EDGES + OBJECT_EDGES if object_nodes else list(COCO_EDGES)


def adjacency(object_nodes: bool) -> np.ndarray:
    """Symmetrically normalised adjacency with self-loops, D^-1/2 (A + I) D^-1/2 (one partition:
    ST-GCN's "uniform" labelling, not its 3-subset spatial partitioning)."""
    n = num_nodes(object_nodes)
    a = np.eye(n, dtype=np.float32)
    for i, j in edges(object_nodes):
        a[i, j] = a[j, i] = 1.0
    d = 1.0 / np.sqrt(a.sum(axis=1))
    return (a * d[:, None] * d[None, :]).astype(np.float32)


def flip_permutation(n: int) -> np.ndarray:
    perm = np.arange(n)
    for i, j in FLIP_PAIRS:
        perm[i], perm[j] = j, i
    return perm

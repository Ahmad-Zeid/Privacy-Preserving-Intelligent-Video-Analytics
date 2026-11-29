"""Skeleton graph for the keypoint-only action model: COCO-17 joints + 2 object nodes.

The object nodes are the top-left and bottom-right corners of the interacting object's box (no
pixels), linked to both wrists. Pure skeletons do badly on object interactions (see
docs/background/team2-literature-review.md section 2), and the box is information we already have
in tracks.jsonl.
"""

from __future__ import annotations

import numpy as np

NUM_JOINTS = 17  # COCO order, as in contracts/schemas.py NUM_KEYPOINTS
OBJ_TL, OBJ_BR = 17, 18
NUM_NODES = 19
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
EDGES = COCO_EDGES + OBJECT_EDGES

# Left/right joint pairs, swapped by the horizontal-flip augmentation.
FLIP_PAIRS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]


def adjacency(num_nodes: int = NUM_NODES, edges: list[tuple[int, int]] = EDGES) -> np.ndarray:
    """Symmetrically normalised adjacency with self-loops: D^-1/2 (A + I) D^-1/2."""
    a = np.eye(num_nodes, dtype=np.float32)
    for i, j in edges:
        a[i, j] = a[j, i] = 1.0
    d = 1.0 / np.sqrt(a.sum(axis=1))
    return (a * d[:, None] * d[None, :]).astype(np.float32)


def flip_permutation() -> np.ndarray:
    perm = np.arange(NUM_NODES)
    for i, j in FLIP_PAIRS:
        perm[i], perm[j] = j, i
    return perm

"""ST-GCN (Yan, Xiong, Lin, AAAI 2018), small and written from scratch for MEVA-sized data.

Input (N, C, T, V): C = x, y, confidence; T frames; V = 17 joints (pose model) or 19 (pose +
object-corner nodes). Each block = spatial graph conv (normalised adjacency x learnable edge
importance, ST-GCN's single "uniform" partition) then a temporal conv over frames, with a residual
connection. Global average over time and nodes, then a linear classifier. Output: class logits.
"""

from __future__ import annotations

import torch
from torch import nn

from behavior.actions.graph import adjacency, num_nodes


class GraphConv(nn.Module):
    def __init__(self, c_in: int, c_out: int, a: torch.Tensor):
        super().__init__()
        self.register_buffer("a", a)
        self.importance = nn.Parameter(torch.ones_like(a))  # learnable edge weights (ST-GCN)
        self.proj = nn.Conv2d(c_in, c_out, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (N, C, T, V)
        return torch.einsum("nctv,vw->nctw", self.proj(x), self.a * self.importance)


class STGCNBlock(nn.Module):
    def __init__(
        self, c_in: int, c_out: int, a: torch.Tensor, stride: int, k_t: int, dropout: float
    ):
        super().__init__()
        self.gcn = GraphConv(c_in, c_out, a)
        self.tcn = nn.Sequential(
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, (k_t, 1), (stride, 1), ((k_t - 1) // 2, 0)),
            nn.BatchNorm2d(c_out),
            nn.Dropout(dropout),
        )
        if c_in == c_out and stride == 1:
            self.res = nn.Identity()
        else:
            self.res = nn.Sequential(nn.Conv2d(c_in, c_out, 1, (stride, 1)), nn.BatchNorm2d(c_out))
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.tcn(self.gcn(x)) + self.res(x))


class STGCN(nn.Module):
    def __init__(
        self,
        num_classes: int,
        in_channels: int = 3,
        channels: tuple[int, ...] = (64, 64, 128, 128, 256, 256),
        strides: tuple[int, ...] = (1, 1, 2, 1, 2, 1),
        temporal_kernel: int = 9,
        dropout: float = 0.1,
        object_nodes: bool = False,
    ):
        super().__init__()
        a = torch.from_numpy(adjacency(object_nodes))
        self.num_nodes = num_nodes(object_nodes)
        self.data_bn = nn.BatchNorm1d(in_channels * self.num_nodes)
        blocks, c_prev = [], in_channels
        for c, s in zip(channels, strides, strict=True):
            blocks.append(STGCNBlock(c_prev, c, a, s, temporal_kernel, dropout))
            c_prev = c
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(c_prev, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, c, t, v = x.shape
        x = self.data_bn(x.permute(0, 3, 1, 2).reshape(n, v * c, t))
        x = x.reshape(n, v, c, t).permute(0, 2, 3, 1)
        x = self.blocks(x)
        return self.head(x.mean(dim=(2, 3)))


def build_model(cfg: dict, num_classes: int) -> STGCN:
    """`cfg` = a whole configs/actions/*.yaml; the graph follows `data.object_nodes`."""
    model_cfg = cfg["model"]
    return STGCN(
        num_classes=num_classes,
        channels=tuple(model_cfg["channels"]),
        strides=tuple(model_cfg["strides"]),
        temporal_kernel=model_cfg["temporal_kernel"],
        dropout=model_cfg["dropout"],
        object_nodes=cfg["data"]["object_nodes"],
    )

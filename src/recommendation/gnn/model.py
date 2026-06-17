"""
model.py
========
GNN 기반 축구 장면 인코더.

아키텍처:
    1. 2-layer GATv2Conv  (node_dim=6, edge_dim=2 → hidden=64 → hidden=64)
       - edge_attr (거리, 같은팀 여부)로 attention weight 계산
    2. Global mean pooling → (B, 64)
    3. Concat global_feat (캐리어 위치 2차원) → (B, 66)
    4. MLP projection     → embedding (B, EMBED_DIM=64)
    5. Linear head        → VAEP 예측 (B, 1)  [학습 시에만 사용]
"""

import torch
import torch.nn as nn
from torch_geometric.nn import GATv2Conv, global_mean_pool


NODE_DIM   = 6
EDGE_DIM   = 2
GLOBAL_DIM = 4   # carrier_x, carrier_y, ball_rel_x, ball_rel_y
HIDDEN_DIM = 64
EMBED_DIM  = 64


class SceneEncoder(nn.Module):
    """축구 장면 그래프 → 고정 크기 임베딩."""

    def __init__(
        self,
        node_dim:   int = NODE_DIM,
        edge_dim:   int = EDGE_DIM,
        global_dim: int = GLOBAL_DIM,
        hidden_dim: int = HIDDEN_DIM,
        embed_dim:  int = EMBED_DIM,
        heads:      int = 4,
    ) -> None:
        super().__init__()
        # GATv2Conv: heads개 attention head, concat=True → hidden_dim*heads
        self.conv1 = GATv2Conv(node_dim,          hidden_dim, heads=heads, edge_dim=edge_dim, concat=True)
        self.conv2 = GATv2Conv(hidden_dim * heads, hidden_dim, heads=1,     edge_dim=edge_dim, concat=False)
        self.bn1   = nn.BatchNorm1d(hidden_dim * heads)
        self.bn2   = nn.BatchNorm1d(hidden_dim)

        self.proj = nn.Sequential(
            nn.Linear(hidden_dim + global_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embed_dim),
        )
        self.head = nn.Linear(embed_dim, 1)

    def encode(self, x, edge_index, edge_attr, global_feat, batch) -> torch.Tensor:
        """장면 → 임베딩 벡터 (B, EMBED_DIM)."""
        h = self.conv1(x, edge_index, edge_attr).relu()
        h = self.bn1(h)
        h = self.conv2(h, edge_index, edge_attr).relu()
        h = self.bn2(h)

        pooled = global_mean_pool(h, batch)            # (B, hidden)
        g      = global_feat.view(pooled.size(0), -1)  # (B, global_dim)
        fused  = torch.cat([pooled, g], dim=-1)        # (B, hidden + global_dim)
        return self.proj(fused)                        # (B, embed_dim)

    def forward(self, x, edge_index, edge_attr, global_feat, batch):
        """학습용: (embedding, vaep_pred) 반환."""
        emb  = self.encode(x, edge_index, edge_attr, global_feat, batch)
        pred = self.head(emb).squeeze(-1)
        return emb, pred

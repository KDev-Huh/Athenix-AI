"""
augment.py
==========
축구 장면 그래프 augmentation (Contrastive learning용).

Augmentation 전략:
    1. Position jitter  : 비캐리어 선수 dx/dy에 Gaussian 노이즈
    2. Player dropout   : 비캐리어 선수 일부를 확률적으로 제거
    3. Ball jitter      : dist_to_ball 노이즈

두 번 호출하면 같은 장면의 서로 다른 두 view 생성.
"""

import math
import random

import torch
from torch_geometric.data import Data


def augment(
    data: Data,
    pos_sigma:      float = 1.5,   # 위치 노이즈 표준편차 (SB units)
    ball_sigma:     float = 1.0,   # 공 거리 노이즈 표준편차
    dropout_prob:   float = 0.2,   # 비캐리어 선수 제거 확률
) -> Data:
    """
    그래프 data의 augmented view를 반환한다.
    원본 data는 수정하지 않는다.

    Args:
        data:         build_graph()로 생성된 PyG Data
        pos_sigma:    선수 위치 노이즈 크기 (SB 좌표 단위)
        ball_sigma:   공 거리 노이즈 크기
        dropout_prob: 비캐리어 선수 제거 확률

    Returns:
        augmented Data (새 객체)
    """
    x          = data.x.clone()          # (N, 6)
    edge_index = data.edge_index.clone() # (2, E)
    edge_attr  = data.edge_attr.clone()  # (E, 2)
    global_feat = data.global_feat.clone()

    n = x.size(0)
    # carrier는 항상 인덱스 0, is_carrier == 1
    non_carrier_mask = x[:, 2] == 0  # is_carrier 컬럼

    # ── 1. Position jitter ─────────────────────────────────────────────────
    noise = torch.randn(n, 2) * pos_sigma          # (N, 2)
    noise[0] = 0.0                                  # 캐리어 위치 고정
    x[:, 0] += noise[:, 0]                         # dx
    x[:, 1] += noise[:, 1]                         # dy

    # 엣지 거리 재계산 (변경된 dx/dy 기반)
    src, dst = edge_index[0], edge_index[1]
    dx_diff = x[src, 0] - x[dst, 0]
    dy_diff = x[src, 1] - x[dst, 1]
    edge_attr[:, 0] = torch.sqrt(dx_diff**2 + dy_diff**2 + 1e-8) / 10.0

    # ── 2. Ball jitter ────────────────────────────────────────────────────
    # dist_to_ball (노드 피처 [5]) 노이즈
    ball_noise = torch.randn(n) * ball_sigma
    ball_noise[0] = 0.0
    x[:, 5] = (x[:, 5] + ball_noise).clamp(min=0.0)
    # global_feat의 ball_rel_x/y ([2],[3])에도 노이즈
    global_feat = global_feat.clone()
    global_feat[0, 2] += torch.randn(1).item() * (ball_sigma / 10.0)
    global_feat[0, 3] += torch.randn(1).item() * (ball_sigma / 10.0)

    # ── 3. Player dropout ─────────────────────────────────────────────────
    keep_mask = torch.ones(n, dtype=torch.bool)
    for i in range(1, n):                           # 인덱스 0 = 캐리어, 항상 유지
        if random.random() < dropout_prob:
            keep_mask[i] = False

    # 최소 2명 (캐리어 + 1) 은 유지
    if keep_mask.sum() < 2:
        keep_mask[1] = True

    if not keep_mask.all():
        # 노드 필터
        x = x[keep_mask]
        # 인덱스 재매핑
        old_to_new = torch.full((n,), -1, dtype=torch.long)
        old_to_new[keep_mask] = torch.arange(keep_mask.sum())
        # 엣지 필터 (두 끝점 모두 keep)
        edge_keep = keep_mask[src] & keep_mask[dst]
        edge_index = old_to_new[edge_index[:, edge_keep]]
        edge_attr  = edge_attr[edge_keep]

    new_data = Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        global_feat=global_feat,
    )
    if hasattr(data, 'y') and data.y is not None:
        new_data.y = data.y.clone()
    return new_data

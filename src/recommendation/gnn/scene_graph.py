"""
scene_graph.py
==============
축구 장면(freeze_frame) → PyG Data 그래프 변환.

노드: 선수 1명 = 노드 1개 (캐리어 포함)
노드 피처 (6차원):
    [0] dx            - 캐리어 기준 상대 x
    [1] dy            - 캐리어 기준 상대 y
    [2] is_carrier    - 캐리어 여부
    [3] is_teammate   - 팀메이트 여부 (캐리어 포함)
    [4] is_opponent   - 상대 여부
    [5] dist_to_ball  - 공까지 유클리드 거리

엣지 피처 (2차원):  ← 노드 간 관계
    [0] distance      - 두 선수 간 유클리드 거리 (/ 10 정규화)
    [1] same_team     - 같은 팀이면 1.0, 다른 팀이면 0.0

글로벌 피처 (4차원):
    [0] carrier_x_norm = (carrier_x - 60) / 30   # 캐리어 피치 위치
    [1] carrier_y_norm = (carrier_y - 40) / 20
    [2] ball_rel_x     = (ball_x - carrier_x) / 10  # 캐리어 기준 공 위치
    [3] ball_rel_y     = (ball_y - carrier_y) / 10
"""

import json
import math

import torch
from torch_geometric.data import Data


NODE_DIM   = 6
EDGE_DIM   = 2
GLOBAL_DIM = 4


def build_graph(
    freeze_frame: list[dict],
    ball_x: float,
    ball_y: float,
    carrier_x: float,
    carrier_y: float,
    vaep: float | None = None,
) -> Data:
    """
    Args:
        freeze_frame: [{"x": float, "y": float, "role": int}, ...]
                      role: 1=팀메이트, -1=상대, 2=골키퍼
        ball_x/y:     공 위치 (StatsBomb 좌표)
        carrier_x/y:  캐리어 위치 (StatsBomb 좌표)
        vaep:         VAEP 레이블 (학습용, 없으면 None)

    Returns:
        torch_geometric.data.Data
    """
    cx, cy = carrier_x, carrier_y

    # ── 노드 구성 ──────────────────────────────────────────────────────────
    # 캐리어: dx=0, dy=0, is_carrier=1, is_teammate=1 (같은 팀으로 처리)
    positions = [(cx, cy)]   # 절대 좌표 (엣지 거리 계산용)
    is_friendly = [True]     # 캐리어 = 아군

    node_feats = [[
        0.0, 0.0,            # dx, dy
        1.0,                 # is_carrier
        1.0,                 # is_teammate (캐리어 포함)
        0.0,                 # is_opponent
        math.hypot(cx - ball_x, cy - ball_y),  # dist_to_ball
    ]]

    for p in freeze_frame:
        px, py = float(p["x"]), float(p["y"])
        role   = int(p["role"])
        friendly = (role != -1)   # teammate(1) or GK(2) → 아군으로 처리

        positions.append((px, py))
        is_friendly.append(friendly)
        node_feats.append([
            px - cx,                             # dx
            py - cy,                             # dy
            0.0,                                 # is_carrier
            1.0 if role in (1, 2) else 0.0,      # is_teammate (GK 포함)
            1.0 if role == -1 else 0.0,          # is_opponent
            math.hypot(px - ball_x, py - ball_y),# dist_to_ball
        ])

    x = torch.tensor(node_feats, dtype=torch.float)  # (N, 6)

    # ── 엣지 구성 (fully-connected, 자기 루프 제외) ────────────────────────
    n = len(positions)
    src_list, dst_list, edge_feats = [], [], []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            px_i, py_i = positions[i]
            px_j, py_j = positions[j]
            dist      = math.hypot(px_i - px_j, py_i - py_j) / 10.0  # 정규화
            same_team = 1.0 if (is_friendly[i] == is_friendly[j]) else 0.0
            src_list.append(i)
            dst_list.append(j)
            edge_feats.append([dist, same_team])

    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
    edge_attr  = torch.tensor(edge_feats, dtype=torch.float)  # (E, 2)

    # ── 글로벌 피처: 캐리어 절대 위치 + 캐리어 기준 공 위치 ───────────────
    g = torch.tensor(
        [
            (cx - 60.0) / 30.0,           # carrier_x_norm
            (cy - 40.0) / 20.0,           # carrier_y_norm
            (ball_x - cx) / 10.0,         # ball_rel_x
            (ball_y - cy) / 10.0,         # ball_rel_y
        ],
        dtype=torch.float,
    ).unsqueeze(0)  # (1, 4)

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, global_feat=g)
    if vaep is not None:
        data.y = torch.tensor([vaep], dtype=torch.float)
    return data


def graph_from_row(row) -> Data | None:
    """CSV 한 행 (pandas Series / dict) → Data. freeze_frame NaN이면 None."""
    ff_raw = row.get("freeze_frame") if isinstance(row, dict) else getattr(row, "freeze_frame", None)
    if ff_raw is None or not isinstance(ff_raw, str):
        return None
    try:
        ff = json.loads(ff_raw)
    except Exception:
        return None

    return build_graph(
        freeze_frame=ff,
        ball_x=float(row["start_x"]),
        ball_y=float(row["start_y"]),
        carrier_x=float(row["carrier_x"]),
        carrier_y=float(row["carrier_y"]),
        vaep=float(row["vaep_value"]),
    )

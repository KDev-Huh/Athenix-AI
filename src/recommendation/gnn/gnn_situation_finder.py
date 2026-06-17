"""
gnn_situation_finder.py
=======================
GNNSituationIndex를 사용해 유사 장면을 검색한다.
SituationFinder의 GNN 대체 버전.
"""

import numpy as np
import pandas as pd
import torch

from .model import SceneEncoder
from .scene_graph import build_graph
from .gnn_situation_index import GNNSituationIndex

ALLOWED_TYPES = {"pass", "shot", "dribble", "cross"}

_RESULT_COLS = [
    "event_id", "match_id", "type_name", "result_name",
    "start_x", "start_y", "end_x", "end_y", "vaep_value", "distance",
    "carrier_x", "carrier_y", "freeze_frame",
]


class GNNSituationFinder:
    """학습된 GNN 임베딩 기반 KNN 유사 장면 검색기."""

    def __init__(self, index: GNNSituationIndex, model: SceneEncoder) -> None:
        self._idx   = index
        self._model = model
        self._device = next(model.parameters()).device

    @staticmethod
    def _get_zone(x: float, y: float) -> tuple:
        col = 0 if x < 40 else (1 if x < 80 else 2)
        row = 0 if y < 40 else 1
        return (col, row)

    def find(
        self,
        players:      list[dict],
        ball_pos:     tuple[float, float],
        carrier_pos:  tuple[float, float],
        max_distance: float = 10.0,
        top_k:        int   = 5,
    ) -> pd.DataFrame:
        """
        GNN 임베딩 기반 유사 장면 top-k 반환.

        Args:
            players:      [{"x", "y", "role"}, ...]
            ball_pos:     공 위치 (x, y)
            carrier_pos:  캐리어 위치 (x, y)
            max_distance: GNN 임베딩 공간 최대 유클리드 거리
            top_k:        반환할 최대 결과 수

        Returns:
            DataFrame — vaep_value 내림차순 정렬
        """
        # 쿼리 임베딩
        q_emb = self._embed_query(players, ball_pos, carrier_pos)

        n_candidates = min(top_k * 100, len(self._idx.meta))
        dists, js = self._idx.kneighbors(q_emb, n_candidates)
        dists, js = dists[0], js[0]

        result = self._idx.meta.iloc[js].copy()
        result["distance"] = dists

        # 같은 구역 사전 필터
        query_zone = self._get_zone(carrier_pos[0], carrier_pos[1])
        result["_zone"] = result.apply(
            lambda r: self._get_zone(r["carrier_x"], r["carrier_y"]), axis=1
        )

        filtered = (
            result[
                (result["distance"] <= max_distance) &
                (result["type_name"].isin(ALLOWED_TYPES)) &
                (result["_zone"] == query_zone)
            ]
            .sort_values("vaep_value", ascending=False)
            .head(top_k)
            .reset_index(drop=True)
        )

        if filtered.empty:
            return pd.DataFrame(columns=_RESULT_COLS)

        return filtered[_RESULT_COLS]

    def _embed_query(
        self,
        players:     list[dict],
        ball_pos:    tuple[float, float],
        carrier_pos: tuple[float, float],
    ) -> np.ndarray:
        graph = build_graph(
            freeze_frame=players,
            ball_x=ball_pos[0],
            ball_y=ball_pos[1],
            carrier_x=carrier_pos[0],
            carrier_y=carrier_pos[1],
        )
        graph = graph.to(self._device)
        # 단일 그래프이므로 batch=zeros
        batch = torch.zeros(graph.x.size(0), dtype=torch.long, device=self._device)

        self._model.eval()
        with torch.no_grad():
            emb = self._model.encode(
                graph.x,
                graph.edge_index,
                graph.edge_attr,
                graph.global_feat,
                batch,
            )
        return emb.cpu().numpy().astype(np.float32)

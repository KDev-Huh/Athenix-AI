"""
gnn_situation_index.py
======================
학습된 SceneEncoder로 전체 이벤트를 임베딩하고 KNN 인덱스를 빌드한다.
SituationIndex의 GNN 대체 버전.

사용법:
    python -m src.recommendation.gnn.gnn_situation_index \\
        --csv      data/StatsBombGithub/processed/vaep_360_merged.csv \\
        --model    models/gnn/encoder.pt \\
        --out      models/gnn_index \\
        --batch    512
"""

import argparse
import os
import pickle

import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import NearestNeighbors
from torch_geometric.loader import DataLoader

from .model import SceneEncoder
from .scene_graph import graph_from_row

ALLOWED_TYPES = {"pass", "shot", "dribble", "cross"}

_META_COLS = [
    "event_id", "match_id", "type_name", "result_name",
    "start_x", "start_y", "end_x", "end_y", "vaep_value",
    "carrier_x", "carrier_y", "freeze_frame",
]


class GNNSituationIndex:
    """학습된 GNN으로 임베딩된 KNN 인덱스."""

    def __init__(self) -> None:
        self._nn      = None
        self._vectors = None
        self.meta     = None

    def build(self, csv_path: str, model_path: str, batch_size: int = 512) -> None:
        device = (
            torch.device("mps")  if torch.backends.mps.is_available() else
            torch.device("cuda") if torch.cuda.is_available() else
            torch.device("cpu")
        )

        model = SceneEncoder()
        model.load_state_dict(torch.load(model_path, map_location=device))
        model = model.to(device)
        model.eval()

        print(f"CSV 로드 중...")
        df = pd.read_csv(csv_path)
        df = df[df["type_name"].isin(ALLOWED_TYPES)].reset_index(drop=True)
        print(f"  대상 이벤트: {len(df):,}개")

        graphs, valid_idx = [], []
        for i, row in df.iterrows():
            g = graph_from_row(row)
            if g is None:
                continue
            graphs.append(g)
            valid_idx.append(i)

        print(f"  그래프 변환: {len(graphs):,}개")

        # 임베딩 추출
        loader = DataLoader(graphs, batch_size=batch_size, shuffle=False, num_workers=0)
        embeds = []
        with torch.no_grad():
            for b in loader:
                b = b.to(device)
                emb = model.encode(b.x, b.edge_index, b.edge_attr, b.global_feat, b.batch)
                embeds.append(emb.cpu().numpy())

        self._vectors = np.vstack(embeds).astype(np.float32)
        self.meta     = df.iloc[valid_idx][_META_COLS].reset_index(drop=True)
        self._nn      = NearestNeighbors(metric="euclidean", n_jobs=-1).fit(self._vectors)

        print(f"인덱스 빌드 완료: {len(self.meta):,}개  벡터 shape={self._vectors.shape}")

    def save(self, dir_path: str) -> None:
        if self._nn is None:
            raise RuntimeError("먼저 build()를 호출하세요.")
        os.makedirs(dir_path, exist_ok=True)
        np.savez_compressed(os.path.join(dir_path, "vectors.npz"), vectors=self._vectors)
        self.meta.to_csv(os.path.join(dir_path, "meta.csv"), index=False, encoding="utf-8-sig")
        with open(os.path.join(dir_path, "nn.pkl"), "wb") as f:
            pickle.dump(self._nn, f)
        print(f"저장 완료: {dir_path}")

    def load(self, dir_path: str) -> None:
        self._vectors = np.load(os.path.join(dir_path, "vectors.npz"))["vectors"]
        self.meta     = pd.read_csv(os.path.join(dir_path, "meta.csv"))
        with open(os.path.join(dir_path, "nn.pkl"), "rb") as f:
            self._nn = pickle.load(f)
        print(f"로드 완료: {dir_path}  ({len(self.meta):,}개 이벤트)")

    def kneighbors(self, query: np.ndarray, n_neighbors: int):
        if self._nn is None:
            raise RuntimeError("먼저 build() 또는 load()를 호출하세요.")
        return self._nn.kneighbors(query.reshape(1, -1), n_neighbors=n_neighbors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv",   default="data/StatsBombGithub/processed/vaep_360_merged.csv")
    parser.add_argument("--model", default="models/gnn/encoder.pt")
    parser.add_argument("--out",   default="models/gnn_index")
    parser.add_argument("--batch", type=int, default=512)
    args = parser.parse_args()

    idx = GNNSituationIndex()
    idx.build(args.csv, args.model, args.batch)
    idx.save(args.out)

"""
trainer.py
==========
SceneEncoder Contrastive 학습 파이프라인 (SimCLR 방식).

학습 방식:
    - 같은 장면의 두 augmented view → 임베딩 공간에서 가깝게
    - 다른 장면 → 멀게
    - Loss: NT-Xent (Normalized Temperature-scaled Cross Entropy)

사용법:
    python -m src.recommendation.gnn.trainer \\
        --csv    data/StatsBombGithub/processed/vaep_360_merged.csv \\
        --out    models/gnn \\
        --epochs 30 \\
        --batch  256 \\
        --temp   0.5

학습 후 models/gnn/ 에 저장:
    encoder.pt  — SceneEncoder 가중치 (best val loss 기준)
    config.json — 하이퍼파라미터
"""

import argparse
import json
import os
import time

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from .augment import augment
from .model import SceneEncoder
from .scene_graph import graph_from_row

ALLOWED_TYPES = {"pass", "shot", "dribble", "cross"}


# ── NT-Xent Loss ───────────────────────────────────────────────────────────

def nt_xent_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.5) -> torch.Tensor:
    """
    SimCLR NT-Xent loss.

    Args:
        z1, z2:      (B, D) L2-정규화된 임베딩
        temperature: softmax 온도 (기본 0.5)
    """
    B = z1.size(0)
    z = torch.cat([z1, z2], dim=0)                          # (2B, D)
    z = F.normalize(z, dim=-1)
    sim = torch.mm(z, z.T) / temperature                    # (2B, 2B)

    # 자기 자신(대각)은 분모에서 제외
    mask = torch.eye(2 * B, dtype=torch.bool, device=z.device)
    sim.masked_fill_(mask, -1e9)

    # positive pair: i ↔ i+B
    labels = torch.cat([
        torch.arange(B, 2 * B, device=z.device),
        torch.arange(0, B,     device=z.device),
    ])
    return F.cross_entropy(sim, labels)


# ── Contrastive Dataset ────────────────────────────────────────────────────

class ContrastiveDataset(torch.utils.data.Dataset):
    """DataFrame row를 on-the-fly로 그래프 변환 — 메모리 절약."""

    def __init__(self, df: pd.DataFrame, **aug_kwargs) -> None:
        self.df         = df.reset_index(drop=True)
        self.aug_kwargs = aug_kwargs

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx):
        g = graph_from_row(self.df.iloc[idx])
        if g is None:
            # 유효하지 않은 행 → 0번 행으로 fallback
            g = graph_from_row(self.df.iloc[0])
        return augment(g, **self.aug_kwargs), augment(g, **self.aug_kwargs)


def collate_contrastive(batch):
    """(view1, view2) 쌍 리스트 → (Batch1, Batch2)."""
    from torch_geometric.data import Batch
    v1 = Batch.from_data_list([item[0] for item in batch])
    v2 = Batch.from_data_list([item[1] for item in batch])
    return v1, v2


# ── 데이터 로드 ────────────────────────────────────────────────────────────

def load_df(csv_path: str) -> pd.DataFrame:
    print(f"CSV 로드 중: {csv_path}")
    df = pd.read_csv(csv_path)
    df = df[df["type_name"].isin(ALLOWED_TYPES)].reset_index(drop=True)
    # freeze_frame NaN 행 제거
    df = df[df["freeze_frame"].notna() & df["freeze_frame"].apply(lambda x: isinstance(x, str))]
    df = df.reset_index(drop=True)
    print(f"  대상 이벤트: {len(df):,}개  (on-the-fly 변환)")
    return df


# ── 학습 루프 ──────────────────────────────────────────────────────────────

def train(
    csv_path:    str,
    out_dir:     str,
    epochs:      int   = 30,
    batch:       int   = 256,
    lr:          float = 1e-3,
    temperature: float = 0.5,
    val_ratio:   float = 0.1,
    pos_sigma:   float = 1.5,
    ball_sigma:  float = 1.0,
    dropout_prob: float = 0.2,
) -> None:
    device = (
        torch.device("mps")  if torch.backends.mps.is_available() else
        torch.device("cuda") if torch.cuda.is_available() else
        torch.device("cpu")
    )
    print(f"Device: {device}")
    print(f"Augmentation: pos_sigma={pos_sigma}, ball_sigma={ball_sigma}, dropout_prob={dropout_prob}")
    print(f"NT-Xent temperature: {temperature}")

    df = load_df(csv_path)

    n_val   = int(len(df) * val_ratio)
    val_df  = df.iloc[:n_val]
    trn_df  = df.iloc[n_val:]

    aug_kwargs = dict(pos_sigma=pos_sigma, ball_sigma=ball_sigma, dropout_prob=dropout_prob)

    trn_dataset = ContrastiveDataset(trn_df, **aug_kwargs)
    val_dataset = ContrastiveDataset(val_df, **aug_kwargs)

    trn_loader = DataLoader(
        trn_dataset, batch_size=batch, shuffle=True,
        collate_fn=collate_contrastive, num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch, shuffle=False,
        collate_fn=collate_contrastive, num_workers=0,
    )

    model     = SceneEncoder().to(device)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.01)

    best_val = float("inf")
    os.makedirs(out_dir, exist_ok=True)

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()

        # ── train ──
        model.train()
        trn_loss = 0.0
        for v1, v2 in trn_loader:
            v1, v2 = v1.to(device), v2.to(device)
            optimizer.zero_grad()

            z1 = model.encode(v1.x, v1.edge_index, v1.edge_attr, v1.global_feat, v1.batch)
            z2 = model.encode(v2.x, v2.edge_index, v2.edge_attr, v2.global_feat, v2.batch)

            loss = nt_xent_loss(z1, z2, temperature)
            loss.backward()
            optimizer.step()
            trn_loss += loss.item() * v1.num_graphs
        trn_loss /= len(trn_df)

        # ── val ──
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for v1, v2 in val_loader:
                v1, v2 = v1.to(device), v2.to(device)
                z1 = model.encode(v1.x, v1.edge_index, v1.edge_attr, v1.global_feat, v1.batch)
                z2 = model.encode(v2.x, v2.edge_index, v2.edge_attr, v2.global_feat, v2.batch)
                val_loss += nt_xent_loss(z1, z2, temperature).item() * v1.num_graphs
        val_loss /= len(val_df)

        scheduler.step()
        elapsed = time.perf_counter() - t0
        print(f"Epoch {epoch:3d}/{epochs}  trn={trn_loss:.4f}  val={val_loss:.4f}  {elapsed:.1f}s")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), os.path.join(out_dir, "encoder.pt"))
            print(f"  ✓ 저장 (best val={best_val:.4f})")

    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump({
            "mode": "contrastive",
            "epochs": epochs, "batch": batch, "lr": lr,
            "temperature": temperature,
            "pos_sigma": pos_sigma, "ball_sigma": ball_sigma,
            "dropout_prob": dropout_prob,
            "best_val": best_val,
        }, f, indent=2)

    print(f"\n학습 완료. 저장: {out_dir}/encoder.pt  (best_val={best_val:.4f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv",          default="data/StatsBombGithub/processed/vaep_360_merged.csv")
    parser.add_argument("--out",          default="models/gnn")
    parser.add_argument("--epochs",       type=int,   default=30)
    parser.add_argument("--batch",        type=int,   default=256)
    parser.add_argument("--lr",           type=float, default=1e-3)
    parser.add_argument("--temp",         type=float, default=0.5,  dest="temperature")
    parser.add_argument("--pos_sigma",    type=float, default=1.5)
    parser.add_argument("--ball_sigma",   type=float, default=1.0)
    parser.add_argument("--dropout_prob", type=float, default=0.2)
    args = parser.parse_args()
    train(
        args.csv, args.out, args.epochs, args.batch, args.lr,
        args.temperature, pos_sigma=args.pos_sigma,
        ball_sigma=args.ball_sigma, dropout_prob=args.dropout_prob,
    )

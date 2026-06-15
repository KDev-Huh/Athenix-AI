"""
RecommendService
================
SoccerSceneRecommender + LLMService 를 조합하는 서비스 레이어.
이미지 분석 → KNN 추천 → LLM 텍스트 생성까지 전체 파이프라인을 담당한다.
"""

import json
import os
import tempfile
import time  # ── [TIMING] 삭제 시 제거

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

from api.service.llm import LLMService
from src.recommendation.soccer_scene_recommender import SoccerSceneRecommender
from src.recommendation.topview_analyzer import TopViewAnalyzer

# ── [DEBUG] top-k 시각화 저장 경로 (배포 시 이 블록 전체 삭제) ────────────────
_DEBUG_VIZ_DIR = os.getenv("DEBUG_VIZ_DIR", "debug_topview")

# ── 환경 변수 ────────────────────────────────────────────────────────────────
DETECTION_MODEL_DIR  = os.getenv("DETECTION_MODEL_DIR",  "models/detection")
KEYPOINTS_MODEL_DIR  = os.getenv("KEYPOINTS_MODEL_DIR",  "models/keypoints")
KNN_INDEX_DIR        = os.getenv("KNN_INDEX_DIR",        "models/knn_index")
CSV_PATH             = os.getenv("CSV_PATH",             "data/StatsBombGithub/processed/vaep_360_merged.csv")
DETECTION_MODEL_NAME = os.getenv("DETECTION_MODEL_NAME", "soccana_detection_v1.pt")
KEYPOINTS_MODEL_NAME = os.getenv("KEYPOINTS_MODEL_NAME", "soccernet_keypoints_v1.pt")
ZONE_RADIUS_REL      = float(os.getenv("ZONE_RADIUS_REL", "3.0"))
ZONE_MIN_MATCHES     = int(os.getenv("ZONE_MIN_MATCHES", "3"))


# ── [DEBUG] top-k 시각화 함수 (배포 시 이 함수 전체 삭제) ────────────────────
def _debug_visualize_topk(results, query_ball_pos, save_dir: str) -> None:
    """KNN top-k 결과를 top-view(StatsBomb 좌표) 피치에 시각화해 저장한다.

    각 패널에 추천 장면의 전체 선수(freeze_frame + 캐리어) + 액션 화살표 표시.
    """
    import json as _json
    import numpy as _np

    os.makedirs(save_dir, exist_ok=True)
    _SB_W, _SB_H = 120.0, 80.0

    _COLOR = {1: "#1E90FF", -1: "#FF4444", 2: "#FFD700"}  # teammate / opponent / GK

    def _draw_pitch(ax):
        ax.set_facecolor("#3a7d44")
        ax.set_xlim(0, _SB_W)
        ax.set_ylim(_SB_H, 0)   # y=0 위, y=80 아래 (StatsBomb 좌표계)
        ax.set_aspect("equal")
        # 터치라인
        ax.plot([0, _SB_W, _SB_W, 0, 0], [0, 0, _SB_H, _SB_H, 0], "w-", lw=1.5)
        # 센터라인 / 센터서클
        ax.axvline(60, color="white", lw=1)
        ax.add_patch(plt.Circle((60, 40), 9.15 * _SB_W / 105, color="white", fill=False, lw=1))
        # 패널티 박스 (좌/우)
        pb_w = 16.5 * _SB_W / 105
        pb_h = 40.32 * _SB_H / 68
        pb_y = (_SB_H - pb_h) / 2
        ax.add_patch(mpatches.Rectangle((0,          pb_y), pb_w, pb_h, fill=False, ec="white", lw=1))
        ax.add_patch(mpatches.Rectangle((_SB_W - pb_w, pb_y), pb_w, pb_h, fill=False, ec="white", lw=1))
        # 골대 (좌/우)
        gw = 7.32 * _SB_H / 68
        gy = (_SB_H - gw) / 2
        ax.add_patch(mpatches.Rectangle((-2, gy), 2, gw, fill=False, ec="yellow", lw=2))
        ax.add_patch(mpatches.Rectangle((_SB_W, gy), 2, gw, fill=False, ec="yellow", lw=2))

    n = min(len(results), 3)
    fig, axes = plt.subplots(1, n, figsize=(8 * n, 7))
    if n == 1:
        axes = [axes]
    fig.patch.set_facecolor("#222")

    for ax, (_, row) in zip(axes, results.head(n).iterrows()):
        _draw_pitch(ax)

        # ── freeze_frame 선수 전체 표시 ──────────────────────────
        ff_str = row.get("freeze_frame", None)
        if ff_str and isinstance(ff_str, str):
            players = _json.loads(ff_str)
            for p in players:
                role  = p.get("role", 0)
                color = _COLOR.get(role, "#AAAAAA")
                ax.scatter(p["x"], p["y"], c=color, s=160,
                           edgecolors="white", linewidths=0.7, zorder=4)

        # ── 캐리어 (별 마커) ──────────────────────────────────────
        cx, cy = float(row["carrier_x"]), float(row["carrier_y"])
        ax.scatter(cx, cy, c="white", s=350, marker="*",
                   edgecolors="black", linewidths=1.0, zorder=6, label="Carrier")

        # ── 공 / 액션 화살표 (start → end) ───────────────────────
        sx, sy = float(row["start_x"]), float(row["start_y"])
        ax.scatter(sx, sy, c="#FFD700", s=140, zorder=5, label="Ball (start)")

        ex_val = row.get("end_x", _np.nan)
        if ex_val == ex_val:   # NaN 체크
            ex, ey = float(row["end_x"]), float(row["end_y"])
            ax.annotate(
                "", xy=(ex, ey), xytext=(sx, sy),
                arrowprops=dict(arrowstyle="->", color="white", lw=2.5),
                zorder=7,
            )
            ax.scatter(ex, ey, c="orange", s=100, zorder=5, label="Action end")

        # ── 쿼리 공 위치 ──────────────────────────────────────────
        qx, qy = float(query_ball_pos[0]), float(query_ball_pos[1])
        ax.scatter(qx, qy, c="red", s=200, marker="*",
                   edgecolors="white", linewidths=1.0, zorder=8, label="Query ball")

        n_players = len(_json.loads(ff_str)) if (ff_str and isinstance(ff_str, str)) else 0
        rank = results.index.get_loc(row.name) + 1
        ax.set_title(
            f"Rank {rank}  |  {row['type_name']} / {row['result_name']}\n"
            f"VAEP={row['vaep_value']:.4f}  |  선수 {n_players + 1}명",
            color="white", fontsize=11,
        )
        ax.tick_params(colors="white")

        # 범례
        legend_items = [
            mpatches.Patch(fc="#1E90FF", label="Teammate"),
            mpatches.Patch(fc="#FF4444", label="Opponent"),
            mpatches.Patch(fc="#FFD700", label="Goalkeeper"),
            plt.scatter([], [], c="white",  s=200, marker="*", label="Carrier"),
            plt.scatter([], [], c="#FFD700", s=80, marker="o", label="Ball"),
            plt.scatter([], [], c="red",    s=150, marker="*", label="Query ball"),
        ]
        ax.legend(handles=legend_items, loc="upper left",
                  fontsize=8, facecolor="#222", labelcolor="white", framealpha=0.8)

    plt.tight_layout()
    out_path = os.path.join(save_dir, "topk_topview.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[DEBUG] top-k 시각화 저장 → {out_path}")
# ── [DEBUG] 끝 ────────────────────────────────────────────────────────────────


class RecommendService:
    """이미지 → 추천 액션 + LLM 설명 생성 서비스."""

    def __init__(self) -> None:
        self._recommender = SoccerSceneRecommender(
            detection_model_dir=DETECTION_MODEL_DIR,
            keypoints_model_dir=KEYPOINTS_MODEL_DIR,
            knn_index_dir=KNN_INDEX_DIR,
            csv_path=CSV_PATH,
        )
        self._recommender.load_models(
            detection_model_name=DETECTION_MODEL_NAME,
            keypoints_model_name=KEYPOINTS_MODEL_NAME,
        )
        self._llm = LLMService()

    def recommend_from_bytes(self, image_bytes: bytes, suffix: str, is_rtl: bool = False) -> dict:
        """
        이미지 바이트를 받아 추천 결과 + LLM 설명을 반환한다.

        Returns:
            {
                "situation": str,
                "playGuide": {
                    "type":         str,
                    "start_x":      float,
                    "start_y":      float,
                    "end_x":        float | None,
                    "end_y":        float | None,
                    "start_pixel":  {"x": float, "y": float} | None,
                    "end_pixel":    {"x": float, "y": float} | None,
                    "message":      str,
                }
            }

        Raises:
            RuntimeError: 호모그래피 실패 등 파이프라인 오류
            ValueError:   선수 미감지
            LookupError:  유사 장면 없음
        """
        # ── [TIMING] 전체 시작 (삭제 시 이 줄 제거) ──────────────────────────────
        _t_total = time.perf_counter()

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(image_bytes)
            tmp_path = tmp.name

        # ── [TIMING] 이미지 분석 + KNN 시작 (삭제 시 이 줄 제거) ──────────────
        _t0 = time.perf_counter()
        try:
            output = self._recommender.zone_recommend(image_path=tmp_path, show_plot=False, is_rtl=is_rtl, radius_rel=ZONE_RADIUS_REL, min_matches=ZONE_MIN_MATCHES)
        finally:
            os.unlink(tmp_path)
        # ── [TIMING] 이미지 분석 + KNN 종료 (삭제 시 이 줄 제거) ──────────────
        print(f"[TIMING] 이미지 분석 + KNN 검색  : {time.perf_counter() - _t0:.2f}s")

        results = output["results"]
        if results.empty:
            raise LookupError("유사 장면을 찾지 못했습니다.")

        top   = results.iloc[0]
        query = output["query"]

        action_type = top["type_name"]

        # start = 실제 이미지에서 감지된 공 위치
        ball_pos = query["ball_pos"]
        start = {"x": round(float(ball_pos[0]), 2), "y": round(float(ball_pos[1]), 2)}

        # end = KNN 장면의 (carrier → end) 상대 벡터를 쿼리 공 위치에 적용
        _SB_W, _SB_H = 120.0, 80.0
        if "end_x" in top.index and "carrier_x" in top.index:
            knn_dx = float(top["end_x"]) - float(top["carrier_x"])
            knn_dy = float(top["end_y"]) - float(top["carrier_y"])
            raw_ex = float(ball_pos[0]) + knn_dx
            raw_ey = float(ball_pos[1]) + knn_dy
            end = {
                "x": round(max(0.0, min(_SB_W, raw_ex)), 2),
                "y": round(max(0.0, min(_SB_H, raw_ey)), 2),
            }
        else:
            end = None

        print(f"[RecommendService] type={action_type}")
        print(f"  start (query ball)         : {start}")
        print(f"  KNN carrier→end offset     : ({knn_dx:.2f}, {knn_dy:.2f})" if end else "  end: None")
        print(f"  end   (query + offset)     : {end}")

        # ── [DEBUG] top-k top-view 시각화 (배포 시 아래 3줄 삭제) ────────────
        _debug_visualize_topk(results, ball_pos, _DEBUG_VIZ_DIR)
        # ── [DEBUG] 끝 ──────────────────────────────────────────────────────

        # RTL 요청이면 LTR로 뒤집힌 좌표를 다시 원본 RTL 공간으로 복원
        # (호모그래피 H는 원본 RTL 이미지 기준이므로 픽셀 변환에 RTL 좌표가 필요)
        if is_rtl:
            start = {"x": round(_SB_W - start["x"], 2), "y": round(_SB_H - start["y"], 2)}
            if end is not None:
                end = {"x": round(_SB_W - end["x"], 2), "y": round(_SB_H - end["y"], 2)}
            print(f"  [RTL 복원] start={start}  end={end}")

        # ── [TIMING] 픽셀 역변환 시작 (삭제 시 이 줄 제거) ────────────────────
        _t0 = time.perf_counter()
        H            = output["topview_result"]["homography"]
        image_shape  = output["topview_result"]["image_shape"]
        start_pixel  = TopViewAnalyzer.sb_to_pixel(start["x"], start["y"], H, image_shape)
        end_pixel    = TopViewAnalyzer.sb_to_pixel(end["x"], end["y"], H, image_shape) if end is not None else None
        # ── [TIMING] 픽셀 역변환 종료 (삭제 시 이 줄 제거) ────────────────────
        print(f"[TIMING] 픽셀 역변환              : {time.perf_counter() - _t0:.2f}s")

        print(f"  start_pixel : {start_pixel}")
        print(f"  end_pixel   : {end_pixel}")

        # ── [TIMING] LLM 통합 요청 시작 (삭제 시 이 줄 제거) ─────────────────
        _t0 = time.perf_counter()
        situation, message = self._llm.generate(query, action_type, start, end)
        # ── [TIMING] LLM 통합 요청 종료 (삭제 시 이 줄 제거) ─────────────────
        print(f"[TIMING] LLM 통합 요청 (situation+message) : {time.perf_counter() - _t0:.2f}s")

        # ── [TIMING] 전체 종료 (삭제 시 이 줄 제거) ───────────────────────────
        print(f"[TIMING] 전체 파이프라인 총 소요시간 : {time.perf_counter() - _t_total:.2f}s")

        response = {
            "situation": situation,
            "playGuide": {
                "type":         action_type,
                "start":        start,
                "end":          end,
                "start_pixel":  start_pixel,
                "end_pixel":    end_pixel,
                "message":      message,
            },
        }

        print("[RecommendService] 최종 응답:")
        print(json.dumps(response, ensure_ascii=False, indent=2))

        return response

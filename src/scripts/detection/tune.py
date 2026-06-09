"""
YOLOv8 Bayesian 최적화 하이퍼파라미터 튜닝 스크립트

전략:
    1. yolov8s (경량 모델) + TPE Bayesian 최적화로 핵심 파라미터 탐색
    2. 찾은 최적 파라미터를 yolov8m (대형 모델) 에 적용해 최종 학습

시간 예측:
    탐색: N_TRIALS × TUNE_EPOCHS × ~1h(yolov8s 기준)
    최종: FINAL_EPOCHS × ~3h(yolov8m 기준)

실행 방법:
    pip install optuna
    python -m src.scripts.detection.tune

결과:
    - 최적 파라미터를 콘솔에 출력
    - runs/detection_tuning/ 에 각 trial 결과 저장
    - best config 를 models/detection/best_tune_config.json 으로 저장
    - 최종 모델은 models/detection/soccana_detection_v2_tuned.pt 로 저장
"""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import optuna
from ultralytics import YOLO

from src.modeling.detection import DetectionConfig

# ── 설정 ──────────────────────────────────────────────────────────────
DATASET_YAML = str(ROOT / "data/detection/external/detection_Soccana/V1/data.yaml")
MODEL_DIR    = str(ROOT / "models/detection")
RESULT_DIR   = str(ROOT / "runs/detection_tuning")
STORAGE_PATH = str(ROOT / "runs/detection_tuning/optuna_study.db")  # 재시작 시 이어서 진행
STUDY_NAME   = "soccana_detection_tune"

SEARCH_MODEL = "yolov8s.pt"   # 탐색용 경량 모델 (~1h/trial)
FINAL_MODEL  = "yolov8m.pt"   # 최종 학습용 대형 모델

N_TRIALS     = 10             # Bayesian 탐색 횟수 (TPE라 랜덤 20번보다 효과적)
TUNE_EPOCHS  = 10             # 탐색 trial당 에포크
FINAL_EPOCHS = 50             # 최종 학습 에포크
DEVICE       = 0              # GPU 번호 (CPU면 "cpu")

# 핵심 4개 파라미터만 탐색 (나머지는 YOLO 기본값 사용)
# lr0, momentum, weight_decay: 수렴 품질에 가장 큰 영향
# mosaic: 축구 데이터 특성상 augmentation 효과가 큼
SEARCH_SPACE = {
    "lr0":          ("float_log", 1e-4,  1e-2),
    "momentum":     ("float",     0.85,  0.98),
    "weight_decay": ("float_log", 1e-5,  1e-3),
    "mosaic":       ("float",     0.5,   1.0),
}


def objective(trial: optuna.Trial) -> float:
    """단일 trial: 파라미터 샘플링 → yolov8s 학습 → mAP50 반환."""
    params = {}
    for name, (kind, low, high) in SEARCH_SPACE.items():
        if kind == "float_log":
            params[name] = trial.suggest_float(name, low, high, log=True)
        elif kind == "float":
            params[name] = trial.suggest_float(name, low, high)
        elif kind == "int":
            params[name] = trial.suggest_int(name, int(low), int(high))

    model = YOLO(SEARCH_MODEL)
    results = model.train(
        data=DATASET_YAML,
        epochs=TUNE_EPOCHS,
        batch=16,
        device=DEVICE,
        optimizer="AdamW",
        project=RESULT_DIR,
        name=f"trial_{trial.number}",
        verbose=False,
        cls=3.0,   # Ball(1개/프레임) vs Player(22개/프레임) 불균형 보정
        **params,
    )

    map50 = results.results_dict.get("metrics/mAP50(B)", 0.0)
    return map50


def run():
    print("=" * 60)
    print("  YOLOv8 Bayesian 하이퍼파라미터 최적화")
    print(f"  탐색 모델  : {SEARCH_MODEL}  ({N_TRIALS} trials × {TUNE_EPOCHS} epochs)")
    print(f"  최종 모델  : {FINAL_MODEL}  ({FINAL_EPOCHS} epochs)")
    print(f"  탐색 파라미터: {list(SEARCH_SPACE.keys())}")
    print("=" * 60)

    t0 = time.time()

    Path(RESULT_DIR).mkdir(parents=True, exist_ok=True)
    storage = optuna.storages.RDBStorage(f"sqlite:///{STORAGE_PATH}")
    study = optuna.create_study(
        study_name=STUDY_NAME,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),       # Bayesian 최적화
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=3),
        storage=storage,
        load_if_exists=True,   # 기존 study가 있으면 이어서 진행
    )

    done = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    remaining = N_TRIALS - done
    print(f"  완료된 trials : {done} / {N_TRIALS}  (남은 횟수: {remaining})")

    if remaining <= 0:
        print("  모든 trial 완료. 최적 파라미터로 최종 학습만 진행합니다.")
    else:
        study.optimize(objective, n_trials=remaining, show_progress_bar=True)

    elapsed = time.time() - t0
    best = study.best_trial

    print("\n" + "=" * 60)
    print(f"  탐색 완료  ({elapsed/60:.1f}분 소요)")
    print(f"  Best mAP50 : {best.value:.4f}  (trial #{best.number})")
    print("  Best params:")
    for k, v in best.params.items():
        print(f"    {k:<18}: {v}")
    print("=" * 60)

    # ── 최적 파라미터로 yolov8m 최종 학습 ────────────────────────────
    print(f"\n최적 파라미터로 최종 학습 시작  ({FINAL_MODEL}, epochs={FINAL_EPOCHS}) ...")
    best_config = DetectionConfig(
        model_type=FINAL_MODEL,
        yolo_params={
            "epochs": FINAL_EPOCHS,
            "batch": 16,
            "device": DEVICE,
            "optimizer": "AdamW",
            **best.params,
        },
        project_name="runs",
        run_name="football_players_Soccana_yolov8m_tuned",
    )

    config_path = str(Path(MODEL_DIR) / "best_tune_config.json")
    Path(MODEL_DIR).mkdir(parents=True, exist_ok=True)
    best_config.save(config_path)
    print(f"Best config 저장 완료: {config_path}")

    from src.modeling.detection import DetectionModel
    t1 = time.time()
    model = DetectionModel(model_dir=MODEL_DIR, config=best_config)
    model.train(dataset_yaml=DATASET_YAML)
    final_elapsed = time.time() - t1

    print(f"\n최종 학습 완료 ({final_elapsed/60:.1f}분 소요)")
    model.save(name="soccana_detection_v2_tuned")
    print("모델 저장 완료: soccana_detection_v2_tuned.pt")

    # ── 시간 요약 ──────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  시간 요약")
    print(f"  Bayesian 탐색  : {elapsed/60:.1f}분  ({N_TRIALS} trials × {TUNE_EPOCHS} epochs, {SEARCH_MODEL})")
    print(f"  최종 학습      : {final_elapsed/60:.1f}분  ({FINAL_EPOCHS} epochs, {FINAL_MODEL})")
    print(f"  총 소요 시간   : {(elapsed+final_elapsed)/60:.1f}분")
    print("=" * 60)


if __name__ == "__main__":
    run()

"""
YOLO .pt 모델을 TensorFlow.js 포맷으로 변환하는 스크립트

변환 순서:
    1. .pt (YOLO)  →  TensorFlow SavedModel  (Ultralytics 내장 익스포트)
    2. SavedModel  →  TensorFlow.js          (tensorflowjs Python API)

실행 방법:
    python -m src.scripts.detection.export_tfjs
    python -m src.scripts.detection.export_tfjs --model soccana_detection_v1.pt
"""

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

# ── 설정 ──────────────────────────────────────────────────────────────

MODEL_DIR  = ROOT / "models/detection"
OUTPUT_DIR = ROOT / "models/detection/tfjs"

# 변환할 모델 파일명 (models/detection/ 기준)
MODEL_NAME = "soccana_detection_v2_tuned.pt"

# ── 실행 ──────────────────────────────────────────────────────────────

def run(model_name: str = MODEL_NAME) -> None:
    model_path = MODEL_DIR / model_name
    stem       = Path(model_name).stem          # e.g. soccana_detection_v2_tuned

    # Ultralytics 는 <stem>_saved_model/ 을 .pt 와 같은 디렉토리에 생성함
    saved_model_dir = MODEL_DIR / f"{stem}_saved_model"
    tfjs_dir        = OUTPUT_DIR / stem

    # ── Step 1. 모델 파일 확인 ────────────────────────────────────────
    print("\n[Step 1] 모델 파일 확인")
    if not model_path.exists():
        raise FileNotFoundError(f".pt 파일을 찾을 수 없습니다: {model_path}")
    print(f"  입력 모델  : {model_path}")
    print(f"  SavedModel : {saved_model_dir}")
    print(f"  TFJS 출력  : {tfjs_dir}")

    # ── Step 2. YOLO .pt → TensorFlow SavedModel ─────────────────────
    print("\n[Step 2] YOLO .pt → TensorFlow SavedModel 변환")
    if saved_model_dir.exists():
        shutil.rmtree(saved_model_dir)

    from ultralytics import YOLO
    yolo = YOLO(str(model_path))
    yolo.export(format="saved_model", nms=True)

    if not saved_model_dir.exists():
        raise RuntimeError(f"SavedModel 생성 실패: {saved_model_dir}")
    print(f"  완료 → {saved_model_dir}")

    # ── Step 3. SavedModel → TensorFlow.js ───────────────────────────
    print("\n[Step 3] TensorFlow SavedModel → TensorFlow.js 변환")
    if tfjs_dir.exists():
        shutil.rmtree(tfjs_dir)
    tfjs_dir.mkdir(parents=True, exist_ok=True)

    from tensorflowjs.converters.tf_saved_model_conversion_v2 import convert_tf_saved_model
    convert_tf_saved_model(
        saved_model_dir=str(saved_model_dir),
        output_dir=str(tfjs_dir),
        signature_def="serving_default",
        saved_model_tags="serve",
        quantization_dtype_map=None,
    )
    print(f"  완료 → {tfjs_dir}")

    # ── 완료 요약 ─────────────────────────────────────────────────────
    print("\n" + "="*55)
    print("  변환 완료!")
    print(f"  SavedModel : {saved_model_dir}")
    print(f"  TFJS       : {tfjs_dir}")
    print("="*55)
    print("\n  TensorFlow.js 에서 로드하는 방법:")
    print(f"    const model = await tf.loadGraphModel(")
    print(f"      '<서버경로>/{stem}/model.json'")
    print(f"    );")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLO .pt → TensorFlow.js 변환")
    parser.add_argument(
        "--model",
        default=MODEL_NAME,
        help=f"변환할 모델 파일명 (models/detection/ 기준, 기본값: {MODEL_NAME})",
    )
    args = parser.parse_args()
    run(model_name=args.model)

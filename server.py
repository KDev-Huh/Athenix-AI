"""
server.py — Athenix AI uvicorn entry point (macOS Apple Silicon safe)
======================================================================
IMPORTANT: env vars that affect C-level libraries (OMP, Objective-C runtime)
MUST be set via os.environ BEFORE any C-extension is imported (torch, cv2,
numpy).  Loading them from .env is too late — the OMP/libiomp5 runtime
initialises when the first import of those packages occurs.

This file sets those vars first, then disables ultralytics background threads,
then launches uvicorn programmatically.
"""

# ── 1. macOS / OMP safety vars — MUST be first, before any C-extension ───────
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES")

# Disable ultralytics telemetry / hub sync at the env level as well
# (belt-and-suspenders alongside ~/.config/Ultralytics/settings.json)
os.environ.setdefault("YOLO_VERBOSE", "False")
os.environ.setdefault("ULTRALYTICS_OFFLINE", "1")

# ── 2. Standard library imports only ─────────────────────────────────────────
import sys
import logging

# ── 3. Limit PyTorch inter-op threads to avoid MPS/OMP thread collisions ─────
# Must be called before torch spawns its thread pool.
# We do it via a deferred import so the env vars above are already in place.
try:
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    if "ATHENIX_DEVICE" not in os.environ:
        if torch.backends.mps.is_available():
            os.environ["ATHENIX_DEVICE"] = "mps"
        elif torch.cuda.is_available():
            os.environ["ATHENIX_DEVICE"] = "cuda"
        else:
            os.environ["ATHENIX_DEVICE"] = "cpu"

    logging.getLogger(__name__).info(
        f"device={os.environ['ATHENIX_DEVICE']}  num_threads=1"
    )
except Exception:
    os.environ.setdefault("ATHENIX_DEVICE", "cpu")

# ── 4. Disable ultralytics hub / telemetry at the Python level ───────────────
try:
    # ultralytics reads its settings from ~/.config/Ultralytics/settings.json
    # but also exposes a settings object we can patch at runtime.
    from ultralytics.utils import SETTINGS
    SETTINGS.update({
        "sync":        False,
        "hub":         False,
        "clearml":     False,
        "comet":       False,
        "mlflow":      False,
        "neptune":     False,
        "raytune":     False,
        "tensorboard": False,
        "wandb":       False,
    })
    logging.getLogger(__name__).info("Ultralytics telemetry disabled via SETTINGS patch")
except Exception as e:
    logging.getLogger(__name__).warning(f"Could not patch ultralytics SETTINGS: {e}")

# ── 5. Launch uvicorn ─────────────────────────────────────────────────────────
import uvicorn

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=8000,
        # Use the plain asyncio loop and h11 HTTP impl — avoids uvloop/httptools
        # thread interactions that can trigger macOS ObjC runtime crashes.
        loop="asyncio",
        http="h11",
        # Single worker — multiple workers fork the process which triggers
        # OBJC_DISABLE_INITIALIZE_FORK_SAFETY issues on macOS.
        workers=1,
        reload=False,
    )

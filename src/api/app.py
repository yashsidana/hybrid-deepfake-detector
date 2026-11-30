"""
FastAPI backend for the Hybrid Deepfake Detector research pipeline.

Exposes:
  GET  /health   - lightweight liveness endpoint
  GET  /status   - dynamic checkpoint readiness & architecture info (no hardcoded flags)
  GET  /metrics  - reads saved evaluation/ablation artifacts when present (no fabricated metrics)
  POST /predict  - uploads a video clip, validates, runs full hybrid inference, cleans temp file
"""

import json
import math
import os
from pathlib import Path
import tempfile

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import torch

from src.api.inference import get_pipeline_status, predict_video
from src.config import load_config, resolve_path
from src.modeling.checkpoint_loader import (
    CheckpointCompatibilityError,
    ModelArtifactMissingError,
)


def _sanitize_json(obj):
    """Replace non-finite float values (NaN/Inf) with None for RFC-compliant JSON serialization."""
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj

ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
_UPLOAD_CHUNK_BYTES = 1024 * 1024

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_DIST_DIR = _REPO_ROOT / "frontend" / "dist"
_INDEX_HTML = _DIST_DIR / "index.html"

app = FastAPI(title="Hybrid Deepfake Detector")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if (_DIST_DIR / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=_DIST_DIR / "assets"), name="assets")


@app.get("/health")
def health():
    """Lightweight health check endpoint."""
    cfg = load_config()
    return {
        "status": "ok",
        "version": cfg.get("project", {}).get("version", "1.0.0"),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }


@app.get("/status")
def status():
    """Report actual artifact readiness and architecture metadata."""
    cfg = load_config()
    artifact_status = get_pipeline_status()
    temp_cfg = cfg.get("models", {}).get("temporal", {})
    fusion_cfg = cfg.get("models", {}).get("fusion", {})

    ready = artifact_status["ready"]
    stages = artifact_status["stages"]
    missing = artifact_status["missing_artifacts"]

    if ready:
        message = "All trained checkpoints and fusion artifacts are present and ready for inference."
        error_code = None
    else:
        missing_stages = [name for name, present in stages.items() if not present]
        message = (
            f"Model artifact file(s) missing for stage(s): {', '.join(missing_stages)}. "
            "Check the configured checkpoint paths before running inference."
        )
        error_code = "MODEL_ARTIFACT_MISSING"

    return {
        "ready": ready,
        "error_code": error_code,
        "stages": stages,
        "missing_artifacts": missing,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "version": cfg.get("project", {}).get("version", "1.0.0"),
        "architecture": {
            "semantic": f"EfficientNet-B0 ({cfg.get('models', {}).get('semantic', {}).get('features_dim', 256)}-D)",
            "temporal": (
                f"ResNet-18 + {temp_cfg.get('lstm_num_layers', 1)}-layer "
                f"{'BiLSTM' if temp_cfg.get('bidirectional', False) else 'LSTM'} "
                f"({temp_cfg.get('features_dim', 256)}-D)"
            ),
            "forensic": f"Handcrafted SRM + LBP/Texture + Landmark Motion + rPPG ({cfg.get('models', {}).get('forensic', {}).get('total_dim', 63)}-D)",
            "fusion": (
                f"{fusion_cfg.get('expected_base_dim', 575)}-D base + 1-D Ledoit-Wolf Mahalanobis -> "
                f"{fusion_cfg.get('expected_fused_dim', 576)}-D RBF-SVM"
            ),
        },
        "message": message,
    }


@app.get("/metrics")
def metrics():
    """Return saved held-out evaluation and ablation reports without fabricating fallbacks."""
    cfg = load_config()
    eval_cfg = cfg.get("evaluation", {})
    eval_path = resolve_path(
        eval_cfg.get("evaluation_report_path", "saved_models/test_fusion_evaluation_report.json")
    )
    ablation_path = resolve_path(
        eval_cfg.get("ablation_report_path", "saved_models/ablation_report.json")
    )

    report = None
    if os.path.isfile(eval_path):
        with open(eval_path, "r", encoding="utf-8") as f:
            report = json.load(f)

    ablation = None
    if os.path.isfile(ablation_path):
        with open(ablation_path, "r", encoding="utf-8") as f:
            ablation = json.load(f)

    if report is None:
        return {
            "ready": False,
            "error_code": "METRICS_NOT_AVAILABLE",
            "report": None,
            "ablation": ablation,
            "message": (
                f"No saved evaluation report found at {eval_path}. "
                "Run `python -m src.modeling.test_fusion` to generate real evaluation metrics."
            ),
        }

    return {
        "ready": True,
        "error_code": None,
        "report": report,
        "ablation": ablation,
        "message": None,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """Upload a video clip and run the hybrid research inference pipeline."""
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail={
                "error_code": "UNSUPPORTED_FILE_TYPE",
                "detail": (
                    f"Unsupported file type '{ext or '(none)'}'. "
                    f"Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
                ),
            },
        )

    # Check readiness before saving large files unnecessarily when artifacts are absent
    artifact_status = get_pipeline_status()
    if not artifact_status["ready"]:
        return JSONResponse(
            status_code=503,
            content={
                "error_code": "MODEL_ARTIFACT_MISSING",
                "detail": (
                    "Missing required trained model artifact(s): "
                    + ", ".join(artifact_status["missing_artifacts"])
                ),
                "missing_artifacts": artifact_status["missing_artifacts"],
                "stages": artifact_status["stages"],
            },
        )

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp_path = tmp.name
            size = 0
            while chunk := await file.read(_UPLOAD_CHUNK_BYTES):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail={
                            "error_code": "FILE_TOO_LARGE",
                            "detail": f"File exceeds limit of {MAX_UPLOAD_BYTES // (1024 * 1024)}MB.",
                        },
                    )
                tmp.write(chunk)

        if size == 0:
            raise HTTPException(
                status_code=400,
                detail={"error_code": "EMPTY_FILE", "detail": "Uploaded file is empty."},
            )

        try:
            result = predict_video(tmp_path)
        except ModelArtifactMissingError as exc:
            return JSONResponse(
                status_code=503,
                content={
                    "error_code": exc.error_code,
                    "detail": str(exc),
                    "missing_artifacts": exc.missing_artifacts,
                    "stages": exc.stages,
                },
            )
        except CheckpointCompatibilityError as exc:
            return JSONResponse(
                status_code=500,
                content={
                    "error_code": exc.error_code,
                    "detail": str(exc),
                },
            )
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(
                status_code=400,
                detail={"error_code": "INVALID_VIDEO", "detail": str(exc)},
            )
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail={"error_code": "INFERENCE_FAILED", "detail": f"Inference failed: {exc}"},
            )

        return JSONResponse(_sanitize_json(result))
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


@app.get("/{full_path:path}")
def spa_fallback(full_path: str):
    """Serve built React SPA index.html for client-side routes."""
    if not _INDEX_HTML.exists():
        raise HTTPException(
            status_code=503,
            detail="Frontend build not found at frontend/dist/index.html. Run `npm run build` in frontend/.",
        )
    return FileResponse(_INDEX_HTML)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))

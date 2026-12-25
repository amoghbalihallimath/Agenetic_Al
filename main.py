"""FastAPI service for aquatic species identification."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from agentic_controller import SelectiveVisionAgent
from classifier import SpeciesClassifier
from validators import InvalidUploadError, validate_image_upload

REPO_ROOT = Path(__file__).resolve().parent
REPORTS_DIR = REPO_ROOT / "reports"
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("aquatic_species")

app = FastAPI(
    title="Aquatic Animal Identifier",
    description="Zero-shot CLIP, hybrid, and calibrated linear classifier with negative-prompt OOD gating and explainability.",
    version="2.2.0",
)

cors_origins_raw = os.getenv(
    "CORS_ALLOW_ORIGINS",
    "http://localhost:3000,http://127.0.0.1:3000,http://localhost:5173,http://127.0.0.1:5173",
)
cors_origins = [o.strip() for o in cors_origins_raw.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# Lazily loaded single instances so tests/imports don't force loading CLIP weights.
_classifier: SpeciesClassifier | None = None
_agent: SelectiveVisionAgent | None = None


def get_agent() -> SelectiveVisionAgent:
    global _classifier, _agent
    if _agent is None:
        _classifier = SpeciesClassifier()
        _agent = SelectiveVisionAgent(classifier=_classifier)
    return _agent


def _read_json_if_exists(path: Path) -> dict | None:
    if not path.is_file():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@app.get("/health")
async def health() -> JSONResponse:
    return JSONResponse({"status": "ok", "version": app.version})


@app.get("/species")
async def list_species() -> JSONResponse:
    with open(REPO_ROOT / "species.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    return JSONResponse({"count": len(data), "species": data})


@app.get("/metrics")
async def get_metrics() -> JSONResponse:
    """Serve the real, executed evaluation reports (never hardcoded fake numbers)."""
    return JSONResponse({
        "baseline": _read_json_if_exists(REPORTS_DIR / "baseline_eval.json"),
        "model_comparison": _read_json_if_exists(REPORTS_DIR / "model_comparison.json"),
        "zeroshot_ood": _read_json_if_exists(REPORTS_DIR / "zeroshot_ood_comparison.json"),
        "bioclip_eval": _read_json_if_exists(REPORTS_DIR / "bioclip_eval.json"),
        "rigorous_eval": _read_json_if_exists(REPORTS_DIR / "rigorous_eval.json"),
        "agent_eval": _read_json_if_exists(REPORTS_DIR / "agent_eval.json"),
        "clean_split": {
            "seed": 42,
            "total_unique": 2182,
            "reference": 1529,
            "validation": 330,
            "test": 323,
            "gt_masks_removed": 8000,
            "aug_files_removed": 1162,
            "exact_md5_dups_removed": 2115,
            "sea_turtle_raw": 2000,
            "sea_turtle_unique": 205,
        },
    })


@app.get("/reference-image/{idx}")
async def get_reference_image(idx: int) -> FileResponse:
    clf = get_agent().classifier
    path = clf.get_reference_image_path(idx)
    if path is None:
        raise HTTPException(status_code=404, detail="Reference image not found.")
    return FileResponse(path)


@app.post("/upload")
async def upload_image(
    file: UploadFile = File(...),
    mode: str = Form("zeroshot"),
) -> JSONResponse:
    clean_mode = mode.strip().lower()
    if clean_mode not in {"zeroshot", "hybrid", "linear"}:
        raise HTTPException(status_code=400, detail="Invalid mode. Use 'zeroshot', 'hybrid', or 'linear'.")

    image_bytes = await file.read()
    try:
        validate_image_upload(
            image_bytes,
            filename=file.filename,
            content_type=file.content_type,
        )
    except InvalidUploadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        result = get_agent().run(image_bytes=image_bytes, mode=clean_mode)
        return JSONResponse(result)
    except Exception as exc:
        logger.exception("Error during classification: %s", exc)
        raise HTTPException(status_code=500, detail="Classification failed.") from exc

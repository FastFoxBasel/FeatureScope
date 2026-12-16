"""FastAPI native-ONNX inference & UMAP sprite server for FeatureScope.

Run locally:
    uvicorn digitscope.server:app --host 0.0.0.0 --port 8000

Or via Docker (defaults to $PORT or 7860 for Hugging Face Spaces / Render / Railway):
    uvicorn digitscope.server:app --host 0.0.0.0 --port ${PORT:-7860}
"""

from __future__ import annotations

import base64
import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = Path(os.environ.get("FEATURESCOPE_WEB_DIR", str(REPO_ROOT / "web")))
MODELS_DIR = WEB_DIR / "models"

MODEL_FILES: dict[str, dict[str, str]] = {
    "digits": {
        "baseline": "baseline.onnx",
        "hardened": "hardened_glassbox.onnx",
    },
    "fashion": {
        "baseline": "fashion_baseline.onnx",
        "hardened": "fashion_glassbox.onnx",
    },
}


def _create_ort_session(path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    cpu_cnt = os.cpu_count() or 4
    opts.intra_op_num_threads = max(1, min(8, cpu_cnt))
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def _softmax_batch(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return (exp / np.sum(exp, axis=-1, keepdims=True)).astype(np.float32)


def _arr_to_b64(arr: np.ndarray) -> str:
    c = np.ascontiguousarray(arr, dtype="<f4")
    return base64.b64encode(c.tobytes()).decode("ascii")


def _b64_to_f32(b64_str: str, expected_floats: int) -> np.ndarray:
    try:
        raw = base64.b64decode(b64_str, validate=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 payload: {exc}") from exc
    expected_bytes = expected_floats * 4
    if len(raw) != expected_bytes:
        raise HTTPException(
            status_code=400,
            detail=f"Expected {expected_bytes} bytes ({expected_floats} float32s), got {len(raw)}",
        )
    return np.frombuffer(raw, dtype="<f4").copy()


def _resolve_sprite_meta_path(mode: str) -> Path:
    dense = MODELS_DIR / f"umap_dense_{mode}.json"
    if dense.exists():
        return dense
    std = MODELS_DIR / f"umap_sprites_{mode}.json"
    if std.exists():
        return std
    raise HTTPException(status_code=404, detail=f"UMAP sprite metadata not found for mode '{mode}'")


def _resolve_sprite_sheet_path(mode: str) -> Path:
    dense = MODELS_DIR / f"umap_dense_{mode}.png"
    if dense.exists():
        return dense
    std = MODELS_DIR / f"umap_sprites_{mode}.png"
    if std.exists():
        return std
    raise HTTPException(status_code=404, detail=f"UMAP sprite sheet not found for mode '{mode}'")


def _read_umap_dense_summary() -> dict[str, dict[str, int]]:
    summary: dict[str, dict[str, int]] = {}
    for mode in ("digits", "fashion"):
        for candidate in (
            MODELS_DIR / f"umap_dense_{mode}.json",
            MODELS_DIR / f"umap_sprites_{mode}.json",
        ):
            if candidate.exists():
                try:
                    data = json.loads(candidate.read_text(encoding="utf-8"))
                    summary[mode] = {
                        "count": int(data.get("count", 0)),
                        "per_class": int(data.get("per_class", 0)),
                    }
                except Exception:
                    summary[mode] = {"count": 0, "per_class": 0}
                break
        else:
            summary[mode] = {"count": 0, "per_class": 0}
    return summary


class InferRequest(BaseModel):
    mode: Literal["digits", "fashion"]
    batch: int = Field(..., ge=1, le=32)
    input_b64: str


class OcclusionRequest(BaseModel):
    mode: Literal["digits", "fashion"]
    input_b64: str
    target_class: int = Field(..., ge=0, le=9)
    base_win_prob: float


def _load_sessions_into(state) -> None:
    sessions: dict[str, dict[str, ort.InferenceSession]] = {}
    errors: dict[str, str] = {}
    for mode, files in MODEL_FILES.items():
        sessions[mode] = {}
        for kind, fname in files.items():
            fpath = MODELS_DIR / fname
            if not fpath.exists():
                errors[f"{mode}.{kind}"] = f"Missing model file: {fpath}"
                continue
            try:
                sessions[mode][kind] = _create_ort_session(fpath)
            except Exception as exc:
                errors[f"{mode}.{kind}"] = f"Failed to load {fpath}: {exc}"
    state.sessions = sessions
    state.load_errors = errors
    state.umap_dense = _read_umap_dense_summary()


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_sessions_into(app.state)
    yield
    app.state.sessions = {}


app = FastAPI(
    title="FeatureScope Native ONNX API",
    version="1.0.0",
    lifespan=lifespan,
)

cors_env = os.environ.get("FEATURESCOPE_CORS_ORIGINS", "*").strip()
allow_origins = [o.strip() for o in cors_env.split(",") if o.strip()] if cors_env else ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)
app.add_middleware(GZipMiddleware, minimum_size=1024)


def _get_sessions(mode: str) -> dict[str, ort.InferenceSession]:
    if not hasattr(app.state, "sessions"):
        _load_sessions_into(app.state)
    mode_map = app.state.sessions.get(mode)
    if not mode_map or ("baseline" not in mode_map and "hardened" not in mode_map):
        raise HTTPException(
            status_code=503,
            detail=f"Models for mode '{mode}' are not loaded: {getattr(app.state, 'load_errors', {})}",
        )
    return mode_map


@app.get("/api/health")
async def health() -> dict:
    if not hasattr(app.state, "sessions"):
        _load_sessions_into(app.state)
    sessions = app.state.sessions
    umap_dense = getattr(app.state, "umap_dense", _read_umap_dense_summary())
    return {
        "status": "ok",
        "backend": "fastapi-ort",
        "providers": ort.get_available_providers(),
        "models_loaded": {
            "digits": "baseline" in sessions.get("digits", {}) and "hardened" in sessions.get("digits", {}),
            "fashion": "baseline" in sessions.get("fashion", {}) and "hardened" in sessions.get("fashion", {}),
        },
        "umap_dense": umap_dense,
    }


@app.post("/api/infer")
async def infer(req: InferRequest) -> dict:
    mode_map = _get_sessions(req.mode)
    x = _b64_to_f32(req.input_b64, req.batch * 784).reshape(req.batch, 1, 28, 28)

    base_ms = 0.0
    hard_ms = 0.0
    baseline_logits_b64: str | None = None
    outputs_b64: dict[str, str] = {}

    base_sess = mode_map.get("baseline")
    if base_sess is not None:
        in_name = base_sess.get_inputs()[0].name
        t0 = time.perf_counter()
        base_out = base_sess.run(None, {in_name: x})
        base_ms = (time.perf_counter() - t0) * 1000.0
        baseline_logits_b64 = _arr_to_b64(np.asarray(base_out[0], dtype=np.float32))

    hard_sess = mode_map.get("hardened")
    if hard_sess is not None:
        in_name = hard_sess.get_inputs()[0].name
        out_names = [o.name for o in hard_sess.get_outputs()]
        t0 = time.perf_counter()
        hard_out = hard_sess.run(out_names, {in_name: x})
        hard_ms = (time.perf_counter() - t0) * 1000.0
        for name, val in zip(out_names, hard_out):
            outputs_b64[name] = _arr_to_b64(np.asarray(val, dtype=np.float32))

    return {
        "mode": req.mode,
        "batch": req.batch,
        "base_ms": round(base_ms, 3),
        "hard_ms": round(hard_ms, 3),
        "total_ms": round(base_ms + hard_ms, 3),
        "baseline_logits_b64": baseline_logits_b64,
        "outputs": outputs_b64,
    }


@app.post("/api/occlusion")
async def occlusion(req: OcclusionRequest) -> dict:
    mode_map = _get_sessions(req.mode)
    single = _b64_to_f32(req.input_b64, 784).reshape(28, 28)

    grid = 7
    patch = 4
    n = grid * grid  # 49 patches
    erase_val = np.float32(-0.4242) if req.mode == "digits" else np.float32(0.0)

    batch = np.broadcast_to(single[None, None, :, :], (n, 1, 28, 28)).copy()
    for p in range(n):
        gy = p // grid
        gx = p % grid
        batch[p, 0, gy * patch : (gy + 1) * patch, gx * patch : (gx + 1) * patch] = erase_val

    hard_sess = mode_map.get("hardened")
    base_sess = mode_map.get("baseline")

    t0 = time.perf_counter()
    if hard_sess is not None:
        in_name = hard_sess.get_inputs()[0].name
        probs = np.asarray(hard_sess.run(["calibrated_probs"], {in_name: batch})[0], dtype=np.float32)
    elif base_sess is not None:
        in_name = base_sess.get_inputs()[0].name
        logits = np.asarray(base_sess.run(None, {in_name: batch})[0], dtype=np.float32)
        probs = _softmax_batch(logits)
    else:
        raise HTTPException(status_code=503, detail=f"No active session for mode '{req.mode}'")
    ms = (time.perf_counter() - t0) * 1000.0

    drops = (float(req.base_win_prob) - probs[:, req.target_class]).astype(np.float32)
    return {
        "mode": req.mode,
        "grid7": [round(float(v), 6) for v in drops],
        "ms": round(ms, 3),
    }


@app.get("/api/umap-sprites/{mode}/meta")
async def get_umap_sprites_meta(mode: Literal["digits", "fashion"]) -> FileResponse:
    path = _resolve_sprite_meta_path(mode)
    return FileResponse(
        path,
        media_type="application/json",
        headers={"Cache-Control": "public, max-age=3600"},
    )


@app.get("/api/umap-sprites/{mode}/sheet.png")
async def get_umap_sprites_sheet(mode: Literal["digits", "fashion"]) -> FileResponse:
    path = _resolve_sprite_sheet_path(mode)
    return FileResponse(
        path,
        media_type="image/png",
        headers={"Cache-Control": "public, max-age=3600"},
    )


if WEB_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")

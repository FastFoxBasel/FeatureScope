from __future__ import annotations

import base64

import numpy as np
from fastapi.testclient import TestClient

from digitscope.server import app


def _make_dummy_input_b64(batch: int = 1) -> str:
    arr = np.linspace(0.0, 1.0, batch * 784, dtype=np.float32)
    return base64.b64encode(arr.astype("<f4").tobytes()).decode("ascii")


def test_api_health() -> None:
    with TestClient(app) as client:
        resp = client.get("/api/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["backend"] == "fastapi-ort"
        assert data["models_loaded"]["digits"] is True
        assert data["models_loaded"]["fashion"] is True
        assert data["umap_dense"]["digits"]["count"] == 1000
        assert data["umap_dense"]["fashion"]["count"] == 1000


def test_api_infer_digits_and_fashion() -> None:
    with TestClient(app) as client:
        for mode in ("digits", "fashion"):
            resp = client.post(
                "/api/infer",
                json={
                    "mode": mode,
                    "batch": 2,
                    "input_b64": _make_dummy_input_b64(batch=2),
                },
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["mode"] == mode
            assert data["batch"] == 2
            assert data["baseline_logits_b64"]
            outputs = data["outputs"]
            for key in (
                "calibrated_probs",
                "umap_xy",
                "conv1_top8",
                "conv2_top8",
                "conv3_top8",
                "conv1_energy",
                "conv2_energy",
                "conv3_energy",
                "embedding",
            ):
                assert key in outputs
            cal_bytes = base64.b64decode(outputs["calibrated_probs"])
            cal = np.frombuffer(cal_bytes, dtype="<f4").reshape(2, 10)
            assert np.allclose(cal.sum(axis=1), 1.0, atol=1e-4)
            if mode == "fashion":
                assert "base_probs" in outputs
                assert "specialist_probs" in outputs
                assert "cascade_routed" in outputs


def test_api_occlusion_digits_and_fashion() -> None:
    with TestClient(app) as client:
        for mode in ("digits", "fashion"):
            resp = client.post(
                "/api/occlusion",
                json={
                    "mode": mode,
                    "input_b64": _make_dummy_input_b64(batch=1),
                    "target_class": 3,
                    "base_win_prob": 0.75,
                },
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["mode"] == mode
            assert len(data["grid7"]) == 49
            assert data["ms"] >= 0.0


def test_api_umap_dense_sprites() -> None:
    with TestClient(app) as client:
        for mode in ("digits", "fashion"):
            meta_resp = client.get(f"/api/umap-sprites/{mode}/meta")
            assert meta_resp.status_code == 200
            meta = meta_resp.json()
            assert meta["version"] >= 2
            assert meta["count"] == 1000
            assert meta["per_class"] == 100
            assert meta["cols"] == 40
            assert meta["rows"] == 25
            if meta["version"] >= 3:
                assert meta["emb_dim"] == (64 if mode == "digits" else 256)
                assert isinstance(meta.get("emb_i8_b64"), str) and len(meta["emb_i8_b64"]) > 1000
                assert isinstance(meta.get("centroids_i8_b64"), str) and len(meta["centroids_i8_b64"]) > 100

            img_resp = client.get(f"/api/umap-sprites/{mode}/sheet.png")
            assert img_resp.status_code == 200
            assert img_resp.headers["content-type"].startswith("image/png")
            assert img_resp.content[:8] == b"\x89PNG\r\n\x1a\n"

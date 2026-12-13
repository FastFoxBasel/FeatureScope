"""Tests for 3D Parametric UMAP generalization and exported JSON sidecars."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from digitscope.calibrate_and_umap import fit_parametric_umap
from digitscope.models import ParametricUMAPHead

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_parametric_umap_head_supports_2d_and_3d() -> None:
    x = torch.randn(8, 64)
    head_2d = ParametricUMAPHead(embedding_dim=64, hidden_dim=64)
    head_3d = ParametricUMAPHead(embedding_dim=64, hidden_dim=64, out_dim=3)
    assert head_2d(x).shape == (8, 2)
    assert head_3d(x).shape == (8, 3)


def test_fit_parametric_umap_3d_returns_finite_coords() -> None:
    torch.manual_seed(0)
    embs = torch.randn(40, 16)
    head, _ = fit_parametric_umap(embs, seed=7, n_components=3)
    with torch.no_grad():
        out = head(embs)
    assert out.shape == (40, 3)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize(
    ("filename", "expected_mode", "expected_dim"),
    [
        ("umap3d_digits.json", "digits", 64),
        ("umap3d_fashion.json", "fashion", 256),
    ],
)
def test_exported_umap3d_sidecar_schema_and_mlp_parity(
    filename: str, expected_mode: str, expected_dim: int
) -> None:
    path = REPO_ROOT / "web" / "models" / filename
    if not path.exists():
        pytest.skip(f"{path} not generated yet")

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["version"] == 1
    assert payload["mode"] == expected_mode
    assert payload["count"] == 10_000
    assert payload["embedding_dim"] == expected_dim
    assert len(payload["x"]) == 10_000
    assert len(payload["y"]) == 10_000
    assert len(payload["z"]) == 10_000
    assert all(math.isfinite(v) for v in payload["x"][:100])
    assert all(math.isfinite(v) for v in payload["y"][:100])
    assert all(math.isfinite(v) for v in payload["z"][:100])

    bounds = payload["bounds"]
    assert bounds["xmin"] < bounds["xmax"]
    assert bounds["ymin"] < bounds["ymax"]
    assert bounds["zmin"] < bounds["zmax"]

    head_json = payload["head"]
    hid = head_json["hidden_dim"]
    assert head_json["in_dim"] == expected_dim
    assert head_json["out_dim"] == 3
    assert len(head_json["w1"]) == hid * expected_dim
    assert len(head_json["b1"]) == hid
    assert len(head_json["w2"]) == hid * hid
    assert len(head_json["b2"]) == hid
    assert len(head_json["w3"]) == 3 * hid
    assert len(head_json["b3"]) == 3

    # Verify serialized MLP matches PyTorch forward pass
    head = ParametricUMAPHead(embedding_dim=expected_dim, hidden_dim=hid, out_dim=3)
    with torch.no_grad():
        head.net[0].weight.copy_(torch.tensor(head_json["w1"]).reshape(hid, expected_dim))
        head.net[0].bias.copy_(torch.tensor(head_json["b1"]))
        head.net[2].weight.copy_(torch.tensor(head_json["w2"]).reshape(hid, hid))
        head.net[2].bias.copy_(torch.tensor(head_json["b2"]))
        head.net[4].weight.copy_(torch.tensor(head_json["w3"]).reshape(3, hid))
        head.net[4].bias.copy_(torch.tensor(head_json["b3"]))

        sample = torch.linspace(-0.5, 0.5, expected_dim).unsqueeze(0)
        pt_out = head(sample).squeeze(0).numpy()

    w1 = np.array(head_json["w1"], dtype=np.float32).reshape(hid, expected_dim)
    b1 = np.array(head_json["b1"], dtype=np.float32)
    w2 = np.array(head_json["w2"], dtype=np.float32).reshape(hid, hid)
    b2 = np.array(head_json["b2"], dtype=np.float32)
    w3 = np.array(head_json["w3"], dtype=np.float32).reshape(3, hid)
    b3 = np.array(head_json["b3"], dtype=np.float32)

    x_np = sample.squeeze(0).numpy()
    h1 = np.maximum(0.0, w1 @ x_np + b1)
    h2 = np.maximum(0.0, w2 @ h1 + b2)
    np_out = w3 @ h2 + b3
    assert np.allclose(pt_out, np_out, atol=1e-5)


@pytest.mark.parametrize(
    ("json_name", "png_name", "expected_mode"),
    [
        ("umap_sprites_digits.json", "umap_sprites_digits.png", "digits"),
        ("umap_sprites_fashion.json", "umap_sprites_fashion.png", "fashion"),
    ],
)
def test_exported_umap_sprites_schema_and_png(
    json_name: str, png_name: str, expected_mode: str
) -> None:
    from PIL import Image

    json_path = REPO_ROOT / "web" / "models" / json_name
    png_path = REPO_ROOT / "web" / "models" / png_name
    if not json_path.exists() or not png_path.exists():
        pytest.skip(f"{json_path} or {png_path} not generated yet")

    meta = json.loads(json_path.read_text(encoding="utf-8"))
    assert meta["version"] == 1
    assert meta["mode"] == expected_mode
    assert meta["per_class"] == 20
    assert meta["count"] == 200
    assert meta["cols"] == 20
    assert meta["rows"] == 10
    assert meta["tile_size"] == 28
    assert len(meta["items"]) == 200

    class_counts = {c: 0 for c in range(10)}
    for item in meta["items"]:
        assert 0 <= item["t"] <= 9
        assert 0 <= item["p"] <= 9
        assert 0 <= item["col"] <= 19
        assert 0 <= item["row"] <= 9
        class_counts[item["t"]] += 1
        for k in ("x2", "y2", "x3", "y3", "z3"):
            assert math.isfinite(item[k])

    assert all(cnt == 20 for cnt in class_counts.values())

    with Image.open(png_path) as img:
        assert img.size == (560, 280)

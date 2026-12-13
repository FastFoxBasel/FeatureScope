"""Export standalone 3D Parametric UMAP sidecars for Digits and Fashion-MNIST.

Run:
    python -m digitscope.export_umap3d

Produces (without modifying existing ONNX graphs or 2D test atlases):
- web/models/umap3d_digits.json
- web/models/umap3d_fashion.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from digitscope.calibrate_and_umap import (
    DEFAULT_HARDENED_CKPT,
    _collect_all,
    fit_parametric_umap,
)
from digitscope.data import get_mnist_loaders, set_seed
from digitscope.fashion_models import load_fashion_cascade
from digitscope.fashion_pipeline import (
    DEFAULT_CASCADE_CKPT,
    _collect_large_cnn,
    get_fashion_loaders,
)
from digitscope.models import HardenedCNN, ParametricUMAPHead

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_UMAP3D_DIGITS = REPO_ROOT / "web" / "models" / "umap3d_digits.json"
DEFAULT_UMAP3D_FASHION = REPO_ROOT / "web" / "models" / "umap3d_fashion.json"


def _round_list(arr: np.ndarray, decimals: int = 4) -> list[float]:
    return [round(float(v), decimals) for v in arr.reshape(-1)]


def serialize_umap_head(head: ParametricUMAPHead) -> dict:
    """Serialize ``ParametricUMAPHead`` (Linear -> ReLU -> Linear -> ReLU -> Linear) to JSON."""
    l1, _, l2, _, l3 = head.net
    return {
        "in_dim": int(l1.in_features),
        "hidden_dim": int(l1.out_features),
        "out_dim": int(l3.out_features),
        "w1": _round_list(l1.weight.detach().cpu().numpy(), 4),
        "b1": _round_list(l1.bias.detach().cpu().numpy(), 4),
        "w2": _round_list(l2.weight.detach().cpu().numpy(), 4),
        "b2": _round_list(l2.bias.detach().cpu().numpy(), 4),
        "w3": _round_list(l3.weight.detach().cpu().numpy(), 4),
        "b3": _round_list(l3.bias.detach().cpu().numpy(), 4),
    }


def _build_sidecar_payload(
    *,
    mode: str,
    test_xyz: np.ndarray,
    head: ParametricUMAPHead,
    umap_r2: float,
) -> dict:
    bounds = {
        "xmin": round(float(np.percentile(test_xyz[:, 0], 0.5)), 3),
        "xmax": round(float(np.percentile(test_xyz[:, 0], 99.5)), 3),
        "ymin": round(float(np.percentile(test_xyz[:, 1], 0.5)), 3),
        "ymax": round(float(np.percentile(test_xyz[:, 1], 99.5)), 3),
        "zmin": round(float(np.percentile(test_xyz[:, 2], 0.5)), 3),
        "zmax": round(float(np.percentile(test_xyz[:, 2], 99.5)), 3),
    }
    return {
        "version": 1,
        "mode": mode,
        "count": int(test_xyz.shape[0]),
        "embedding_dim": int(head.net[0].in_features),
        "hidden_dim": int(head.net[0].out_features),
        "umap_r2": round(float(umap_r2), 4),
        "bounds": bounds,
        "x": _round_list(test_xyz[:, 0], 3),
        "y": _round_list(test_xyz[:, 1], 3),
        "z": _round_list(test_xyz[:, 2], 3),
        "head": serialize_umap_head(head),
    }


def export_digits_umap3d(
    *,
    hardened_ckpt: Path = DEFAULT_HARDENED_CKPT,
    output_path: Path = DEFAULT_UMAP3D_DIGITS,
    data_dir: Path = REPO_ROOT / "data",
    seed: int = 42,
) -> dict:
    """Fit 3D Parametric UMAP on MNIST validation embeddings and export 10k test sidecar."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(hardened_ckpt, map_location=device, weights_only=True)
    backbone = HardenedCNN().to(device)
    backbone.load_state_dict(ckpt["model_state_dict"])
    backbone.eval()

    loaders = get_mnist_loaders(data_dir=data_dir, batch_size=256, augment=False, seed=seed)
    _, val_embs, _, _, _, _ = _collect_all(backbone, loaders["val"], device)
    _, test_embs, _, _, _, _ = _collect_all(backbone, loaders["test"], device)

    head_3d, r2 = fit_parametric_umap(val_embs, seed=seed, n_components=3)
    with torch.no_grad():
        test_xyz = head_3d(test_embs).cpu().numpy()

    payload = _build_sidecar_payload(
        mode="digits",
        test_xyz=test_xyz,
        head=head_3d,
        umap_r2=r2,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    kb = output_path.stat().st_size / 1024.0
    print(f"Exported 3D Digits UMAP -> {output_path} ({kb:.1f} KB, count={payload['count']})")
    return payload


def export_fashion_umap3d(
    *,
    cascade_ckpt: Path = DEFAULT_CASCADE_CKPT,
    output_path: Path = DEFAULT_UMAP3D_FASHION,
    data_dir: Path | None = None,
    seed: int = 42,
) -> dict:
    """Fit 3D Parametric UMAP on Fashion-MNIST validation embeddings and export 10k test sidecar."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    base_model, _, _ = load_fashion_cascade(cascade_ckpt, device=device)
    loaders = get_fashion_loaders(data_dir=data_dir, batch_size=256, seed=seed)

    _, val_embs, _, _, _, _ = _collect_large_cnn(base_model, loaders["val"], device)
    _, test_embs, _, _, _, _ = _collect_large_cnn(base_model, loaders["test"], device)

    head_3d, r2 = fit_parametric_umap(val_embs, seed=seed, n_components=3)
    with torch.no_grad():
        test_xyz = head_3d(test_embs).cpu().numpy()

    payload = _build_sidecar_payload(
        mode="fashion",
        test_xyz=test_xyz,
        head=head_3d,
        umap_r2=r2,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    kb = output_path.stat().st_size / 1024.0
    print(f"Exported 3D Fashion UMAP -> {output_path} ({kb:.1f} KB, count={payload['count']})")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Export 3D Parametric UMAP sidecars for web.")
    parser.add_argument("--mode", choices=["all", "digits", "fashion"], default="all")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.mode in ("all", "digits"):
        export_digits_umap3d(seed=args.seed)
    if args.mode in ("all", "fashion"):
        export_fashion_umap3d(seed=args.seed)


if __name__ == "__main__":
    main()

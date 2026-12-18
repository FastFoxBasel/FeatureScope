"""Export 300-image (30/class) UMAP sprite sheets + metadata for Digits and Fashion-MNIST.

Run:
    python -m digitscope.export_umap_sprites

Produces:
- web/models/umap_sprites_digits.png   (840x280 grayscale 30x10 sprite grid)
- web/models/umap_sprites_digits.json  (300 sample coords in 2D & 3D)
- web/models/umap_sprites_fashion.png  (840x280 grayscale 30x10 sprite grid)
- web/models/umap_sprites_fashion.json (300 sample coords in 2D & 3D)
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from digitscope.data import get_mnist_loaders
from digitscope.fashion_pipeline import get_fashion_loaders

REPO_ROOT = Path(__file__).resolve().parents[2]
WEB_MODELS = REPO_ROOT / "web" / "models"


def _select_diverse_class_indices(
    coords5d: np.ndarray,
    true_labels: np.ndarray,
    pred_labels: np.ndarray,
    cls: int,
    per_class: int = 30,
) -> list[int]:
    """Select ``per_class`` spatially diverse indices for class ``cls`` via farthest-point sampling."""
    cls_mask = true_labels == cls
    cls_indices = np.where(cls_mask)[0]
    if len(cls_indices) == 0:
        return []

    correct_indices = cls_indices[pred_labels[cls_indices] == cls]
    mistake_indices = cls_indices[pred_labels[cls_indices] != cls]

    # Standardize 5D coordinates within this class so 2D and 3D distances contribute evenly
    pts = coords5d[cls_indices]
    mean = pts.mean(axis=0, keepdims=True)
    std = np.maximum(pts.std(axis=0, keepdims=True), 1e-4)
    norm_all = (coords5d - mean) / std

    selected: list[int] = []
    pool = correct_indices if len(correct_indices) > 0 else cls_indices

    # Start from the class medoid
    pool_pts = norm_all[pool]
    centroid = pool_pts.mean(axis=0, keepdims=True)
    medoid_pos = int(np.argmin(((pool_pts - centroid) ** 2).sum(axis=1)))
    first_idx = int(pool[medoid_pos])
    selected.append(first_idx)

    n_mistakes = min(max(3, per_class // 10), len(mistake_indices))
    target_correct = min(per_class - n_mistakes, len(pool))
    remaining = np.array([i for i in pool if i != first_idx], dtype=np.int64)

    if len(remaining) > 0 and len(selected) < target_correct:
        rem_pts = norm_all[remaining]
        min_d2 = ((rem_pts - norm_all[first_idx]) ** 2).sum(axis=1)
        while len(selected) < target_correct and len(remaining) > 0:
            best_pos = int(np.argmax(min_d2))
            chosen = int(remaining[best_pos])
            selected.append(chosen)
            remaining = np.delete(remaining, best_pos)
            min_d2 = np.delete(min_d2, best_pos)
            if len(remaining) > 0:
                d2_new = ((norm_all[remaining] - norm_all[chosen]) ** 2).sum(axis=1)
                min_d2 = np.minimum(min_d2, d2_new)

    if len(mistake_indices) > 0 and len(selected) < per_class:
        rem_mistakes = mistake_indices.copy()
        sel_pts = norm_all[selected]
        mis_pts = norm_all[rem_mistakes]
        min_d2 = ((mis_pts[:, None, :] - sel_pts[None, :, :]) ** 2).sum(axis=2).min(axis=1)
        while len(selected) < per_class and len(rem_mistakes) > 0:
            best_pos = int(np.argmax(min_d2))
            chosen = int(rem_mistakes[best_pos])
            selected.append(chosen)
            rem_mistakes = np.delete(rem_mistakes, best_pos)
            min_d2 = np.delete(min_d2, best_pos)
            if len(rem_mistakes) > 0:
                d2_new = ((norm_all[rem_mistakes] - norm_all[chosen]) ** 2).sum(axis=1)
                min_d2 = np.minimum(min_d2, d2_new)

    return selected[:per_class]


def _extract_test_uint8(loader) -> np.ndarray:
    """Return raw ``[N, 28, 28]`` uint8 test images in exact loader order."""
    ds = loader.dataset
    if hasattr(ds, "data"):
        arr = ds.data.numpy() if hasattr(ds.data, "numpy") else np.asarray(ds.data)
        return arr.astype(np.uint8)
    imgs = []
    for x, _ in loader:
        imgs.append((x.squeeze(1).numpy() * 255.0).clip(0, 255).astype(np.uint8))
    return np.concatenate(imgs, axis=0)


def export_sprites_for_mode(
    *,
    mode: str,
    atlas_2d_path: Path,
    umap_3d_path: Path,
    out_png: Path,
    out_json: Path,
    raw_imgs: np.ndarray,
    per_class: int = 30,
) -> dict:
    atlas_2d = json.loads(atlas_2d_path.read_text(encoding="utf-8"))
    umap_3d = json.loads(umap_3d_path.read_text(encoding="utf-8"))

    count = min(int(atlas_2d["count"]), int(umap_3d["count"]), len(raw_imgs))
    x2 = np.asarray(atlas_2d["x"][:count], dtype=np.float32)
    y2 = np.asarray(atlas_2d["y"][:count], dtype=np.float32)
    x3 = np.asarray(umap_3d["x"][:count], dtype=np.float32)
    y3 = np.asarray(umap_3d["y"][:count], dtype=np.float32)
    z3 = np.asarray(umap_3d["z"][:count], dtype=np.float32)
    true_labels = np.asarray(atlas_2d["true"][:count], dtype=np.int64)
    pred_labels = np.asarray(atlas_2d["pred"][:count], dtype=np.int64)

    coords5d = np.stack([x2, y2, x3, y3, z3], axis=1)

    tile_size = 28
    rows = 10
    cols = per_class
    sprite_grid = np.zeros((rows * tile_size, cols * tile_size), dtype=np.uint8)
    items: list[dict] = []

    for cls in range(10):
        chosen = _select_diverse_class_indices(
            coords5d, true_labels, pred_labels, cls, per_class=per_class
        )
        for col, idx in enumerate(chosen):
            r0 = cls * tile_size
            c0 = col * tile_size
            sprite_grid[r0 : r0 + tile_size, c0 : c0 + tile_size] = raw_imgs[idx]
            items.append(
                {
                    "idx": int(idx),
                    "t": int(true_labels[idx]),
                    "p": int(pred_labels[idx]),
                    "col": int(col),
                    "row": int(cls),
                    "x2": round(float(x2[idx]), 3),
                    "y2": round(float(y2[idx]), 3),
                    "x3": round(float(x3[idx]), 3),
                    "y3": round(float(y3[idx]), 3),
                    "z3": round(float(z3[idx]), 3),
                }
            )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    Image.fromarray(sprite_grid, mode="L").save(out_png, format="PNG", optimize=True)
    payload = {
        "version": 1,
        "mode": mode,
        "per_class": per_class,
        "count": len(items),
        "cols": cols,
        "rows": rows,
        "tile_size": tile_size,
        "items": items,
    }
    out_json.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")

    png_kb = out_png.stat().st_size / 1024.0
    json_kb = out_json.stat().st_size / 1024.0
    print(
        f"Exported {mode} UMAP sprites ({len(items)} items) -> "
        f"{out_png.name} ({png_kb:.1f} KB) + {out_json.name} ({json_kb:.1f} KB)"
    )
    return payload


def _compute_quantized_embeddings(
    mode: str,
    raw_imgs_selected: np.ndarray,
    true_labels_selected: np.ndarray,
) -> tuple[int, str, str]:
    """Run the exported GlassBox ONNX model on selected 28x28 uint8 images.

    Returns ``(emb_dim, emb_i8_b64, centroids_i8_b64)`` where each row is an
    L2-normalized embedding quantized to int8 ([-127, 127]).
    """
    onnx_name = "hardened_glassbox.onnx" if mode == "digits" else "fashion_glassbox.onnx"
    onnx_path = WEB_MODELS / onnx_name
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    x = raw_imgs_selected.astype(np.float32) / 255.0
    if mode == "digits":
        # CRITICAL: Digits uses MNIST (x - 0.1307) / 0.3081; Fashion uses RAW [0.0, 1.0].
        x = (x - 0.1307) / 0.3081
    x = x[:, None, :, :]

    chunks = []
    batch = 256
    for start in range(0, len(x), batch):
        out = sess.run(["embedding"], {"input": x[start : start + batch]})[0]
        chunks.append(out.astype(np.float32))
    emb = np.concatenate(chunks, axis=0)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    unit = emb / np.maximum(norms, 1e-8)

    emb_dim = int(unit.shape[1])
    emb_i8 = np.clip(np.round(unit * 127.0), -127, 127).astype(np.int8)

    centroids = np.zeros((10, emb_dim), dtype=np.float32)
    for cls in range(10):
        mask = true_labels_selected == cls
        if np.any(mask):
            c = unit[mask].mean(axis=0)
            c_norm = float(np.linalg.norm(c))
            if c_norm > 1e-8:
                centroids[cls] = c / c_norm
    centroids_i8 = np.clip(np.round(centroids * 127.0), -127, 127).astype(np.int8)

    return (
        emb_dim,
        base64.b64encode(emb_i8.tobytes()).decode("ascii"),
        base64.b64encode(centroids_i8.tobytes()).decode("ascii"),
    )


def export_dense_sprites_for_mode(
    *,
    mode: str,
    atlas_2d_path: Path,
    umap_3d_path: Path,
    out_png: Path,
    out_json: Path,
    raw_imgs: np.ndarray,
    per_class: int = 100,
    cols: int = 40,
) -> dict:
    """Export 1,000-image (100/class) GPU-ready 40x25 sprite sheet + columnar v2 JSON."""
    atlas_2d = json.loads(atlas_2d_path.read_text(encoding="utf-8"))
    umap_3d = json.loads(umap_3d_path.read_text(encoding="utf-8"))

    count = min(int(atlas_2d["count"]), int(umap_3d["count"]), len(raw_imgs))
    x2 = np.asarray(atlas_2d["x"][:count], dtype=np.float32)
    y2 = np.asarray(atlas_2d["y"][:count], dtype=np.float32)
    x3 = np.asarray(umap_3d["x"][:count], dtype=np.float32)
    y3 = np.asarray(umap_3d["y"][:count], dtype=np.float32)
    z3 = np.asarray(umap_3d["z"][:count], dtype=np.float32)
    true_labels = np.asarray(atlas_2d["true"][:count], dtype=np.int64)
    pred_labels = np.asarray(atlas_2d["pred"][:count], dtype=np.int64)

    coords5d = np.stack([x2, y2, x3, y3, z3], axis=1)

    selected_all: list[int] = []
    for cls in range(10):
        selected_all.extend(
            _select_diverse_class_indices(
                coords5d, true_labels, pred_labels, cls, per_class=per_class
            )
        )

    total = len(selected_all)
    rows = (total + cols - 1) // cols
    tile_size = 28
    sprite_grid = np.zeros((rows * tile_size, cols * tile_size), dtype=np.uint8)

    idx_list: list[int] = []
    t_list: list[int] = []
    p_list: list[int] = []
    col_list: list[int] = []
    row_list: list[int] = []
    x2_list: list[float] = []
    y2_list: list[float] = []
    x3_list: list[float] = []
    y3_list: list[float] = []
    z3_list: list[float] = []

    for pos, idx in enumerate(selected_all):
        row = pos // cols
        col = pos % cols
        r0 = row * tile_size
        c0 = col * tile_size
        sprite_grid[r0 : r0 + tile_size, c0 : c0 + tile_size] = raw_imgs[idx]

        idx_list.append(int(idx))
        t_list.append(int(true_labels[idx]))
        p_list.append(int(pred_labels[idx]))
        col_list.append(int(col))
        row_list.append(int(row))
        x2_list.append(round(float(x2[idx]), 3))
        y2_list.append(round(float(y2[idx]), 3))
        x3_list.append(round(float(x3[idx]), 3))
        y3_list.append(round(float(y3[idx]), 3))
        z3_list.append(round(float(z3[idx]), 3))

    selected_imgs = raw_imgs[selected_all]
    selected_true = true_labels[selected_all]
    emb_dim, emb_i8_b64, centroids_i8_b64 = _compute_quantized_embeddings(
        mode=mode,
        raw_imgs_selected=selected_imgs,
        true_labels_selected=selected_true,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    Image.fromarray(sprite_grid, mode="L").save(out_png, format="PNG", optimize=True)
    payload = {
        "version": 3,
        "mode": mode,
        "per_class": per_class,
        "count": total,
        "cols": cols,
        "rows": rows,
        "tile_size": tile_size,
        "emb_dim": emb_dim,
        "emb_i8_b64": emb_i8_b64,
        "centroids_i8_b64": centroids_i8_b64,
        "idx": idx_list,
        "t": t_list,
        "p": p_list,
        "col": col_list,
        "row": row_list,
        "x2": x2_list,
        "y2": y2_list,
        "x3": x3_list,
        "y3": y3_list,
        "z3": z3_list,
    }
    out_json.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")

    png_kb = out_png.stat().st_size / 1024.0
    json_kb = out_json.stat().st_size / 1024.0
    print(
        f"Exported {mode} DENSE UMAP sprites ({total} items, {cols}x{rows}) -> "
        f"{out_png.name} ({png_kb:.1f} KB) + {out_json.name} ({json_kb:.1f} KB)"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Export UMAP sprite sheets (300-item and 3,000-item dense).")
    parser.add_argument("--mode", choices=["all", "digits", "fashion"], default="all")
    parser.add_argument("--dense", action="store_true", help="Also export dense 3,000-image sprite sheets.")
    parser.add_argument("--dense-only", action="store_true", help="Only export dense 3,000-image sprite sheets.")
    args = parser.parse_args()

    export_standard = not args.dense_only
    export_dense = args.dense or args.dense_only

    if args.mode in ("all", "digits"):
        loaders = get_mnist_loaders(data_dir=REPO_ROOT / "data", batch_size=256, augment=False, seed=42)
        raw_imgs = _extract_test_uint8(loaders["test"])
        if export_standard:
            export_sprites_for_mode(
                mode="digits",
                atlas_2d_path=WEB_MODELS / "test_atlas.json",
                umap_3d_path=WEB_MODELS / "umap3d_digits.json",
                out_png=WEB_MODELS / "umap_sprites_digits.png",
                out_json=WEB_MODELS / "umap_sprites_digits.json",
                raw_imgs=raw_imgs,
            )
        if export_dense:
            export_dense_sprites_for_mode(
                mode="digits",
                atlas_2d_path=WEB_MODELS / "test_atlas.json",
                umap_3d_path=WEB_MODELS / "umap3d_digits.json",
                out_png=WEB_MODELS / "umap_dense_digits.png",
                out_json=WEB_MODELS / "umap_dense_digits.json",
                raw_imgs=raw_imgs,
            )

    if args.mode in ("all", "fashion"):
        loaders = get_fashion_loaders(batch_size=256, seed=42)
        raw_imgs = _extract_test_uint8(loaders["test"])
        if export_standard:
            export_sprites_for_mode(
                mode="fashion",
                atlas_2d_path=WEB_MODELS / "fashion_test_atlas.json",
                umap_3d_path=WEB_MODELS / "umap3d_fashion.json",
                out_png=WEB_MODELS / "umap_sprites_fashion.png",
                out_json=WEB_MODELS / "umap_sprites_fashion.json",
                raw_imgs=raw_imgs,
            )
        if export_dense:
            export_dense_sprites_for_mode(
                mode="fashion",
                atlas_2d_path=WEB_MODELS / "fashion_test_atlas.json",
                umap_3d_path=WEB_MODELS / "umap3d_fashion.json",
                out_png=WEB_MODELS / "umap_dense_fashion.png",
                out_json=WEB_MODELS / "umap_dense_fashion.json",
                raw_imgs=raw_imgs,
            )


if __name__ == "__main__":
    main()

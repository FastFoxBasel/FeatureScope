# FeatureScope

## Check the web application out:
[![Live Demo](https://img.shields.io/badge/demo-online-brightgreen)](https://wandering-limit-d5db.basel189.workers.dev)

**FeatureScope** is a browser-native, glass-box CNN inspection studio running PyTorch-trained convolutional neural networks locally in WebAssembly via ONNX Runtime Web — with zero backend servers required.

Switch seamlessly between **Digits · MNIST** and **Fashion · Apparel (Fashion-MNIST)** directly from the topbar or studio bench.

## What You Can Inspect

- **Compact First-Visit Guided Presentation:** On your first visit (after the 3D WebGL dataset tunnel intro), FeatureScope opens a compact 8-step walkthrough so you can explore one stage at a time instead of the full workbench at once. You can also relaunch it anytime via **Guided tour** in the topbar or `?tour=1`:
  1. Choose **Digits · MNIST** or **Fashion · Apparel** and meet the drawing canvas.
  2. Draw freehand or load a preset / real Fashion-MNIST sample.
  3. Stress-test framing and predictions with live distortion sliders.
  4. Compare both models in the live **Model Duel**.
  5. Step through the visual pipeline (`Input` → `Conv1/Block1` → `Conv2+pool/Block2` → `Conv3+pool/Block3` → `49-patch Occlusion`).
  6. Follow the **Neural Network X-Ray** left-to-right across the most active neurons to see what drove the prediction (or expand to **Full screen**).
  7. Locate your drawing on the **10,000-sample UMAP projection**.
  8. Inspect the **Dual 10×10 Error Atlas** and highest-confidence mistakes before entering the full studio.
- **Dual-Mode Interactive Canvas:** Draw single or multi-item sketches (such as `2026` or a 3-garment outfit), erase with right-click, apply real-time distortions (rotation, shift, stroke morphology, noise), or click **Sample real Fashion-MNIST** to load real 28×28 test garments across all 10 apparel classes.
- **Live Side-by-Side Model Duel:**
  - **Digits · MNIST:** `BaselineCNN` vs. `HardenedCNN` (temperature-calibrated with Mahalanobis OOD rejection and MNIST center-of-mass framing + x-overlap merging).
  - **Fashion · Apparel:** `BaseLineFashionCNN` (TinyVGG · 84.32%) vs. `Hardened Fashion Cascade` (Large CNN + 3-class Weighted Specialist · 93.11%). When the base model predicts `{T-shirt/top, Coat, Shirt}`, the **Cascade Specialist Active** badge highlights the live base vs. specialist probability shift.
- **6-Layer Interactive Neural Network X-Ray & Mechanistic Neuron Inspector:**
  - Trace live activations across every layer in compact or full-screen mode (all 170 hidden + output neurons for Digits; all 490 neurons for Fashion Base Large CNN, plus a **Base Large CNN | Weighted Specialist** stage toggle).
  - Click any neuron to inspect its live spatial activation on your drawing, learned 3×3 kernel / prototype / top-activating dataset examples, 10-class selectivity chart, and clickable upstream/downstream circuit wiring.
- **Feature Maps, 28×28 Batched Occlusion & 10,000-Sample UMAP Radar:** Watch top-8 channel maps, 49-patch occlusion sensitivity heatmaps, and live multi-item trajectories projected onto a 10,000-sample parametric UMAP map.
- **Synchronized Dual 10×10 Error Atlas:** Compare confusion matrices and highest-confidence mistakes for both models side-by-side, filter by shared vs. model-specific errors, and click any off-diagonal pair to inspect misclassified samples.

## Running Locally

Serve the `web/` directory with any static HTTP server (required for ONNX Runtime Web WASM and fetch):

```bash
python -m http.server 8000 --directory web
```

Then open `http://localhost:8000` in your browser.

> Note: The Python training, calibration, UMAP, and export utilities live in the `digitscope` package under `src/digitscope/`.

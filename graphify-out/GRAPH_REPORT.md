# Graph Report - fastfoxbasel-effective-system  (2026-12-13)

## Corpus Check
- 49 files · ~86,614 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 16 file(s) not represented in the graph (top: .pt 4, .onnx 4, .ipynb 3)

## Summary
- 710 nodes · 1599 edges · 34 communities (29 shown, 5 thin omitted)
- Extraction: 92% EXTRACTED · 8% INFERRED · 0% AMBIGUOUS · INFERRED: 120 edges (avg confidence: 0.9)
- Token cost: unavailable; semantic extraction usage counts were not exposed by the agent tool.

## Community Hubs (Navigation)
- Studio Interface
- Image Preprocessing
- Fashion Pipeline
- Neuron Atlas
- Dataset Pipeline
- Guided Tour
- 3D UMAP
- Outlier Detection
- Model Export
- OOD Evaluation
- Training Calibration
- Parametric UMAP
- CNN Evaluation
- UMAP Visualization
- Model Architecture
- Neuron Inspector
- Network Graph View
- Drawing and Inference
- Fashion Mode UI
- Intro Tunnel
- ONNX Parity Tests
- Fashion Sprite Atlas
- Model Bundles
- JavaScript Preprocessing
- FeatureScope Studio
- MNIST Neuron Atlas
- Fashion Neuron Atlas
- MNIST Sprite Sheet
- Preprocessing Benchmark
- AUROC Metric
- DigitScope Package
- Digit Sprite Sheet
- Fashion Sprite Sheet

## God Nodes (most connected - your core abstractions)
1. `HardenedCNN` - 27 edges
2. `TemperatureScaler` - 27 edges
3. `MahalanobisOOD` - 26 edges
4. `get_mnist_loaders()` - 22 edges
5. `build_fashion_neuron_atlas()` - 22 edges
6. `ParametricUMAPHead` - 22 edges
7. `createUmap3DViewer()` - 22 edges
8. `renderUmapPoints()` - 21 edges
9. `run_fashion_pipeline()` - 20 edges
10. `build_glassbox_and_atlas()` - 19 edges

## Surprising Connections (you probably didn't know these)
- `Hardened Fashion Cascade` --semantically_similar_to--> `Weighted 3-Class Specialist`  [INFERRED] [semantically similar]
  README.md → web/index.html
- `test_cascade_routed_flag_and_mass_preserving_fusion()` --uses--> `FashionMNISTLargeCNN`  [INFERRED]
  tests/test_fashion_pipeline.py → src/digitscope/fashion_models.py
- `test_fashion_glassbox_onnx_parity_and_fc1_spatial()` --uses--> `FashionMNISTLargeCNN`  [INFERRED]
  tests/test_fashion_pipeline.py → src/digitscope/fashion_models.py
- `test_baseline_onnx_parity()` --uses--> `BaselineCNN`  [INFERRED]
  tests/test_onnx_parity.py → src/digitscope/models.py
- `test_fold_conv_bn_matches_pytorch_conv_plus_bn()` --uses--> `HardenedCNN`  [INFERRED]
  tests/test_neuron_atlas.py → src/digitscope/models.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **MNIST 8x8 Sample Sprite Sheet Structure** — web_assets_mnist_samples_sprite_sheet, web_assets_mnist_samples_grid_layout, web_assets_mnist_samples_grayscale_tiles, web_assets_mnist_samples_handwritten_digits [EXTRACTED 1.00]
- **Fashion-MNIST Neuron Sprite Atlas Composition** — web_models_fashion_neuron_sprites_sprite_sheet, web_models_fashion_neuron_sprites_row_layout, web_models_fashion_neuron_sprites_feature_tile, web_models_fashion_neuron_sprites_sample_tiles, web_models_fashion_neuron_sprites_multicolor_upper_rows, web_models_fashion_neuron_sprites_red_blue_lower_rows, web_models_fashion_neuron_sprites_grayscale_bottom_rows [EXTRACTED 1.00]
- **Vertical Layer-by-Layer Neuron Progression** — web_models_neuron_sprites_color_coded_early_band, web_models_neuron_sprites_middle_hidden_band, web_models_neuron_sprites_blue_active_penultimate_rows, web_models_neuron_sprites_output_class_band [INFERRED 0.85]
- **10 Fashion-MNIST Garment & Accessory Classes Depicted in Atlas** — web_assets_fashion_samples_fashion_mnist_dataset, web_assets_fashion_samples_class_tshirt_top, web_assets_fashion_samples_class_trouser, web_assets_fashion_samples_class_pullover, web_assets_fashion_samples_class_dress, web_assets_fashion_samples_class_coat, web_assets_fashion_samples_class_sandal, web_assets_fashion_samples_class_shirt, web_assets_fashion_samples_class_sneaker, web_assets_fashion_samples_class_bag, web_assets_fashion_samples_class_ankle_boot [INFERRED 0.95]
- **UMAP Rendering Quality Fix** — graphify_out_memory_query_20261211_153117_a3960b10_the_10000_digit_umap_appears_low_quality_on_both_d_umap_low_quality, graphify_out_memory_query_20261211_153117_a3960b10_the_10000_digit_umap_appears_low_quality_on_both_d_hidpi_dpr_scaling, graphify_out_memory_query_20261211_153117_a3960b10_the_10000_digit_umap_appears_low_quality_on_both_d_resizeobserver_canvas_sizing [EXTRACTED 1.00]
- **Benchmark Ablation Views** — web_benchmark_real_freehand_benchmark_collector, web_benchmark_raw_28x28_view, web_benchmark_mnist_framed_view, web_benchmark_ablation_benchmark [EXTRACTED 1.00]

## Communities (34 total, 5 thin omitted)

### Community 0 - "Studio Interface"
Cohesion: 0.03
Nodes (57): activeCmFilter, brushSlider, brushValueEl, canvasHintEl, CLASS_COLORS, conv1Canvases, conv2Canvases, conv3Canvases (+49 more)

### Community 1 - "Image Preprocessing"
Cohesion: 0.07
Nodes (24): export_sprites_for_mode(), _extract_test_uint8(), _select_diverse_class_indices(), bilinear_resize(), bilinear_shift(), center_of_mass(), DigitBox, _find_component_boxes() (+16 more)

### Community 2 - "Fashion Pipeline"
Cohesion: 0.06
Nodes (17): BaseLineFashionCNN, FashionMNISTLargeCNN, load_fashion_baseline(), load_fashion_cascade(), _collect_large_cnn(), _encode_png_b64(), export_fashion_baseline_onnx(), export_fashion_glassbox_onnx() (+9 more)

### Community 3 - "Neuron Atlas"
Cohesion: 0.08
Nodes (18): _adapt_conv1_desc_for_fashion(), _adapt_spatial_label(), build_fashion_neuron_atlas(), _format_garment_list(), build_neuron_atlas(), classify_conv1_kernel(), describe_spatial_focus(), fold_conv_bn() (+10 more)

### Community 4 - "Dataset Pipeline"
Cohesion: 0.09
Nodes (9): default_num_workers(), get_mnist_loaders(), stratified_split_indices(), main(), main(), rebuild_fashion_test_atlas(), _select_capped_mistakes(), test_exported_web_fashion_neuron_atlas_and_sprites_integrity() (+1 more)

### Community 5 - "Guided Tour"
Cohesion: 0.17
Nodes (31): applyDecompStage(), bindGlobalEvents(), buildStepBody(), clearInterstitialTimers(), clearStepTimers(), ensureSampleLoadedIfEmpty(), getDecompStageSpecs(), getInterstitialMeta() (+23 more)

### Community 6 - "3D UMAP"
Cohesion: 0.14
Nodes (29): buildWireframeVertices(), clamp(), compileShader(), createProgram(), createUmap3DViewer(), getMatrices(), initWebGL(), normalizeCoord() (+21 more)

### Community 7 - "Outlier Detection"
Cohesion: 0.08
Nodes (7): get_eval_transform(), get_hardened_train_transform(), get_outlier_dataset(), ProceduralOutlierDataset, RandomGaussianNoise, RandomStrokeMorphology, TransposeTensor

### Community 8 - "Model Export"
Cohesion: 0.12
Nodes (11): build_glassbox_and_atlas(), _encode_png_b64(), main(), export_baseline_onnx(), export_glassbox_onnx(), main(), resolve_baseline_checkpoint(), _run_torch_onnx_export() (+3 more)

### Community 9 - "OOD Evaluation"
Cohesion: 0.10
Nodes (4): collect_features(), evaluate_loader(), _recalibrate_bn(), test_mahalanobis_ood_ranks_far_outliers_higher_than_in_distribution()

### Community 10 - "Training Calibration"
Cohesion: 0.12
Nodes (9): compute_ece(), TemperatureScaler, closure(), main(), _set_bn_train(), train_baseline(), train_hardened(), test_temperature_scaler_never_sharpens_below_one() (+1 more)

### Community 11 - "Parametric UMAP"
Cohesion: 0.15
Nodes (10): _collect_all(), fit_parametric_umap(), _fit_parametric_umap_pytorch(), set_seed(), _build_sidecar_payload(), export_digits_umap3d(), export_fashion_umap3d(), main() (+2 more)

### Community 12 - "CNN Evaluation"
Cohesion: 0.14
Nodes (9): evaluate_model(), load_hardened_bundle(), main(), normalized_entropy(), _score_batch(), _to_norm_tensor(), BaselineCNN, HardenedCNN (+1 more)

### Community 13 - "UMAP Visualization"
Cohesion: 0.15
Nodes (22): applyUmap2dCam(), bindUmap2dNavHandlers(), buildUmap2dBuckets(), drawUmap2dCentroids(), drawUmap2dGrid(), ensureUmap3dLoaded(), ensureUmapResizeObserver(), ensureUmapSpritesLoaded() (+14 more)

### Community 14 - "Model Architecture"
Cohesion: 0.19
Nodes (4): test_exported_umap3d_sidecar_schema_and_mlp_parity(), test_exported_umap_sprites_schema_and_png(), test_fit_parametric_umap_3d_returns_finite_coords(), test_parametric_umap_head_supports_2d_and_3d()

### Community 15 - "Neuron Inspector"
Cohesion: 0.15
Nodes (20): appendLivePoint(), computeActiveNeuronTrace(), computeGridFocus(), computeLayerRank(), createInspectorTile(), createWiringChip(), drawConv1KernelCanvas(), drawInputStripCanvas() (+12 more)

### Community 16 - "Network Graph View"
Cohesion: 0.19
Nodes (7): computeHiddenRadius(), NetworkGraphView, pickSplitIndices(), renderColoredDecomposition(), renderGrayDigit(), rgbCss(), sampleInputNodes()

### Community 17 - "Drawing and Inference"
Cohesion: 0.21
Nodes (16): applyDistortions28x28(), argmax(), drawBoundingBoxes(), drawEraserRing(), endStroke(), pushNetworkGraphState(), renderAllItemsFlowStrip(), renderFeatureMaps() (+8 more)

### Community 18 - "Fashion Mode UI"
Cohesion: 0.30
Nodes (16): buildConfusionTableHtml(), buildUmapLegend(), cfg(), clearAll(), ensureModeLoaded(), getClassName(), refreshProbRowLabels(), renderConfusionMatrixAndMistakes() (+8 more)

### Community 19 - "Intro Tunnel"
Cohesion: 0.20
Nodes (11): buildMixedDatasetAtlas(), compileShader(), createTubeGeometry(), finishIntro(), getMixedDatasetAtlas(), loadSprite(), runIntro(), startFallback2DTunnel() (+3 more)

### Community 20 - "ONNX Parity Tests"
Cohesion: 0.19
Nodes (5): _find_checkpoint(), _run_ort(), test_baseline_onnx_parity(), test_exported_web_baseline_onnx_parity(), test_exported_web_glassbox_onnx_parity()

### Community 21 - "Fashion Sprite Atlas"
Cohesion: 0.14
Nodes (15): Footwear Class: Ankle Boot, Accessory Class: Bag / Handbag, Garment Class: Coat / Jacket, Garment Class: Dress, Garment Class: Pullover / Hoodie, Footwear Class: Sandal / Heeled Sandal, Garment Class: Shirt / Blouse, Footwear Class: Sneaker (+7 more)

### Community 22 - "Model Bundles"
Cohesion: 0.23
Nodes (5): FashionGlassBoxWrapper, MahalanobisOOD, ParametricUMAPHead, test_cascade_routed_flag_and_mass_preserving_fusion(), test_fashion_glassbox_onnx_parity_and_fc1_spatial()

### Community 23 - "JavaScript Preprocessing"
Cohesion: 0.32
Nodes (11): bilinearResize(), bilinearShift(), centerOfMass(), findComponentBoxes(), frameDigitMnist(), median(), mergeOverlappingXBoxes(), roundHalfEven() (+3 more)

### Community 24 - "FeatureScope Studio"
Cohesion: 0.20
Nodes (9): BaselineCNN, Dual 10x10 Error Atlas, FeatureScope, HardenedCNN, Neural Network X-Ray, Hardened Fashion Cascade, FeatureScope Interactive Studio, Live Model Duel (+1 more)

### Community 25 - "MNIST Neuron Atlas"
Cohesion: 0.22
Nodes (11): Blue-Tinted Active Penultimate Neuron Rows, Color-Coded Early Layer Neuron Band, Column 1 Neuron Prototype Cell, Columns 2-4 Top-Activating Digit Samples, Four-Column Neuron Row Layout, Dark-Background Hidden Layer Neuron Band, MNIST Handwritten Digits Model Inspection, Ordered MNIST Output Class Band (Digits 0-9) (+3 more)

### Community 26 - "Fashion Neuron Atlas"
Cohesion: 0.24
Nodes (10): Fashion-MNIST Clothing and Footwear Categories, Column 0 Neuron Feature / Weight Visualization Tile, Bottom Section Monochrome Garment and Footwear Rows, Empty Black Sample Slots in Red-Tinted Rows, Upper Section Multi-Color Tinted Neuron Rows, Neural Network Neuron Feature and Example Inspection Texture Atlas, Lower Section Alternating Red and Blue Neuron Rows, Per-Neuron 6-Tile Horizontal Row Layout (+2 more)

### Community 27 - "MNIST Sprite Sheet"
Cohesion: 0.40
Nodes (6): Ambiguous Handwritten Strokes (Row 5 Col 6 and Row 7 Col 6), Grayscale Digit Tiles (White Strokes on Black Background), 8x8 Tile Grid Layout (64 Digit Cells), MNIST Handwritten Digit Classes (0-9), MNIST Handwritten Digit Sprite Sheet, Web UI Sample Digit Gallery and Test Input Asset

### Community 28 - "Preprocessing Benchmark"
Cohesion: 0.67
Nodes (3): MNIST-Framed 28x28 View, Raw 28x28 View, Real Freehand Benchmark Collector

## Ambiguous Edges - Review These
- `Blue-Tinted Active Penultimate Neuron Rows` → `Red Mottled Prototype / Blank Sample Rows`  [AMBIGUOUS]
  web/models/neuron_sprites.png · relation: contrasts_inactive_or_unassigned_neurons_with
- `Ambiguous Handwritten Strokes (Row 5 Col 6 and Row 7 Col 6)` → `MNIST Handwritten Digit Sprite Sheet`  [AMBIGUOUS]
  web/assets/mnist_samples.png · relation: contains

## Knowledge Gaps
- **27 isolated node(s):** `Footwear Class: Ankle Boot`, `Accessory Class: Bag / Handbag`, `Garment Class: Coat / Jacket`, `Garment Class: Dress`, `Garment Class: Pullover / Hoodie` (+22 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 258 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **5 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `HardenedCNN` connect `CNN Evaluation` to `Neuron Atlas`, `Model Export`, `OOD Evaluation`, `Training Calibration`, `Parametric UMAP`, `Model Architecture`?**
  _High betweenness centrality (0.024) - this node is a cross-community bridge._
- **Are the 9 inferred relationships involving `HardenedCNN` (e.g. with `_collect_all()` and `evaluate_model()`) actually correct?**
  _`HardenedCNN` has 9 INFERRED edges - model-reasoned connections that need verification._
- **What connects `Footwear Class: Ankle Boot`, `Accessory Class: Bag / Handbag`, `Garment Class: Coat / Jacket` to the rest of the system?**
  _27 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Studio Interface` be split into smaller, more focused modules?**
  _Cohesion score 0.0331002331002331 - nodes in this community are weakly interconnected._
- **Why does `MahalanobisOOD` connect `Model Bundles` to `Fashion Pipeline`, `Dataset Pipeline`, `Model Export`, `OOD Evaluation`, `Training Calibration`, `CNN Evaluation`, `Model Architecture`?**
  _High betweenness centrality (0.019) - this node is a cross-community bridge._

### Low-confidence Hints
_AMBIGUOUS edges — the extractor was unsure. Verify before acting on these._

- **What is the exact relationship between `Blue-Tinted Active Penultimate Neuron Rows` and `Red Mottled Prototype / Blank Sample Rows`?**
  _Edge tagged AMBIGUOUS (relation: contrasts_inactive_or_unassigned_neurons_with) - confidence is low._
- **What is the exact relationship between `Ambiguous Handwritten Strokes (Row 5 Col 6 and Row 7 Col 6)` and `MNIST Handwritten Digit Sprite Sheet`?**
  _Edge tagged AMBIGUOUS (relation: contains) - confidence is low._

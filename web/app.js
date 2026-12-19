/* FeatureScope — Unified Glass-Box CNN Studio (Digits · MNIST & Fashion · Apparel)
 * Multi-item x-overlap preprocessing, Live Model Duel (Baseline vs Hardened / Weighted Cascade),
 * Distortion Sliders, Layer X-Ray, 28x28 Batched Occlusion, Clickable Mechanistic Neuron Inspector,
 * Live 10,000-Sample Parametric UMAP Radar, and Synchronized Dual 10x10 Error Atlas.
 */

const PRE = window.DigitScopePreprocess;
const XRAY = window.DigitScopeXRay || null;
const MNIST_MEAN = PRE ? PRE.MNIST_MEAN : 0.1307;
const MNIST_STD = PRE ? PRE.MNIST_STD : 0.3081;
const NORM_BLACK = (0.0 - MNIST_MEAN) / MNIST_STD; // -0.4242129 (true erased ink in MNIST-normalized space)

const PLAY_ICON_HTML =
  '<svg class="icon" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polygon points="6 4 20 12 6 20 6 4" /></svg><span>Play all</span>';
const PAUSE_ICON_HTML =
  '<svg class="icon" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="6" y="4" width="4" height="16" /><rect x="14" y="4" width="4" height="16" /></svg><span>Pause</span>';
const EXPAND_NN_ICON_HTML =
  '<svg class="icon" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="15 3 21 3 21 9" /><polyline points="9 21 3 21 3 15" /><line x1="21" y1="3" x2="14" y2="10" /><line x1="3" y1="21" x2="10" y2="14" /></svg><span>Full screen</span>';
const COLLAPSE_NN_ICON_HTML =
  '<svg class="icon" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="4 14 10 14 10 20" /><polyline points="20 10 14 10 14 4" /><line x1="14" y1="10" x2="21" y2="3" /><line x1="3" y1="21" x2="10" y2="14" /></svg><span>Exit</span><kbd class="kbd">Esc</kbd>';

const CLASS_COLORS = [
  "#38bdf8", // 0 sky
  "#a78bfa", // 1 violet
  "#34d399", // 2 emerald
  "#fbbf24", // 3 amber
  "#f472b6", // 4 pink
  "#2dd4bf", // 5 teal
  "#60a5fa", // 6 blue
  "#facc15", // 7 yellow
  "#c084fc", // 8 purple
  "#fb923c", // 9 orange
];

const FASHION_CLASS_NAMES = [
  "T-shirt/top",
  "Trouser",
  "Pullover",
  "Dress",
  "Coat",
  "Sandal",
  "Shirt",
  "Sneaker",
  "Bag",
  "Ankle boot",
];
const FASHION_SHORT_NAMES = ["Tee", "Trs", "Pul", "Drs", "Cot", "Snd", "Shr", "Snk", "Bag", "Bot"];
const FASHION_FOCUS_IDS = [0, 4, 6];

const DIGITS_ARCH_CONFIG = XRAY ? XRAY.DEFAULT_DIGITS_ARCH : null;
if (DIGITS_ARCH_CONFIG && Array.isArray(DIGITS_ARCH_CONFIG.layers)) {
  for (let l = 1; l <= 4; l++) {
    if (DIGITS_ARCH_CONFIG.layers[l]) {
      DIGITS_ARCH_CONFIG.layers[l].fixedColor = [161, 161, 166];
    }
  }
}

const FASHION_BASE_ARCH_CONFIG = {
  mode: "fashion",
  stage: "base",
  modelName: "Fashion Base Large CNN",
  itemWord: "Garment",
  showUmapCallout: true,
  umapCalloutText: "↳ UMAP",
  hasTextOutputLabels: true,
  layers: [
    {
      key: "input",
      title: "Input",
      compactSub: "28×28",
      expandedSub: "28×28 · minimized",
      count: 784,
      isInput: true,
    },
    {
      key: "conv1",
      title: "Block1",
      compactSub: "32@28×28",
      expandedSub: "all 32 @ 28×28",
      count: 32,
      fixedColor: [161, 161, 166],
      labelPrefix: "Block1 ch",
      spatialText: "28×28",
    },
    {
      key: "conv2",
      title: "Block2",
      compactSub: "64@14×14",
      expandedSub: "all 64 @ 14×14",
      count: 64,
      fixedColor: [161, 161, 166],
      labelPrefix: "Block2 ch",
      spatialText: "14×14",
    },
    {
      key: "conv3",
      title: "Block3",
      compactSub: "128@7×7",
      expandedSub: "all 128 @ 7×7",
      count: 128,
      fixedColor: [161, 161, 166],
      labelPrefix: "Block3 ch",
      spatialText: "7×7",
    },
    {
      key: "fc1",
      title: "FC1 emb",
      compactSub: "256-dim",
      expandedSub: "all 256 dims",
      count: 256,
      fixedColor: [161, 161, 166],
      labelPrefix: "FC1 emb",
      spatialText: "256-dim",
    },
    {
      key: "output",
      title: "Output",
      compactSub: "10 garments",
      expandedSub: "10 garments",
      count: 10,
      outputLabels: FASHION_CLASS_NAMES,
      outputFullLabels: FASHION_CLASS_NAMES.map((n) => `Output ${n}`),
    },
  ],
};

const FASHION_SPEC_ARCH_CONFIG = {
  mode: "fashion",
  stage: "specialist",
  modelName: "Weighted Cascade Specialist",
  itemWord: "Garment",
  showUmapCallout: false,
  hasTextOutputLabels: true,
  layers: [
    {
      key: "input",
      title: "Input",
      compactSub: "28×28",
      expandedSub: "28×28 · minimized",
      count: 784,
      isInput: true,
    },
    {
      key: "conv1",
      title: "Spec B1",
      compactSub: "32@28×28",
      expandedSub: "all 32 @ 28×28",
      count: 32,
      fixedColor: [161, 161, 166],
      labelPrefix: "Spec B1 ch",
      spatialText: "28×28",
    },
    {
      key: "conv2",
      title: "Spec B2",
      compactSub: "64@14×14",
      expandedSub: "all 64 @ 14×14",
      count: 64,
      fixedColor: [161, 161, 166],
      labelPrefix: "Spec B2 ch",
      spatialText: "14×14",
    },
    {
      key: "conv3",
      title: "Spec B3",
      compactSub: "128@7×7",
      expandedSub: "all 128 @ 7×7",
      count: 128,
      fixedColor: [161, 161, 166],
      labelPrefix: "Spec B3 ch",
      spatialText: "7×7",
    },
    {
      key: "fc1",
      title: "Spec FC1",
      compactSub: "256-dim",
      expandedSub: "all 256 dims",
      count: 256,
      fixedColor: [161, 161, 166],
      labelPrefix: "Spec FC1",
      spatialText: "256-dim",
    },
    {
      key: "output",
      title: "Focus (3)",
      compactSub: "3 classes",
      expandedSub: "3 focus classes",
      count: 3,
      outputLabels: ["T-shirt/top", "Coat", "Shirt"],
      outputFullLabels: ["Specialist T-shirt/top", "Specialist Coat", "Specialist Shirt"],
    },
  ],
};

const MODE_CONFIGS = {
  digits: {
    id: "digits",
    datasetName: "MNIST",
    datasetShort: "MNIST",
    itemSingular: "digit",
    itemPlural: "digits",
    itemCap: "Digit",
    classNames: ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
    shortNames: ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
    urls: {
      baseline: "./models/baseline.onnx?v=fs1",
      hardened: "./models/hardened_glassbox.onnx?v=fs1",
      atlas: "./models/test_atlas.json?v=fs1",
      neuronAtlas: "./models/neuron_atlas.json?v=fs1",
      neuronSprites: "./models/neuron_sprites.png?v=fs1",
      umap3d: "./models/umap3d_digits.json?v=fs1",
      umapSpritesJson: "./models/umap_sprites_digits.json?v=fs3",
      umapSpritesImg: "./models/umap_sprites_digits.png?v=fs3",
      umapDenseJson: "./models/umap_dense_digits.json?v=fs3",
      umapDenseImg: "./models/umap_dense_digits.png?v=fs3",
    },
    normalizeInput: true,
    eraseValue: NORM_BLACK,
    baseModelName: "BaselineCNN",
    hardModelName: "HardenedCNN",
    baseLegend: "Baseline",
    hardLegend: "Hardened",
    layerNames: ["Input", "Conv1", "Conv2+P", "Conv3+P", "FC1", "Output"],
    layerSizes: [14, 24, 24, 48, 64, 10],
    conv1Size: 28,
    conv2Size: 14,
    conv3Size: 14,
    fc1SpatialSize: 7,
    defaultAccText: "98.81% / 98.44%",
    hero: {
      title: "Inspect every layer of a CNN in the browser",
      subHtml:
        'Draw a single digit, a multi-digit number like <code>2026</code>, or switch to Fashion-MNIST to compare <code>BaselineCNN</code> and <code>HardenedCNN</code> live in WebAssembly with feature maps, <code>28×28</code> occlusion, and 10,000-sample UMAP maps.',
      accLabel: "MNIST test accuracy",
      accMeta: "Baseline vs. Hardened",
      extraLabel: "Freehand benchmark",
      extraVal: "41.2% → 85.2%",
      extraDelta: "+44.0%",
      extraMeta: "300 real-world samples",
      atlasMeta: "Parametric UMAP",
    },
    lab: {
      descHtml:
        'Strokes pass through 1998 MNIST center-of-mass framing and horizontal overlap merging (keeping two-stroke <code>4</code>, <code>5</code>, and <code>7</code> intact) before scoring both ONNX models locally.',
      meta: "6 layers · 14 ONNX outputs",
      canvasTitle: "Multi-digit canvas",
      canvasHint: "Hold left-click to draw · Hold right-click to erase",
      presetsLabel: "Digit samples & presets",
      decodedBaseLbl: "Baseline sequence",
      decodedHardLbl: "Hardened sequence",
      probTitle: "Class probabilities (0–9)",
      xraySub:
        "Trace how each segmented digit decomposes into edge, curve, and loop activations across all six HardenedCNN layers. Select any neuron and scroll the vertical focus bar to move up or down through neurons and inspect their details.",
      emptyStripHtml:
        'Draw digits or choose <code>2026</code> to compare every digit pipeline',
      decomp: [
        ["Conv1 edges", "24 @ 28×28"],
        ["Conv2 + pool", "24 @ 14×14"],
        ["Conv3 + pool", "48 @ 7×7"],
      ],
      convGrids: [
        ["Conv1 top-8 edge maps", "24 ch · 28×28"],
        ["Conv2 top-8 pooled maps", "24 ch · 14×14"],
        ["Conv3 top-8 loop maps", "48 ch · 14×14"],
      ],
      umapTitle: "10,000-digit UMAP projection",
      atlasTitle: "10,000-digit error atlas",
      atlasDescHtml:
        'Compare every mistake made by <code>BaselineCNN</code> and <code>HardenedCNN</code> on the same MNIST test set. Click any off-diagonal cell on either matrix to filter both galleries together.',
      baseAtlasTitle: "BaselineCNN mistakes",
      hardAtlasTitle: "HardenedCNN mistakes",
    },
  },
  fashion: {
    id: "fashion",
    datasetName: "Fashion-MNIST",
    datasetShort: "FMNIST",
    itemSingular: "garment",
    itemPlural: "garments",
    itemCap: "Garment",
    classNames: FASHION_CLASS_NAMES,
    shortNames: FASHION_SHORT_NAMES,
    focusClassIds: FASHION_FOCUS_IDS,
    urls: {
      baseline: "./models/fashion_baseline.onnx?v=fs1",
      hardened: "./models/fashion_glassbox.onnx?v=fs1",
      atlas: "./models/fashion_test_atlas.json?v=fs4",
      neuronAtlas: "./models/fashion_neuron_atlas.json?v=fs1",
      neuronSprites: "./models/fashion_neuron_sprites.png?v=fs1",
      umap3d: "./models/umap3d_fashion.json?v=fs1",
      umapSpritesJson: "./models/umap_sprites_fashion.json?v=fs3",
      umapSpritesImg: "./models/umap_sprites_fashion.png?v=fs3",
      umapDenseJson: "./models/umap_dense_fashion.json?v=fs3",
      umapDenseImg: "./models/umap_dense_fashion.png?v=fs3",
    },
    normalizeInput: false, // RAW [0.0, 1.0] float32 — NO mean/std normalization!
    eraseValue: 0.0,
    baseModelName: "BaseLineFashionCNN",
    hardModelName: "Hardened Fashion Cascade",
    baseLegend: "BaseLineFashionCNN",
    hardLegend: "Fashion Cascade",
    layerNames: ["Input", "Block1", "Block2", "Block3", "FC1", "Output"],
    layerSizes: [14, 32, 64, 128, 256, 10],
    conv1Size: 28,
    conv2Size: 14,
    conv3Size: 7,
    fc1SpatialSize: 3,
    defaultAccText: "84.32% / 93.15%",
    hero: {
      title: "Inspect Fashion-MNIST CNNs & cascade routing live",
      subHtml:
        'Sample real Fashion-MNIST garments or sketch silhouettes to compare <code>BaseLineFashionCNN</code> (TinyVGG) against the <code>Hardened Fashion Cascade</code> (Large CNN + Weighted Specialist for T-shirt/top, Coat, and Shirt) locally in WASM.',
      accLabel: "Fashion-MNIST accuracy",
      accMeta: "TinyVGG vs. Weighted Cascade",
      extraLabel: "Cascade specialist gate",
      extraVal: "70.6% → 86.6%",
      extraMeta: "Weighted 3-class specialist",
      atlasMeta: "256-d Parametric UMAP",
    },
    lab: {
      descHtml:
        'Garments are framed to raw <code>[0, 1]</code> <code>28×28</code> grayscale (no MNIST mean/std scaling) and scored by both TinyVGG and the 2-stage Weighted Cascade in WebAssembly.',
      meta: "6 layers · 21 ONNX outputs",
      canvasTitle: "Multi-garment canvas",
      canvasHint: "Hold left-click to sketch · Hold right-click to erase",
      presetsLabel: "Fashion samples & sketches",
      decodedBaseLbl: "TinyVGG prediction",
      decodedHardLbl: "Cascade prediction",
      probTitle: "Garment probabilities (10 classes)",
      xraySub:
        "Inspect all 490 neurons across Block1–FC1–Output of the Base Large CNN, or toggle to the Weighted Specialist triggered on T-shirt/top, Coat, and Shirt. Select any neuron and scroll the vertical focus bar to move up or down through neurons and inspect their details.",
      emptyStripHtml:
        'Sample a real Fashion-MNIST garment or choose <code>Outfit (3 items)</code> to trace every pipeline',
      decomp: [
        ["Block1 edges", "32 @ 28×28"],
        ["Block2 textures", "64 @ 14×14"],
        ["Block3 parts", "128 @ 7×7"],
      ],
      convGrids: [
        ["Block1 top-8 edge maps", "32 ch · 28×28"],
        ["Block2 top-8 texture maps", "64 ch · 14×14"],
        ["Block3 top-8 part maps", "128 ch · 7×7"],
      ],
      umapTitle: "10,000-garment UMAP projection",
      atlasTitle: "10,000-garment error atlas",
      atlasDescHtml:
        'Compare mistakes made by <code>BaseLineFashionCNN</code> and <code>Hardened Fashion Cascade</code> on the 10k Fashion-MNIST test set. Click any off-diagonal cell to inspect confusing garment pairs.',
      baseAtlasTitle: "BaseLineFashionCNN mistakes",
      hardAtlasTitle: "Hardened Fashion Cascade mistakes",
    },
  },
};

function createModeState() {
  return {
    loaded: false,
    loadingPromise: null,
    baseSession: null,
    hardSession: null,
    atlasData: null,
    atlasPromise: null,
    neuronAtlas: null,
    neuronSpritesImg: null,
    umapStaticCanvas: null,
    umapStaticSize: null,
    umap2dBuckets: null,
    umap3dData: null,
    umap3dPromise: null,
    umapSpritesMeta: null,
    umapSpritesImg: null,
    umapSpritesPromise: null,
    umapDenseMeta: null,
    umapDenseImg: null,
    umapDensePromise: null,
    umapDenseImagesCanvas: null,
    umapDenseImagesSize: null,
    sampleCursor: 0,
  };
}

const modeStore = {
  digits: createModeState(),
  fashion: createModeState(),
};

let activeMode = "digits";
let fashionStage = "base"; // "base" | "specialist"

function cfg() {
  return MODE_CONFIGS[activeMode];
}

function store() {
  return modeStore[activeMode];
}

function getActiveArchConfig() {
  if (activeMode === "digits") return DIGITS_ARCH_CONFIG;
  return fashionStage === "specialist" ? FASHION_SPEC_ARCH_CONFIG : FASHION_BASE_ARCH_CONFIG;
}

function getClassName(idx, mode = activeMode) {
  const c = MODE_CONFIGS[mode];
  const st = modeStore[mode];
  const names = (st.atlasData && st.atlasData.class_names) || c.classNames;
  return names[idx] !== undefined ? names[idx] : String(idx);
}

function getShortName(idx, mode = activeMode) {
  const c = MODE_CONFIGS[mode];
  const st = modeStore[mode];
  const names = (st.atlasData && st.atlasData.short_names) || c.shortNames;
  return names[idx] !== undefined ? names[idx] : String(idx);
}

// ---------------------------------------------------------------------------
// 1. Lenis Smooth Scroll + GSAP ScrollTrigger Choreography
// ---------------------------------------------------------------------------
let lenisInstance = null;

function initSmoothScrollAndAnimations() {
  if (typeof gsap === "undefined" || typeof ScrollTrigger === "undefined") {
    return;
  }
  gsap.registerPlugin(ScrollTrigger);

  if (typeof Lenis !== "undefined") {
    lenisInstance = new Lenis({
      duration: 1.15,
      easing: (t) => Math.min(1, 1.001 - Math.pow(2, -10 * t)),
      smoothWheel: true,
    });

    lenisInstance.on("scroll", ScrollTrigger.update);
    gsap.ticker.add((time) => lenisInstance.raf(time * 1000));
    gsap.ticker.lagSmoothing(0);
    lenisInstance.stop();
  }

  document.querySelectorAll("[data-scroll-to]").forEach((link) => {
    link.addEventListener("click", (e) => {
      const target = link.getAttribute("data-scroll-to");
      if (!target) return;
      e.preventDefault();
      if (target === "#xray-panel") {
        setStudioTab("xray");
      } else if (target === "#atlas") {
        setStudioTab("atlas");
      }
      const scrollDest = target === "#xray-panel" || target === "#atlas" ? "#lab" : target;
      if (lenisInstance) {
        lenisInstance.scrollTo(scrollDest, { offset: -20 });
      } else {
        document.querySelector(scrollDest)?.scrollIntoView({ behavior: "smooth" });
      }
    });
  });

  gsap.to("#scroll-progress-bar", {
    scaleX: 1,
    ease: "none",
    scrollTrigger: {
      trigger: document.body,
      start: "top top",
      end: "bottom bottom",
      scrub: true,
    },
  });

  gsap.set(".js-hero-reveal", { y: 10, opacity: 0 });

  gsap.utils.toArray(".js-reveal").forEach((el) => {
    gsap.from(el, {
      y: 12,
      opacity: 0,
      duration: 0.42,
      ease: "power2.out",
      clearProps: "transform",
      scrollTrigger: { trigger: el, start: "top 92%", once: true },
    });
  });
}

function playHeroReveal() {
  if (lenisInstance) lenisInstance.start();
  if (typeof gsap !== "undefined") {
    gsap.to(".js-hero-reveal", {
      y: 0,
      opacity: 1,
      duration: 0.44,
      stagger: 0.05,
      ease: "power2.out",
      overwrite: "auto",
    });
  }
  if (typeof ScrollTrigger !== "undefined") ScrollTrigger.refresh();
}

// ---------------------------------------------------------------------------
// 2. Build Static UI Grids (Probability Bars, X-Ray Canvases, UMAP Legend)
// ---------------------------------------------------------------------------
const probListEl = document.getElementById("prob-list");
const probRows = [];
for (let d = 0; d < 10; d++) {
  const row = document.createElement("div");
  row.className = "prob-row";
  row.innerHTML = `
    <span class="prob-row__digit mono">${d}</span>
    <div class="prob-bars">
      <div class="prob-track"><div class="prob-fill--base"></div></div>
      <div class="prob-track"><div class="prob-fill--hard"></div></div>
    </div>
    <span class="prob-row__pct mono">0% / 0%</span>
  `;
  probListEl.appendChild(row);
  probRows.push({
    row,
    labelEl: row.querySelector(".prob-row__digit"),
    baseFill: row.querySelector(".prob-fill--base"),
    hardFill: row.querySelector(".prob-fill--hard"),
    pct: row.querySelector(".prob-row__pct"),
  });
}

function refreshProbRowLabels() {
  const isFashion = activeMode === "fashion";
  probListEl.classList.toggle("is-fashion", isFashion);
  for (let d = 0; d < 10; d++) {
    const name = getClassName(d);
    probRows[d].labelEl.textContent = name;
    probRows[d].labelEl.title = name;
  }
}

function buildXrayCanvases(containerId, size) {
  const container = document.getElementById(containerId);
  const items = [];
  const palette = XRAY ? XRAY.FILTER_PALETTE : null;
  for (let i = 0; i < 8; i++) {
    const c = document.createElement("canvas");
    c.width = size;
    c.height = size;
    if (palette && XRAY) {
      c.style.borderTop = `2px solid ${XRAY.rgbCss(palette[i], 0.95)}`;
    }
    container.appendChild(c);
    items.push({ canvas: c, ctx: c.getContext("2d") });
  }
  return items;
}

const conv1Canvases = buildXrayCanvases("conv1-grid", 28);
const conv2Canvases = buildXrayCanvases("conv2-grid", 14);
const conv3Canvases = buildXrayCanvases("conv3-grid", 14);
const nnGraphWrap = document.getElementById("nn-graph-wrap");
const nnGraphCanvas = document.getElementById("nn-graph-canvas");
const nnFullscreenBtn = document.getElementById("nn-fullscreen-btn");
const nnInspectorEl = document.getElementById("nn-inspector");
const nnInsCloseBtn = document.getElementById("nn-ins-close");
let currentNeuronSelection = null;

const nnGraph =
  XRAY && nnGraphCanvas
    ? new XRAY.NetworkGraphView(nnGraphCanvas, {
        onSelect: (sel) => {
          currentNeuronSelection = sel;
          renderNeuronInspector(sel);
          window.dispatchEvent(new CustomEvent("featurescope:neuronselect", { detail: { selection: sel } }));
        },
      })
    : null;

let lastUmapPoints = [];
let lastUmapActiveIdx = 0;
let lastTop3Classes = [0, 1, 2];
let umapShowTethers = true;
let lastHighDSim = null;
let ambientEngine = null;

const umapLegendEl = document.getElementById("umap-legend");
function buildUmapLegend() {
  syncUmapLegendFocusUi();
}
buildUmapLegend();

// ---------------------------------------------------------------------------
// 3. ONNX Sessions & Test Atlas Loading (Per-Mode, Fashion Lazy-Loaded)
// ---------------------------------------------------------------------------
let isInferring = false;
let pendingInference = false;
let pendingOcclusion = false;
let ortConfigured = false;

const API_STORAGE_KEY = "featurescope_api_url";
const DEFAULT_API_URL = "https://featurescope.onrender.com";
const apiState = {
  baseUrl: "",
  connected: false,
  health: null,
  checked: false,
  waking: false,
  optedOutWasm: false,
  probePromise: null,
  wakePromise: null,
  lastMs: null,
};

function normalizeApiBaseUrl(raw) {
  return String(raw || "").trim().replace(/\/+$/, "");
}

function isRenderApiTarget(baseUrl) {
  const host = (window.location && window.location.hostname) || "";
  if (!baseUrl) return host === "featurescope.onrender.com";
  return baseUrl.indexOf("featurescope.onrender.com") !== -1;
}

function isApiOptedOutToWasm() {
  if (apiState.optedOutWasm) return true;
  try {
    const params = new URLSearchParams(window.location.search || "");
    const q = normalizeApiBaseUrl(params.get("api") || "");
    return q === "wasm" || q === "off";
  } catch (_) {
    return false;
  }
}

function resolveInitialApiUrl() {
  try {
    const params = new URLSearchParams(window.location.search || "");
    const fromQuery = params.get("api");
    if (fromQuery !== null) {
      const cleaned = normalizeApiBaseUrl(fromQuery);
      if (!cleaned || cleaned === "wasm" || cleaned === "off" || cleaned === "local") {
        apiState.optedOutWasm = true;
        return "";
      }
      localStorage.setItem(API_STORAGE_KEY, cleaned);
      return cleaned;
    }
    const stored = localStorage.getItem(API_STORAGE_KEY);
    // Clear legacy persisted "wasm" opt-out so Render is always the default when opened
    if (stored === "wasm") {
      localStorage.removeItem(API_STORAGE_KEY);
    } else {
      const fromStorage = normalizeApiBaseUrl(stored);
      if (fromStorage) return fromStorage;
    }
  } catch (_) {
    // ignore storage errors
  }
  if (typeof window.FEATURESCOPE_API_URL === "string" && window.FEATURESCOPE_API_URL.trim()) {
    return normalizeApiBaseUrl(window.FEATURESCOPE_API_URL);
  }
  const host = (window.location && window.location.hostname) || "";
  if (host === "featurescope.onrender.com") {
    return "";
  }
  return DEFAULT_API_URL;
}

async function fetchHealthOnce(targetUrl, timeoutMs) {
  const healthEndpoint = targetUrl ? `${targetUrl}/api/health` : "./api/health";
  const ctrl = typeof AbortController === "function" ? new AbortController() : null;
  const timer = ctrl ? setTimeout(() => ctrl.abort(), timeoutMs) : null;
  try {
    const res = await fetch(healthEndpoint, {
      method: "GET",
      signal: ctrl ? ctrl.signal : undefined,
    });
    if (!res.ok) return null;
    const data = await res.json();
    if (!data || data.status !== "ok") return null;
    return data;
  } catch (_) {
    return null;
  } finally {
    if (timer) clearTimeout(timer);
  }
}

function startBackgroundRenderWake(targetUrl) {
  if (apiState.connected || apiState.wakePromise || isApiOptedOutToWasm()) return;
  const wakeTarget = targetUrl !== undefined ? targetUrl : DEFAULT_API_URL;
  apiState.waking = true;
  updateStatusIndicator();

  apiState.wakePromise = (async () => {
    try {
      // Allow Render free tier up to ~55s to finish cold-starting without blocking the UI
      for (let attempt = 0; attempt < 2; attempt++) {
        if (apiState.connected || isApiOptedOutToWasm()) return false;
        const data = await fetchHealthOnce(wakeTarget, 28000);
        if (data && !isApiOptedOutToWasm()) {
          apiState.baseUrl = wakeTarget;
          apiState.connected = true;
          apiState.health = data;
          apiState.checked = true;
          apiState.waking = false;
          updateStatusIndicator();
          refreshServerModalReadout();
          if (hasInk) scheduleInference(true);
          return true;
        }
        if (attempt === 0) {
          await new Promise((r) => setTimeout(r, 2500));
        }
      }
      return false;
    } finally {
      apiState.waking = false;
      apiState.wakePromise = null;
      updateStatusIndicator();
      refreshServerModalReadout();
    }
  })();
}

function float32ToBase64(f32) {
  const bytes = new Uint8Array(f32.buffer, f32.byteOffset, f32.byteLength);
  let bin = "";
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    bin += String.fromCharCode.apply(null, bytes.subarray(i, Math.min(i + chunk, bytes.length)));
  }
  return btoa(bin);
}

function base64ToFloat32(b64) {
  if (!b64) return null;
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) {
    bytes[i] = bin.charCodeAt(i);
  }
  return new Float32Array(bytes.buffer);
}

async function probeBackendApi(explicitUrl = null) {
  if (explicitUrl === null && isApiOptedOutToWasm()) {
    apiState.baseUrl = "";
    apiState.checked = true;
    apiState.connected = false;
    apiState.health = null;
    apiState.waking = false;
    return false;
  }
  if (explicitUrl === null && apiState.probePromise) return apiState.probePromise;

  const host = (window.location && window.location.hostname) || "";
  const isLocalHost = host === "localhost" || host === "127.0.0.1";
  const targetUrl =
    explicitUrl !== null
      ? normalizeApiBaseUrl(explicitUrl)
      : normalizeApiBaseUrl(apiState.baseUrl || resolveInitialApiUrl());

  const timeoutMs = explicitUrl !== null ? 15000 : 4500;

  const runProbe = (async () => {
    try {
      // On localhost, briefly check local uvicorn first; otherwise connect straight to Render default
      if (explicitUrl === null && isLocalHost && targetUrl === DEFAULT_API_URL) {
        const localData = await fetchHealthOnce("", 700);
        if (localData) {
          apiState.baseUrl = "";
          apiState.connected = true;
          apiState.health = localData;
          apiState.checked = true;
          apiState.waking = false;
          return true;
        }
      }

      const data = await fetchHealthOnce(targetUrl, timeoutMs);
      if (data) {
        apiState.baseUrl = targetUrl;
        apiState.connected = true;
        apiState.health = data;
        apiState.checked = true;
        apiState.waking = false;
        return true;
      }

      apiState.connected = false;
      apiState.health = null;
      apiState.checked = true;

      // If Render default is cold-starting (>4.5s), continue waking it in the background while WASM serves immediately
      if (explicitUrl === null && isRenderApiTarget(targetUrl)) {
        apiState.baseUrl = targetUrl;
        startBackgroundRenderWake(targetUrl);
      }
      return false;
    } finally {
      apiState.probePromise = null;
    }
  })();

  if (explicitUrl === null) apiState.probePromise = runProbe;
  return runProbe;
}

async function ensureWasmSessionsForMode(mode) {
  const st = modeStore[mode];
  const c = MODE_CONFIGS[mode];
  if (!st || !c) return;
  if (st.baseSession && st.hardSession) return;
  if (!ortConfigured && typeof ort !== "undefined") {
    ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
    ort.env.wasm.numThreads = 1;
    ortConfigured = true;
  }
  if (!st.baseSession && typeof ort !== "undefined") {
    try {
      st.baseSession = await ort.InferenceSession.create(c.urls.baseline, {
        executionProviders: ["wasm"],
      });
    } catch (err) {
      console.error(`Failed to load ${c.urls.baseline}:`, err);
    }
  }
  if (!st.hardSession && typeof ort !== "undefined") {
    try {
      const res = await fetch(c.urls.hardened, { method: "HEAD" });
      if (res.ok) {
        st.hardSession = await ort.InferenceSession.create(c.urls.hardened, {
          executionProviders: ["wasm"],
        });
      }
    } catch (err) {
      console.error(`Failed to load ${c.urls.hardened}:`, err);
    }
  }
}

async function callBackendInfer(mode, batchData, N) {
  const endpoint = apiState.baseUrl ? `${apiState.baseUrl}/api/infer` : "./api/infer";
  const res = await fetch(endpoint, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      mode,
      batch: N,
      input_b64: float32ToBase64(batchData),
    }),
  });
  if (!res.ok) throw new Error(`Backend /api/infer HTTP ${res.status}`);
  return res.json();
}

async function callBackendOcclusion(mode, normTensor, targetClass, baseWinProb) {
  const endpoint = apiState.baseUrl ? `${apiState.baseUrl}/api/occlusion` : "./api/occlusion";
  const res = await fetch(endpoint, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      mode,
      input_b64: float32ToBase64(normTensor),
      target_class: targetClass,
      base_win_prob: baseWinProb,
    }),
  });
  if (!res.ok) throw new Error(`Backend /api/occlusion HTTP ${res.status}`);
  return res.json();
}

const statusPillEl = document.getElementById("model-status");
const statusTextEl = document.getElementById("model-status-text");
const footerEngineBadgeEl = document.getElementById("footer-engine-badge");

function updateStatusIndicator() {
  const st = store();
  const c = cfg();
  statusPillEl.classList.remove("is-ready", "is-error");

  if (window.location.protocol === "file:" && !apiState.connected) {
    statusPillEl.classList.add("is-error");
    statusTextEl.textContent = "Serve via http.server";
    return;
  }

  if (st.loadingPromise && !st.loaded) {
    statusTextEl.textContent =
      activeMode === "fashion" ? "Loading Fashion models…" : "Loading models…";
    return;
  }

  if (apiState.connected) {
    const isRender = isRenderApiTarget(apiState.baseUrl);
    statusPillEl.classList.add("is-ready");
    statusTextEl.textContent = `${c.datasetShort} ready · ${isRender ? "Render" : "FastAPI"}`;
    if (footerEngineBadgeEl) {
      footerEngineBadgeEl.textContent = isRender
        ? "Render FastAPI Server · Native ONNX + WASM fallback"
        : "FastAPI Server · Native ONNX + WASM fallback";
    }
    return;
  }

  if (footerEngineBadgeEl) {
    footerEngineBadgeEl.textContent = apiState.waking
      ? "Waking Render server… · Browser WASM active"
      : "Client-side WASM · Zero servers";
  }

  if (st.baseSession && st.hardSession) {
    statusPillEl.classList.add("is-ready");
    statusTextEl.textContent = apiState.waking
      ? `${c.datasetShort} · Waking Render`
      : `${c.datasetShort} ready · WASM`;
  } else if (st.baseSession) {
    statusPillEl.classList.add("is-ready");
    statusTextEl.textContent = `${c.datasetShort} baseline ready`;
  } else {
    statusPillEl.classList.add("is-error");
    statusTextEl.textContent = `${c.datasetShort} load failed`;
  }
}

async function ensureAtlasLoaded(mode = activeMode) {
  const st = modeStore[mode];
  const c = MODE_CONFIGS[mode];
  if (!st || !c || !c.urls.atlas) return null;
  if (st.atlasData) return st.atlasData;
  if (st.atlasPromise) return st.atlasPromise;

  st.atlasPromise = (async () => {
    try {
      const atlasRes = await fetch(c.urls.atlas);
      if (!atlasRes.ok) throw new Error(`HTTP ${atlasRes.status}`);
      st.atlasData = await atlasRes.json();
      if (activeMode === mode) {
        syncHeroMetricsForMode();
        buildUmapLegend();
        refreshProbRowLabels();
        prerenderUmapAtlas(mode);
        if (umapViewMode === "3d") {
          syncUmap3dDataset(mode);
        }
        renderUmapPoints(lastUmapPoints, lastUmapActiveIdx);
        renderConfusionMatrixAndMistakes(null, null);
      }
      window.dispatchEvent(new CustomEvent("featurescope:atlasready", { detail: { mode } }));
      return st.atlasData;
    } catch (err) {
      console.error(`Failed to load ${c.urls.atlas}:`, err);
      return null;
    } finally {
      st.atlasPromise = null;
    }
  })();

  return st.atlasPromise;
}

async function ensureModeLoaded(mode) {
  const st = modeStore[mode];
  if (st.loaded) return st;
  if (st.loadingPromise) return st.loadingPromise;

  const c = MODE_CONFIGS[mode];

  st.loadingPromise = (async () => {
    if (activeMode === mode) updateStatusIndicator();

    // Probe FastAPI native-ONNX backend on first load (no-op if already checked)
    if (!apiState.checked) {
      await probeBackendApi(null);
    }

    if (window.location.protocol === "file:" && !apiState.connected) {
      st.loadingPromise = null;
      if (activeMode === mode) updateStatusIndicator();
      return st;
    }

    // Start 2D & 3D UMAP atlases immediately in parallel so 3D embedding is always ready without waiting for ONNX or drawing
    const atlasTask = ensureAtlasLoaded(mode);
    ensureUmap3dLoaded(mode);
    if (umapDisplayMode === "images") {
      ensureUmapDenseSpritesLoaded(mode);
    }
    if (umapViewMode === "3d" && activeMode === mode) {
      syncUmap3dDataset(mode);
    }

    // Only download browser WASM ONNX sessions if FastAPI backend is not connected
    if (!apiState.connected) {
      await ensureWasmSessionsForMode(mode);
    }

    await atlasTask;

    // Load mechanistic neuron atlas + sprite sheet (non-blocking for inference)
    try {
      const nRes = await fetch(c.urls.neuronAtlas);
      if (nRes.ok) {
        st.neuronAtlas = await nRes.json();
        const spriteImg = new Image();
        spriteImg.onload = () => {
          st.neuronSpritesImg = spriteImg;
          if (activeMode === mode && currentNeuronSelection) {
            renderNeuronInspector(currentNeuronSelection);
          }
          window.dispatchEvent(new CustomEvent("featurescope:atlasready", { detail: { mode } }));
        };
        spriteImg.src = c.urls.neuronSprites;
        if (activeMode === mode && currentNeuronSelection) {
          renderNeuronInspector(currentNeuronSelection);
        }
        window.dispatchEvent(new CustomEvent("featurescope:atlasready", { detail: { mode } }));
      }
    } catch (err) {
      console.error(`Failed to load ${c.urls.neuronAtlas}:`, err);
    }

    st.loaded = true;
    st.loadingPromise = null;
    if (activeMode === mode) {
      updateStatusIndicator();
      if (hasInk) {
        scheduleInference(true);
      } else {
        document.getElementById("hard-conf").textContent =
          apiState.connected || st.hardSession ? "Confidence: —" : "Waiting for model";
      }
    }
    return st;
  })();

  return st.loadingPromise;
}

// ---------------------------------------------------------------------------
// 4. Math & Distortion Helpers (Mode-Aware Normalization!)
// ---------------------------------------------------------------------------
function softmax(logits, offset = 0, len = 10) {
  let maxVal = -Infinity;
  for (let i = 0; i < len; i++) {
    const v = logits[offset + i];
    if (v > maxVal) maxVal = v;
  }
  const exps = new Float32Array(len);
  let sum = 0;
  for (let i = 0; i < len; i++) {
    const e = Math.exp(logits[offset + i] - maxVal);
    exps[i] = e;
    sum += e;
  }
  for (let i = 0; i < len; i++) exps[i] /= sum;
  return exps;
}

function shannonEntropy(probs) {
  let h = 0;
  for (let i = 0; i < probs.length; i++) {
    if (probs[i] > 1e-12) h -= probs[i] * Math.log(probs[i]);
  }
  return h;
}

function argmax(arr) {
  let best = 0;
  for (let i = 1; i < arr.length; i++) {
    if (arr[i] > arr[best]) best = i;
  }
  return best;
}

function applyDistortions28x28(img01, normalizeInput = cfg().normalizeInput) {
  const deg = Number(document.getElementById("distort-rot").value);
  const sx = Number(document.getElementById("distort-sx").value);
  const sy = Number(document.getElementById("distort-sy").value);
  const morph = Number(document.getElementById("distort-morph").value);
  const noise = Number(document.getElementById("distort-noise").value);

  let cur = Float32Array.from(img01);

  // 1. Rotation around (13.5, 13.5)
  if (Math.abs(deg) > 0.1) {
    const rad = (-deg * Math.PI) / 180;
    const c = Math.cos(rad);
    const s = Math.sin(rad);
    const out = new Float32Array(28 * 28);
    for (let y = 0; y < 28; y++) {
      for (let x = 0; x < 28; x++) {
        const dx = x - 13.5;
        const dy = y - 13.5;
        const srcX = dx * c - dy * s + 13.5;
        const srcY = dx * s + dy * c + 13.5;
        const x0 = Math.floor(srcX);
        const y0 = Math.floor(srcY);
        const wx = srcX - x0;
        const wy = srcY - y0;
        const get = (yy, xx) => (yy >= 0 && yy < 28 && xx >= 0 && xx < 28 ? cur[yy * 28 + xx] : 0);
        const top = get(y0, x0) * (1 - wx) + get(y0, x0 + 1) * wx;
        const bot = get(y0 + 1, x0) * (1 - wx) + get(y0 + 1, x0 + 1) * wx;
        out[y * 28 + x] = top * (1 - wy) + bot * wy;
      }
    }
    cur = out;
  }

  // 2. Sub-pixel translation
  if (Math.abs(sx) > 0.01 || Math.abs(sy) > 0.01) {
    cur = PRE.bilinearShift(cur, 28, 28, sy, sx);
  }

  // 3. Morphological stroke thinning (-) or thickening (+)
  if (Math.abs(morph) > 0.01) {
    const out = new Float32Array(28 * 28);
    const dilate = morph > 0;
    const alpha = Math.abs(morph);
    for (let y = 0; y < 28; y++) {
      for (let x = 0; x < 28; x++) {
        let extreme = dilate ? 0 : 1;
        for (let ky = -1; ky <= 1; ky++) {
          for (let kx = -1; kx <= 1; kx++) {
            const yy = y + ky;
            const xx = x + kx;
            const v = yy >= 0 && yy < 28 && xx >= 0 && xx < 28 ? cur[yy * 28 + xx] : 0;
            extreme = dilate ? Math.max(extreme, v) : Math.min(extreme, v);
          }
        }
        out[y * 28 + x] = cur[y * 28 + x] * (1 - alpha) + extreme * alpha;
      }
    }
    cur = out;
  }

  // 4. Deterministic pseudo-Gaussian noise (smooth slider scrubbing without flicker)
  if (noise > 0.001) {
    let seed = 1337;
    const rand = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 4294967296;
    };
    const out = new Float32Array(28 * 28);
    for (let i = 0; i < 28 * 28; i++) {
      const g = (rand() + rand() + rand() - 1.5) * 1.4;
      out[i] = Math.max(0, Math.min(1, cur[i] + g * noise));
    }
    cur = out;
  }

  // CRITICAL: Digits uses MNIST (x - 0.1307)/0.3081; Fashion uses RAW [0.0, 1.0]!
  const norm = new Float32Array(28 * 28);
  if (normalizeInput) {
    for (let i = 0; i < 28 * 28; i++) {
      norm[i] = (cur[i] - MNIST_MEAN) / MNIST_STD;
    }
  } else {
    for (let i = 0; i < 28 * 28; i++) {
      norm[i] = cur[i];
    }
  }
  return { img01: cur, norm };
}

// ---------------------------------------------------------------------------
// 5. Canvas Drawing, Multi-Item Segmentation & Inference Loop
// ---------------------------------------------------------------------------
const drawCanvas = document.getElementById("draw-canvas");
const drawCtx = drawCanvas.getContext("2d", { willReadFrequently: true });
const overlayCanvas = document.getElementById("box-overlay-canvas");
const overlayCtx = overlayCanvas.getContext("2d");
const canvasHintEl = document.getElementById("canvas-hint");
const brushSlider = document.getElementById("brush-size");
const brushValueEl = document.getElementById("brush-value");
const segStripEl = document.getElementById("seg-strip");
const segCountEl = document.getElementById("seg-count");
const sampleMetaEl = document.getElementById("sample-meta");

let isDrawing = false;
let isErasing = false;
let eraserPt = null;
let hasInk = false;
let lastPt = null;
let segmentedItems = [];
let activeItemIdx = 0;
let lastBatchResult = null;
let autoPlayTimer = null;

const xrayPillsEl = document.getElementById("xray-digit-pills");
const xrayFlowStripEl = document.getElementById("xray-all-digits-strip");
const xrayPlayBtn = document.getElementById("xray-play-btn");
const decompInputCanvas = document.getElementById("decomp-input");
const decompConv1Canvas = document.getElementById("decomp-conv1");
const decompConv2Canvas = document.getElementById("decomp-conv2");
const decompConv3Canvas = document.getElementById("decomp-conv3");
const fashionStageControlsEl = document.getElementById("fashion-stage-controls");
const xrayCascadeStatusEl = document.getElementById("xray-cascade-status");

function stopAutoPlay() {
  if (autoPlayTimer) {
    clearInterval(autoPlayTimer);
    autoPlayTimer = null;
  }
  if (xrayPlayBtn) {
    xrayPlayBtn.innerHTML = PLAY_ICON_HTML;
    xrayPlayBtn.classList.remove("btn--primary");
  }
}

// Canvas Undo Stack (Ctrl+Z / Cmd+Z)
const MAX_CANVAS_UNDO = 30;
const canvasUndoStack = [];

function pushCanvasUndoState() {
  if (!drawCanvas || !drawCtx) return;
  try {
    const imageData = drawCtx.getImageData(0, 0, drawCanvas.width, drawCanvas.height);
    canvasUndoStack.push({
      imageData,
      hasInk,
      sampleMetaText: sampleMetaEl ? sampleMetaEl.textContent : "",
    });
    if (canvasUndoStack.length > MAX_CANVAS_UNDO) {
      canvasUndoStack.shift();
    }
  } catch (_) {
    // Ignore getImageData errors
  }
}

function undoCanvasEdit() {
  if (canvasUndoStack.length === 0 || !drawCanvas || !drawCtx) return false;
  const prev = canvasUndoStack.pop();
  stopAutoPlay();
  drawCtx.putImageData(prev.imageData, 0, 0);
  hasInk = Boolean(prev.hasInk);
  if (sampleMetaEl) sampleMetaEl.textContent = prev.sampleMetaText || "";

  if (!hasInk) {
    overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
    segmentedItems = [];
    activeItemIdx = 0;
    lastBatchResult = null;
    canvasHintEl.classList.remove("is-hidden");
    segCountEl.textContent = `0 ${cfg().itemPlural}`;
    segStripEl.innerHTML = '<span class="empty-note mono">Draw above to segment</span>';
    resetReadouts();
  } else {
    canvasHintEl.classList.add("is-hidden");
    scheduleInference(true);
  }
  return true;
}

function clearAll({ recordUndo = false } = {}) {
  if (recordUndo && hasInk) {
    pushCanvasUndoState();
  }
  stopAutoPlay();
  drawCtx.fillStyle = "#000000";
  drawCtx.fillRect(0, 0, drawCanvas.width, drawCanvas.height);
  overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
  hasInk = false;
  segmentedItems = [];
  activeItemIdx = 0;
  lastBatchResult = null;
  canvasHintEl.classList.remove("is-hidden");
  segCountEl.textContent = `0 ${cfg().itemPlural}`;
  segStripEl.innerHTML = '<span class="empty-note mono">Draw above to segment</span>';
  if (sampleMetaEl) sampleMetaEl.textContent = "";
  resetReadouts();
}

function resetReadouts() {
  const c = cfg();
  const st = store();
  const isFashion = activeMode === "fashion";

  const decBaseEl = document.getElementById("decoded-base");
  const decHardEl = document.getElementById("decoded-hard");
  decBaseEl.textContent = "—";
  decHardEl.textContent = "—";
  decBaseEl.classList.toggle("is-fashion-text", isFashion);
  decHardEl.classList.toggle("is-fashion-text", isFashion);

  const baseDigitEl = document.getElementById("base-digit");
  const hardDigitEl = document.getElementById("hard-digit");
  baseDigitEl.textContent = "—";
  hardDigitEl.textContent = "—";
  baseDigitEl.classList.toggle("is-word", isFashion);
  hardDigitEl.classList.toggle("is-word", isFashion);

  document.getElementById("base-conf").textContent = "Confidence: —";
  document.getElementById("base-entropy").textContent = "Entropy: —";
  document.getElementById("base-ms").textContent = "— ms";
  document.getElementById("hard-conf").textContent = st.hardSession
    ? "Confidence: —"
    : "Waiting for model";
  document.getElementById("hard-ms").textContent = "— ms";

  const cascadeRow = document.getElementById("hard-cascade-row");
  if (cascadeRow) cascadeRow.hidden = true;
  const cascadeDetail = document.getElementById("hard-cascade-detail");
  if (cascadeDetail) cascadeDetail.textContent = "";

  const agreeBadge = document.getElementById("duel-agree-badge");
  if (agreeBadge) {
    agreeBadge.hidden = true;
    agreeBadge.classList.remove("is-diff");
  }
  const top3Strip = document.getElementById("duel-top3-strip");
  if (top3Strip) top3Strip.innerHTML = "";

  document.getElementById("latency-readout").textContent = "— ms";
  document.getElementById("occlusion-ms").textContent = "49× map";
  document.getElementById("umap-coords").textContent = "—";
  document.getElementById("xray-status").textContent = `Active ${c.itemSingular} #1`;

  if (xrayCascadeStatusEl) {
    xrayCascadeStatusEl.classList.remove("is-routed");
    xrayCascadeStatusEl.textContent = "Gate: idle";
  }

  probRows.forEach(({ row, baseFill, hardFill, pct }) => {
    row.classList.remove("is-top");
    baseFill.style.transform = "scaleX(0)";
    hardFill.style.transform = "scaleX(0)";
    pct.textContent = "0% / 0%";
  });

  conv1Canvases.forEach(({ ctx, canvas }) => ctx.clearRect(0, 0, canvas.width, canvas.height));
  conv2Canvases.forEach(({ ctx, canvas }) => ctx.clearRect(0, 0, canvas.width, canvas.height));
  conv3Canvases.forEach(({ ctx, canvas }) => ctx.clearRect(0, 0, canvas.width, canvas.height));
  [
    decompInputCanvas,
    decompConv1Canvas,
    decompConv2Canvas,
    decompConv3Canvas,
    document.getElementById("occlusion-canvas"),
  ].forEach((cv) => {
    if (cv) cv.getContext("2d").clearRect(0, 0, cv.width, cv.height);
  });
  if (xrayPillsEl) xrayPillsEl.innerHTML = "";
  if (xrayFlowStripEl) {
    xrayFlowStripEl.innerHTML = `<span class="empty-note mono">${c.lab.emptyStripHtml}</span>`;
  }
  if (nnGraph) nnGraph.setState(null);
  if (currentNeuronSelection) renderNeuronInspector(currentNeuronSelection);
  renderUmapPoints([], 0);
}

function drawEraserRing() {
  if (!isErasing || !eraserPt) return;
  const r = (Number(brushSlider.value) * 1.35) / 2;
  overlayCtx.save();
  overlayCtx.beginPath();
  overlayCtx.arc(eraserPt.x, eraserPt.y, r, 0, Math.PI * 2);
  overlayCtx.strokeStyle = "rgba(237, 237, 237, 0.72)";
  overlayCtx.lineWidth = 1.25;
  overlayCtx.setLineDash([3, 3]);
  overlayCtx.stroke();
  overlayCtx.restore();
}

function drawBoundingBoxes(segments) {
  overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
  segments.forEach((seg, idx) => {
    const { x0, y0, x1, y1 } = seg.box;
    const isSel = idx === activeItemIdx;
    overlayCtx.strokeStyle = isSel ? "#47a8ff" : "rgba(237, 237, 237, 0.45)";
    overlayCtx.lineWidth = isSel ? 1.75 : 1.1;
    overlayCtx.setLineDash(isSel ? [] : [4, 3]);
    overlayCtx.strokeRect(x0 - 2, y0 - 2, x1 - x0 + 4, y1 - y0 + 4);
    overlayCtx.setLineDash([]);
    overlayCtx.fillStyle = isSel ? "#47a8ff" : "#a1a1a6";
    overlayCtx.font = '500 11px "IBM Plex Mono", monospace';
    overlayCtx.fillText(`#${idx + 1}`, Math.max(2, x0), Math.max(12, y0 - 5));
  });
  drawEraserRing();
}

function renderSegmentedStrip(segments, activeDistortedImg01) {
  const c = cfg();
  segCountEl.textContent = `${segments.length} ${segments.length === 1 ? c.itemSingular : c.itemPlural}`;
  segStripEl.innerHTML = "";
  if (segments.length === 0) {
    segStripEl.innerHTML = '<span class="empty-note mono">No strokes detected</span>';
    return;
  }

  segments.forEach((seg, idx) => {
    const tile = document.createElement("button");
    tile.type = "button";
    tile.className = `seg-tile${idx === activeItemIdx ? " is-selected" : ""}`;
    const cv = document.createElement("canvas");
    cv.width = 28;
    cv.height = 28;
    const cCtx = cv.getContext("2d");
    const src = idx === activeItemIdx && activeDistortedImg01 ? activeDistortedImg01 : seg.image28x28;
    const imgData = cCtx.createImageData(28, 28);
    for (let i = 0; i < 28 * 28; i++) {
      const v = Math.round(src[i] * 255);
      imgData.data[i * 4] = v;
      imgData.data[i * 4 + 1] = v;
      imgData.data[i * 4 + 2] = v;
      imgData.data[i * 4 + 3] = 255;
    }
    cCtx.putImageData(imgData, 0, 0);

    const lbl = document.createElement("span");
    lbl.className = "mono";
    lbl.textContent = `#${idx + 1}`;
    tile.appendChild(cv);
    tile.appendChild(lbl);
    tile.addEventListener("click", () => {
      stopAutoPlay();
      selectActiveItem(idx, true);
    });
    segStripEl.appendChild(tile);
  });
}

function renderFeatureMaps(canvases, flatData, spatialSize, batchIdx) {
  if (!flatData) return;
  const plane = spatialSize * spatialSize;
  const baseOffset = batchIdx * 8 * plane;
  const palette = XRAY ? XRAY.FILTER_PALETTE : null;

  for (let ch = 0; ch < 8; ch++) {
    const { canvas, ctx } = canvases[ch];
    if (canvas.width !== spatialSize || canvas.height !== spatialSize) {
      canvas.width = spatialSize;
      canvas.height = spatialSize;
    }
    const start = baseOffset + ch * plane;
    let maxVal = 1e-5;
    for (let i = 0; i < plane; i++) {
      const v = flatData[start + i];
      if (v > maxVal) maxVal = v;
    }
    const img = ctx.createImageData(spatialSize, spatialSize);
    const col = palette ? palette[ch] : [56, 189, 248];
    for (let i = 0; i < plane; i++) {
      const t = Math.max(0, Math.min(1, flatData[start + i] / maxVal));
      const glow = t > 0.78 ? (t - 0.78) / 0.22 : 0;
      img.data[i * 4] = Math.round(15 + col[0] * t * 0.88 + (255 - col[0]) * glow * 0.5);
      img.data[i * 4 + 1] = Math.round(15 + col[1] * t * 0.88 + (255 - col[1]) * glow * 0.5);
      img.data[i * 4 + 2] = Math.round(16 + col[2] * t * 0.88 + (255 - col[2]) * glow * 0.5);
      img.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }
}

function renderAllItemsFlowStrip(batch) {
  if (!xrayPillsEl || !xrayFlowStripEl) return;
  const N = batch.processed.length;
  const c = cfg();
  const st = store();

  xrayPillsEl.innerHTML = "";
  xrayFlowStripEl.innerHTML = "";

  for (let i = 0; i < N; i++) {
    const hardProbs = batch.hardProbsAll ? batch.hardProbsAll[i] : null;
    const baseProbs = batch.baseProbsAll ? batch.baseProbsAll[i] : null;
    const probs = hardProbs || baseProbs;
    const predIdx = probs ? argmax(probs) : -1;
    const confPct = probs && predIdx >= 0 ? Math.round(probs[predIdx] * 100) : 0;
    const labelTxt = predIdx >= 0 ? getClassName(predIdx) : "?";
    const fullTxt = labelTxt;

    // 1. Pill button
    const pill = document.createElement("button");
    pill.type = "button";
    pill.className = `xray-digit-pill${i === activeItemIdx ? " is-active" : ""}`;
    pill.title = fullTxt;
    pill.textContent = `#${i + 1} → ${fullTxt} (${confPct}%)`;
    pill.addEventListener("click", () => {
      stopAutoPlay();
      selectActiveItem(i, true);
    });
    xrayPillsEl.appendChild(pill);

    // 2. Mini 3-stage pipeline card: Input -> Stage1 -> Stage3
    const card = document.createElement("button");
    card.type = "button";
    card.className = `digit-flow-card${i === activeItemIdx ? " is-active" : ""}`;

    const head = document.createElement("div");
    head.className = "digit-flow-card__head mono";
    head.innerHTML = `<span>${c.itemCap} #${i + 1}</span><span class="digit-flow-card__pred">${labelTxt} · ${confPct}%</span>`;

    const stages = document.createElement("div");
    stages.className = "digit-flow-card__stages";

    const cIn = document.createElement("canvas");
    cIn.width = 28;
    cIn.height = 28;
    const c1 = document.createElement("canvas");
    c1.width = 28;
    c1.height = 28;
    const c2 = document.createElement("canvas");
    c2.width = 28;
    c2.height = 28;

    if (XRAY) {
      XRAY.renderGrayDigit(cIn, batch.processed[i].img01);
      XRAY.renderColoredDecomposition(c1, batch.processed[i].img01, batch.conv1All, c.conv1Size, i);
      XRAY.renderColoredDecomposition(
        c2,
        batch.processed[i].img01,
        batch.conv3All || batch.conv2All,
        batch.conv3All ? c.conv3Size : c.conv2Size,
        i
      );
    }

    const a1 = document.createElement("span");
    a1.className = "digit-flow-card__arrow mono";
    a1.textContent = "→";
    const a2 = document.createElement("span");
    a2.className = "digit-flow-card__arrow mono";
    a2.textContent = "→";

    stages.append(cIn, a1, c1, a2, c2);
    card.append(head, stages);
    card.addEventListener("click", () => {
      stopAutoPlay();
      selectActiveItem(i, true);
    });
    xrayFlowStripEl.appendChild(card);
  }
}

function pushNetworkGraphState(batch) {
  if (!XRAY || !nnGraph || !batch || batch.processed.length === 0) return;

  const c = cfg();
  const st = store();
  const idx = activeItemIdx;
  const N = batch.processed.length;
  const activeImg = batch.processed[idx].img01;
  const hardProbsActive = batch.hardProbsAll ? batch.hardProbsAll[idx] : null;
  const baseProbsActive = batch.baseProbsAll ? batch.baseProbsAll[idx] : new Float32Array(10);

  const isFashionSpec = activeMode === "fashion" && fashionStage === "specialist";
  const c1Count = c.layerSizes[1];
  const c2Count = c.layerSizes[2];
  const c3Count = c.layerSizes[3];
  const fc1Count = c.layerSizes[4];

  if (isFashionSpec) {
    const specProbs = batch.specialistProbsAll
      ? batch.specialistProbsAll.subarray(idx * 3, idx * 3 + 3)
      : new Float32Array(3);
    const specWinLocal = argmax(specProbs);
    const specWinClass = FASHION_FOCUS_IDS[specWinLocal] ?? 0;
    const specPredLabel = getClassName(specWinClass);

    const conv1Energy = XRAY.normalizeVector(batch.specConv1EnergyAll, idx * c1Count, c1Count);
    const conv2Energy = XRAY.normalizeVector(batch.specConv2EnergyAll, idx * c2Count, c2Count);
    const conv3Energy = XRAY.normalizeVector(batch.specConv3EnergyAll, idx * c3Count, c3Count);
    const embedding = XRAY.normalizeVector(batch.specEmbeddingAll, idx * fc1Count, fc1Count);
    const rawEmbedding = batch.specEmbeddingAll
      ? batch.specEmbeddingAll.subarray(idx * fc1Count, (idx + 1) * fc1Count)
      : null;

    nnGraph.setState({
      img01: activeImg,
      conv1Energy,
      conv2Energy,
      conv3Energy,
      embedding,
      rawEmbedding,
      conv1Maps: null,
      conv2Maps: null,
      conv3Maps: null,
      fc1Spatial: null,
      probs: specProbs,
      isSpecialistView: true,
      cascadeRouted: batch.cascadeRoutedAll ? batch.cascadeRoutedAll[idx] >= 0.5 : false,
      digitIdx: idx,
      totalDigits: N,
      predLabel: specPredLabel,
    });
  } else {
    const activeProbs = hardProbsActive || baseProbsActive;
    const predLabel = getClassName(argmax(activeProbs));

    const conv1Energy = XRAY.normalizeVector(batch.conv1EnergyAll, idx * c1Count, c1Count);
    const conv2Energy = XRAY.normalizeVector(batch.conv2EnergyAll, idx * c2Count, c2Count);
    const conv3Energy = XRAY.normalizeVector(batch.conv3EnergyAll, idx * c3Count, c3Count);
    const embedding = XRAY.normalizeVector(batch.embeddingAll, idx * fc1Count, fc1Count);
    const rawEmbedding = batch.embeddingAll
      ? batch.embeddingAll.subarray(idx * fc1Count, (idx + 1) * fc1Count)
      : null;

    const c1Plane = c.conv1Size * c.conv1Size;
    const c2Plane = c.conv2Size * c.conv2Size;
    const c3Plane = c.conv3Size * c.conv3Size;
    const fc1Plane = c.fc1SpatialSize * c.fc1SpatialSize;

    const conv1Maps = batch.conv1MapsAll
      ? batch.conv1MapsAll.subarray(idx * c1Count * c1Plane, (idx + 1) * c1Count * c1Plane)
      : null;
    const conv2Maps = batch.conv2MapsAll
      ? batch.conv2MapsAll.subarray(idx * c2Count * c2Plane, (idx + 1) * c2Count * c2Plane)
      : null;
    const conv3Maps = batch.conv3MapsAll
      ? batch.conv3MapsAll.subarray(idx * c3Count * c3Plane, (idx + 1) * c3Count * c3Plane)
      : null;
    const fc1Spatial = batch.fc1SpatialAll
      ? batch.fc1SpatialAll.subarray(idx * fc1Count * fc1Plane, (idx + 1) * fc1Count * fc1Plane)
      : null;

    nnGraph.setState({
      img01: activeImg,
      conv1Energy,
      conv2Energy,
      conv3Energy,
      embedding,
      rawEmbedding,
      conv1Maps,
      conv2Maps,
      conv3Maps,
      fc1Spatial,
      probs: activeProbs,
      isSpecialistView: false,
      cascadeRouted: batch.cascadeRoutedAll ? batch.cascadeRoutedAll[idx] >= 0.5 : false,
      digitIdx: idx,
      totalDigits: N,
      predLabel,
    });
  }

  if (currentNeuronSelection) renderNeuronInspector(currentNeuronSelection);
}

function updateActiveItemViews(batch, runOccNow = false) {
  const N = batch.processed.length;
  if (N === 0) return;
  if (activeItemIdx >= N) activeItemIdx = N - 1;

  const c = cfg();
  const st = store();
  const isFashion = activeMode === "fashion";

  drawBoundingBoxes(segmentedItems);
  renderSegmentedStrip(segmentedItems, batch.processed[activeItemIdx].img01);
  renderAllItemsFlowStrip(batch);

  const baseProbsActive = batch.baseProbsAll ? batch.baseProbsAll[activeItemIdx] : new Float32Array(10);
  const hardProbsActive = batch.hardProbsAll ? batch.hardProbsAll[activeItemIdx] : null;

  if (batch.baseProbsAll) {
    const bTop = argmax(baseProbsActive);
    const baseDigitEl = document.getElementById("base-digit");
    baseDigitEl.classList.toggle("is-word", isFashion);
    baseDigitEl.textContent = getClassName(bTop);
    document.getElementById("base-conf").textContent = `Confidence: ${(baseProbsActive[bTop] * 100).toFixed(1)}%`;
    document.getElementById("base-entropy").textContent = `Entropy: ${shannonEntropy(baseProbsActive).toFixed(2)}`;
  }

  let activeWinClass = argmax(baseProbsActive);
  let activeWinProb = baseProbsActive[activeWinClass];

  const cascadeRow = document.getElementById("hard-cascade-row");
  const cascadeDetail = document.getElementById("hard-cascade-detail");

  if (hardProbsActive) {
    const hTop = argmax(hardProbsActive);
    activeWinClass = hTop;
    activeWinProb = hardProbsActive[hTop];

    const hardDigitEl = document.getElementById("hard-digit");
    hardDigitEl.classList.toggle("is-word", isFashion);
    hardDigitEl.textContent = getClassName(hTop);
    document.getElementById("hard-conf").textContent =
      `Calibrated: ${(hardProbsActive[hTop] * 100).toFixed(1)}%`;

    // Fashion Cascade Specialist Active badge & base vs specialist probability comparison
    const routed =
      isFashion &&
      batch.cascadeRoutedAll &&
      batch.cascadeRoutedAll[activeItemIdx] >= 0.5;
    if (cascadeRow && cascadeDetail) {
      if (routed && batch.fashionBaseProbsAll && batch.specialistProbsAll) {
        const bSlice = batch.fashionBaseProbsAll.subarray(activeItemIdx * 10, activeItemIdx * 10 + 10);
        const sSlice = batch.specialistProbsAll.subarray(activeItemIdx * 3, activeItemIdx * 3 + 3);
        const bLargeTop = argmax(bSlice);
        const sLocalTop = argmax(sSlice);
        const sClass = FASHION_FOCUS_IDS[sLocalTop] ?? 0;
        cascadeRow.hidden = false;
        cascadeDetail.textContent =
          `Base: ${getClassName(bLargeTop)} ${(bSlice[bLargeTop] * 100).toFixed(0)}% → Specialist: ${getClassName(sClass)} ${(sSlice[sLocalTop] * 100).toFixed(0)}%`;
      } else {
        cascadeRow.hidden = true;
        cascadeDetail.textContent = "";
      }
    }

    if (xrayCascadeStatusEl && isFashion) {
      xrayCascadeStatusEl.classList.toggle("is-routed", Boolean(routed));
      xrayCascadeStatusEl.textContent = routed
        ? "Specialist Active (T-shirt/top · Coat · Shirt)"
        : "Direct Base (non-focus)";
    }

    renderFeatureMaps(conv1Canvases, batch.conv1All, c.conv1Size, activeItemIdx);
    renderFeatureMaps(conv2Canvases, batch.conv2All, c.conv2Size, activeItemIdx);
    if (batch.conv3All) {
      renderFeatureMaps(conv3Canvases, batch.conv3All, c.conv3Size, activeItemIdx);
    }
  } else if (cascadeRow) {
    cascadeRow.hidden = true;
  }

  // Dual 10-class probability bars (GPU-composited scaleX)
  for (let d = 0; d < 10; d++) {
    const bp = baseProbsActive[d];
    const hp = hardProbsActive ? hardProbsActive[d] : 0;
    probRows[d].baseFill.style.transform = `scaleX(${Math.min(1, Math.max(0, bp)).toFixed(4)})`;
    probRows[d].hardFill.style.transform = `scaleX(${Math.min(1, Math.max(0, hp)).toFixed(4)})`;
    probRows[d].pct.textContent = hardProbsActive
      ? `${(bp * 100).toFixed(0)}% / ${(hp * 100).toFixed(0)}%`
      : `${(bp * 100).toFixed(1)}% / —`;
    probRows[d].row.classList.toggle("is-top", d === activeWinClass);
  }

  // Live Agreement Badge & Top-3 Compact Probability Strip
  const agreeBadge = document.getElementById("duel-agree-badge");
  if (agreeBadge && batch.baseProbsAll && hardProbsActive) {
    const bTopCls = argmax(baseProbsActive);
    const hTopCls = argmax(hardProbsActive);
    agreeBadge.hidden = false;
    if (bTopCls === hTopCls) {
      agreeBadge.classList.remove("is-diff");
      agreeBadge.textContent = "✓ Both agree";
    } else {
      agreeBadge.classList.add("is-diff");
      agreeBadge.textContent =
        uiComplexity === "beginner" ? "⚡ Hardened AI differs" : "⚡ Models disagree";
    }
  } else if (agreeBadge) {
    agreeBadge.hidden = true;
  }

  const top3Strip = document.getElementById("duel-top3-strip");
  if (top3Strip) {
    const ranked = Array.from({ length: 10 }, (_, idx) => ({
      idx,
      prob: hardProbsActive ? hardProbsActive[idx] : baseProbsActive[idx],
    }))
      .sort((a, b) => b.prob - a.prob)
      .slice(0, 3);
    top3Strip.innerHTML = ranked
      .map(
        (item, rankIdx) =>
          `<div class="duel-top3-chip${rankIdx === 0 ? " is-top" : ""}">` +
          `<div class="duel-top3-chip__row">` +
          `<span class="duel-top3-chip__lbl">${getClassName(item.idx)}</span>` +
          `<span class="duel-top3-chip__pct mono">${(item.prob * 100).toFixed(0)}%</span>` +
          `</div>` +
          `<div class="duel-top3-chip__bar"><div class="duel-top3-chip__fill" style="transform:scaleX(${Math.min(1, Math.max(0, item.prob)).toFixed(3)})"></div></div>` +
          `</div>`
      )
      .join("");
  }

  // Decomposition strip & 6-layer interactive neural network graph
  const activeImg = batch.processed[activeItemIdx].img01;
  const activeProbs = hardProbsActive || baseProbsActive;
  const predLabel = getClassName(argmax(activeProbs));
  document.getElementById("xray-status").textContent =
    `Active ${c.itemSingular} #${activeItemIdx + 1}/${N} → ${predLabel}`;

  if (XRAY) {
    if (decompInputCanvas) XRAY.renderGrayDigit(decompInputCanvas, activeImg);
    if (decompConv1Canvas) {
      XRAY.renderColoredDecomposition(decompConv1Canvas, activeImg, batch.conv1All, c.conv1Size, activeItemIdx);
    }
    if (decompConv2Canvas) {
      XRAY.renderColoredDecomposition(decompConv2Canvas, activeImg, batch.conv2All, c.conv2Size, activeItemIdx);
    }
    if (decompConv3Canvas) {
      XRAY.renderColoredDecomposition(
        decompConv3Canvas,
        activeImg,
        batch.conv3All || batch.conv2All,
        batch.conv3All ? c.conv3Size : c.conv2Size,
        activeItemIdx
      );
    }
    pushNetworkGraphState(batch);
  }

  // Multi-item UMAP radar pins + active halo (plus 28x28 thumbnail for Images view)
  if (batch.umapXYAll) {
    const embDim = batch.embeddingAll && N > 0 ? Math.floor(batch.embeddingAll.length / N) : 0;
    const points = [];
    for (let i = 0; i < N; i++) {
      const pArr = batch.hardProbsAll[i];
      const img01 = batch.processed && batch.processed[i] ? batch.processed[i].img01 : null;
      const top3ProbClasses = Array.from({ length: 10 }, (_, c) => c)
        .sort((a, b) => (pArr[b] || 0) - (pArr[a] || 0))
        .slice(0, 3);
      points.push({
        x: batch.umapXYAll[i * 2],
        y: batch.umapXYAll[i * 2 + 1],
        embedding:
          embDim > 0 && batch.embeddingAll
            ? batch.embeddingAll.subarray(i * embDim, (i + 1) * embDim)
            : null,
        thumbCanvas: createThumbCanvasFromImg01(img01),
        pred: argmax(pArr),
        probs: pArr,
        top3ProbClasses,
        label: getClassName(argmax(pArr)),
        idx: i,
      });
    }
    const enriched = projectLivePoints3d(points, activeMode);
    updateUmapCoordsLabel(enriched, activeItemIdx);
    renderUmapPoints(enriched, activeItemIdx);
    if (ambientEngine && enriched[activeItemIdx] && typeof enriched[activeItemIdx].pred === "number") {
      ambientEngine.triggerInferencePulse(CLASS_COLORS[enriched[activeItemIdx].pred]);
    }
  }

  if (runOccNow) {
    runBatchedOcclusion(
      batch.processed[activeItemIdx].img01,
      batch.processed[activeItemIdx].norm,
      activeWinClass,
      activeWinProb,
      activeMode
    );
  }

  window.dispatchEvent(
    new CustomEvent("featurescope:inference", {
      detail: { mode: activeMode, activeItemIdx },
    })
  );
}

function selectActiveItem(idx, withOcclusion = true) {
  if (!lastBatchResult || idx < 0 || idx >= lastBatchResult.processed.length) return;
  activeItemIdx = idx;
  updateActiveItemViews(lastBatchResult, withOcclusion);
}

async function runBatchedOcclusion(img01, normTensor, targetClass, baseWinProb, modeAtStart) {
  const st = modeStore[modeAtStart];
  const c = MODE_CONFIGS[modeAtStart];

  const GRID = 7;
  const PATCH = 4;
  const N = GRID * GRID; // 49 patches
  let ms = 0;
  let grid7 = null;

  if (apiState.connected) {
    try {
      const t0 = performance.now();
      const resp = await callBackendOcclusion(modeAtStart, normTensor, targetClass, baseWinProb);
      ms = typeof resp.ms === "number" ? resp.ms : performance.now() - t0;
      if (activeMode !== modeAtStart) return;
      if (Array.isArray(resp.grid7) && resp.grid7.length === N) {
        grid7 = new Float32Array(resp.grid7);
      }
    } catch (err) {
      console.warn("FastAPI occlusion failed, falling back to browser WASM:", err);
      apiState.connected = false;
      updateStatusIndicator();
      await ensureWasmSessionsForMode(modeAtStart);
    }
  }

  if (!grid7) {
    const activeSession = st.hardSession || st.baseSession;
    if (!activeSession) return;

    const batch = new Float32Array(N * 784);
    const eraseVal = c.eraseValue; // NORM_BLACK (-0.4242) in Digits, 0.0 in Fashion!

    for (let p = 0; p < N; p++) {
      const gy = Math.floor(p / GRID);
      const gx = p % GRID;
      const offset = p * 784;
      batch.set(normTensor, offset);
      for (let py = gy * PATCH; py < (gy + 1) * PATCH; py++) {
        for (let px = gx * PATCH; px < (gx + 1) * PATCH; px++) {
          batch[offset + py * 28 + px] = eraseVal;
        }
      }
    }

    const t0 = performance.now();
    const input = new ort.Tensor("float32", batch, [N, 1, 28, 28]);
    const outputs = st.hardSession
      ? await activeSession.run({ [activeSession.inputNames[0]]: input }, ["calibrated_probs"])
      : await activeSession.run({ [activeSession.inputNames[0]]: input });
    ms = performance.now() - t0;

    // Discard stale occlusion result if the user switched modes mid-flight
    if (activeMode !== modeAtStart) return;

    const probsData = st.hardSession
      ? outputs.calibrated_probs.data
      : (() => {
          const logits = outputs[activeSession.outputNames[0]].data;
          const allP = new Float32Array(N * 10);
          for (let i = 0; i < N; i++) {
            allP.set(softmax(logits, i * 10, 10), i * 10);
          }
          return allP;
        })();

    // Importance = how much erasing patch drops winning class probability
    grid7 = new Float32Array(N);
    for (let i = 0; i < N; i++) {
      grid7[i] = baseWinProb - probsData[i * 10 + targetClass];
    }
  }

  document.getElementById("occlusion-ms").textContent = `${ms.toFixed(1)} ms (49×)`;

  let maxAbs = 1e-4;
  for (let i = 0; i < N; i++) {
    if (Math.abs(grid7[i]) > maxAbs) maxAbs = Math.abs(grid7[i]);
  }

  // Bilinearly upsample 7x7 -> 28x28 and mask onto the drawn item
  const up28 = PRE.bilinearResize(grid7, 7, 7, 28, 28);
  const occCanvas = document.getElementById("occlusion-canvas");
  const occCtx = occCanvas.getContext("2d");
  const img = occCtx.createImageData(28, 28);

  for (let i = 0; i < 784; i++) {
    const ink = img01[i];
    const score = up28[i] / maxAbs; // [-1, +1]
    const mag = Math.min(1, Math.abs(score));
    const baseGray = ink * 210;
    let r = baseGray;
    let g = baseGray;
    let b = baseGray;
    const weight = 0.25 + 0.75 * ink;
    if (score >= 0) {
      g = Math.min(255, baseGray + mag * 220 * weight);
      r = Math.max(0, baseGray * (1 - 0.55 * mag));
      b = Math.min(255, baseGray + mag * 70 * weight);
    } else {
      r = Math.min(255, baseGray + mag * 235 * weight);
      g = Math.max(0, baseGray * (1 - 0.65 * mag));
      b = Math.max(0, baseGray * (1 - 0.55 * mag));
    }
    img.data[i * 4] = Math.round(r);
    img.data[i * 4 + 1] = Math.round(g);
    img.data[i * 4 + 2] = Math.round(b);
    img.data[i * 4 + 3] = 255;
  }
  occCtx.putImageData(img, 0, 0);
  window.dispatchEvent(new CustomEvent("featurescope:occlusion", { detail: { mode: modeAtStart } }));
}

async function scheduleInference(withOcclusion = false) {
  const modeAtStart = activeMode;
  const st = modeStore[modeAtStart];
  const c = MODE_CONFIGS[modeAtStart];

  if (!hasInk || (!apiState.connected && !st.baseSession && !st.hardSession)) return;
  if (isInferring) {
    pendingInference = true;
    pendingOcclusion = pendingOcclusion || withOcclusion;
    return;
  }

  isInferring = true;
  pendingInference = false;
  const runOccNow = withOcclusion;
  pendingOcclusion = false;

  try {
    const raw = drawCtx.getImageData(0, 0, drawCanvas.width, drawCanvas.height).data;
    const gray = new Float32Array(drawCanvas.width * drawCanvas.height);
    for (let i = 0; i < gray.length; i++) gray[i] = raw[i * 4] / 255.0;

    segmentedItems = PRE.segmentAndPreprocess(gray, drawCanvas.height, drawCanvas.width, {
      autoInvert: false,
    });

    if (segmentedItems.length === 0) {
      lastBatchResult = null;
      hasInk = false;
      canvasHintEl.classList.remove("is-hidden");
      overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
      drawEraserRing();
      renderSegmentedStrip([], null);
      resetReadouts();
      return;
    }

    if (activeItemIdx >= segmentedItems.length) {
      activeItemIdx = segmentedItems.length - 1;
    }

    // Apply live distortion sliders + mode-specific normalization (MNIST z-score vs Fashion raw [0,1])
    const processed = segmentedItems.map((seg) =>
      applyDistortions28x28(seg.image28x28, c.normalizeInput)
    );
    const N = processed.length;
    const batchData = new Float32Array(N * 784);
    for (let i = 0; i < N; i++) {
      batchData.set(processed[i].norm, i * 784);
    }

    let baseProbsAll = null;
    let hardProbsAll = null;
    let umapXYAll = null;
    let conv1All = null;
    let conv2All = null;
    let conv3All = null;
    let conv1EnergyAll = null;
    let conv2EnergyAll = null;
    let conv3EnergyAll = null;
    let embeddingAll = null;
    let conv1MapsAll = null;
    let conv2MapsAll = null;
    let conv3MapsAll = null;
    let fc1SpatialAll = null;
    // Fashion cascade extras (present on fashion_glassbox.onnx)
    let fashionBaseProbsAll = null;
    let specialistProbsAll = null;
    let cascadeRoutedAll = null;
    let specConv1EnergyAll = null;
    let specConv2EnergyAll = null;
    let specConv3EnergyAll = null;
    let specEmbeddingAll = null;
    let totalMs = 0;
    let usedBackend = false;

    const isFashion = modeAtStart === "fashion";

    if (apiState.connected) {
      try {
        const resp = await callBackendInfer(modeAtStart, batchData, N);
        if (activeMode !== modeAtStart) return;
        usedBackend = true;

        const bMs = typeof resp.base_ms === "number" ? resp.base_ms : 0;
        const hMs = typeof resp.hard_ms === "number" ? resp.hard_ms : 0;
        totalMs = bMs + hMs;

        if (resp.baseline_logits_b64) {
          const logits = base64ToFloat32(resp.baseline_logits_b64);
          baseProbsAll = [];
          const baseTokens = [];
          for (let i = 0; i < N; i++) {
            const p = softmax(logits, i * 10, 10);
            baseProbsAll.push(p);
            const top = argmax(p);
            baseTokens.push(isFashion ? getClassName(top, modeAtStart) : String(top));
          }
          const decBaseEl = document.getElementById("decoded-base");
          decBaseEl.classList.toggle("is-fashion-text", isFashion);
          decBaseEl.textContent = isFashion ? baseTokens.join(" · ") : baseTokens.join("");
          document.getElementById("base-ms").textContent = `${bMs.toFixed(1)} ms`;
        }

        const outMap = resp.outputs || {};
        if (outMap.calibrated_probs) {
          const calProbs = base64ToFloat32(outMap.calibrated_probs);
          umapXYAll = base64ToFloat32(outMap.umap_xy);
          conv1All = base64ToFloat32(outMap.conv1_top8);
          conv2All = base64ToFloat32(outMap.conv2_top8);
          conv3All = base64ToFloat32(outMap.conv3_top8);
          conv1EnergyAll = base64ToFloat32(outMap.conv1_energy);
          conv2EnergyAll = base64ToFloat32(outMap.conv2_energy);
          conv3EnergyAll = base64ToFloat32(outMap.conv3_energy);
          embeddingAll = base64ToFloat32(outMap.embedding);
          conv1MapsAll = base64ToFloat32(outMap.conv1_maps);
          conv2MapsAll = base64ToFloat32(outMap.conv2_maps);
          conv3MapsAll = base64ToFloat32(outMap.conv3_maps);
          fc1SpatialAll = base64ToFloat32(outMap.fc1_spatial);

          fashionBaseProbsAll = base64ToFloat32(outMap.base_probs);
          specialistProbsAll = base64ToFloat32(outMap.specialist_probs);
          cascadeRoutedAll = base64ToFloat32(outMap.cascade_routed);
          specConv1EnergyAll = base64ToFloat32(outMap.spec_conv1_energy);
          specConv2EnergyAll = base64ToFloat32(outMap.spec_conv2_energy);
          specConv3EnergyAll = base64ToFloat32(outMap.spec_conv3_energy);
          specEmbeddingAll = base64ToFloat32(outMap.spec_embedding);

          hardProbsAll = [];
          const hardTokens = [];
          for (let i = 0; i < N; i++) {
            const slice = calProbs.subarray(i * 10, i * 10 + 10);
            hardProbsAll.push(slice);
            const top = argmax(slice);
            hardTokens.push(isFashion ? getClassName(top, modeAtStart) : String(top));
          }

          const decHardEl = document.getElementById("decoded-hard");
          decHardEl.classList.toggle("is-fashion-text", isFashion);
          decHardEl.textContent = isFashion ? hardTokens.join(" · ") : hardTokens.join("");
          document.getElementById("hard-ms").textContent = `${hMs.toFixed(1)} ms`;
        }
      } catch (err) {
        console.warn("FastAPI inference failed, falling back to browser WASM:", err);
        apiState.connected = false;
        updateStatusIndicator();
        await ensureWasmSessionsForMode(modeAtStart);
        if (activeMode !== modeAtStart) return;
      }
    }

    if (!usedBackend) {
      const inputTensor = new ort.Tensor("float32", batchData, [N, 1, 28, 28]);

      // 1. Run Baseline model across all N items
      if (st.baseSession) {
        const t0 = performance.now();
        const baseOut = await st.baseSession.run({ [st.baseSession.inputNames[0]]: inputTensor });
        const bMs = performance.now() - t0;
        totalMs += bMs;

        if (activeMode !== modeAtStart) return;

        const logits = baseOut[st.baseSession.outputNames[0]].data;
        baseProbsAll = [];
        const baseTokens = [];
        for (let i = 0; i < N; i++) {
          const p = softmax(logits, i * 10, 10);
          baseProbsAll.push(p);
          const top = argmax(p);
          baseTokens.push(isFashion ? getClassName(top, modeAtStart) : String(top));
        }
        const decBaseEl = document.getElementById("decoded-base");
        decBaseEl.classList.toggle("is-fashion-text", isFashion);
        decBaseEl.textContent = isFashion ? baseTokens.join(" · ") : baseTokens.join("");
        document.getElementById("base-ms").textContent = `${bMs.toFixed(1)} ms`;
      }

      // 2. Run Hardened / Fashion Cascade GlassBox ONNX across all N items
      if (st.hardSession) {
        const t0 = performance.now();
        const hOut = await st.hardSession.run({ [st.hardSession.inputNames[0]]: inputTensor });
        const hMs = performance.now() - t0;
        totalMs += hMs;

        if (activeMode !== modeAtStart) return;

        const calProbs = hOut.calibrated_probs.data;
        umapXYAll = hOut.umap_xy.data;
        conv1All = hOut.conv1_top8.data;
        conv2All = hOut.conv2_top8.data;
        conv3All = hOut.conv3_top8 ? hOut.conv3_top8.data : null;
        conv1EnergyAll = hOut.conv1_energy ? hOut.conv1_energy.data : null;
        conv2EnergyAll = hOut.conv2_energy ? hOut.conv2_energy.data : null;
        conv3EnergyAll = hOut.conv3_energy ? hOut.conv3_energy.data : null;
        embeddingAll = hOut.embedding ? hOut.embedding.data : null;
        conv1MapsAll = hOut.conv1_maps ? hOut.conv1_maps.data : null;
        conv2MapsAll = hOut.conv2_maps ? hOut.conv2_maps.data : null;
        conv3MapsAll = hOut.conv3_maps ? hOut.conv3_maps.data : null;
        fc1SpatialAll = hOut.fc1_spatial ? hOut.fc1_spatial.data : null;

        // Fashion-only cascade outputs
        fashionBaseProbsAll = hOut.base_probs ? hOut.base_probs.data : null;
        specialistProbsAll = hOut.specialist_probs ? hOut.specialist_probs.data : null;
        cascadeRoutedAll = hOut.cascade_routed ? hOut.cascade_routed.data : null;
        specConv1EnergyAll = hOut.spec_conv1_energy ? hOut.spec_conv1_energy.data : null;
        specConv2EnergyAll = hOut.spec_conv2_energy ? hOut.spec_conv2_energy.data : null;
        specConv3EnergyAll = hOut.spec_conv3_energy ? hOut.spec_conv3_energy.data : null;
        specEmbeddingAll = hOut.spec_embedding ? hOut.spec_embedding.data : null;

        hardProbsAll = [];
        const hardTokens = [];
        for (let i = 0; i < N; i++) {
          const slice = calProbs.subarray(i * 10, i * 10 + 10);
          hardProbsAll.push(slice);
          const top = argmax(slice);
          hardTokens.push(isFashion ? getClassName(top, modeAtStart) : String(top));
        }

        const decHardEl = document.getElementById("decoded-hard");
        decHardEl.classList.toggle("is-fashion-text", isFashion);
        decHardEl.textContent = isFashion ? hardTokens.join(" · ") : hardTokens.join("");
        document.getElementById("hard-ms").textContent = `${hMs.toFixed(1)} ms`;
      }
    }

    document.getElementById("latency-readout").textContent = `${totalMs.toFixed(2)} ms`;
    const heroLatencyEl = document.getElementById("hero-latency");
    if (heroLatencyEl) heroLatencyEl.textContent = `${totalMs.toFixed(1)} ms`;

    lastBatchResult = {
      mode: modeAtStart,
      processed,
      baseProbsAll,
      hardProbsAll,
      umapXYAll,
      conv1All,
      conv2All,
      conv3All,
      conv1EnergyAll,
      conv2EnergyAll,
      conv3EnergyAll,
      embeddingAll,
      conv1MapsAll,
      conv2MapsAll,
      conv3MapsAll,
      fc1SpatialAll,
      fashionBaseProbsAll,
      specialistProbsAll,
      cascadeRoutedAll,
      specConv1EnergyAll,
      specConv2EnergyAll,
      specConv3EnergyAll,
      specEmbeddingAll,
    };

    updateActiveItemViews(lastBatchResult, runOccNow);
  } catch (err) {
    console.error("Studio inference error:", err);
  } finally {
    isInferring = false;
    if (pendingInference) {
      scheduleInference(pendingOcclusion);
    }
  }
}

// ---------------------------------------------------------------------------
// 6. Live 10,000-Sample Parametric UMAP Renderer (Navigable 2D + WebGL 3D)
// ---------------------------------------------------------------------------
const UMAP3D = window.FeatureScopeUmap3D || null;
const UMAP_RADAR = window.FeatureScopeRadar || null;
let umapViewMode = "3d"; // "2d" | "3d"
let umapDisplayMode = "images"; // "dots" | "images"
const umap2dCam = { zoom: 1.0, panX: 0.0, panY: 0.0 };
let umap3dViewer = null;
let umap3dSyncedMode = null;
let umap3dSyncingMode = null;
let umapResizeObserved = false;
let umapResizeTimer = null;

function getActiveUmapPoint(points = lastUmapPoints, activeIdx = lastUmapActiveIdx) {
  return points && points.length ? points[activeIdx] || points[0] : null;
}

function getEffectiveTop3List(points = lastUmapPoints, activeIdx = lastUmapActiveIdx) {
  const pt = getActiveUmapPoint(points, activeIdx);
  if (pt && Array.isArray(pt.top3ProbClasses) && pt.top3ProbClasses.length) {
    lastTop3Classes = pt.top3ProbClasses.slice(0, 3);
    return lastTop3Classes;
  }
  return lastTop3Classes;
}

function getEffectiveFocusedClasses(points = lastUmapPoints, activeIdx = lastUmapActiveIdx) {
  return new Set(getEffectiveTop3List(points, activeIdx));
}

function syncUmapLegendFocusUi() {
  if (umapLegendEl) {
    const top3 = getEffectiveTop3List();
    const activePt = getActiveUmapPoint();
    const probs = activePt && activePt.probs ? activePt.probs : null;
    umapLegendEl.innerHTML = "";
    top3.forEach((cls) => {
      const col = CLASS_COLORS[cls] || "#47a8ff";
      const chip = document.createElement("span");
      chip.className = "umap-chip is-focused";
      const prob = probs && typeof probs[cls] === "number" ? probs[cls] : null;
      const pctStr =
        prob !== null
          ? prob * 100 >= 1 || prob === 0
            ? ` · ${Math.round(prob * 100)}%`
            : ` · ${(prob * 100).toFixed(1)}%`
          : "";
      chip.innerHTML = `<i style="background:${col}"></i>${getClassName(cls)}${pctStr}`;
      umapLegendEl.appendChild(chip);
    });
    const errChip = document.createElement("span");
    errChip.className = "umap-chip";
    errChip.innerHTML = `<i style="background:#e5484d"></i>Mistakes`;
    umapLegendEl.appendChild(errChip);
  }
  const tethersBtn = document.getElementById("umap-tethers-btn");
  if (tethersBtn) {
    tethersBtn.classList.toggle("is-active", umapShowTethers);
    tethersBtn.setAttribute("aria-pressed", String(umapShowTethers));
  }
}

function applyUmapFocusToViewers() {
  const activePt = getActiveUmapPoint();
  const eff = getEffectiveFocusedClasses();
  syncUmapLegendFocusUi();
  updateUmap2dStatus();
  if (umap3dViewer && typeof umap3dViewer.setFocusedClasses === "function") {
    umap3dViewer.setFocusedClasses(eff, activePt ? activePt.probs : null);
  }
  if (umapViewMode === "2d") {
    renderUmapPoints(lastUmapPoints, lastUmapActiveIdx);
  }
}

function computeAndSyncHighDSim(points, activeIdx) {
  const st = store();
  const activePt = getActiveUmapPoint(points, activeIdx);
  if (!UMAP_RADAR || !st || !st.umapDenseMeta || !activePt || !activePt.embedding) {
    lastHighDSim = null;
  } else {
    lastHighDSim = UMAP_RADAR.computeHighDSimilarities(activePt.embedding, st.umapDenseMeta, 6, 6);
  }

  const eff = getEffectiveFocusedClasses(points, activeIdx);
  syncUmapLegendFocusUi();

  const neighbors = lastHighDSim ? lastHighDSim.topNeighbors : [];
  if (umap3dViewer) {
    if (typeof umap3dViewer.setFocusedClasses === "function") {
      umap3dViewer.setFocusedClasses(eff, activePt ? activePt.probs : null);
    }
    if (typeof umap3dViewer.setNeighborTethers === "function") {
      umap3dViewer.setNeighborTethers(neighbors, umapShowTethers);
    }
  }
}

function initUmap3dViewer() {
  if (umap3dViewer || !UMAP3D) return umap3dViewer;
  const glCanvas = document.getElementById("umap-gl-canvas");
  const hudCanvas = document.getElementById("umap-hud-canvas");
  const statusEl = document.getElementById("umap-3d-status");
  const spinBtn = document.getElementById("umap-3d-spin-btn");
  if (!glCanvas || !hudCanvas) return null;

  umap3dViewer = UMAP3D.createUmap3DViewer({
    glCanvas,
    hudCanvas,
    statusEl,
    classColors: CLASS_COLORS,
    getClassName,
    onSpinChange: (spinning) => {
      if (spinBtn) {
        spinBtn.classList.toggle("is-active", spinning);
        spinBtn.setAttribute("aria-pressed", String(spinning));
      }
    },
  });
  umap3dViewer.setDisplayMode(umapDisplayMode);
  return umap3dViewer;
}

async function ensureUmap3dLoaded(mode = activeMode) {
  const st = modeStore[mode];
  const c = MODE_CONFIGS[mode];
  if (!st || !c || !c.urls.umap3d) return null;
  if (st.umap3dData) return st.umap3dData;
  if (st.umap3dPromise) return st.umap3dPromise;

  st.umap3dPromise = (async () => {
    try {
      const res = await fetch(c.urls.umap3d);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      st.umap3dData = await res.json();
      return st.umap3dData;
    } catch (err) {
      console.error(`Failed to load ${c.urls.umap3d}:`, err);
      return null;
    } finally {
      st.umap3dPromise = null;
    }
  })();

  return st.umap3dPromise;
}

async function ensureUmapSpritesLoaded(mode = activeMode) {
  const st = modeStore[mode];
  const c = MODE_CONFIGS[mode];
  if (!st || !c || !c.urls.umapSpritesJson || !c.urls.umapSpritesImg) return null;
  if (st.umapSpritesMeta && st.umapSpritesImg) {
    return { meta: st.umapSpritesMeta, image: st.umapSpritesImg };
  }
  if (st.umapSpritesPromise) return st.umapSpritesPromise;

  st.umapSpritesPromise = (async () => {
    try {
      const [metaRes, imgObj] = await Promise.all([
        fetch(c.urls.umapSpritesJson),
        new Promise((resolve, reject) => {
          const img = new Image();
          img.onload = () => resolve(img);
          img.onerror = () => reject(new Error(`Failed to load ${c.urls.umapSpritesImg}`));
          img.src = c.urls.umapSpritesImg;
        }),
      ]);
      if (!metaRes.ok) throw new Error(`HTTP ${metaRes.status}`);
      st.umapSpritesMeta = await metaRes.json();
      st.umapSpritesImg = imgObj;
      if (ambientEngine) {
        ambientEngine.registerSprites(mode, st.umapSpritesMeta, st.umapSpritesImg);
      }
      return { meta: st.umapSpritesMeta, image: st.umapSpritesImg };
    } catch (err) {
      console.error(`Failed to load UMAP sprites for ${mode}:`, err);
      return null;
    } finally {
      st.umapSpritesPromise = null;
    }
  })();

  return st.umapSpritesPromise;
}

function getDenseSpriteCount(meta) {
  if (!meta) return 0;
  if (typeof meta.count === "number") return meta.count;
  if (Array.isArray(meta.items)) return meta.items.length;
  if (Array.isArray(meta.idx)) return meta.idx.length;
  return 0;
}

function iterateUmapSpriteMeta(meta, cb) {
  if (!meta) return;
  if (Array.isArray(meta.items)) {
    for (let i = 0; i < meta.items.length; i++) {
      const it = meta.items[i];
      cb(it.x2, it.y2, it.col, it.row, it.t, it.p, typeof it.z3 === "number" ? it.z3 : 0);
    }
    return;
  }
  const n = getDenseSpriteCount(meta);
  const zArr = meta.z3 || null;
  for (let i = 0; i < n; i++) {
    cb(meta.x2[i], meta.y2[i], meta.col[i], meta.row[i], meta.t[i], meta.p[i], zArr ? zArr[i] : 0);
  }
}

async function ensureUmapDenseSpritesLoaded(mode = activeMode) {
  const st = modeStore[mode];
  const c = MODE_CONFIGS[mode];
  if (!st || !c) return null;
  if (st.umapDenseMeta && st.umapDenseImg) {
    return { meta: st.umapDenseMeta, image: st.umapDenseImg };
  }
  if (st.umapDensePromise) return st.umapDensePromise;

  st.umapDensePromise = (async () => {
    const loadPair = async (metaUrl, imgUrl) => {
      const [metaRes, imgObj] = await Promise.all([
        fetch(metaUrl),
        new Promise((resolve, reject) => {
          const img = new Image();
          img.crossOrigin = "anonymous";
          img.onload = () => resolve(img);
          img.onerror = () => reject(new Error(`Failed to load ${imgUrl}`));
          img.src = imgUrl;
        }),
      ]);
      if (!metaRes.ok) throw new Error(`HTTP ${metaRes.status}`);
      const meta = await metaRes.json();
      return { meta, image: imgObj };
    };

    try {
      let result = null;
      if (apiState.connected) {
        try {
          const apiBase = apiState.baseUrl ? `${apiState.baseUrl}` : ".";
          result = await loadPair(
            `${apiBase}/api/umap-sprites/${mode}/meta`,
            `${apiBase}/api/umap-sprites/${mode}/sheet.png`
          );
        } catch (err) {
          console.warn(`FastAPI dense sprite fetch failed for ${mode}, falling back to static:`, err);
        }
      }
      if (!result && c.urls.umapDenseJson && c.urls.umapDenseImg) {
        try {
          result = await loadPair(c.urls.umapDenseJson, c.urls.umapDenseImg);
        } catch (err) {
          console.warn(`Static dense sprite fetch failed for ${mode}, falling back to 300-item sheet:`, err);
        }
      }
      if (!result) {
        result = await ensureUmapSpritesLoaded(mode);
      }
      if (result) {
        st.umapDenseMeta = result.meta;
        st.umapDenseImg = result.image;
        st.umapDenseImagesCanvas = null;
        if (ambientEngine) {
          ambientEngine.registerSprites(mode, result.meta, result.image);
        }
      }
      return result;
    } finally {
      st.umapDensePromise = null;
    }
  })();

  return st.umapDensePromise;
}

function createThumbCanvasFromImg01(img01) {
  if (!img01 || img01.length < 784) return null;
  const c = document.createElement("canvas");
  c.width = 28;
  c.height = 28;
  const ctx = c.getContext("2d");
  const id = ctx.createImageData(28, 28);
  const d = id.data;
  for (let p = 0; p < 784; p++) {
    const v = Math.max(0, Math.min(255, Math.round(img01[p] * 255)));
    const o = p * 4;
    d[o] = v;
    d[o + 1] = v;
    d[o + 2] = v;
    d[o + 3] = 255;
  }
  ctx.putImageData(id, 0, 0);
  return c;
}

function projectLivePoints3d(points, mode = activeMode) {
  if (!points || points.length === 0) return [];
  const st = modeStore[mode];
  const head = st && st.umap3dData && st.umap3dData.head;
  if (!head || !UMAP3D) return points;
  return points.map((pt) => {
    if (!pt.embedding) return pt;
    const coords = UMAP3D.projectEmbedding3D(pt.embedding, head);
    return coords ? { ...pt, z3: coords.z, x3: coords.x, y3: coords.y } : pt;
  });
}

function updateUmapCoordsLabel(points, activeIdx) {
  const el = document.getElementById("umap-coords");
  if (!el) return;
  if (!points || points.length === 0) {
    el.textContent = "—";
    return;
  }
  const curPt = points[activeIdx] || points[0];
  if (umapViewMode === "3d" && typeof curPt.x3 === "number" && typeof curPt.z3 === "number") {
    el.textContent = `#${activeIdx + 1}: (${curPt.x3.toFixed(2)}, ${curPt.y3.toFixed(2)}, ${curPt.z3.toFixed(2)})`;
  } else {
    el.textContent = `#${activeIdx + 1}: (${curPt.x.toFixed(2)}, ${curPt.y.toFixed(2)})`;
  }
}

async function syncUmap3dDataset(mode = activeMode) {
  const viewer = initUmap3dViewer();
  if (!viewer) return;
  if (umap3dSyncingMode === mode) return;
  umap3dSyncingMode = mode;
  try {
    const st = modeStore[mode];
    if (!st.umap3dData || !st.atlasData) {
      umap3dSyncedMode = null;
      viewer.showMessage("Loading 3D embedding…");
    }
    const [atlasData, umap3dData] = await Promise.all([
      ensureAtlasLoaded(mode),
      ensureUmap3dLoaded(mode),
    ]);
    if (activeMode !== mode) return;
    if (!umap3dData || !atlasData) {
      umap3dSyncedMode = null;
      viewer.showMessage("3D embedding unavailable");
      return;
    }
    viewer.setDataset({ mode, atlasData, umap3dData });
    umap3dSyncedMode = mode;
    if (umapDisplayMode === "images") {
      const sprites = await ensureUmapDenseSpritesLoaded(mode);
      if (activeMode === mode && sprites) {
        viewer.setSpriteData(sprites);
      }
    } else if (st.umapDenseMeta && st.umapDenseImg) {
      viewer.setSpriteData({ meta: st.umapDenseMeta, image: st.umapDenseImg });
    }
    lastUmapPoints = projectLivePoints3d(lastUmapPoints, mode);
    const activePt3d = getActiveUmapPoint(lastUmapPoints, lastUmapActiveIdx);
    const live3d = activePt3d
      ? [
          {
            ...activePt3d,
            origIdx: lastUmapActiveIdx,
            x: typeof activePt3d.x3 === "number" ? activePt3d.x3 : activePt3d.x,
            y: typeof activePt3d.y3 === "number" ? activePt3d.y3 : activePt3d.y,
            z: typeof activePt3d.z3 === "number" ? activePt3d.z3 : undefined,
          },
        ]
      : [];
    viewer.setLivePoints(live3d, 0);
    viewer.resize();
    requestAnimationFrame(() => {
      if (umapViewMode === "3d" && umap3dViewer) umap3dViewer.resize();
    });
    updateUmapCoordsLabel(lastUmapPoints, lastUmapActiveIdx);
  } finally {
    if (umap3dSyncingMode === mode) umap3dSyncingMode = null;
  }
}

function updateUmap2dStatus() {
  const el = document.getElementById("umap-2d-status");
  if (!el) return;
  const st = store();
  const activeMeta = st.umapDenseMeta || st.umapSpritesMeta;
  const eff = getEffectiveFocusedClasses();
  const perClass = activeMeta && activeMeta.per_class ? activeMeta.per_class : 100;
  const imgCount = eff ? eff.size * perClass : activeMeta ? getDenseSpriteCount(activeMeta) : 1000;
  const focusTag = eff ? (eff.size === 3 ? "Top 3 classes · " : `${eff.size} classes · `) : "";
  const base =
    umapDisplayMode === "images"
      ? `2D depth · ${focusTag}${imgCount.toLocaleString()} images · Scroll to zoom deeper`
      : `2D depth · ${focusTag}${st.atlasData ? (eff ? Math.round((st.atlasData.count / 10) * eff.size) : st.atlasData.count).toLocaleString() : "10,000"} pts · Scroll to zoom deeper`;
  el.textContent = Math.abs(umap2dCam.zoom - 1) > 0.05 ? `${base} · ${umap2dCam.zoom.toFixed(1)}×` : base;
}

function resetUmap2dView() {
  umap2dCam.zoom = 1.0;
  umap2dCam.panX = 0.0;
  umap2dCam.panY = 0.0;
  updateUmap2dStatus();
  renderUmapPoints(lastUmapPoints, lastUmapActiveIdx);
}

async function setUmapDisplayMode(repr) {
  const next = repr === "images" ? "images" : "dots";
  umapDisplayMode = next;

  document.querySelectorAll("#umap-repr-toggle .seg-toggle__btn").forEach((btn) => {
    const active = btn.dataset.umapRepr === next;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-pressed", String(active));
  });

  if (umap3dViewer) {
    umap3dViewer.setDisplayMode(next);
  }

  if (next === "images") {
    const st = store();
    if (!st.umapDenseMeta || !st.umapDenseImg) {
      const status2d = document.getElementById("umap-2d-status");
      if (status2d && umapViewMode === "2d") status2d.textContent = "Loading 1,000 sample images…";
      const sprites = await ensureUmapDenseSpritesLoaded(activeMode);
      if (sprites && umap3dViewer) {
        umap3dViewer.setSpriteData(sprites);
      }
    } else if (umap3dViewer) {
      umap3dViewer.setSpriteData({ meta: st.umapDenseMeta, image: st.umapDenseImg });
    }
  }

  updateUmap2dStatus();
  renderUmapPoints(lastUmapPoints, lastUmapActiveIdx);
  window.dispatchEvent(new CustomEvent("featurescope:umapreprchange", { detail: { repr: next } }));
}

async function setUmapViewMode(dim) {
  const next = dim === "3d" ? "3d" : "2d";
  umapViewMode = next;

  document.querySelectorAll("#umap-dim-toggle .seg-toggle__btn").forEach((btn) => {
    const active = btn.dataset.umapDim === next;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-pressed", String(active));
  });

  const stage2d = document.getElementById("umap-2d-stage");
  const stage3d = document.getElementById("umap-3d-stage");
  if (stage2d) stage2d.hidden = next !== "2d";
  if (stage3d) stage3d.hidden = next !== "3d";

  if (next === "3d") {
    const viewer = initUmap3dViewer();
    if (viewer) {
      viewer.setDisplayMode(umapDisplayMode);
      requestAnimationFrame(() => viewer.resize());
    }
    await syncUmap3dDataset(activeMode);
    computeAndSyncHighDSim(lastUmapPoints, lastUmapActiveIdx);
    if (viewer) viewer.resize();
  } else {
    if (umap3dViewer && umap3dViewer.isAutoSpinning()) {
      umap3dViewer.setAutoSpin(false);
    }
    updateUmap2dStatus();
    updateUmapCoordsLabel(lastUmapPoints, lastUmapActiveIdx);
    renderUmapPoints(lastUmapPoints, lastUmapActiveIdx);
  }
  window.dispatchEvent(new CustomEvent("featurescope:umapdimchange", { detail: { dim: next } }));
}

document.getElementById("umap-tethers-btn")?.addEventListener("click", () => {
  umapShowTethers = !umapShowTethers;
  syncUmapLegendFocusUi();
  const neighbors = lastHighDSim ? lastHighDSim.topNeighbors : [];
  if (umap3dViewer && typeof umap3dViewer.setNeighborTethers === "function") {
    umap3dViewer.setNeighborTethers(neighbors, umapShowTethers);
  }
  if (umapViewMode === "2d") {
    renderUmapPoints(lastUmapPoints, lastUmapActiveIdx);
  }
});

document.querySelectorAll("#umap-repr-toggle .seg-toggle__btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const repr = btn.dataset.umapRepr;
    if (repr) setUmapDisplayMode(repr);
  });
});

document.querySelectorAll("#umap-dim-toggle .seg-toggle__btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const dim = btn.dataset.umapDim;
    if (dim) setUmapViewMode(dim);
  });
});

function zoomUmap2dBy(factor) {
  const prevZoom = umap2dCam.zoom;
  const nextZoom = Math.max(0.75, Math.min(20.0, prevZoom * factor));
  if (Math.abs(nextZoom - prevZoom) < 1e-5) return;
  const ratio = nextZoom / prevZoom;
  umap2dCam.panX *= ratio;
  umap2dCam.panY *= ratio;
  umap2dCam.zoom = nextZoom;
  updateUmap2dStatus();
  renderUmapPoints(lastUmapPoints, lastUmapActiveIdx);
}

document.getElementById("umap-2d-zoom-in")?.addEventListener("click", () => {
  zoomUmap2dBy(1.35);
});

document.getElementById("umap-2d-zoom-out")?.addEventListener("click", () => {
  zoomUmap2dBy(1 / 1.35);
});

document.getElementById("umap-2d-reset-btn")?.addEventListener("click", () => {
  resetUmap2dView();
});

document.getElementById("umap-3d-zoom-in")?.addEventListener("click", () => {
  const viewer = initUmap3dViewer();
  if (viewer && viewer.zoomBy) viewer.zoomBy(0.75);
});

document.getElementById("umap-3d-zoom-out")?.addEventListener("click", () => {
  const viewer = initUmap3dViewer();
  if (viewer && viewer.zoomBy) viewer.zoomBy(1.33);
});

document.getElementById("umap-3d-spin-btn")?.addEventListener("click", () => {
  const viewer = initUmap3dViewer();
  if (!viewer) return;
  viewer.setAutoSpin(!viewer.isAutoSpinning());
});

document.getElementById("umap-3d-reset-btn")?.addEventListener("click", () => {
  const viewer = initUmap3dViewer();
  if (viewer) viewer.resetView();
});

// Safe native Fullscreen helper with timeout fallback (handles webviews where requestFullscreen never settles)
async function requestNativeFullscreenSafe(el, timeoutMs = 400) {
  if (!el || document.fullscreenEnabled === false) return false;
  const reqFs = el.requestFullscreen || el.webkitRequestFullscreen || el.msRequestFullscreen;
  if (typeof reqFs !== "function") return false;
  try {
    await Promise.race([
      Promise.resolve(reqFs.call(el)),
      new Promise((resolve) => setTimeout(resolve, timeoutMs)),
    ]);
  } catch {
    return false;
  }
  const activeFs =
    document.fullscreenElement ||
    document.webkitFullscreenElement ||
    document.msFullscreenElement ||
    null;
  return activeFs === el;
}

// Clean DOM portal helper for CSS full-viewport fullscreen (escapes ancestor backdrop-filter / transform traps)
const fsPortalHomes = new WeakMap();
function portalElementToBody(el) {
  if (!el || !el.parentNode || fsPortalHomes.has(el)) return;
  const placeholder = document.createComment(`fs-portal:${el.id || "node"}`);
  el.parentNode.insertBefore(placeholder, el);
  fsPortalHomes.set(el, placeholder);
  document.body.appendChild(el);
}
function restoreElementFromBody(el) {
  if (!el || !fsPortalHomes.has(el)) return;
  const placeholder = fsPortalHomes.get(el);
  fsPortalHomes.delete(el);
  if (placeholder && placeholder.parentNode) {
    placeholder.parentNode.insertBefore(el, placeholder);
    placeholder.remove();
  }
}

// UMAP projection full screen toggle (native Fullscreen API + CSS viewport fallback)
const EXPAND_UMAP_ICON_HTML = `<svg class="icon" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="15 3 21 3 21 9"/><polyline points="9 21 3 21 3 15"/><line x1="21" y1="3" x2="14" y2="10"/><line x1="3" y1="21" x2="10" y2="14"/></svg><span>Full screen</span>`;
const COLLAPSE_UMAP_ICON_HTML = `<svg class="icon" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="4 14 10 14 10 20"/><polyline points="20 10 14 10 14 4"/><line x1="14" y1="10" x2="21" y2="3"/><line x1="3" y1="21" x2="10" y2="14"/></svg><span>Exit</span>`;

const umapBlockEl = document.getElementById("umap-block");
const umapFullscreenBtn = document.getElementById("umap-fullscreen-btn");
let isUmapFullscreenFn = () => false;
let exitUmapFullscreenFn = async () => {};

if (umapBlockEl && umapFullscreenBtn) {
  let cssFallbackUmapFullscreen = false;

  const getFsEl = () => document.fullscreenElement || document.webkitFullscreenElement || null;
  const isUmapFullscreen = () => getFsEl() === umapBlockEl || cssFallbackUmapFullscreen;
  isUmapFullscreenFn = isUmapFullscreen;

  const refreshUmapAfterResize = () => {
    if (umapViewMode === "3d") {
      if (umap3dViewer) umap3dViewer.resize();
    } else {
      renderUmapPoints(lastUmapPoints, lastUmapActiveIdx);
    }
  };

  const syncUmapFullscreenState = () => {
    const active = isUmapFullscreen();
    if (cssFallbackUmapFullscreen) {
      portalElementToBody(umapBlockEl);
    } else {
      restoreElementFromBody(umapBlockEl);
    }
    umapBlockEl.classList.toggle("is-fullscreen", cssFallbackUmapFullscreen);
    document.body.classList.toggle("umap-fullscreen-open", active);
    umapFullscreenBtn.classList.toggle("is-active", active);
    umapFullscreenBtn.innerHTML = active ? COLLAPSE_UMAP_ICON_HTML : EXPAND_UMAP_ICON_HTML;
    umapFullscreenBtn.setAttribute("aria-pressed", String(active));
    umapFullscreenBtn.setAttribute(
      "aria-label",
      active ? "Exit full screen UMAP projection" : "Open full screen UMAP projection"
    );

    if (lenisInstance) {
      if (active) {
        lenisInstance.stop();
      } else if (!document.body.classList.contains("intro-active") && !isNnFullscreenFn()) {
        lenisInstance.start();
        lenisInstance.resize();
      }
    }

    refreshUmapAfterResize();
    requestAnimationFrame(() => {
      refreshUmapAfterResize();
      requestAnimationFrame(refreshUmapAfterResize);
    });
    setTimeout(refreshUmapAfterResize, 90);
  };

  const enterUmapFullscreen = async () => {
    if (!document.body.classList.contains("tour-active")) {
      const enteredNative = await requestNativeFullscreenSafe(umapBlockEl);
      if (enteredNative) {
        cssFallbackUmapFullscreen = false;
        syncUmapFullscreenState();
        return;
      }
    }
    cssFallbackUmapFullscreen = true;
    syncUmapFullscreenState();
  };

  const exitUmapFullscreen = async () => {
    const exitFs = document.exitFullscreen || document.webkitExitFullscreen;
    if (getFsEl() === umapBlockEl && typeof exitFs === "function") {
      try {
        await exitFs.call(document);
      } catch {
        // Handled below
      }
    }
    cssFallbackUmapFullscreen = false;
    syncUmapFullscreenState();
  };
  exitUmapFullscreenFn = exitUmapFullscreen;

  umapFullscreenBtn.addEventListener("click", () => {
    if (isUmapFullscreen()) {
      exitUmapFullscreen();
    } else {
      enterUmapFullscreen();
    }
  });

  const onFsChange = () => {
    if (getFsEl() !== umapBlockEl && cssFallbackUmapFullscreen) return;
    syncUmapFullscreenState();
  };
  document.addEventListener("fullscreenchange", onFsChange);
  document.addEventListener("webkitfullscreenchange", onFsChange);

  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && cssFallbackUmapFullscreen) {
      e.preventDefault();
      exitUmapFullscreen();
    }
  });
}

function getUmapMetrics(canvas) {
  const rect = canvas.getBoundingClientRect();
  const cssW = rect.width > 20 ? Math.round(rect.width) : 440;
  const cssH = rect.height > 20 ? Math.round(rect.height) : Math.round((cssW * 10) / 16);
  const dpr = Math.min(Math.max(window.devicePixelRatio || 1, 2), 3);
  return {
    cssW,
    cssH,
    dpr,
    pixelW: Math.round(cssW * dpr),
    pixelH: Math.round(cssH * dpr),
  };
}

function ensureUmapResizeObserver(wrapEl) {
  if (umapResizeObserved || typeof ResizeObserver === "undefined" || !wrapEl) return;
  umapResizeObserved = true;
  let prevW = Math.round(wrapEl.getBoundingClientRect().width);
  let prevH = Math.round(wrapEl.getBoundingClientRect().height);
  const ro = new ResizeObserver((entries) => {
    const cr = entries[0] && entries[0].contentRect;
    const nw = cr ? Math.round(cr.width) : Math.round(wrapEl.getBoundingClientRect().width);
    const nh = cr ? Math.round(cr.height) : Math.round(wrapEl.getBoundingClientRect().height);
    if (nw === prevW && nh === prevH) return;
    prevW = nw;
    prevH = nh;
    if (umapResizeTimer) clearTimeout(umapResizeTimer);
    umapResizeTimer = setTimeout(() => {
      if (umapViewMode === "3d" && umap3dViewer) {
        umap3dViewer.resize();
      } else {
        renderUmapPoints(lastUmapPoints, lastUmapActiveIdx);
      }
    }, 80);
  });
  ro.observe(wrapEl);
}

function compute2dFocusedBounds(atlasData, focusedSet, denseMeta, points) {
  if (!atlasData || !focusedSet || focusedSet.size === 0) return atlasData ? atlasData.bounds : null;
  const xs = [];
  const ys = [];
  if (denseMeta) {
    iterateUmapSpriteMeta(denseMeta, (x2, y2, _c, _r, t) => {
      if (focusedSet.has(t)) {
        xs.push(x2);
        ys.push(y2);
      }
    });
  } else {
    const count = atlasData.count || 0;
    for (let i = 0; i < count; i++) {
      if (focusedSet.has(atlasData.true[i])) {
        xs.push(atlasData.x[i]);
        ys.push(atlasData.y[i]);
      }
    }
  }
  if (xs.length < 6) return atlasData.bounds;
  xs.sort((a, b) => a - b);
  ys.sort((a, b) => a - b);
  const loIdx = Math.max(0, Math.floor((xs.length - 1) * 0.03));
  const hiIdx = Math.min(xs.length - 1, Math.ceil((xs.length - 1) * 0.97));
  let xmin = xs[loIdx];
  let xmax = xs[hiIdx];
  let ymin = ys[loIdx];
  let ymax = ys[hiIdx];
  if (Array.isArray(points)) {
    for (let i = 0; i < points.length; i++) {
      const pt = points[i];
      if (typeof pt.x === "number" && typeof pt.y === "number") {
        if (pt.x < xmin) xmin = pt.x;
        if (pt.x > xmax) xmax = pt.x;
        if (pt.y < ymin) ymin = pt.y;
        if (pt.y > ymax) ymax = pt.y;
      }
    }
  }
  const padX = Math.max(0.25, (xmax - xmin) * 0.12);
  const padY = Math.max(0.25, (ymax - ymin) * 0.12);
  return { xmin: xmin - padX, xmax: xmax + padX, ymin: ymin - padY, ymax: ymax + padY };
}

function mapUmapBase(x, y, width, height, atlasData, customBounds = null) {
  const b = customBounds || atlasData.bounds;
  const pad = 22;
  const nx = (x - b.xmin) / Math.max(1e-4, b.xmax - b.xmin);
  const ny = (y - b.ymin) / Math.max(1e-4, b.ymax - b.ymin);
  const clamped = nx < -0.05 || nx > 1.05 || ny < -0.05 || ny > 1.05;
  const bx = pad + nx * (width - pad * 2);
  const by = height - pad - ny * (height - pad * 2);
  return { bx, by, clamped };
}

function applyUmap2dCam(bx, by, width, height) {
  const hw = width * 0.5;
  const hh = height * 0.5;
  return {
    cx: (bx - hw) * umap2dCam.zoom + hw + umap2dCam.panX,
    cy: (by - hh) * umap2dCam.zoom + hh + umap2dCam.panY,
  };
}

function mapUmapToCanvas(x, y, width, height, atlasData, customBounds = null) {
  const { bx, by, clamped } = mapUmapBase(x, y, width, height, atlasData, customBounds);
  const { cx, cy } = applyUmap2dCam(bx, by, width, height);
  return { cx, cy, clamped };
}

function compute2dZRange(atlasData, focusedSet, denseMeta, umap3dData) {
  const zs = [];
  if (denseMeta && (denseMeta.z3 || Array.isArray(denseMeta.items))) {
    iterateUmapSpriteMeta(denseMeta, (_x2, _y2, _c, _r, t, _p, z3) => {
      if (!focusedSet || focusedSet.has(t)) {
        if (typeof z3 === "number" && Number.isFinite(z3)) zs.push(z3);
      }
    });
  } else if (atlasData && umap3dData && umap3dData.z) {
    const count = Math.min(atlasData.count || 0, umap3dData.z.length);
    for (let i = 0; i < count; i++) {
      if (!focusedSet || focusedSet.has(atlasData.true[i])) {
        zs.push(umap3dData.z[i]);
      }
    }
  }
  if (zs.length < 6) {
    return { zMin: -1, zMax: 1, invSpan: 0.5 };
  }
  zs.sort((a, b) => a - b);
  const lo = zs[Math.max(0, Math.floor((zs.length - 1) * 0.03))];
  const hi = zs[Math.min(zs.length - 1, Math.ceil((zs.length - 1) * 0.97))];
  const span = Math.max(1e-4, hi - lo);
  return { zMin: lo, zMax: hi, invSpan: 1.0 / span };
}

function buildUmap2dBuckets(atlasData, umap3dData = null) {
  if (!atlasData) return null;
  const correct = Array.from({ length: 10 }, () => []);
  const correctZ = Array.from({ length: 10 }, () => []);
  const mistakesByClass = Array.from({ length: 10 }, () => []);
  const mistakesByClassZ = Array.from({ length: 10 }, () => []);
  const mistakes = [];
  const sumX = new Float64Array(10);
  const sumY = new Float64Array(10);
  const counts = new Int32Array(10);
  const zArr = umap3dData && umap3dData.z ? umap3dData.z : null;

  for (let i = 0; i < atlasData.count; i++) {
    const t = atlasData.true[i];
    const p = atlasData.pred[i];
    const x = atlasData.x[i];
    const y = atlasData.y[i];
    const z = zArr && i < zArr.length ? zArr[i] : 0;
    sumX[t] += x;
    sumY[t] += y;
    counts[t]++;
    if (t === p) {
      correct[t].push(x, y);
      correctZ[t].push(z);
    } else {
      mistakes.push(x, y);
      if (t >= 0 && t < 10) {
        mistakesByClass[t].push(x, y);
        mistakesByClassZ[t].push(z);
      }
    }
  }

  const centroids = [];
  for (let d = 0; d < 10; d++) {
    if (counts[d] > 0) {
      centroids.push({ cls: d, x: sumX[d] / counts[d], y: sumY[d] / counts[d] });
    }
  }
  return { correct, correctZ, mistakes, mistakesByClass, mistakesByClassZ, centroids, hasZ: Boolean(zArr) };
}

let umap2dNavBound = false;
function bindUmap2dNavHandlers(canvas) {
  if (umap2dNavBound || !canvas) return;
  umap2dNavBound = true;
  const activePointers = new Map();
  let lastX = 0;
  let lastY = 0;
  let prevPinchDist = 0;
  let prevPinchMidX = 0;
  let prevPinchMidY = 0;

  function getPinchState() {
    const pts = Array.from(activePointers.values());
    if (pts.length < 2) return null;
    const dx = pts[1].x - pts[0].x;
    const dy = pts[1].y - pts[0].y;
    return {
      dist: Math.hypot(dx, dy),
      midX: (pts[0].x + pts[1].x) * 0.5,
      midY: (pts[0].y + pts[1].y) * 0.5,
    };
  }

  canvas.addEventListener("pointerdown", (e) => {
    if (e.pointerType === "mouse" && e.button !== 0) return;
    activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    canvas.classList.add("is-dragging");
    try {
      canvas.setPointerCapture(e.pointerId);
    } catch (_) {
      // ignore
    }
    if (activePointers.size === 1) {
      lastX = e.clientX;
      lastY = e.clientY;
    } else if (activePointers.size >= 2) {
      const p = getPinchState();
      if (p) {
        prevPinchDist = p.dist;
        prevPinchMidX = p.midX;
        prevPinchMidY = p.midY;
      }
    }
  });

  canvas.addEventListener("pointermove", (e) => {
    if (!activePointers.has(e.pointerId)) return;
    activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });

    if (activePointers.size >= 2) {
      const p = getPinchState();
      if (!p) return;
      if (prevPinchDist > 4 && p.dist > 4) {
        const rect = canvas.getBoundingClientRect();
        const mx = p.midX - rect.left;
        const my = p.midY - rect.top;
        const hw = rect.width * 0.5;
        const hh = rect.height * 0.5;

        const prevZoom = umap2dCam.zoom;
        const nextZoom = Math.max(0.75, Math.min(20.0, prevZoom * (p.dist / prevPinchDist)));
        const ratio = nextZoom / prevZoom;
        umap2dCam.panX = mx - hw - (mx - hw - umap2dCam.panX) * ratio + (p.midX - prevPinchMidX);
        umap2dCam.panY = my - hh - (my - hh - umap2dCam.panY) * ratio + (p.midY - prevPinchMidY);
        umap2dCam.zoom = nextZoom;

        updateUmap2dStatus();
        renderUmapPoints(lastUmapPoints, lastUmapActiveIdx);
      }
      prevPinchDist = p.dist;
      prevPinchMidX = p.midX;
      prevPinchMidY = p.midY;
      return;
    }

    const dx = e.clientX - lastX;
    const dy = e.clientY - lastY;
    lastX = e.clientX;
    lastY = e.clientY;
    umap2dCam.panX += dx;
    umap2dCam.panY += dy;
    renderUmapPoints(lastUmapPoints, lastUmapActiveIdx);
  });

  const endDrag = (e) => {
    if (!activePointers.has(e.pointerId)) return;
    activePointers.delete(e.pointerId);
    if (activePointers.size === 1) {
      const remaining = Array.from(activePointers.values())[0];
      lastX = remaining.x;
      lastY = remaining.y;
      prevPinchDist = 0;
    } else if (activePointers.size === 0) {
      prevPinchDist = 0;
      canvas.classList.remove("is-dragging");
    }
  };
  canvas.addEventListener("pointerup", endDrag);
  canvas.addEventListener("pointercancel", endDrag);

  canvas.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      e.stopPropagation();
      const rect = canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const hw = rect.width * 0.5;
      const hh = rect.height * 0.5;

      const prevZoom = umap2dCam.zoom;
      const factor = Math.exp(-e.deltaY * 0.0014);
      const nextZoom = Math.max(0.75, Math.min(20.0, prevZoom * factor));
      if (Math.abs(nextZoom - prevZoom) < 1e-5) return;

      const ratio = nextZoom / prevZoom;
      umap2dCam.panX = mx - hw - (mx - hw - umap2dCam.panX) * ratio;
      umap2dCam.panY = my - hh - (my - hh - umap2dCam.panY) * ratio;
      umap2dCam.zoom = nextZoom;

      updateUmap2dStatus();
      renderUmapPoints(lastUmapPoints, lastUmapActiveIdx);
    },
    { passive: false }
  );

  canvas.addEventListener("dblclick", () => {
    resetUmap2dView();
  });
}

function drawUmap2dGrid(ctx, cssW, cssH) {
  ctx.fillStyle = "#0c1018";
  ctx.fillRect(0, 0, cssW, cssH);
  ctx.strokeStyle = "rgba(186, 212, 248, 0.055)";
  ctx.lineWidth = 1;
  for (let gx = 1; gx < 6; gx++) {
    const xPos = Math.round((cssW / 6) * gx) + 0.5;
    ctx.beginPath();
    ctx.moveTo(xPos, 0);
    ctx.lineTo(xPos, cssH);
    ctx.stroke();
  }
  for (let gy = 1; gy < 4; gy++) {
    const yPos = Math.round((cssH / 4) * gy) + 0.5;
    ctx.beginPath();
    ctx.moveTo(0, yPos);
    ctx.lineTo(cssW, yPos);
    ctx.stroke();
  }
}

function drawUmap2dCentroids(
  ctx,
  centroids,
  cssW,
  cssH,
  atlasData,
  mode,
  focusedSet = null,
  probs = null,
  customBounds = null
) {
  const isFashion = mode === "fashion";
  ctx.font = `${isFashion ? "700 11.5px" : "700 12.5px"} "IBM Plex Mono", monospace`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  for (let i = 0; i < centroids.length; i++) {
    const c = centroids[i];
    if (focusedSet && !focusedSet.has(c.cls)) continue;
    const { cx: mx, cy: my } = mapUmapToCanvas(c.x, c.y, cssW, cssH, atlasData, customBounds);
    if (mx < -60 || mx > cssW + 60 || my < -30 || my > cssH + 30) continue;
    const baseName = getClassName(c.cls, mode);
    const prob = probs && typeof probs[c.cls] === "number" ? probs[c.cls] : null;
    const showProb = Boolean(focusedSet && prob !== null);
    const pctStr = showProb ? (prob * 100 >= 1 || prob === 0 ? `${Math.round(prob * 100)}%` : `${(prob * 100).toFixed(1)}%`) : "";
    const label = showProb ? `${baseName} · ${pctStr}` : baseName;
    ctx.fillStyle = "rgba(12, 16, 24, 0.94)";
    ctx.strokeStyle = CLASS_COLORS[c.cls] + "dd";
    ctx.lineWidth = 1.45;
    if (isFashion || showProb) {
      const bw = Math.max(38, Math.ceil(ctx.measureText(label).width) + 14);
      const bh = 20;
      ctx.fillRect(mx - bw / 2, my - bh / 2, bw, bh);
      ctx.strokeRect(mx - bw / 2 + 0.5, my - bh / 2 + 0.5, bw - 1, bh - 1);
    } else {
      ctx.beginPath();
      ctx.arc(mx, my, 11.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
    ctx.fillStyle = "#ffffff";
    ctx.fillText(label, mx, my + 0.5);
  }
}

function prerenderUmapAtlas(mode = activeMode) {
  const st = modeStore[mode];
  const atlasData = st.atlasData;
  if (!atlasData) return;
  if (!st.umap2dBuckets) {
    st.umap2dBuckets = buildUmap2dBuckets(atlasData);
  }
  const mainCanvas = document.getElementById("umap-canvas");
  if (!mainCanvas) return;
  const { cssW, cssH, dpr, pixelW, pixelH } = getUmapMetrics(mainCanvas);
  const staticCanvas = document.createElement("canvas");
  staticCanvas.width = pixelW;
  staticCanvas.height = pixelH;
  const ctx = staticCanvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  drawUmap2dGrid(ctx, cssW, cssH);

  // Draw correct test points first (default camera)
  const buckets = st.umap2dBuckets;
  for (let d = 0; d < 10; d++) {
    const arr = buckets.correct[d];
    ctx.fillStyle = CLASS_COLORS[d] + "66";
    for (let i = 0; i < arr.length; i += 2) {
      const { bx, by } = mapUmapBase(arr[i], arr[i + 1], cssW, cssH, atlasData);
      ctx.fillRect(bx - 0.9, by - 0.9, 1.8, 1.8);
    }
  }

  // Highlight test mistakes on top in toned semantic red
  ctx.fillStyle = "#e5484d";
  const mis = buckets.mistakes;
  for (let i = 0; i < mis.length; i += 2) {
    const { bx, by } = mapUmapBase(mis[i], mis[i + 1], cssW, cssH, atlasData);
    ctx.beginPath();
    ctx.arc(bx, by, 1.9, 0, Math.PI * 2);
    ctx.fill();
  }

  // Crisp class centroid labels ("0..9" or full garment names)
  const isFashion = mode === "fashion";
  ctx.font = `${isFashion ? "700 11.5px" : "700 13px"} "IBM Plex Mono", monospace`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  for (let i = 0; i < buckets.centroids.length; i++) {
    const c = buckets.centroids[i];
    const { bx: mx, by: my } = mapUmapBase(c.x, c.y, cssW, cssH, atlasData);
    const label = getClassName(c.cls, mode);
    ctx.fillStyle = "rgba(15, 15, 16, 0.92)";
    ctx.strokeStyle = CLASS_COLORS[c.cls] + "bb";
    ctx.lineWidth = 1.35;
    if (isFashion) {
      const bw = Math.max(34, Math.ceil(ctx.measureText(label).width) + 14);
      const bh = 19;
      ctx.fillRect(mx - bw / 2, my - bh / 2, bw, bh);
      ctx.strokeRect(mx - bw / 2 + 0.5, my - bh / 2 + 0.5, bw - 1, bh - 1);
    } else {
      ctx.beginPath();
      ctx.arc(mx, my, 11.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
    ctx.fillStyle = "#ffffff";
    ctx.fillText(label, mx, my + 0.5);
  }

  st.umapStaticCanvas = staticCanvas;
  st.umapStaticSize = { pixelW, pixelH, cssW, cssH, dpr };
}

function prerenderUmapDenseImages2d(mode = activeMode) {
  const st = modeStore[mode];
  const atlasData = st.atlasData;
  const meta = st.umapDenseMeta;
  const img = st.umapDenseImg;
  if (!atlasData || !meta || !img) return;
  const mainCanvas = document.getElementById("umap-canvas");
  if (!mainCanvas) return;
  const { cssW, cssH, dpr, pixelW, pixelH } = getUmapMetrics(mainCanvas);
  const off = document.createElement("canvas");
  off.width = pixelW;
  off.height = pixelH;
  const ctx = off.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  drawUmap2dGrid(ctx, cssW, cssH);

  const tileSize = meta.tile_size || 28;
  const total = getDenseSpriteCount(meta);
  const sz = total > 600 ? 9 : 16;
  const half = sz * 0.5;

  iterateUmapSpriteMeta(meta, (x2, y2, col, row, t, p) => {
    const { bx, by } = mapUmapBase(x2, y2, cssW, cssH, atlasData);
    const dx = bx - half;
    const dy = by - half;
    const isMistake = t !== p;
    ctx.fillStyle = "#0b0b0c";
    ctx.fillRect(dx, dy, sz, sz);
    ctx.drawImage(img, col * tileSize, row * tileSize, tileSize, tileSize, dx, dy, sz, sz);
    ctx.strokeStyle = isMistake ? "#e5484d" : CLASS_COLORS[t] || "#a1a1a6";
    ctx.lineWidth = 1.0;
    ctx.strokeRect(dx + 0.5, dy + 0.5, sz - 1, sz - 1);
  });

  if (st.umap2dBuckets) {
    drawUmap2dCentroids(ctx, st.umap2dBuckets.centroids, cssW, cssH, atlasData, mode);
  }
  st.umapDenseImagesCanvas = off;
  st.umapDenseImagesSize = { pixelW, pixelH, cssW, cssH, dpr };
}

function renderUmapPoints(points, activeIdx) {
  lastUmapPoints = points || [];
  lastUmapActiveIdx = activeIdx || 0;

  const canvas = document.getElementById("umap-canvas");
  if (!canvas) return;
  const wrapEl = canvas.closest(".umap-wrap") || canvas.parentElement || canvas;
  ensureUmapResizeObserver(wrapEl);
  bindUmap2dNavHandlers(canvas);

  const stNow = store();
  if (!stNow.umapDenseMeta && !stNow.umapDensePromise) {
    ensureUmapDenseSpritesLoaded(activeMode).then((res) => {
      if (res && activeMode === stNow.mode) {
        computeAndSyncHighDSim(lastUmapPoints, lastUmapActiveIdx);
        if (umapViewMode === "2d") {
          renderUmapPoints(lastUmapPoints, lastUmapActiveIdx);
        }
      }
    });
  }
  computeAndSyncHighDSim(lastUmapPoints, lastUmapActiveIdx);
  updateUmap2dStatus();

  if (umapViewMode === "3d") {
    const viewer = initUmap3dViewer();
    if (viewer) {
      if (umap3dSyncedMode !== activeMode) {
        syncUmap3dDataset(activeMode);
        return;
      }
      lastUmapPoints = projectLivePoints3d(lastUmapPoints, activeMode);
      const activePt3d = getActiveUmapPoint(lastUmapPoints, lastUmapActiveIdx);
      const live3d = activePt3d
        ? [
            {
              ...activePt3d,
              origIdx: lastUmapActiveIdx,
              x: typeof activePt3d.x3 === "number" ? activePt3d.x3 : activePt3d.x,
              y: typeof activePt3d.y3 === "number" ? activePt3d.y3 : activePt3d.y,
              z: typeof activePt3d.z3 === "number" ? activePt3d.z3 : undefined,
            },
          ]
        : [];
      viewer.resize();
      viewer.setLivePoints(live3d, 0);
      updateUmapCoordsLabel(lastUmapPoints, lastUmapActiveIdx);
    }
    return;
  }

  const ctx = canvas.getContext("2d");
  const st = store();
  const atlasData = st.atlasData;
  const { cssW, cssH, dpr, pixelW, pixelH } = getUmapMetrics(canvas);

  if (!st.umap3dData && !st.umap3dPromise) {
    ensureUmap3dLoaded(activeMode).then((res) => {
      if (res && activeMode === st.mode) {
        if (st.atlasData) {
          st.umap2dBuckets = buildUmap2dBuckets(st.atlasData, res);
        }
        if (umapViewMode === "2d") {
          renderUmapPoints(lastUmapPoints, lastUmapActiveIdx);
        }
      }
    });
  }

  if (canvas.width !== pixelW || canvas.height !== pixelH) {
    canvas.width = pixelW;
    canvas.height = pixelH;
  }

  if (
    atlasData &&
    (!st.umapStaticCanvas ||
      !st.umapStaticSize ||
      st.umapStaticSize.pixelW !== pixelW ||
      st.umapStaticSize.pixelH !== pixelH)
  ) {
    prerenderUmapAtlas(activeMode);
  }

  if (!atlasData) {
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#0c1018";
    ctx.fillRect(0, 0, cssW, cssH);
    ctx.fillStyle = "#7b91b0";
    ctx.font = '12px "IBM Plex Mono", monospace';
    ctx.textAlign = "center";
    ctx.fillText(
      st.loadingPromise ? "Loading 10k UMAP atlas…" : "10k UMAP atlas unavailable",
      cssW / 2,
      cssH / 2
    );
    return;
  }

  const effFocus = getEffectiveFocusedClasses();
  const activePt = getActiveUmapPoint(points, activeIdx);
  const focusedBounds2d = compute2dFocusedBounds(
    atlasData,
    effFocus,
    st.umapDenseMeta,
    activePt ? [activePt] : []
  );
  const zRange = compute2dZRange(atlasData, effFocus, st.umapDenseMeta, st.umap3dData);

  // Depth simulation: higher z3 => larger zNorm (0 = front/closest, 1 = deep/farthest)
  // Deeper items appear smaller and require zooming in further to become clearly visible
  const normZ = (zVal) => Math.max(0, Math.min(1, (zVal - zRange.zMin) * zRange.invSpan));
  const zoomPow = Math.pow(umap2dCam.zoom, 0.78);

  if (umapDisplayMode === "images") {
    const denseMeta = st.umapDenseMeta;
    const denseImg = st.umapDenseImg;
    if (!denseMeta || !denseImg) {
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      drawUmap2dGrid(ctx, cssW, cssH);
      ctx.fillStyle = "#7b91b0";
      ctx.font = '12px "IBM Plex Mono", monospace';
      ctx.textAlign = "center";
      ctx.fillText("Loading sample images…", cssW / 2, cssH / 2);
    } else {
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      drawUmap2dGrid(ctx, cssW, cssH);
      const tileSize = denseMeta.tile_size || 28;
      const baseSz = 9 + zoomPow * 11.5;

      // Collect visible Top-3 items and sort back-to-front (highest Z first, lowest Z on top)
      const visibleSprites = [];
      iterateUmapSpriteMeta(denseMeta, (x2, y2, col, row, t, p, z3) => {
        if (effFocus && !effFocus.has(t)) return;
        const { cx, cy } = mapUmapToCanvas(x2, y2, cssW, cssH, atlasData, focusedBounds2d);
        if (cx < -56 || cx > cssW + 56 || cy < -56 || cy > cssH + 56) return;
        visibleSprites.push({ cx, cy, col, row, t, p, zNorm: normZ(z3) });
      });
      visibleSprites.sort((a, b) => b.zNorm - a.zNorm);

      ctx.save();
      for (let i = 0; i < visibleSprites.length; i++) {
        const it = visibleSprites[i];
        const depthScale = 1.0 / (0.85 + it.zNorm * 3.35);
        const sz = Math.max(3.2, Math.min(50, baseSz * depthScale));
        const depthAlpha = Math.max(
          0.14,
          Math.min(1.0, (umap2dCam.zoom - (it.zNorm - 0.28) * 3.0) / 1.35)
        );
        const isMistake = it.t !== it.p;
        const borderCol = isMistake ? "#e5484d" : CLASS_COLORS[it.t] || "#9cb0cc";

        // Distant high-Z items appear as subtle miniature depth specks until zoomed in
        if (sz < 7.5) {
          ctx.globalAlpha = depthAlpha * 0.72;
          ctx.fillStyle = borderCol;
          ctx.beginPath();
          ctx.arc(it.cx, it.cy, Math.max(1.5, sz * 0.36), 0, Math.PI * 2);
          ctx.fill();
          continue;
        }

        const half = sz * 0.5;
        const dx = it.cx - half;
        const dy = it.cy - half;
        ctx.globalAlpha = depthAlpha;
        ctx.fillStyle = "#0b1019";
        ctx.fillRect(dx, dy, sz, sz);
        ctx.drawImage(
          denseImg,
          it.col * tileSize,
          it.row * tileSize,
          tileSize,
          tileSize,
          dx,
          dy,
          sz,
          sz
        );
        ctx.strokeStyle = borderCol;
        ctx.lineWidth = it.zNorm < 0.35 ? 1.25 : 0.95;
        ctx.strokeRect(dx + 0.5, dy + 0.5, sz - 1, sz - 1);
      }
      ctx.restore();

      if (st.umap2dBuckets) {
        drawUmap2dCentroids(
          ctx,
          st.umap2dBuckets.centroids,
          cssW,
          cssH,
          atlasData,
          activeMode,
          effFocus,
          activePt ? activePt.probs : null,
          focusedBounds2d
        );
      }
    }
  } else {
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    drawUmap2dGrid(ctx, cssW, cssH);
    if (!st.umap2dBuckets || (st.umap3dData && !st.umap2dBuckets.hasZ)) {
      st.umap2dBuckets = buildUmap2dBuckets(atlasData, st.umap3dData);
    }
    const buckets = st.umap2dBuckets;
    const baseDot = 2.0 + zoomPow * 1.45;
    const visibleDots = [];

    for (let d = 0; d < 10; d++) {
      if (effFocus && !effFocus.has(d)) continue;
      const arr = buckets.correct[d];
      const zArr = buckets.correctZ ? buckets.correctZ[d] : null;
      for (let i = 0; i < arr.length; i += 2) {
        const { cx, cy } = mapUmapToCanvas(arr[i], arr[i + 1], cssW, cssH, atlasData, focusedBounds2d);
        if (cx < -6 || cx > cssW + 6 || cy < -6 || cy > cssH + 6) continue;
        const zVal = zArr ? zArr[i >> 1] : 0;
        visibleDots.push({ cx, cy, col: CLASS_COLORS[d], isMistake: false, zNorm: normZ(zVal) });
      }
      if (buckets.mistakesByClass) {
        const mis = buckets.mistakesByClass[d];
        const misZ = buckets.mistakesByClassZ ? buckets.mistakesByClassZ[d] : null;
        for (let i = 0; i < mis.length; i += 2) {
          const { cx, cy } = mapUmapToCanvas(mis[i], mis[i + 1], cssW, cssH, atlasData, focusedBounds2d);
          if (cx < -6 || cx > cssW + 6 || cy < -6 || cy > cssH + 6) continue;
          const zVal = misZ ? misZ[i >> 1] : 0;
          visibleDots.push({ cx, cy, col: "#e5484d", isMistake: true, zNorm: normZ(zVal) });
        }
      }
    }

    // Painter's order: deepest (highest Z) first, closest (lowest Z) on top
    visibleDots.sort((a, b) => b.zNorm - a.zNorm);

    ctx.save();
    for (let i = 0; i < visibleDots.length; i++) {
      const pt = visibleDots[i];
      const depthScale = 1.0 / (0.85 + pt.zNorm * 3.1);
      const r = Math.max(0.85, Math.min(5.2, baseDot * depthScale * (pt.isMistake ? 0.72 : 0.6)));
      const depthAlpha = Math.max(
        0.14,
        Math.min(0.92, (umap2dCam.zoom - (pt.zNorm - 0.25) * 2.8) / 1.45)
      );
      ctx.globalAlpha = pt.isMistake ? Math.min(1, depthAlpha * 1.15) : depthAlpha;
      ctx.fillStyle = pt.col;
      if (pt.isMistake) {
        ctx.beginPath();
        ctx.arc(pt.cx, pt.cy, r, 0, Math.PI * 2);
        ctx.fill();
      } else {
        const dSz = r * 2;
        ctx.fillRect(pt.cx - r, pt.cy - r, dSz, dSz);
      }
    }
    ctx.restore();

    drawUmap2dCentroids(
      ctx,
      buckets.centroids,
      cssW,
      cssH,
      atlasData,
      activeMode,
      effFocus,
      activePt ? activePt.probs : null,
      focusedBounds2d
    );
  }

  if (!activePt) return;

  const activeMapped2d = {
    ...activePt,
    ...mapUmapToCanvas(activePt.x, activePt.y, cssW, cssH, atlasData, focusedBounds2d),
  };

  ctx.save();

  // True High-D Nearest Neighbor Tethers in 2D UMAP (only for the selected image, to visible classes)
  if (umapShowTethers && activeMapped2d && lastHighDSim && lastHighDSim.topNeighbors.length) {
    const nbs = lastHighDSim.topNeighbors;
    let rank = 0;
    for (let i = 0; i < nbs.length; i++) {
      const nb = nbs[i];
      if (effFocus && !effFocus.has(nb.t)) continue;
      if (typeof nb.x2 !== "number" || typeof nb.y2 !== "number") continue;
      rank++;
      const np = mapUmapToCanvas(nb.x2, nb.y2, cssW, cssH, atlasData, focusedBounds2d);
      const col = CLASS_COLORS[nb.t] || "#47a8ff";
      ctx.beginPath();
      ctx.moveTo(activeMapped2d.cx, activeMapped2d.cy);
      ctx.lineTo(np.cx, np.cy);
      ctx.strokeStyle = rank === 1 ? "#47a8ff" : col + "bb";
      ctx.lineWidth = rank === 1 ? 2.0 : 1.25;
      ctx.setLineDash(rank === 1 ? [] : [4, 3]);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.beginPath();
      ctx.arc(np.cx, np.cy, rank === 1 ? 6.5 : 4.5, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(12, 16, 24, 0.88)";
      ctx.fill();
      ctx.strokeStyle = rank === 1 ? "#47a8ff" : col;
      ctx.lineWidth = 1.6;
      ctx.stroke();

      ctx.font = '700 8.5px "IBM Plex Mono", monospace';
      ctx.fillStyle = "#ffffff";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(String(rank), np.cx, np.cy + 0.5);
    }
  }

  // Render ONLY the selected user-drawn image (never compare with other user-drawn images)
  const m = activeMapped2d;
  const bgTileSz = Math.max(14, Math.min(34, 11 + Math.sqrt(umap2dCam.zoom) * 6));

  if (umapDisplayMode === "images" && m.thumbCanvas) {
    const sz = Math.max(24, Math.min(54, Math.round(bgTileSz * 1.65)));
    const half = sz * 0.5;
    const dx = m.cx - half;
    const dy = m.cy - half;

    ctx.fillStyle = "rgba(71, 168, 255, 0.34)";
    ctx.fillRect(dx - 3, dy - 3, sz + 6, sz + 6);

    ctx.fillStyle = "#0b1019";
    ctx.fillRect(dx, dy, sz, sz);
    ctx.drawImage(m.thumbCanvas, 0, 0, 28, 28, dx, dy, sz, sz);

    ctx.strokeStyle = "#47a8ff";
    ctx.lineWidth = 2.2;
    ctx.strokeRect(dx - 0.5, dy - 0.5, sz + 1, sz + 1);
    ctx.strokeStyle = "#edf3fc";
    ctx.lineWidth = 1;
    ctx.strokeRect(dx - 2, dy - 2, sz + 4, sz + 4);

    const tag = `#${activeIdx + 1}:${m.label}`;
    ctx.font = '600 10px "IBM Plex Mono", monospace';
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    const tw = Math.ceil(ctx.measureText(tag).width) + 8;
    const th = 14;
    const ly = Math.max(th * 0.5 + 2, dy - th * 0.5 - 5);
    ctx.fillStyle = "rgba(12, 16, 24, 0.92)";
    ctx.fillRect(m.cx - tw * 0.5, ly - th * 0.5, tw, th);
    ctx.strokeStyle = "rgba(71, 168, 255, 0.85)";
    ctx.lineWidth = 1;
    ctx.strokeRect(m.cx - tw * 0.5 + 0.5, ly - th * 0.5 + 0.5, tw - 1, th - 1);
    ctx.fillStyle = "#edf3fc";
    ctx.fillText(tag, m.cx, ly + 0.5);
  } else {
    ctx.beginPath();
    ctx.arc(m.cx, m.cy, 11, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(71, 168, 255, 0.28)";
    ctx.fill();

    ctx.beginPath();
    ctx.arc(m.cx, m.cy, 7, 0, Math.PI * 2);
    ctx.strokeStyle = "#edf3fc";
    ctx.lineWidth = 2;
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(m.cx, m.cy, 3, 0, Math.PI * 2);
    ctx.fillStyle = "#47a8ff";
    ctx.fill();

    ctx.font = '600 10px "IBM Plex Mono", monospace';
    ctx.fillStyle = "#edf3fc";
    ctx.textAlign = "center";
    ctx.fillText(`#${activeIdx + 1}:${m.label}`, m.cx, Math.max(12, m.cy - 14));
  }
  ctx.restore();
}

// ---------------------------------------------------------------------------
// 7. Synchronized Dual 10x10 Confusion Matrix & Side-by-Side Mistake Galleries
// ---------------------------------------------------------------------------
let activeCmFilter = { actual: null, pred: null };
let activeDiffMode = "all"; // "all" | "both" | "unique"

function buildConfusionTableHtml(cm, diagBg, diagColor, filterActual, filterPred) {
  let maxErr = 1;
  for (let r = 0; r < 10; r++) {
    for (let c = 0; c < 10; c++) {
      if (r !== c && cm[r][c] > maxErr) maxErr = cm[r][c];
    }
  }

  const isFashion = activeMode === "fashion";
  let html = `<table class="cm-table${isFashion ? " is-fashion" : ""} mono"><thead><tr><th>T\\P</th>`;
  for (let c = 0; c < 10; c++) {
    html += `<th title="${getClassName(c)}">${getShortName(c)}</th>`;
  }
  html += "</tr></thead><tbody>";

  for (let r = 0; r < 10; r++) {
    html += `<tr><th title="${getClassName(r)}">${getShortName(r)}</th>`;
    for (let c = 0; c < 10; c++) {
      const val = cm[r][c];
      const isDiag = r === c;
      const isSelected = filterActual === r && filterPred === c;
      const bg = isDiag
        ? diagBg
        : val > 0
          ? `rgba(229, 72, 77, ${(0.16 + 0.62 * (val / maxErr)).toFixed(2)})`
          : "rgba(237, 237, 237, 0.03)";
      const color = isDiag ? diagColor : val > 0 ? "#ededed" : "#55555a";
      const cellTitle = `Actual ${getClassName(r)} → Pred ${getClassName(c)}: ${val}`;
      html += `<td class="cm-cell${isSelected ? " is-active" : ""}" data-r="${r}" data-c="${c}" title="${cellTitle}" style="background:${bg};color:${color}">${val}</td>`;
    }
    html += "</tr>";
  }
  html += "</tbody></table>";
  return html;
}

function renderMistakeCards(gridEl, mistakes, otherShortLabel, pngMap = null, emptyMessage = null) {
  const c = cfg();
  gridEl.innerHTML = "";
  gridEl.scrollTop = 0;
  if (mistakes.length === 0) {
    const note = document.createElement("div");
    note.className = "empty-note mono";
    note.style.gridColumn = "1 / -1";
    note.textContent = emptyMessage || "No mistakes match this filter";
    gridEl.appendChild(note);
    return;
  }

  const frag = document.createDocumentFragment();
  const isFashion = activeMode === "fashion";
  mistakes.forEach((m) => {
    const card = document.createElement("div");
    card.className = "mistake-card";
    const predName = getClassName(m.pred);
    const trueName = getClassName(m.true);
    const hasOther = typeof m.other_pred === "number";
    const otherName = hasOther ? getClassName(m.other_pred) : "";
    const statusText = m.both_wrong ? "miss" : "ok";
    const otherBadge = hasOther
      ? isFashion
        ? `<div class="mistake-card__other ${m.both_wrong ? "is-shared" : "is-fixed"}">
             <div class="mistake-card__other-head mono">
               <span>${otherShortLabel}</span>
               <span>${statusText}</span>
             </div>
             <div class="mistake-card__other-val">${otherName}</div>
           </div>`
        : `<div class="mistake-card__other is-compact mono ${m.both_wrong ? "is-shared" : "is-fixed"}">
             <span>${otherShortLabel}: <strong>${otherName}</strong></span>
             <span>${statusText}</span>
           </div>`
      : "";
    const png = m.png || (pngMap && pngMap[String(m.index)]) || "";
    card.title = `${c.datasetName} #${m.index}: Pred ${predName} (${(m.conf * 100).toFixed(1)}%), Actual ${trueName}`;
    card.innerHTML = `
      <div class="mistake-card__top mono">
        <span class="mistake-card__idx">#${m.index}</span>
        <span class="mistake-card__conf">${(m.conf * 100).toFixed(0)}%</span>
      </div>
      <img width="28" height="28" src="data:image/png;base64,${png}" alt="${c.datasetName} #${m.index}" />
      <div class="mistake-card__meta">
        <div class="mistake-card__row">
          <span class="mistake-card__k mono">Pred</span>
          <strong class="mistake-card__v">${predName}</strong>
        </div>
        <div class="mistake-card__row">
          <span class="mistake-card__k mono">True</span>
          <span class="mistake-card__v">${trueName}</span>
        </div>
      </div>
      ${otherBadge}
    `;
    frag.appendChild(card);
  });
  gridEl.appendChild(frag);
}

function renderConfusionMatrixAndMistakes(filterActual, filterPred) {
  const st = store();
  const c = cfg();
  const atlasData = st.atlasData;

  const baseCmEl = document.getElementById("base-cm-container");
  const hardCmEl = document.getElementById("hard-cm-container");

  if (!atlasData) {
    const msg = st.loadingPromise
      ? `Loading ${c.datasetName} error atlas…`
      : `${c.datasetName} atlas unavailable`;
    document.getElementById("base-atlas-stats").textContent = msg;
    document.getElementById("hard-atlas-stats").textContent = msg;
    baseCmEl.innerHTML = `<div class="empty-note mono">${msg}</div>`;
    hardCmEl.innerHTML = `<div class="empty-note mono">${msg}</div>`;
    document.getElementById("base-mistake-grid").innerHTML = "";
    document.getElementById("hard-mistake-grid").innerHTML = "";
    document.getElementById("base-mistake-count").textContent = "0 shown";
    document.getElementById("hard-mistake-count").textContent = "0 shown";
    return;
  }

  activeCmFilter = { actual: filterActual, pred: filterPred };

  const filterLabelEl = document.getElementById("cm-active-filter");
  filterLabelEl.textContent =
    filterActual !== null
      ? `Filter: actual ${getClassName(filterActual)} → pred ${getClassName(filterPred)}`
      : "Filter: all pairs";

  const baseData = atlasData.baseline || null;
  if (baseData && baseData.diff_summary) {
    const ds = baseData.diff_summary;
    document.getElementById("pill-both").textContent = `Both wrong (${ds.both_wrong})`;
    document.getElementById("pill-unique").textContent =
      `Model-specific (${ds.only_baseline_wrong} base / ${ds.only_hardened_wrong} hard)`;
  }

  const matchesDiffMode = (m) => {
    if (activeDiffMode === "both") return Boolean(m.both_wrong);
    if (activeDiffMode === "unique") return !m.both_wrong;
    return true;
  };

  const buildDisplayCm = (rawCm, rawMistakes) => {
    if (activeDiffMode === "all") return rawCm;
    const cm = Array.from({ length: 10 }, (_, r) =>
      Array.from({ length: 10 }, (__, col) => (r === col ? rawCm[r][col] : 0))
    );
    rawMistakes.forEach((m) => {
      if (!matchesDiffMode(m)) return;
      const r = m.true;
      const col = m.pred;
      if (r >= 0 && r < 10 && col >= 0 && col < 10 && r !== col) {
        cm[r][col] += 1;
      }
    });
    return cm;
  };

  const filterList = (list) =>
    list.filter((m) => {
      if (filterActual !== null && m.true !== filterActual) return false;
      if (filterPred !== null && m.pred !== filterPred) return false;
      return matchesDiffMode(m);
    });

  // Compute total errors from confusion matrix (handles both full and capped mistake lists accurately)
  const countCmErrors = (cm) => {
    let errs = 0;
    for (let r = 0; r < 10; r++) {
      for (let col = 0; col < 10; col++) {
        if (r !== col) errs += cm[r][col];
      }
    }
    return errs;
  };

  // Render Hardened / Cascade Column (Right)
  const hardDisplayCm = buildDisplayCm(atlasData.confusion_matrix, atlasData.mistakes);
  const hardTotalErrs = countCmErrors(atlasData.confusion_matrix);
  const hardDisplayErrs = countCmErrors(hardDisplayCm);
  const hardErrLabel =
    activeDiffMode === "all" ? `${hardTotalErrs} mistakes` : `${hardDisplayErrs} / ${hardTotalErrs} mistakes`;
  document.getElementById("hard-atlas-stats").textContent =
    `Accuracy ${atlasData.test_acc.toFixed(2)}% · ECE ${atlasData.test_ece.toFixed(4)} · ${hardErrLabel}`;
  hardCmEl.innerHTML = buildConfusionTableHtml(
    hardDisplayCm,
    "rgba(71, 168, 255, 0.14)",
    "#47a8ff",
    filterActual,
    filterPred
  );
  const mistakePngs = atlasData.mistake_pngs || null;
  const hardFiltered = filterList(atlasData.mistakes);
  document.getElementById("hard-mistake-count").textContent = `${hardFiltered.length} shown`;
  document.getElementById("hard-mistake-title").textContent =
    filterActual !== null
      ? `${c.hardLegend}: actual ${getClassName(filterActual)} → pred ${getClassName(filterPred)}`
      : `Highest-confidence ${c.hardLegend.toLowerCase()} mistakes`;
  const hardEmptyMsg =
    filterActual !== null
      ? `0 mistakes for ${c.hardLegend} on ${getClassName(filterActual)} → ${getClassName(filterPred)}`
      : null;
  const isTour = Boolean(window.FeatureScopeTour && window.FeatureScopeTour.isActive());
  const hardSlice = isTour ? hardFiltered.slice(0, 24) : hardFiltered;
  renderMistakeCards(
    document.getElementById("hard-mistake-grid"),
    hardSlice,
    "Base",
    mistakePngs,
    hardEmptyMsg
  );

  // Render Baseline Column (Left)
  if (baseData) {
    const baseDisplayCm = buildDisplayCm(baseData.confusion_matrix, baseData.mistakes);
    const baseTotalErrs = countCmErrors(baseData.confusion_matrix);
    const baseDisplayErrs = countCmErrors(baseDisplayCm);
    const baseErrLabel =
      activeDiffMode === "all" ? `${baseTotalErrs} mistakes` : `${baseDisplayErrs} / ${baseTotalErrs} mistakes`;
    document.getElementById("base-atlas-stats").textContent =
      `Accuracy ${baseData.test_acc.toFixed(2)}% · ECE ${baseData.test_ece.toFixed(4)} · ${baseErrLabel}`;
    baseCmEl.innerHTML = buildConfusionTableHtml(
      baseDisplayCm,
      "rgba(217, 155, 38, 0.15)",
      "#d99b26",
      filterActual,
      filterPred
    );
    const baseFiltered = filterList(baseData.mistakes);
    document.getElementById("base-mistake-count").textContent = `${baseFiltered.length} shown`;
    document.getElementById("base-mistake-title").textContent =
      filterActual !== null
        ? `Baseline: actual ${getClassName(filterActual)} → pred ${getClassName(filterPred)}`
        : "Highest-confidence baseline mistakes";
    const baseEmptyMsg =
      filterActual !== null
        ? `0 mistakes for ${c.baseLegend} on ${getClassName(filterActual)} → ${getClassName(filterPred)}`
        : null;
    const baseSlice = isTour ? baseFiltered.slice(0, 24) : baseFiltered;
    renderMistakeCards(
      document.getElementById("base-mistake-grid"),
      baseSlice,
      activeMode === "fashion" ? "Casc" : "Hard",
      mistakePngs,
      baseEmptyMsg
    );
  } else {
    document.getElementById("base-atlas-stats").textContent = "Baseline atlas data not found";
    baseCmEl.innerHTML = '<div class="empty-note mono">Baseline data unavailable</div>';
  }

  // Bind synchronized cell click handlers across BOTH matrices
  [baseCmEl, hardCmEl].forEach((container) => {
    container.querySelectorAll(".cm-cell").forEach((cell) => {
      cell.addEventListener("click", () => {
        const r = Number(cell.dataset.r);
        const col = Number(cell.dataset.c);
        if (r === col || (activeCmFilter.actual === r && activeCmFilter.pred === col)) {
          renderConfusionMatrixAndMistakes(null, null);
        } else {
          renderConfusionMatrixAndMistakes(r, col);
        }
      });
    });
  });
}

document.getElementById("cm-reset-btn").addEventListener("click", () => {
  activeDiffMode = "all";
  document.querySelectorAll(".atlas-pill").forEach((p) => {
    p.classList.toggle("is-active", p.dataset.diff === "all");
  });
  renderConfusionMatrixAndMistakes(null, null);
});

document.querySelectorAll(".atlas-pill").forEach((pill) => {
  pill.addEventListener("click", () => {
    activeDiffMode = pill.dataset.diff || "all";
    document.querySelectorAll(".atlas-pill").forEach((p) => {
      p.classList.toggle("is-active", p === pill);
    });
    renderConfusionMatrixAndMistakes(activeCmFilter.actual, activeCmFilter.pred);
  });
});

// ---------------------------------------------------------------------------
// 7b. Mode Switcher (Digits <-> Fashion) & Fashion Stage Toggle
// ---------------------------------------------------------------------------
function syncHeroMetricsForMode() {
  const c = cfg();
  const st = store();
  const atlas = st.atlasData;

  const heroTitleEl = document.getElementById("hero-title");
  const heroSubEl = document.getElementById("hero-sub");
  if (heroTitleEl) heroTitleEl.textContent = c.hero.title;
  if (heroSubEl) heroSubEl.innerHTML = c.hero.subHtml;

  const accLabelEl = document.getElementById("hero-metric-acc-label");
  const accMetaEl = document.getElementById("hero-metric-acc-meta");
  const extraLabelEl = document.getElementById("hero-metric-extra-label");
  const extraValEl = document.getElementById("hero-metric-extra-val");
  const extraMetaEl = document.getElementById("hero-metric-extra-meta");
  const atlasMetaEl = document.getElementById("hero-metric-atlas-meta");
  if (accLabelEl) accLabelEl.textContent = c.hero.accLabel;
  if (accMetaEl) accMetaEl.textContent = c.hero.accMeta;
  if (extraLabelEl) extraLabelEl.textContent = c.hero.extraLabel;
  if (atlasMetaEl) atlasMetaEl.textContent = c.hero.atlasMeta;

  const compactTaglineEl = document.getElementById("hero-compact-tagline");
  const compactDeltaEl = document.getElementById("hero-compact-delta");
  if (compactTaglineEl) {
    compactTaglineEl.textContent =
      activeMode === "fashion"
        ? "Sketch or pick a garment — compare two AIs and inspect every layer live."
        : "Draw a digit or number — compare two AIs and inspect every layer live.";
  }

  if (activeMode === "fashion") {
    const focusDefs = [
      { id: 0, label: "T-shirt", base: 80.1, hard: 91.0 },
      { id: 4, label: "Coat", base: 67.0, hard: 93.4 },
      { id: 6, label: "Shirt", base: 64.6, hard: 75.5 },
    ];
    let rows = focusDefs;
    let combBase = 70.57;
    let combHard = 86.63;

    if (
      atlas &&
      Array.isArray(atlas.confusion_matrix) &&
      atlas.baseline &&
      Array.isArray(atlas.baseline.confusion_matrix)
    ) {
      const cmB = atlas.baseline.confusion_matrix;
      const cmH = atlas.confusion_matrix;
      let bCorr = 0;
      let bTot = 0;
      let hCorr = 0;
      let hTot = 0;
      rows = focusDefs.map(({ id, label }) => {
        const bRow = cmB[id] || [];
        const hRow = cmH[id] || [];
        const bt = bRow.reduce((s, v) => s + v, 0) || 1;
        const ht = hRow.reduce((s, v) => s + v, 0) || 1;
        const bc = bRow[id] || 0;
        const hc = hRow[id] || 0;
        bCorr += bc;
        bTot += bt;
        hCorr += hc;
        hTot += ht;
        return { id, label, base: (bc / bt) * 100, hard: (hc / ht) * 100 };
      });
      if (bTot > 0 && hTot > 0) {
        combBase = (bCorr / bTot) * 100;
        combHard = (hCorr / hTot) * 100;
      }
    }

    const combShift = combHard - combBase;
    const combSign = combShift >= 0 ? "+" : "";
    if (extraValEl) {
      extraValEl.innerHTML = `${combBase.toFixed(1)}% → ${combHard.toFixed(1)}% <span class="metric-card__delta">${combSign}${combShift.toFixed(1)}%</span>`;
    }
    if (compactDeltaEl) {
      compactDeltaEl.innerHTML = `Cascade: ${combBase.toFixed(1)}% → ${combHard.toFixed(1)}% <strong>${combSign}${combShift.toFixed(1)}%</strong>`;
    }
    if (extraMetaEl) {
      extraMetaEl.innerHTML = `<span class="metric-shift-list">${rows
        .map((r) => {
          const diff = r.hard - r.base;
          const sign = diff >= 0 ? "+" : "";
          return `<span class="metric-shift-row"><span class="metric-shift-name">${r.label}</span><span class="metric-shift-pair">${r.base.toFixed(1)}% → ${r.hard.toFixed(1)}%</span><span class="metric-shift-delta">${sign}${diff.toFixed(1)}%</span></span>`;
        })
        .join("")}</span>`;
    }
  } else {
    if (extraValEl) {
      if (c.hero.extraDelta) {
        extraValEl.innerHTML = `${c.hero.extraVal} <span class="metric-card__delta">${c.hero.extraDelta}</span>`;
      } else {
        extraValEl.textContent = c.hero.extraVal;
      }
    }
    if (compactDeltaEl) {
      compactDeltaEl.innerHTML = `Freehand: ${c.hero.extraVal} <strong>${c.hero.extraDelta || ""}</strong>`;
    }
    if (extraMetaEl) extraMetaEl.textContent = c.hero.extraMeta;
  }

  const mnistAccEl = document.getElementById("hero-mnist-acc");
  if (mnistAccEl) {
    if (atlas && typeof atlas.test_acc === "number") {
      const baseAcc =
        atlas.baseline && typeof atlas.baseline.test_acc === "number"
          ? atlas.baseline.test_acc.toFixed(2)
          : activeMode === "fashion"
            ? "84.32"
            : "98.81";
      mnistAccEl.textContent = `${baseAcc}% / ${atlas.test_acc.toFixed(2)}%`;
    } else {
      mnistAccEl.textContent = c.defaultAccText;
    }
  }
}

const uiComplexity = "beginner";

function applyComplexityBodyClass() {
  document.body.classList.add("is-beginner-mode");
}

function setUiComplexity() {
  applyComplexityBodyClass();
}

function syncStaticModeCopy() {
  const c = cfg();
  const isFashion = activeMode === "fashion";
  const isBeginner = true;
  applyComplexityBodyClass();

  // Sync both topbar and studio mode switchers
  document.querySelectorAll(".mode-switch__btn").forEach((btn) => {
    const active = btn.dataset.mode === activeMode;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-pressed", String(active));
  });

  syncHeroMetricsForMode();

  // Lab copy & presets
  const labDescEl = document.getElementById("lab-section-desc");
  if (labDescEl) labDescEl.innerHTML = c.lab.descHtml;
  const labMetaEl = document.getElementById("lab-section-meta");
  if (labMetaEl) labMetaEl.textContent = c.lab.meta;

  document.getElementById("canvas-panel-title").textContent = isBeginner
    ? isFashion
      ? "Sketch a garment"
      : "Draw a digit"
    : c.lab.canvasTitle;
  document.getElementById("canvas-hint").textContent = c.lab.canvasHint;
  document.getElementById("presets-label").textContent = isBeginner ? "Samples & presets" : c.lab.presetsLabel;
  document.getElementById("presets-digits").hidden = isFashion;
  document.getElementById("presets-fashion").hidden = !isFashion;

  // Duel labels
  const duelTitleEl = document.getElementById("duel-title");
  if (duelTitleEl) duelTitleEl.textContent = isBeginner ? "Live AI verdict" : "Model duel";
  document.getElementById("decoded-base-lbl").textContent = isBeginner ? "Simple AI guess" : c.lab.decodedBaseLbl;
  document.getElementById("decoded-hard-lbl").textContent = isBeginner ? "Hardened AI guess" : c.lab.decodedHardLbl;
  document.getElementById("base-model-name").textContent = isBeginner
    ? isFashion
      ? "Simple AI (TinyVGG)"
      : "Simple AI"
    : c.baseModelName;
  document.getElementById("hard-model-name").textContent = isBeginner
    ? isFashion
      ? "Smart Cascade AI"
      : "Hardened AI"
    : c.hardModelName;
  document.getElementById("prob-title").textContent = c.lab.probTitle;
  document.getElementById("prob-legend-base").textContent = isBeginner ? "Simple AI" : c.baseLegend;
  document.getElementById("prob-legend-hard").textContent = isBeginner ? "Hardened AI" : c.hardLegend;

  // X-ray panel labels & Fashion specialist toggle + explainers
  const xrayPanelTitleEl = document.getElementById("xray-panel-title");
  if (xrayPanelTitleEl) {
    xrayPanelTitleEl.textContent = isBeginner ? "Inside the AI brain" : "Neural network X-ray & UMAP atlas";
  }
  document.getElementById("xray-panel-sub").innerHTML = isBeginner
    ? "Watch your drawing break down into edges, shapes, parts, and neurons in real time."
    : c.lab.xraySub;
  if (fashionStageControlsEl) fashionStageControlsEl.hidden = !isFashion;
  const cascadeExplainerEl = document.getElementById("fashion-cascade-explainer");
  if (cascadeExplainerEl) cascadeExplainerEl.hidden = !isFashion;
  const specNoteEl = document.getElementById("xray-specialist-note");
  if (specNoteEl) specNoteEl.hidden = !(isFashion && fashionStage === "specialist");

  const c0Title = document.getElementById("decomp-c0-title");
  const c4Title = document.getElementById("decomp-c4-title");
  if (c0Title) c0Title.textContent = isBeginner ? "Input" : "Input (784)";
  if (c4Title) c4Title.textContent = isBeginner ? "4. Key spot" : "Occlusion";

  document.getElementById("decomp-c1-title").textContent = isBeginner ? "1. Edges" : c.lab.decomp[0][0];
  document.getElementById("decomp-c1-sub").textContent = c.lab.decomp[0][1];
  document.getElementById("decomp-c2-title").textContent = isBeginner ? "2. Shapes" : c.lab.decomp[1][0];
  document.getElementById("decomp-c2-sub").textContent = c.lab.decomp[1][1];
  document.getElementById("decomp-c3-title").textContent = isBeginner ? "3. Parts" : c.lab.decomp[2][0];
  document.getElementById("decomp-c3-sub").textContent = c.lab.decomp[2][1];

  document.getElementById("conv1-grid-title").textContent = c.lab.convGrids[0][0];
  document.getElementById("conv1-grid-meta").textContent = c.lab.convGrids[0][1];
  document.getElementById("conv2-grid-title").textContent = c.lab.convGrids[1][0];
  document.getElementById("conv2-grid-meta").textContent = c.lab.convGrids[1][1];
  document.getElementById("conv3-grid-title").textContent = c.lab.convGrids[2][0];
  document.getElementById("conv3-grid-meta").textContent = c.lab.convGrids[2][1];

  document.getElementById("umap-title").textContent = "Top-3 AI Memory Map";
  document.getElementById("atlas-section-title").textContent = isBeginner
    ? "AI Hall of Mistakes"
    : c.lab.atlasTitle;
  document.getElementById("atlas-section-desc").innerHTML = isBeginner
    ? "See real test examples that tricked each AI. Click any item to load it onto your canvas."
    : c.lab.atlasDescHtml;
  document.getElementById("base-atlas-title").textContent = isBeginner ? "Simple AI mistakes" : c.lab.baseAtlasTitle;
  document.getElementById("hard-atlas-title").textContent = isBeginner ? "Hardened AI mistakes" : c.lab.hardAtlasTitle;

  refreshProbRowLabels();
  buildUmapLegend();
}

function setFashionStage(nextStage) {
  const valid = nextStage === "specialist" ? "specialist" : "base";
  if (fashionStage === valid) return;
  fashionStage = valid;

  document.querySelectorAll("#fashion-stage-toggle .seg-toggle__btn").forEach((btn) => {
    btn.classList.toggle("is-active", btn.dataset.stage === fashionStage);
  });

  const specNoteEl = document.getElementById("xray-specialist-note");
  if (specNoteEl) specNoteEl.hidden = !(activeMode === "fashion" && fashionStage === "specialist");

  if (activeMode === "fashion" && nnGraph) {
    nnGraph.setArchitecture(getActiveArchConfig());
    if (lastBatchResult && lastBatchResult.mode === "fashion") {
      pushNetworkGraphState(lastBatchResult);
    } else if (currentNeuronSelection) {
      renderNeuronInspector(currentNeuronSelection);
    }
  }
  window.dispatchEvent(new CustomEvent("featurescope:stagechange", { detail: { stage: fashionStage } }));
}

async function switchMode(nextMode) {
  if (!MODE_CONFIGS[nextMode] || nextMode === activeMode) return;
  activeMode = nextMode;
  fashionStage = "base";
  activeCmFilter = { actual: null, pred: null };
  activeDiffMode = "all";

  document.querySelectorAll(".atlas-pill").forEach((p) => {
    p.classList.toggle("is-active", p.dataset.diff === "all");
  });
  document.querySelectorAll("#fashion-stage-toggle .seg-toggle__btn").forEach((btn) => {
    btn.classList.toggle("is-active", btn.dataset.stage === "base");
  });

  if (nnGraph) {
    nnGraph.selectNeuron(null);
    nnGraph.setArchitecture(getActiveArchConfig());
  }

  syncStaticModeCopy();
  umap3dSyncedMode = null;
  umap2dCam.zoom = 1.0;
  umap2dCam.panX = 0.0;
  umap2dCam.panY = 0.0;
  updateUmap2dStatus();
  clearAll();
  updateStatusIndicator();

  // Start loading 2D & 3D UMAP immediately so 3D embedding works without waiting for ONNX or drawing
  ensureAtlasLoaded(nextMode);
  ensureUmap3dLoaded(nextMode);
  if (umapViewMode === "3d") {
    syncUmap3dDataset(nextMode);
  }

  // Lazy-load Fashion models/atlases on first switch (or render cached immediately)
  const st = store();
  if (!st.loaded) {
    await ensureModeLoaded(nextMode);
  }
  if (activeMode !== nextMode) return;
  if (ambientEngine) {
    ambientEngine.setMode(nextMode);
  }
  lastTop3Classes = [0, 1, 2];
  canvasUndoStack.length = 0;
  if (umapDisplayMode === "images") {
    const sprites = await ensureUmapDenseSpritesLoaded(nextMode);
    if (activeMode === nextMode && sprites && umap3dViewer) {
      umap3dViewer.setSpriteData(sprites);
    }
  }
  if (st.atlasData && !st.umapStaticCanvas) prerenderUmapAtlas(nextMode);
  if (umapViewMode === "3d" && umap3dSyncedMode !== nextMode) {
    await syncUmap3dDataset(nextMode);
  }
  updateUmap2dStatus();
  renderUmapPoints(lastUmapPoints, lastUmapActiveIdx);
  renderConfusionMatrixAndMistakes(null, null);
  updateStatusIndicator();
  window.dispatchEvent(new CustomEvent("featurescope:modechange", { detail: { mode: activeMode } }));
}

document.querySelectorAll(".mode-switch__btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const mode = btn.dataset.mode;
    if (mode) switchMode(mode);
  });
});

// Responsive Topbar Dropdown Menu
const topbarMenuBtn = document.getElementById("topbar-menu-btn");
const topbarNav = document.getElementById("topbar-nav");

function setTopbarMenuOpen(open) {
  if (!topbarMenuBtn || !topbarNav) return;
  const next = Boolean(open);
  topbarNav.classList.toggle("is-open", next);
  topbarMenuBtn.setAttribute("aria-expanded", String(next));
  if (next) {
    topbarNav.scrollTop = 0;
  }
}

if (topbarMenuBtn && topbarNav) {
  let menuTouchStartY = 0;

  topbarNav.addEventListener(
    "touchstart",
    (e) => {
      if (e.touches && e.touches.length === 1) {
        menuTouchStartY = e.touches[0].clientY;
      }
    },
    { passive: true },
  );

  topbarNav.addEventListener(
    "touchmove",
    (e) => {
      if (!topbarNav.classList.contains("is-open")) return;
      const maxScroll = topbarNav.scrollHeight - topbarNav.clientHeight;
      if (maxScroll <= 1) {
        e.preventDefault();
        e.stopPropagation();
        return;
      }
      const currentY =
        e.touches && e.touches.length ? e.touches[0].clientY : menuTouchStartY;
      const dy = currentY - menuTouchStartY;
      menuTouchStartY = currentY;
      const atTop = topbarNav.scrollTop <= 0 && dy > 0;
      const atBottom = topbarNav.scrollTop >= maxScroll - 1 && dy < 0;
      if (atTop || atBottom) {
        e.preventDefault();
      }
      e.stopPropagation();
    },
    { passive: false },
  );

  topbarNav.addEventListener(
    "wheel",
    (e) => {
      if (!topbarNav.classList.contains("is-open")) return;
      const maxScroll = topbarNav.scrollHeight - topbarNav.clientHeight;
      if (maxScroll <= 1) {
        e.preventDefault();
        e.stopPropagation();
        return;
      }
      const atTop = topbarNav.scrollTop <= 0 && e.deltaY < 0;
      const atBottom = topbarNav.scrollTop >= maxScroll - 1 && e.deltaY > 0;
      if (atTop || atBottom) {
        e.preventDefault();
      }
      e.stopPropagation();
    },
    { passive: false },
  );

  topbarMenuBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    setTopbarMenuOpen(!topbarNav.classList.contains("is-open"));
  });

  topbarNav.querySelectorAll("a, button").forEach((item) => {
    item.addEventListener("click", () => {
      setTopbarMenuOpen(false);
    });
  });

  document.addEventListener("click", (e) => {
    if (
      topbarNav.classList.contains("is-open") &&
      !topbarNav.contains(e.target) &&
      !topbarMenuBtn.contains(e.target)
    ) {
      setTopbarMenuOpen(false);
    }
  });

  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && topbarNav.classList.contains("is-open")) {
      setTopbarMenuOpen(false);
    }
  });
}

// App-wide Full-Screen Toggle (Desktop & Mobile)
const appFullscreenBtn = document.getElementById("app-fullscreen-btn");
const APP_FS_ENTER_SVG =
  '<svg class="icon" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="15 3 21 3 21 9" /><polyline points="9 21 3 21 3 15" /><line x1="21" y1="3" x2="14" y2="10" /><line x1="3" y1="21" x2="10" y2="14" /></svg>';
const APP_FS_EXIT_SVG =
  '<svg class="icon" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="4 14 10 14 10 20" /><polyline points="20 10 14 10 14 4" /><line x1="14" y1="10" x2="21" y2="3" /><line x1="3" y1="21" x2="10" y2="14" /></svg>';

if (appFullscreenBtn) {
  let appPseudoFs = false;

  const getFullscreenElement = () =>
    document.fullscreenElement ||
    document.webkitFullscreenElement ||
    document.msFullscreenElement ||
    null;

  const syncAppFullscreenBtn = () => {
    const active = Boolean(getFullscreenElement()) || appPseudoFs;
    appFullscreenBtn.classList.toggle("is-active", active);
    appFullscreenBtn.setAttribute("aria-pressed", String(active));
    const label = active ? "Exit full screen" : "Enter full screen";
    appFullscreenBtn.setAttribute("aria-label", label);
    appFullscreenBtn.title = label;
    appFullscreenBtn.innerHTML = active ? APP_FS_EXIT_SVG : APP_FS_ENTER_SVG;
  };

  appFullscreenBtn.addEventListener("click", async () => {
    const fsEl = getFullscreenElement();
    const docEl = document.documentElement;
    const requestFs =
      docEl.requestFullscreen ||
      docEl.webkitRequestFullscreen ||
      docEl.msRequestFullscreen;
    const exitFs =
      document.exitFullscreen ||
      document.webkitExitFullscreen ||
      document.msExitFullscreen;

    if (fsEl) {
      try {
        if (exitFs) await exitFs.call(document);
      } catch (_) {}
      appPseudoFs = false;
      document.body.classList.remove("app-pseudo-fullscreen");
      syncAppFullscreenBtn();
      return;
    }

    const enteredNative = await requestNativeFullscreenSafe(docEl);
    if (enteredNative) {
      appPseudoFs = false;
      syncAppFullscreenBtn();
      return;
    }

    appPseudoFs = !appPseudoFs;
    document.body.classList.toggle("app-pseudo-fullscreen", appPseudoFs);
    if (appPseudoFs) {
      window.scrollTo(0, 1);
    }
    syncAppFullscreenBtn();
  });

  document.addEventListener("fullscreenchange", () => {
    if (!getFullscreenElement()) appPseudoFs = false;
    syncAppFullscreenBtn();
  });
  document.addEventListener("webkitfullscreenchange", () => {
    if (!getFullscreenElement()) appPseudoFs = false;
    syncAppFullscreenBtn();
  });
  syncAppFullscreenBtn();
}

document.querySelectorAll("#fashion-stage-toggle .seg-toggle__btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    setFashionStage(btn.dataset.stage);
  });
});

// ---------------------------------------------------------------------------
// 8. Pointer Events, Distortion Controls, Real Fashion Sampler & Presets
// ---------------------------------------------------------------------------
function getCanvasPoint(e) {
  const rect = drawCanvas.getBoundingClientRect();
  return {
    x: ((e.clientX - rect.left) / rect.width) * drawCanvas.width,
    y: ((e.clientY - rect.top) / rect.height) * drawCanvas.height,
  };
}

function strokeLine(a, b, erase = false) {
  drawCtx.strokeStyle = erase ? "#000000" : "#ffffff";
  drawCtx.lineWidth = erase ? Number(brushSlider.value) * 1.35 : Number(brushSlider.value);
  drawCtx.lineCap = "round";
  drawCtx.lineJoin = "round";
  drawCtx.beginPath();
  drawCtx.moveTo(a.x, a.y);
  drawCtx.lineTo(b.x, b.y);
  drawCtx.stroke();
}

drawCanvas.addEventListener("contextmenu", (e) => {
  e.preventDefault();
});

drawCanvas.addEventListener("pointerdown", (e) => {
  if (e.button !== 0 && e.button !== 2) return;
  const eraseMode = e.button === 2;
  if (eraseMode) e.preventDefault();

  stopAutoPlay();
  drawCanvas.setPointerCapture(e.pointerId);
  isDrawing = true;
  isErasing = eraseMode;
  lastPt = getCanvasPoint(e);

  if (eraseMode) {
    eraserPt = lastPt;
    if (!hasInk) {
      drawBoundingBoxes(segmentedItems);
      return;
    }
    pushCanvasUndoState();
  } else {
    pushCanvasUndoState();
    eraserPt = null;
    hasInk = true;
    canvasHintEl.classList.add("is-hidden");
    if (sampleMetaEl) sampleMetaEl.textContent = "";
  }

  strokeLine(lastPt, { x: lastPt.x + 0.01, y: lastPt.y + 0.01 }, eraseMode);
  if (eraseMode) drawBoundingBoxes(segmentedItems);
  scheduleInference(false);
});

drawCanvas.addEventListener("pointermove", (e) => {
  if (!isDrawing) return;
  if (e.buttons === 0) {
    endStroke();
    return;
  }
  const pt = getCanvasPoint(e);
  if (isErasing) {
    eraserPt = pt;
    if (hasInk) {
      strokeLine(lastPt, pt, true);
      scheduleInference(false);
    }
    drawBoundingBoxes(segmentedItems);
  } else {
    strokeLine(lastPt, pt, false);
    scheduleInference(false);
  }
  lastPt = pt;
});

function endStroke() {
  if (!isDrawing) return;
  const wasErasing = isErasing;
  isDrawing = false;
  isErasing = false;
  eraserPt = null;
  lastPt = null;
  if (wasErasing) {
    drawBoundingBoxes(segmentedItems);
  }
  if (hasInk) {
    scheduleInference(true);
  }
}

drawCanvas.addEventListener("pointerup", endStroke);
drawCanvas.addEventListener("pointercancel", endStroke);

document.getElementById("clear-btn").addEventListener("click", () => clearAll({ recordUndo: true }));
brushSlider.addEventListener("input", () => {
  brushValueEl.textContent = `${brushSlider.value}px`;
});

const distortSliders = [
  ["distort-rot", "distort-rot-val", (v) => `${v}°`],
  ["distort-sx", "distort-sx-val", (v) => `${v}px`],
  ["distort-sy", "distort-sy-val", (v) => `${v}px`],
  ["distort-morph", "distort-morph-val", (v) => Number(v).toFixed(1)],
  ["distort-noise", "distort-noise-val", (v) => Number(v).toFixed(2)],
];

function syncDistortActiveDot() {
  const dot = document.getElementById("distort-active-dot");
  if (!dot) return;
  const anyActive = distortSliders.some(([id]) => {
    const el = document.getElementById(id);
    return el && Math.abs(Number(el.value)) > 1e-4;
  });
  dot.hidden = !anyActive;
}

distortSliders.forEach(([id, valId, fmt]) => {
  const el = document.getElementById(id);
  const valEl = document.getElementById(valId);
  el.addEventListener("input", () => {
    valEl.textContent = fmt(el.value);
    syncDistortActiveDot();
    scheduleInference(false);
  });
  el.addEventListener("change", () => scheduleInference(true));
});

document.getElementById("reset-distort-btn").addEventListener("click", () => {
  distortSliders.forEach(([id, valId, fmt]) => {
    const el = document.getElementById(id);
    el.value = "0";
    document.getElementById(valId).textContent = fmt("0");
  });
  syncDistortActiveDot();
  scheduleInference(true);
});

// Helper garment silhouette drawing primitives (filled grayscale shapes for Fashion-MNIST)
function drawGarmentTshirt(ctx, cx, cy, scale) {
  ctx.save();
  ctx.translate(cx, cy);
  ctx.scale(scale, scale);
  ctx.fillStyle = "#d8d8d8";
  ctx.beginPath();
  ctx.moveTo(-26, -68);
  ctx.lineTo(-74, -46);
  ctx.lineTo(-92, -6);
  ctx.lineTo(-58, 12);
  ctx.lineTo(-46, -16);
  ctx.lineTo(-46, 76);
  ctx.lineTo(46, 76);
  ctx.lineTo(46, -16);
  ctx.lineTo(58, 12);
  ctx.lineTo(92, -6);
  ctx.lineTo(74, -46);
  ctx.lineTo(26, -68);
  ctx.quadraticCurveTo(0, -48, -26, -68);
  ctx.closePath();
  ctx.fill();
  // Subtle interior torso highlight
  ctx.fillStyle = "#ececec";
  ctx.fillRect(-34, -36, 68, 96);
  ctx.restore();
}

function drawGarmentTrouser(ctx, cx, cy, scale) {
  ctx.save();
  ctx.translate(cx, cy);
  ctx.scale(scale, scale);
  ctx.fillStyle = "#dcdcdc";
  ctx.beginPath();
  ctx.moveTo(-40, -82);
  ctx.lineTo(40, -82);
  ctx.lineTo(44, 82);
  ctx.lineTo(10, 82);
  ctx.lineTo(2, -18);
  ctx.lineTo(-2, -18);
  ctx.lineTo(-10, 82);
  ctx.lineTo(-44, 82);
  ctx.closePath();
  ctx.fill();
  // Subtle leg highlight
  ctx.fillStyle = "#f0f0f0";
  ctx.fillRect(-32, -74, 24, 144);
  ctx.fillRect(8, -74, 24, 144);
  ctx.restore();
}

function drawGarmentSneaker(ctx, cx, cy, scale) {
  ctx.save();
  ctx.translate(cx, cy);
  ctx.scale(scale, scale);
  // Sole
  ctx.fillStyle = "#f2f2f2";
  ctx.beginPath();
  ctx.roundRect(-84, 18, 168, 22, 8);
  ctx.fill();
  // Upper shoe body
  ctx.fillStyle = "#cccccc";
  ctx.beginPath();
  ctx.moveTo(-78, 20);
  ctx.lineTo(-76, -24);
  ctx.quadraticCurveTo(-50, -34, -28, -14);
  ctx.lineTo(-8, -32);
  ctx.lineTo(36, -6);
  ctx.quadraticCurveTo(78, 0, 82, 20);
  ctx.closePath();
  ctx.fill();
  // Subtle lace/collar contrast
  ctx.fillStyle = "#eaeaea";
  ctx.beginPath();
  ctx.moveTo(-66, 16);
  ctx.lineTo(-64, -14);
  ctx.lineTo(-10, -18);
  ctx.lineTo(48, 14);
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

function drawGarmentBag(ctx, cx, cy, scale) {
  ctx.save();
  ctx.translate(cx, cy);
  ctx.scale(scale, scale);
  // Handle arch
  ctx.strokeStyle = "#d4d4d4";
  ctx.lineWidth = 12;
  ctx.beginPath();
  ctx.arc(0, -32, 34, Math.PI, 0);
  ctx.stroke();
  // Main bag body
  ctx.fillStyle = "#dfdfdf";
  ctx.beginPath();
  ctx.roundRect(-64, -32, 128, 100, 12);
  ctx.fill();
  // Front flap / pocket detail
  ctx.fillStyle = "#b8b8b8";
  ctx.fillRect(-52, -14, 104, 10);
  ctx.fillStyle = "#f2f2f2";
  ctx.fillRect(-48, 4, 96, 52);
  ctx.restore();
}

function drawGarmentCoat(ctx, cx, cy, scale) {
  ctx.save();
  ctx.translate(cx, cy);
  ctx.scale(scale, scale);
  ctx.fillStyle = "#d4d4d4";
  ctx.beginPath();
  ctx.moveTo(-22, -82);
  ctx.lineTo(-62, -62);
  ctx.lineTo(-78, 56);
  ctx.lineTo(-50, 62);
  ctx.lineTo(-42, -16);
  ctx.lineTo(-44, 84);
  ctx.lineTo(44, 84);
  ctx.lineTo(42, -16);
  ctx.lineTo(50, 62);
  ctx.lineTo(78, 56);
  ctx.lineTo(62, -62);
  ctx.lineTo(22, -82);
  ctx.lineTo(0, -54);
  ctx.closePath();
  ctx.fill();
  // Center lapel shadow + chest panels
  ctx.fillStyle = "#ececec";
  ctx.fillRect(-34, -46, 28, 118);
  ctx.fillRect(6, -46, 28, 118);
  ctx.fillStyle = "#9a9a9a";
  ctx.fillRect(-3, -52, 6, 134);
  ctx.restore();
}

function drawPreset(name, { recordUndo = false } = {}) {
  if (recordUndo) {
    pushCanvasUndoState();
  }
  clearAll();
  hasInk = true;
  canvasHintEl.classList.add("is-hidden");

  drawCtx.save();
  drawCtx.strokeStyle = "#ffffff";
  drawCtx.fillStyle = "#ffffff";
  drawCtx.lineCap = "round";
  drawCtx.lineJoin = "round";
  drawCtx.lineWidth = 15;

  if (name === "num2026") {
    drawCtx.lineWidth = 11;
    // '2'
    drawCtx.beginPath();
    drawCtx.moveTo(40, 102);
    drawCtx.quadraticCurveTo(64, 66, 90, 96);
    drawCtx.quadraticCurveTo(96, 122, 42, 182);
    drawCtx.lineTo(96, 182);
    drawCtx.stroke();
    // '0'
    drawCtx.beginPath();
    drawCtx.ellipse(162, 134, 28, 48, 0, 0, Math.PI * 2);
    drawCtx.stroke();
    // '2'
    drawCtx.beginPath();
    drawCtx.moveTo(232, 102);
    drawCtx.quadraticCurveTo(256, 66, 282, 96);
    drawCtx.quadraticCurveTo(288, 122, 234, 182);
    drawCtx.lineTo(288, 182);
    drawCtx.stroke();
    // '6'
    drawCtx.beginPath();
    drawCtx.moveTo(382, 84);
    drawCtx.quadraticCurveTo(334, 102, 336, 158);
    drawCtx.arc(362, 158, 26, Math.PI, Math.PI * 3);
    drawCtx.stroke();
  } else if (name === "tilted7") {
    drawCtx.translate(220, 138);
    drawCtx.rotate((-26 * Math.PI) / 180);
    drawCtx.translate(-220, -138);
    drawCtx.beginPath();
    drawCtx.moveTo(164, 72);
    drawCtx.lineTo(274, 72);
    drawCtx.lineTo(204, 212);
    drawCtx.stroke();
  } else if (name === "offcenter6") {
    drawCtx.lineWidth = 13;
    drawCtx.beginPath();
    drawCtx.moveTo(96, 36);
    drawCtx.quadraticCurveTo(46, 68, 52, 122);
    drawCtx.arc(76, 120, 24, Math.PI, Math.PI * 3);
    drawCtx.stroke();
  } else if (name === "twostroke5") {
    drawCtx.lineWidth = 14;
    drawCtx.beginPath();
    drawCtx.moveTo(186, 66);
    drawCtx.lineTo(268, 66);
    drawCtx.stroke();
    drawCtx.beginPath();
    drawCtx.moveTo(186, 92);
    drawCtx.lineTo(182, 134);
    drawCtx.quadraticCurveTo(266, 126, 264, 174);
    drawCtx.quadraticCurveTo(258, 214, 184, 206);
    drawCtx.stroke();
  } else if (name === "smiley") {
    drawCtx.lineWidth = 12;
    drawCtx.beginPath();
    drawCtx.arc(186, 108, 7, 0, Math.PI * 2);
    drawCtx.fill();
    drawCtx.beginPath();
    drawCtx.arc(254, 108, 7, 0, Math.PI * 2);
    drawCtx.fill();
    drawCtx.beginPath();
    drawCtx.arc(220, 140, 48, 0.18 * Math.PI, 0.82 * Math.PI);
    drawCtx.stroke();
    drawCtx.beginPath();
    drawCtx.arc(220, 138, 86, 0, Math.PI * 2);
    drawCtx.stroke();
  } else if (name === "letterA") {
    drawCtx.lineWidth = 15;
    drawCtx.beginPath();
    drawCtx.moveTo(156, 214);
    drawCtx.lineTo(220, 62);
    drawCtx.lineTo(284, 214);
    drawCtx.moveTo(180, 160);
    drawCtx.lineTo(260, 160);
    drawCtx.stroke();
  } else if (name === "fashion_tshirt") {
    drawGarmentTshirt(drawCtx, 220, 136, 1.05);
  } else if (name === "fashion_trouser") {
    drawGarmentTrouser(drawCtx, 220, 138, 1.08);
  } else if (name === "fashion_sneaker") {
    drawGarmentSneaker(drawCtx, 220, 142, 1.15);
  } else if (name === "fashion_bag") {
    drawGarmentBag(drawCtx, 220, 140, 1.05);
  } else if (name === "fashion_coat") {
    drawGarmentCoat(drawCtx, 220, 138, 1.05);
  } else if (name === "fashion_outfit") {
    // 3 horizontally separated garments so multi-item segmentation detects all 3
    drawGarmentTshirt(drawCtx, 74, 138, 0.54);
    drawGarmentTrouser(drawCtx, 212, 138, 0.62);
    drawGarmentSneaker(drawCtx, 356, 144, 0.64);
  }

  drawCtx.restore();
  activeItemIdx = 0;
  scheduleInference(true);
}

async function sampleRealFashionItem() {
  if (activeMode !== "fashion") {
    await switchMode("fashion");
  }
  const st = modeStore.fashion;
  if (!st.loaded) {
    await ensureModeLoaded("fashion");
  }
  const gallery = st.atlasData && Array.isArray(st.atlasData.sample_gallery)
    ? st.atlasData.sample_gallery
    : null;
  if (!gallery || gallery.length === 0) {
    drawPreset("fashion_tshirt");
    return;
  }

  // Interleave across the 10 classes (gallery has 3 per class -> step by 3 so every click cycles classes!)
  const numClasses = 10;
  const perClass = Math.max(1, Math.floor(gallery.length / numClasses));
  const step = st.sampleCursor % gallery.length;
  const clsIdx = step % numClasses;
  const variant = Math.floor(step / numClasses) % perClass;
  const pickIdx = (clsIdx * perClass + variant) % gallery.length;
  st.sampleCursor = (st.sampleCursor + 1) % gallery.length;

  const item = gallery[pickIdx];
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = async () => {
      if (hasInk) pushCanvasUndoState();
      clearAll();
      hasInk = true;
      canvasHintEl.classList.add("is-hidden");
      const size = 204;
      const ox = Math.round((drawCanvas.width - size) / 2);
      const oy = Math.round((drawCanvas.height - size) / 2);
      drawCtx.save();
      drawCtx.fillStyle = "#000000";
      drawCtx.fillRect(0, 0, drawCanvas.width, drawCanvas.height);
      drawCtx.imageSmoothingEnabled = true;
      drawCtx.imageSmoothingQuality = "high";
      drawCtx.drawImage(img, ox, oy, size, size);
      drawCtx.restore();

      if (sampleMetaEl) {
        sampleMetaEl.textContent = `Real #${item.index} · ${item.name}`;
      }
      activeItemIdx = 0;
      await scheduleInference(true);
      resolve();
    };
    img.onerror = () => {
      drawPreset("fashion_tshirt");
      resolve();
    };
    img.src = `data:image/png;base64,${item.png}`;
  });
}

document.querySelectorAll("[data-preset]").forEach((btn) => {
  btn.addEventListener("click", () => drawPreset(btn.getAttribute("data-preset"), { recordUndo: true }));
});

// ---------------------------------------------------------------------------
// 28x28 Dataset Example List Modal (Digit List & Fashion List)
// ---------------------------------------------------------------------------
const sampleListModalEl = document.getElementById("sample-list-modal");
const sampleListBackdropEl = document.getElementById("sample-list-backdrop");
const sampleListTitleEl = document.getElementById("sample-list-title");
const sampleListMetaEl = document.getElementById("sample-list-meta");
const sampleListFiltersEl = document.getElementById("sample-list-filters");
const sampleListBodyEl = document.getElementById("sample-list-body");
const sampleListGridEl = document.getElementById("sample-list-grid");
const sampleListCloseBtn = document.getElementById("sample-list-close-btn");
const sampleListRandomBtn = document.getElementById("sample-list-random-btn");

let sampleModalMode = "digits";
let sampleModalClassFilter = -1; // -1 = All
let sampleModalData = null;
let lastPickedSampleKey = null;
let sampleModalWasLenisStopped = false;
let sampleTileScratchCanvas = null;
let sampleTileScratchCtx = null;

function isSampleListModalOpen() {
  return Boolean(sampleListModalEl && !sampleListModalEl.hidden);
}

function getCanvasInkBoxes() {
  if (!drawCanvas || !drawCtx || !hasInk) return [];
  if (PRE && typeof PRE.segmentAndPreprocess === "function") {
    try {
      const w = drawCanvas.width;
      const h = drawCanvas.height;
      const rgba = drawCtx.getImageData(0, 0, w, h).data;
      const gray = new Float32Array(w * h);
      for (let i = 0; i < w * h; i++) {
        gray[i] = rgba[i * 4] / 255.0;
      }
      const segs = PRE.segmentAndPreprocess(gray, h, w, { autoInvert: false });
      return segs.map((s) => s.box);
    } catch (_) {
      // Fallback to last segmentedItems
    }
  }
  return Array.isArray(segmentedItems) ? segmentedItems.map((s) => s.box) : [];
}

function planSpecimenCanvasDrop(clientX, clientY, mode) {
  const W = drawCanvas.width;
  const H = drawCanvas.height;
  const centered = {
    action: "load",
    size: 204,
    ox: Math.round((W - 204) / 2),
    oy: Math.round((H - 204) / 2),
  };
  if (!hasInk || activeMode !== mode) return centered;

  const boxes = getCanvasInkBoxes();
  if (boxes.length === 0) return centered;

  const rect = drawCanvas.getBoundingClientRect();
  if (!rect || rect.width < 10 || rect.height < 10) return { ...centered, action: "replace" };
  const dropCX = ((clientX - rect.left) / rect.width) * W;
  const dropCY = ((clientY - rect.top) / rect.height) * H;

  // 1. Dropped directly on top of an existing drawing -> replace
  const hitPad = 4;
  for (let i = 0; i < boxes.length; i++) {
    const b = boxes[i];
    if (
      dropCX >= b.x0 - hitPad &&
      dropCX <= b.x1 + hitPad &&
      dropCY >= b.y0 - hitPad &&
      dropCY <= b.y1 + hitPad
    ) {
      return { ...centered, action: "replace" };
    }
  }

  // 2. Dropped outside existing drawing borders -> find free horizontal slots
  const EDGE_PAD = 10;
  const GAP = 14;
  const MIN_TILE_SIZE = 86;
  const MAX_TILE_SIZE = 152;

  const blocked = boxes
    .map((b) => [Math.max(EDGE_PAD, b.x0 - GAP), Math.min(W - EDGE_PAD, b.x1 + GAP)])
    .sort((a, b) => a[0] - b[0]);

  const merged = [];
  for (let i = 0; i < blocked.length; i++) {
    const cur = blocked[i];
    if (!merged.length || cur[0] > merged[merged.length - 1][1]) {
      merged.push([cur[0], cur[1]]);
    } else {
      merged[merged.length - 1][1] = Math.max(merged[merged.length - 1][1], cur[1]);
    }
  }

  const freeSlots = [];
  let cursor = EDGE_PAD;
  for (let i = 0; i < merged.length; i++) {
    if (merged[i][0] > cursor) {
      freeSlots.push({ start: cursor, end: merged[i][0] });
    }
    cursor = Math.max(cursor, merged[i][1]);
  }
  if (cursor < W - EDGE_PAD) {
    freeSlots.push({ start: cursor, end: W - EDGE_PAD });
  }

  // Prefer the exact free slot where the user dropped (left / right / between)
  let chosenSlot = null;
  for (let i = 0; i < freeSlots.length; i++) {
    if (dropCX >= freeSlots[i].start - GAP && dropCX <= freeSlots[i].end + GAP) {
      chosenSlot = freeSlots[i];
      break;
    }
  }

  if (chosenSlot) {
    if (chosenSlot.end - chosenSlot.start < MIN_TILE_SIZE) {
      return { ...centered, action: "replace" };
    }
  } else {
    // Dropped above or below a drawing: pick nearest open horizontal slot with enough room
    let bestDist = Infinity;
    for (let i = 0; i < freeSlots.length; i++) {
      const s = freeSlots[i];
      if (s.end - s.start < MIN_TILE_SIZE) continue;
      const mid = (s.start + s.end) * 0.5;
      const d = Math.abs(dropCX - mid);
      if (d < bestDist) {
        bestDist = d;
        chosenSlot = s;
      }
    }
  }

  if (!chosenSlot) {
    return { ...centered, action: "replace" };
  }

  const slotW = chosenSlot.end - chosenSlot.start;
  const tileDrawSize = Math.min(MAX_TILE_SIZE, H - EDGE_PAD * 2, Math.max(MIN_TILE_SIZE, Math.floor(slotW)));
  const minOx = chosenSlot.start;
  const maxOx = chosenSlot.end - tileDrawSize;
  const ox = Math.round(Math.max(minOx, Math.min(maxOx, dropCX - tileDrawSize * 0.5)));
  const idealOy = Math.round((H - tileDrawSize) * 0.5);
  const clampedDropOy = Math.round(Math.max(EDGE_PAD, Math.min(H - EDGE_PAD - tileDrawSize, dropCY - tileDrawSize * 0.5)));
  const oy = Math.round(idealOy * 0.55 + clampedDropOy * 0.45);
  return { action: "add", size: tileDrawSize, ox, oy };
}

async function drawSpriteSampleToCanvas(mode, item, spriteImg, meta, dropPos = null) {
  if (activeMode !== mode) {
    await switchMode(mode);
  }
  const st = modeStore[mode];
  if (!st.loaded) {
    await ensureModeLoaded(mode);
  }

  const tileSize = (meta && meta.tile_size) || 28;
  if (!sampleTileScratchCanvas) {
    sampleTileScratchCanvas = document.createElement("canvas");
    sampleTileScratchCtx = sampleTileScratchCanvas.getContext("2d");
  }
  if (sampleTileScratchCanvas.width !== tileSize || sampleTileScratchCanvas.height !== tileSize) {
    sampleTileScratchCanvas.width = tileSize;
    sampleTileScratchCanvas.height = tileSize;
  }

  // Blit the single 28x28 tile into an isolated buffer first to prevent edge bleed from neighboring sprites
  sampleTileScratchCtx.save();
  sampleTileScratchCtx.fillStyle = "#000000";
  sampleTileScratchCtx.fillRect(0, 0, tileSize, tileSize);
  sampleTileScratchCtx.imageSmoothingEnabled = false;
  sampleTileScratchCtx.drawImage(
    spriteImg,
    item.col * tileSize,
    item.row * tileSize,
    tileSize,
    tileSize,
    0,
    0,
    tileSize,
    tileSize
  );
  sampleTileScratchCtx.restore();

  pushCanvasUndoState();

  const plan =
    dropPos && typeof dropPos.clientX === "number" && typeof dropPos.clientY === "number"
      ? planSpecimenCanvasDrop(dropPos.clientX, dropPos.clientY, mode)
      : {
          action: "replace",
          size: 204,
          ox: Math.round((drawCanvas.width - 204) / 2),
          oy: Math.round((drawCanvas.height - 204) / 2),
        };

  if (plan.action === "add") {
    hasInk = true;
    canvasHintEl.classList.add("is-hidden");
    drawCtx.save();
    drawCtx.globalCompositeOperation = "lighter";
    drawCtx.imageSmoothingEnabled = true;
    drawCtx.imageSmoothingQuality = "high";
    drawCtx.drawImage(sampleTileScratchCanvas, 0, 0, tileSize, tileSize, plan.ox, plan.oy, plan.size, plan.size);
    drawCtx.restore();
  } else {
    clearAll();
    hasInk = true;
    canvasHintEl.classList.add("is-hidden");
    drawCtx.save();
    drawCtx.fillStyle = "#000000";
    drawCtx.fillRect(0, 0, drawCanvas.width, drawCanvas.height);
    drawCtx.imageSmoothingEnabled = true;
    drawCtx.imageSmoothingQuality = "high";
    drawCtx.drawImage(sampleTileScratchCanvas, 0, 0, tileSize, tileSize, plan.ox, plan.oy, plan.size, plan.size);
    drawCtx.restore();
  }

  const c = MODE_CONFIGS[mode];
  const labelName = c.classNames[item.t] || String(item.t);
  if (sampleMetaEl) {
    const verb = plan.action === "add" ? "Added" : "Real";
    sampleMetaEl.textContent =
      mode === "fashion"
        ? `${verb} #${item.idx} · ${labelName}`
        : `${verb} #${item.idx} · Digit ${labelName}`;
  }
  lastPickedSampleKey = `${mode}:${item.idx}`;
  if (plan.action !== "add") {
    activeItemIdx = 0;
  }
  await scheduleInference(true);
  if (lenisInstance && typeof lenisInstance.resize === "function") {
    requestAnimationFrame(() => lenisInstance.resize());
  }
}

function getFilteredSampleModalItems() {
  if (!sampleModalData || !sampleModalData.meta || !Array.isArray(sampleModalData.meta.items)) {
    return [];
  }
  const items = sampleModalData.meta.items;
  if (sampleModalClassFilter < 0) return items;
  return items.filter((it) => it.t === sampleModalClassFilter);
}

function renderSampleModalFilters() {
  if (!sampleListFiltersEl || !sampleModalData || !sampleModalData.meta) return;
  const c = MODE_CONFIGS[sampleModalMode];
  const items = sampleModalData.meta.items || [];
  const counts = new Array(10).fill(0);
  for (let i = 0; i < items.length; i++) {
    const cls = items[i].t;
    if (cls >= 0 && cls < 10) counts[cls]++;
  }

  sampleListFiltersEl.innerHTML = "";
  const frag = document.createDocumentFragment();

  const makeFilterBtn = (clsVal, labelText, countVal) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `sample-filter-btn${sampleModalClassFilter === clsVal ? " is-active" : ""}`;
    btn.setAttribute("role", "tab");
    btn.setAttribute("aria-selected", String(sampleModalClassFilter === clsVal));
    btn.innerHTML = `<span>${labelText}</span><span class="sample-filter-btn__count mono">${countVal}</span>`;
    btn.addEventListener("click", () => {
      sampleModalClassFilter = clsVal;
      renderSampleModalFilters();
      renderSampleModalGrid();
      if (sampleListBodyEl) sampleListBodyEl.scrollTop = 0;
    });
    return btn;
  };

  frag.appendChild(makeFilterBtn(-1, "All", items.length));
  for (let cls = 0; cls < 10; cls++) {
    const label = c.shortNames ? c.shortNames[cls] : c.classNames[cls];
    frag.appendChild(makeFilterBtn(cls, label, counts[cls]));
  }
  sampleListFiltersEl.appendChild(frag);
}

function renderSampleModalGrid() {
  if (!sampleListGridEl || !sampleModalData || !sampleModalData.meta) return;
  const c = MODE_CONFIGS[sampleModalMode];
  const meta = sampleModalData.meta;
  const spriteImg = sampleModalData.image;
  const cols = meta.cols || 30;
  const rows = meta.rows || 10;
  const spriteUrl = c.urls.umapSpritesImg;
  const items = getFilteredSampleModalItems();

  if (sampleListMetaEl) {
    const clsText =
      sampleModalClassFilter >= 0
        ? ` · ${sampleModalMode === "fashion" ? c.classNames[sampleModalClassFilter] : `Digit ${sampleModalClassFilter}`}`
        : "";
    sampleListMetaEl.textContent = `${items.length} real 28×28 examples${clsText}`;
  }

  sampleListGridEl.innerHTML = "";
  if (items.length === 0) {
    const empty = document.createElement("div");
    empty.className = "sample-modal__status mono";
    empty.textContent = "No 28×28 examples found.";
    sampleListGridEl.appendChild(empty);
    return;
  }

  const frag = document.createDocumentFragment();
  const bgSize = `${cols * 100}% ${rows * 100}%`;
  const maxColDen = Math.max(1, cols - 1);
  const maxRowDen = Math.max(1, rows - 1);

  for (let i = 0; i < items.length; i++) {
    const item = items[i];
    const shortName = c.shortNames ? c.shortNames[item.t] : c.classNames[item.t];
    const fullName = c.classNames[item.t] || String(item.t);
    const key = `${sampleModalMode}:${item.idx}`;

    const tile = document.createElement("button");
    tile.type = "button";
    tile.className = `sample-tile${lastPickedSampleKey === key ? " is-selected" : ""}`;
    tile.title = `${sampleModalMode === "fashion" ? fullName : `Digit ${fullName}`} (#${item.idx})`;
    tile.setAttribute("aria-label", `Load ${sampleModalMode === "fashion" ? fullName : `digit ${fullName}`} example #${item.idx}`);

    const imgSpan = document.createElement("span");
    imgSpan.className = "sample-tile__img";
    imgSpan.style.backgroundImage = `url("${spriteUrl}")`;
    imgSpan.style.backgroundSize = bgSize;
    imgSpan.style.backgroundPosition = `${(item.col / maxColDen) * 100}% ${(item.row / maxRowDen) * 100}%`;

    const metaWrap = document.createElement("span");
    metaWrap.className = "sample-tile__meta";

    const clsSpan = document.createElement("span");
    clsSpan.className = "sample-tile__cls";
    clsSpan.textContent = shortName;

    const idxSpan = document.createElement("span");
    idxSpan.className = "sample-tile__idx mono";
    idxSpan.textContent = `#${item.idx}`;

    metaWrap.append(clsSpan, idxSpan);
    tile.append(imgSpan, metaWrap);

    tile.addEventListener("click", async () => {
      closeSampleListModal();
      await drawSpriteSampleToCanvas(sampleModalMode, item, spriteImg, meta);
    });

    frag.appendChild(tile);
  }
  sampleListGridEl.appendChild(frag);
}

function closeSampleListModal() {
  if (!sampleListModalEl || sampleListModalEl.hidden) return;
  sampleListModalEl.hidden = true;
  document.body.classList.remove("sample-modal-open");
  if (
    sampleModalWasLenisStopped &&
    lenisInstance &&
    typeof lenisInstance.start === "function" &&
    !document.body.classList.contains("intro-active")
  ) {
    lenisInstance.start();
    if (typeof lenisInstance.resize === "function") {
      lenisInstance.resize();
      requestAnimationFrame(() => {
        if (lenisInstance && typeof lenisInstance.resize === "function") {
          lenisInstance.resize();
        }
      });
    }
  }
  sampleModalWasLenisStopped = false;
}

async function openSampleListModal(mode = activeMode) {
  if (!sampleListModalEl) return;
  const targetMode = mode === "fashion" ? "fashion" : "digits";
  if (sampleModalMode !== targetMode) {
    sampleModalClassFilter = -1;
  }
  sampleModalMode = targetMode;
  sampleModalData = null;

  if (sampleListTitleEl) {
    sampleListTitleEl.textContent = targetMode === "fashion" ? "Fashion list" : "Digit list";
  }
  if (sampleListMetaEl) {
    sampleListMetaEl.textContent = "Loading 300 real 28×28 examples…";
  }
  if (sampleListFiltersEl) sampleListFiltersEl.innerHTML = "";
  if (sampleListGridEl) {
    sampleListGridEl.innerHTML = '<div class="sample-modal__status mono">Loading 28×28 examples…</div>';
  }

  sampleListModalEl.hidden = false;
  document.body.classList.add("sample-modal-open");
  if (sampleListBodyEl) sampleListBodyEl.scrollTop = 0;

  if (
    lenisInstance &&
    typeof lenisInstance.stop === "function" &&
    !lenisInstance.isStopped
  ) {
    lenisInstance.stop();
    sampleModalWasLenisStopped = true;
  }

  const loaded = await ensureUmapSpritesLoaded(targetMode);
  if (!isSampleListModalOpen() || sampleModalMode !== targetMode) return;

  if (!loaded || !loaded.meta || !loaded.image) {
    if (sampleListMetaEl) sampleListMetaEl.textContent = "Could not load examples";
    if (sampleListGridEl) {
      sampleListGridEl.innerHTML = '<div class="sample-modal__status mono">Unable to load 28×28 example sheet.</div>';
    }
    return;
  }

  sampleModalData = loaded;
  renderSampleModalFilters();
  renderSampleModalGrid();
}

const openDigitsListBtn = document.getElementById("open-digits-list-btn");
if (openDigitsListBtn) {
  openDigitsListBtn.addEventListener("click", () => {
    openSampleListModal("digits");
  });
}

const openFashionListBtn = document.getElementById("open-fashion-list-btn");
if (openFashionListBtn) {
  openFashionListBtn.addEventListener("click", () => {
    openSampleListModal("fashion");
  });
}

if (sampleListCloseBtn) {
  sampleListCloseBtn.addEventListener("click", () => closeSampleListModal());
}
if (sampleListBackdropEl) {
  sampleListBackdropEl.addEventListener("click", () => closeSampleListModal());
}
if (sampleListRandomBtn) {
  sampleListRandomBtn.addEventListener("click", async () => {
    const items = getFilteredSampleModalItems();
    if (!items.length || !sampleModalData) return;
    const pick = items[Math.floor(Math.random() * items.length)];
    const mode = sampleModalMode;
    const { image, meta } = sampleModalData;
    closeSampleListModal();
    await drawSpriteSampleToCanvas(mode, pick, image, meta);
  });
}

// Isolate scroll inside the modal body so touch/wheel never scroll-chains to the background page
if (sampleListBodyEl) {
  let modalTouchY = 0;
  sampleListBodyEl.addEventListener(
    "touchstart",
    (e) => {
      if (e.touches.length === 1) modalTouchY = e.touches[0].clientY;
    },
    { passive: true }
  );
  sampleListBodyEl.addEventListener(
    "touchmove",
    (e) => {
      if (e.touches.length !== 1) return;
      const curY = e.touches[0].clientY;
      const dy = curY - modalTouchY;
      modalTouchY = curY;
      const maxScroll = sampleListBodyEl.scrollHeight - sampleListBodyEl.clientHeight;
      if (maxScroll <= 0) {
        e.preventDefault();
        return;
      }
      if ((sampleListBodyEl.scrollTop <= 0 && dy > 0) || (sampleListBodyEl.scrollTop >= maxScroll && dy < 0)) {
        e.preventDefault();
      }
    },
    { passive: false }
  );
  sampleListBodyEl.addEventListener(
    "wheel",
    (e) => {
      const maxScroll = sampleListBodyEl.scrollHeight - sampleListBodyEl.clientHeight;
      if (
        maxScroll <= 0 ||
        (sampleListBodyEl.scrollTop <= 0 && e.deltaY < 0) ||
        (sampleListBodyEl.scrollTop >= maxScroll && e.deltaY > 0)
      ) {
        e.preventDefault();
      }
      e.stopPropagation();
    },
    { passive: false }
  );
}

window.addEventListener(
  "keydown",
  (e) => {
    if (e.key === "Escape" && isSampleListModalOpen()) {
      e.preventDefault();
      e.stopPropagation();
      closeSampleListModal();
    }
  },
  true
);

if (xrayPlayBtn) {
  xrayPlayBtn.addEventListener("click", () => {
    if (autoPlayTimer) {
      stopAutoPlay();
      return;
    }
    if (!lastBatchResult || lastBatchResult.processed.length <= 1) return;
    xrayPlayBtn.innerHTML = PAUSE_ICON_HTML;
    xrayPlayBtn.classList.add("btn--primary");
    autoPlayTimer = setInterval(() => {
      if (!lastBatchResult || lastBatchResult.processed.length <= 1) {
        stopAutoPlay();
        return;
      }
      const nextIdx = (activeItemIdx + 1) % lastBatchResult.processed.length;
      selectActiveItem(nextIdx, true);
    }, 1350);
  });
}

// Neural network simulator full screen toggle (native Fullscreen API + CSS viewport fallback)
let isNnFullscreenFn = () => false;
let exitNnFullscreenFn = async () => {};

if (nnGraphWrap && nnFullscreenBtn && nnGraph) {
  let cssFallbackFullscreen = false;

  const isNnFullscreen = () =>
    document.fullscreenElement === nnGraphWrap || cssFallbackFullscreen;
  isNnFullscreenFn = isNnFullscreen;

  const syncNnFullscreenState = () => {
    const active = isNnFullscreen();
    if (cssFallbackFullscreen) {
      portalElementToBody(nnGraphWrap);
    } else {
      restoreElementFromBody(nnGraphWrap);
    }
    nnGraphWrap.classList.toggle("is-fullscreen", cssFallbackFullscreen);
    document.body.classList.toggle("nn-fullscreen-open", active);
    nnFullscreenBtn.innerHTML = active ? COLLAPSE_NN_ICON_HTML : EXPAND_NN_ICON_HTML;
    nnFullscreenBtn.setAttribute(
      "aria-label",
      active ? "Exit full screen neural network view" : "Open full screen neural network view"
    );
    nnGraph.setExpanded(active);
    const redrawNn = () => {
      nnGraph.draw();
      if (currentNeuronSelection) {
        syncNeuronRail(currentNeuronSelection, { forceRebuild: true });
      }
    };
    requestAnimationFrame(() => {
      redrawNn();
      requestAnimationFrame(redrawNn);
    });
    setTimeout(redrawNn, 90);

    if (lenisInstance) {
      if (active) {
        lenisInstance.stop();
      } else if (!document.body.classList.contains("intro-active") && !isUmapFullscreenFn()) {
        lenisInstance.start();
        lenisInstance.resize();
      }
    }
  };

  const enterNnFullscreen = async () => {
    if (!document.body.classList.contains("tour-active")) {
      const enteredNative = await requestNativeFullscreenSafe(nnGraphWrap);
      if (enteredNative) {
        cssFallbackFullscreen = false;
        syncNnFullscreenState();
        return;
      }
    }
    cssFallbackFullscreen = true;
    syncNnFullscreenState();
  };

  const exitNnFullscreen = async () => {
    if (document.fullscreenElement === nnGraphWrap && typeof document.exitFullscreen === "function") {
      try {
        await document.exitFullscreen();
      } catch {
        // Handled below
      }
    }
    cssFallbackFullscreen = false;
    syncNnFullscreenState();
  };
  exitNnFullscreenFn = exitNnFullscreen;

  nnFullscreenBtn.addEventListener("click", () => {
    if (isNnFullscreen()) {
      exitNnFullscreen();
    } else {
      enterNnFullscreen();
    }
  });

  document.addEventListener("fullscreenchange", () => {
    if (document.fullscreenElement !== nnGraphWrap && cssFallbackFullscreen) {
      return;
    }
    syncNnFullscreenState();
  });

  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && cssFallbackFullscreen) {
      exitNnFullscreen();
    }
  });
}

// ---------------------------------------------------------------------------
// 8b. Mechanistic Neuron Representation Inspector (Mode- & Architecture-Aware)
// ---------------------------------------------------------------------------
function getLayerNames() {
  if (activeMode === "fashion" && fashionStage === "specialist") {
    return ["Input", "Spec B1", "Spec B2", "Spec B3", "Spec FC1", "Focus"];
  }
  return cfg().layerNames;
}

function getNeuronSwatchColor(layerIdx, realIdx) {
  const pal = XRAY ? XRAY.FILTER_PALETTE : null;
  if (layerIdx === 0) return "#e2e8f0";
  if (layerIdx === 1 && pal) return XRAY.rgbCss(pal[realIdx % 8], 1);
  if (layerIdx === 2 && pal) return XRAY.rgbCss(pal[(realIdx + 2) % 8], 1);
  if (layerIdx === 3 && pal) return XRAY.rgbCss(pal[realIdx % 8], 1);
  if (layerIdx === 4) return "#a1a1a6";
  return "#47a8ff";
}

function getNeuronPaletteTuple(layerIdx, realIdx) {
  const pal = XRAY ? XRAY.FILTER_PALETTE : null;
  if (!pal) return [71, 168, 255];
  if (layerIdx === 1) return pal[realIdx % 8];
  if (layerIdx === 2) return pal[(realIdx + 2) % 8];
  if (layerIdx === 3) return pal[realIdx % 8];
  return [71, 168, 255];
}

function getLiveNeuronActivation(layerIdx, realIdx) {
  const st = nnGraph ? nnGraph.state : null;
  if (!st) return null;
  if (layerIdx === 0 && st.img01) {
    let sum = 0;
    const r0 = realIdx * 2;
    for (let r = r0; r < r0 + 2; r++) {
      for (let c = 0; c < 28; c++) sum += st.img01[r * 28 + c];
    }
    return Math.min(1, (sum / 56) * 2.5);
  }
  if (layerIdx === 1 && st.conv1Energy) return st.conv1Energy[realIdx] ?? null;
  if (layerIdx === 2 && st.conv2Energy) return st.conv2Energy[realIdx] ?? null;
  if (layerIdx === 3 && st.conv3Energy) return st.conv3Energy[realIdx] ?? null;
  if (layerIdx === 4 && st.embedding) return st.embedding[realIdx] ?? null;
  if (layerIdx === 5 && st.probs) return st.probs[realIdx] ?? null;
  return null;
}

function createInspectorTile(caption, drawFn, w = 28, h = 28) {
  const wrap = document.createElement("div");
  wrap.className = "nn-ins__tile";
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  drawFn(ctx, w, h);
  const label = document.createElement("span");
  label.className = "mono";
  label.textContent = caption;
  wrap.append(canvas, label);
  return wrap;
}

function drawConv1KernelCanvas(ctx, w, h, kernel9) {
  ctx.fillStyle = "#0f0f10";
  ctx.fillRect(0, 0, w, h);
  let maxAbs = 1e-5;
  for (let i = 0; i < 9; i++) {
    const a = Math.abs(kernel9[i]);
    if (a > maxAbs) maxAbs = a;
  }
  const cellW = w / 3;
  const cellH = h / 3;
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      const v = kernel9[r * 3 + c] / maxAbs; // [-1, 1]
      const mag = Math.min(1, Math.abs(v));
      if (v >= 0) {
        ctx.fillStyle = `rgb(${Math.round(18 + mag * 53)}, ${Math.round(22 + mag * 146)}, ${Math.round(28 + mag * 227)})`;
      } else {
        ctx.fillStyle = `rgb(${Math.round(24 + mag * 220)}, ${Math.round(18 + mag * 72)}, ${Math.round(22 + mag * 96)})`;
      }
      ctx.fillRect(c * cellW, r * cellH, cellW, cellH);
    }
  }
  ctx.strokeStyle = "rgba(15, 15, 16, 0.72)";
  ctx.lineWidth = 1;
  for (let i = 1; i < 3; i++) {
    ctx.beginPath();
    ctx.moveTo(i * cellW, 0);
    ctx.lineTo(i * cellW, h);
    ctx.moveTo(0, i * cellH);
    ctx.lineTo(w, i * cellH);
    ctx.stroke();
  }
}

function drawLiveConv1ResponseCanvas(ctx, img01, kernel9, bias, color, normalizeInput = true) {
  // Exact BN-folded 3x3 convolution + ReLU on the 28x28 item (MNIST normalized vs Fashion raw [0,1]!)
  const out = new Float32Array(784);
  let maxOut = 1e-5;
  for (let y = 0; y < 28; y++) {
    for (let x = 0; x < 28; x++) {
      let acc = bias;
      for (let ky = -1; ky <= 1; ky++) {
        const sy = y + ky;
        for (let kx = -1; kx <= 1; kx++) {
          const sx = x + kx;
          let pix = 0.0;
          if (sy >= 0 && sy < 28 && sx >= 0 && sx < 28) {
            const rawV = img01[sy * 28 + sx];
            pix = normalizeInput ? (rawV - MNIST_MEAN) / MNIST_STD : rawV;
          }
          acc += pix * kernel9[(ky + 1) * 3 + (kx + 1)];
        }
      }
      const val = acc > 0 ? acc : 0;
      out[y * 28 + x] = val;
      if (val > maxOut) maxOut = val;
    }
  }

  const img = ctx.createImageData(28, 28);
  for (let i = 0; i < 784; i++) {
    const g = Math.max(0, Math.min(1, img01[i]));
    const h = Math.pow(out[i] / maxOut, 0.75);
    const a = h * 0.76;
    const base = 15 + g * 200;
    const glow = Math.max(0, h - 0.75) * 0.6;
    img.data[i * 4] = Math.min(255, Math.round(base * (1 - a) + color[0] * a + (255 - color[0]) * glow));
    img.data[i * 4 + 1] = Math.min(255, Math.round(base * (1 - a) + color[1] * a + (255 - color[1]) * glow));
    img.data[i * 4 + 2] = Math.min(255, Math.round(base * (1 - a) + color[2] * a + (255 - color[2]) * glow));
    img.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

function drawInputStripCanvas(ctx, img01, stripIdx) {
  const img = ctx.createImageData(28, 28);
  const r0 = stripIdx * 2;
  const r1 = r0 + 1;
  for (let y = 0; y < 28; y++) {
    const inStrip = y === r0 || y === r1;
    for (let x = 0; x < 28; x++) {
      const i = y * 28 + x;
      const g = img01 ? Math.max(0, Math.min(1, img01[i])) : 0;
      if (inStrip) {
        img.data[i * 4] = Math.round(26 + g * 210);
        img.data[i * 4 + 1] = Math.round(74 + g * 175);
        img.data[i * 4 + 2] = Math.round(135 + g * 120);
      } else {
        const v = Math.round(15 + g * 140);
        img.data[i * 4] = v;
        img.data[i * 4 + 1] = v;
        img.data[i * 4 + 2] = v + 1;
      }
      img.data[i * 4 + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
}

function createWiringChip({ layer, idx, sign, text, subText, title }) {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = `nn-ins__chip ${sign === "+" ? "is-pos" : "is-neg"}`;
  if (title) btn.title = title;

  const signSpan = document.createElement("span");
  signSpan.className = "nn-ins__chip-sign";
  signSpan.textContent = sign;

  const mainSpan = document.createElement("span");
  mainSpan.textContent = text;
  btn.append(signSpan, mainSpan);

  if (subText) {
    const subSpan = document.createElement("span");
    subSpan.className = "nn-ins__chip-sub";
    subSpan.textContent = subText;
    btn.append(subSpan);
  }

  btn.addEventListener("click", (e) => {
    e.stopPropagation();
    if (nnGraph) nnGraph.selectNeuron(layer, idx);
  });
  return btn;
}

function computeGridFocus(grid, size, positiveOnly = true) {
  let sum = 0;
  let peak = 0;
  let cxNum = 0;
  let cyNum = 0;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const raw = grid[y * size + x];
      const v = positiveOnly ? (raw > 0 ? raw : 0) : Math.abs(raw);
      if (v > peak) peak = v;
      sum += v;
      cxNum += v * ((x + 0.5) / size);
      cyNum += v * ((y + 0.5) / size);
    }
  }
  if (sum < 1e-6) return { label: "none", peak: 0, mean: 0, cx: 0.5, cy: 0.5 };
  const cx = cxNum / sum;
  const cy = cyNum / sum;
  let varSum = 0;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const raw = grid[y * size + x];
      const v = positiveOnly ? (raw > 0 ? raw : 0) : Math.abs(raw);
      const dx = (x + 0.5) / size - cx;
      const dy = (y + 0.5) / size - cy;
      varSum += v * (dx * dx + dy * dy);
    }
  }
  const spread = Math.sqrt(Math.max(0, varSum / sum));
  let label = "full-frame";
  if (spread <= 0.30) {
    const vBand = cy < 0.42 ? "upper" : cy > 0.58 ? "lower" : "mid";
    const hBand = cx < 0.42 ? "left" : cx > 0.58 ? "right" : "center";
    if (vBand === "mid" && hBand === "center") label = "center";
    else if (hBand === "center") label = vBand;
    else if (vBand === "mid") label = hBand;
    else label = `${vBand}-${hBand}`;
  }
  return { label, peak, mean: sum / (size * size), cx, cy };
}

function computeLayerRank(vec, idx) {
  if (!vec || idx < 0 || idx >= vec.length) return null;
  const val = vec[idx];
  let rank = 1;
  for (let i = 0; i < vec.length; i++) {
    if (vec[i] > val + 1e-6) rank++;
  }
  return { rank, total: vec.length };
}

function drawLiveSpatialOverlayCanvas(ctx, img01, mapSlice, mapSize, color) {
  const up =
    mapSize === 28
      ? mapSlice
      : PRE
        ? PRE.bilinearResize(mapSlice, mapSize, mapSize, 28, 28)
        : mapSlice;
  let maxOut = 1e-5;
  for (let i = 0; i < 784; i++) {
    if (up[i] > maxOut) maxOut = up[i];
  }
  const img = ctx.createImageData(28, 28);
  for (let i = 0; i < 784; i++) {
    const g = Math.max(0, Math.min(1, img01[i]));
    const h = maxOut > 1e-4 ? Math.pow(Math.max(0, up[i]) / maxOut, 0.72) : 0;
    const a = h * 0.78;
    const base = 15 + g * 200;
    const glow = Math.max(0, h - 0.75) * 0.6;
    img.data[i * 4] = Math.min(255, Math.round(base * (1 - a) + color[0] * a + (255 - color[0]) * glow));
    img.data[i * 4 + 1] = Math.min(255, Math.round(base * (1 - a) + color[1] * a + (255 - color[1]) * glow));
    img.data[i * 4 + 2] = Math.min(255, Math.round(base * (1 - a) + color[2] * a + (255 - color[2]) * glow));
    img.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

function drawLiveSignedEvidenceCanvas(ctx, img01, gridFlat, gridSize) {
  const up = PRE ? PRE.bilinearResize(gridFlat, gridSize, gridSize, 28, 28) : new Float32Array(784);
  let maxAbs = 1e-5;
  for (let i = 0; i < 784; i++) {
    const a = Math.abs(up[i]);
    if (a > maxAbs) maxAbs = a;
  }
  const img = ctx.createImageData(28, 28);
  for (let i = 0; i < 784; i++) {
    const g = Math.max(0, Math.min(1, img01[i]));
    const v = maxAbs > 1e-4 ? up[i] / maxAbs : 0;
    const mag = Math.pow(Math.min(1, Math.abs(v)), 0.75);
    const a = mag * 0.74;
    const base = 15 + g * 205;
    const tr = v >= 0 ? 71 : 244;
    const tg = v >= 0 ? 168 : 114;
    const tb = v >= 0 ? 255 : 182;
    img.data[i * 4] = Math.min(255, Math.round(base * (1 - a) + tr * a));
    img.data[i * 4 + 1] = Math.min(255, Math.round(base * (1 - a) + tg * a));
    img.data[i * 4 + 2] = Math.min(255, Math.round(base * (1 - a) + tb * a));
    img.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

function appendLivePoint(container, heading, text) {
  const item = document.createElement("div");
  item.className = "nn-ins__live-item";
  const k = document.createElement("span");
  k.className = "nn-ins__live-k";
  k.textContent = heading;
  const v = document.createElement("span");
  v.className = "nn-ins__live-v";
  v.textContent = text;
  item.append(k, v);
  container.append(item);
}

function renderLiveDrawingSpotlight(liveBodyEl, liveMetaEl, layerIdx, realIdx, atlasClassIdx, entry, st) {
  liveBodyEl.innerHTML = "";
  const c = cfg();
  const modeSt = store();
  const neuronAtlas = modeSt.neuronAtlas;
  const layerNames = getLayerNames();
  const isSpecView = Boolean(st && st.isSpecialistView);
  const fc1Count = c.layerSizes[4];
  const fc1GridSize = c.fc1SpatialSize;
  const fc1Plane = fc1GridSize * fc1GridSize;

  if (!st || !st.img01) {
    liveMetaEl.textContent = "canvas empty";
    const empty = document.createElement("p");
    empty.className = "nn-ins__live-empty";
    empty.textContent =
      activeMode === "fashion"
        ? "Sample a real Fashion-MNIST garment or sketch on the canvas to see how your item drives this neuron."
        : "Draw a digit on the canvas (or click preset 2026) to see how your strokes influence this neuron and what it says about your drawing.";
    liveBodyEl.append(empty);
    return;
  }

  const itemTag = `Pred ${st.predLabel}`;
  liveMetaEl.textContent = `${c.itemCap} #${st.digitIdx + 1}/${st.totalDigits} → ${itemTag}`;

  const tileWrap = document.createElement("div");
  tileWrap.className = "nn-ins__live-tile";
  const canvas = document.createElement("canvas");
  canvas.width = 28;
  canvas.height = 28;
  const ctx = canvas.getContext("2d");
  const tileCaption = document.createElement("span");
  tileCaption.className = "mono";

  const pointsWrap = document.createElement("div");
  pointsWrap.className = "nn-ins__live-points";

  let howText = "";
  let saysText = "";

  if (layerIdx === 0) {
    const r0 = realIdx * 2;
    const r1 = r0 + 1;
    drawInputStripCanvas(ctx, st.img01, realIdx);
    tileCaption.textContent = `Rows ${r0}–${r1}`;

    let inkSum = 0;
    let litCount = 0;
    let xWeighted = 0;
    for (let r = r0; r <= r1; r++) {
      for (let x = 0; x < 28; x++) {
        const px = st.img01[r * 28 + x];
        inkSum += px;
        if (px > 0.15) litCount++;
        xWeighted += px * ((x + 0.5) / 28);
      }
    }
    const coveragePct = Math.round((litCount / 56) * 100);
    const vPos = realIdx < 5 ? "top third" : realIdx < 9 ? "middle third" : "bottom third";
    if (litCount === 0) {
      howText = `0 of 56 pixels lit in rows ${r0}–${r1} — your ${c.itemSingular} leaves this band completely dark.`;
      saysText = `Confirms there is no ink in the ${vPos} (rows ${r0}–${r1}) of your 28×28 box.`;
    } else {
      const cx = xWeighted / Math.max(inkSum, 1e-5);
      const hPos = cx < 0.42 ? "left side" : cx > 0.58 ? "right side" : "center";
      howText = `${litCount}/56 pixels lit (${coveragePct}% intensity coverage), concentrated on the ${hPos} of rows ${r0}–${r1}.`;
      saysText = `Feeds active pixels from the ${vPos} (${hPos}) of your ${c.itemSingular} into ${layerNames[1]}.`;
    }
  } else if (layerIdx === 1 || layerIdx === 2 || layerIdx === 3) {
    const col = getNeuronPaletteTuple(layerIdx, realIdx);
    const energyVec =
      layerIdx === 1 ? st.conv1Energy : layerIdx === 2 ? st.conv2Energy : st.conv3Energy;
    const act = energyVec ? energyVec[realIdx] : 0;
    const rankInfo = computeLayerRank(energyVec, realIdx);

    const mapSize = layerIdx === 1 ? c.conv1Size : layerIdx === 2 ? c.conv2Size : c.conv3Size;
    const mapPlane = mapSize * mapSize;
    let mapSlice = null;
    if (layerIdx === 1 && st.conv1Maps) {
      mapSlice = st.conv1Maps.subarray(realIdx * mapPlane, (realIdx + 1) * mapPlane);
    } else if (layerIdx === 2 && st.conv2Maps) {
      mapSlice = st.conv2Maps.subarray(realIdx * mapPlane, (realIdx + 1) * mapPlane);
    } else if (layerIdx === 3 && st.conv3Maps) {
      mapSlice = st.conv3Maps.subarray(realIdx * mapPlane, (realIdx + 1) * mapPlane);
    }

    if (mapSlice) {
      drawLiveSpatialOverlayCanvas(ctx, st.img01, mapSlice, mapSize, col);
      tileCaption.textContent = `Your ${c.itemSingular}`;
    } else if (layerIdx === 1 && !isSpecView && entry && entry.kernel) {
      drawLiveConv1ResponseCanvas(ctx, st.img01, entry.kernel, entry.bias, col, c.normalizeInput);
      tileCaption.textContent = `Your ${c.itemSingular}`;
    } else {
      XRAY.renderGrayDigit(canvas, st.img01);
      tileCaption.textContent = `Your ${c.itemSingular}`;
    }

    const focus = mapSlice ? computeGridFocus(mapSlice, mapSize, true) : { label: "full-frame", peak: act };
    const rankTxt = rankInfo ? ` (#${rankInfo.rank}/${rankInfo.total} in ${layerNames[layerIdx]})` : "";
    const zoneTxt =
      focus.label === "full-frame" || focus.label === "none"
        ? `across your ${c.itemSingular}`
        : `in the ${focus.label} of your ${c.itemSingular}`;

    let liveParentClause = "";
    if (layerIdx >= 2 && entry && entry.top_inputs && entry.top_inputs.length > 0) {
      const activeParents = entry.top_inputs
        .filter((lnk) => lnk.w > 0)
        .map((lnk) => ({ idx: lnk.idx, act: getLiveNeuronActivation(lnk.layer, lnk.idx) || 0 }))
        .filter((p) => p.act > 0.25)
        .sort((a, b) => b.act - a.act)
        .slice(0, 2);
      if (activeParents.length > 0) {
        const pName = layerNames[layerIdx - 1];
        liveParentClause = ` Driven by ${activeParents.map((p) => `${pName} #${p.idx} (${Math.round(p.act * 100)}%)`).join(" & ")}.`;
      }
    }

    if (act >= 0.65) {
      howText = `Fired strongly at ${Math.round(act * 100)}%${rankTxt} — triggered most ${zoneTxt}.${liveParentClause}`;
    } else if (act >= 0.28) {
      howText = `Moderately active at ${Math.round(act * 100)}%${rankTxt} — responded ${zoneTxt}.${liveParentClause}`;
    } else {
      howText = `Stayed quiet at ${Math.round(act * 100)}%${rankTxt} — your ${c.itemSingular} barely matched this filter's pattern.${liveParentClause}`;
    }

    const pref = entry && entry.preferred_digits ? entry.preferred_digits : [];
    const prefStr = pref.slice(0, 3).map((d) => getClassName(d)).join(", ");
    if (layerIdx === 1) {
      const kTitle = entry ? entry.title.toLowerCase() : "edge pattern";
      saysText =
        act >= 0.4
          ? `Confirms clear "${kTitle}" contrast ${zoneTxt}.`
          : `Finds little "${kTitle}" signal in your current input.`;
    } else if (act >= 0.42) {
      if (pref.length > 0 && pref.length <= 3) {
        saysText = `Detects a ${focus.label} part strongly linked to ${prefStr} — supporting those candidates on your ${c.itemSingular}.`;
      } else {
        const partName = entry ? entry.title.toLowerCase() : "structural part";
        const phrase = partName.includes("shared") ? partName : `shared ${partName}`;
        saysText = `Confirms a ${phrase} ${zoneTxt}, passing structural evidence forward.`;
      }
    } else if (pref.length > 0 && pref.length <= 3) {
      saysText = `Its low response is mild evidence AGAINST ${prefStr} (which usually trigger this part strongly).`;
    } else {
      saysText = `Does not see its learned ${entry && entry.spatial_focus ? entry.spatial_focus.label : ""} pattern in your ${c.itemSingular}, leaving downstream parts quiet.`;
    }
  } else if (layerIdx === 4) {
    const rawVal = st.rawEmbedding ? st.rawEmbedding[realIdx] : 0;
    const normVal = st.embedding ? st.embedding[realIdx] : 0;
    const rankInfo = computeLayerRank(st.embedding, realIdx);
    const grid = st.fc1Spatial
      ? st.fc1Spatial.subarray(realIdx * fc1Plane, (realIdx + 1) * fc1Plane)
      : null;

    if (grid) {
      drawLiveSignedEvidenceCanvas(ctx, st.img01, grid, fc1GridSize);
      tileCaption.textContent = "Blue + / Rose −";
    } else {
      XRAY.renderGrayDigit(canvas, st.img01);
      tileCaption.textContent = `Your ${c.itemSingular}`;
    }

    let posSum = 0;
    let negSum = 0;
    const posGrid = new Float32Array(fc1Plane);
    const negGrid = new Float32Array(fc1Plane);
    if (grid) {
      for (let i = 0; i < fc1Plane; i++) {
        if (grid[i] > 0) {
          posSum += grid[i];
          posGrid[i] = grid[i];
        } else {
          negSum += -grid[i];
          negGrid[i] = -grid[i];
        }
      }
    }
    const posFocus = computeGridFocus(posGrid, fc1GridSize, true);
    const negFocus = computeGridFocus(negGrid, fc1GridSize, true);

    if (entry && entry.dormant && rawVal <= 0.01) {
      howText = `Stayed at 0 — this is a dormant ReLU unit (0% active on ${c.datasetName} as well).`;
      saysText = `Contributes 0 vote to your ${c.itemSingular}.`;
    } else if (rawVal > 0.05) {
      const rankTxt = rankInfo ? ` (#${rankInfo.rank}/${fc1Count})` : "";
      const posZone = grid
        ? posFocus.label === "none"
          ? "overall features"
          : `${posFocus.label} region (+${posSum.toFixed(1)})`
        : "upstream block activations";
      const negClause =
        grid && negSum > 0.25 && negFocus.label !== "none"
          ? ` with pushback from ${negFocus.label} (−${negSum.toFixed(1)})`
          : "";
      howText = `Fired at ${Math.round(normVal * 100)}% (raw ${rawVal.toFixed(2)}${rankTxt}) — excited by ${posZone}${negClause}.`;

      if (!isSpecView && neuronAtlas && neuronAtlas.fc2_weights) {
        const votes = [];
        for (let d = 0; d < 10; d++) {
          votes.push({ d, v: neuronAtlas.fc2_weights[d][realIdx] * rawVal });
        }
        const forCls = votes.filter((x) => x.v > 0.15).sort((a, b) => b.v - a.v).slice(0, 2);
        const againstCls = votes.filter((x) => x.v < -0.15).sort((a, b) => a.v - b.v).slice(0, 2);
        const forTxt = forCls.map((x) => `${getClassName(x.d)} (+${x.v.toFixed(1)})`).join(", ");
        const agTxt = againstCls.map((x) => `${getClassName(x.d)} (${x.v.toFixed(1)})`).join(", ");
        saysText = `Actively pushes your ${c.itemSingular} TOWARD ${forTxt || "no single class"}${agTxt ? ` and AWAY from ${agTxt}` : ""}.`;
      } else {
        saysText = `Recognizes its learned concept in your ${c.itemSingular} and votes forward into Output.`;
      }
    } else {
      const negZone =
        grid && negFocus.label !== "none"
          ? `your ${negFocus.label} region pushed negative (−${negSum.toFixed(1)} vs +${posSum.toFixed(1)})`
          : "pre-activation stayed negative";
      howText = `Suppressed to 0 by ReLU — ${negZone}, shutting this unit off.`;
      const posTargets =
        entry && entry.top_outputs
          ? entry.top_outputs.filter((x) => x.w > 0).slice(0, 3).map((x) => getClassName(x.idx)).join(", ")
          : "";
      saysText = posTargets
        ? `Casts 0 vote — your ${c.itemSingular} lacked this concept, withholding support from ${posTargets}.`
        : `Casts 0 vote on your ${c.itemSingular}.`;
    }
  } else if (layerIdx === 5) {
    const prob = st.probs ? st.probs[realIdx] : 0;
    const rankInfo = computeLayerRank(st.probs, realIdx);
    const isTop = rankInfo && rankInfo.rank === 1;
    const clsName = getClassName(atlasClassIdx);
    const totalOut = st.probs ? st.probs.length : 10;

    const classGrid = new Float32Array(fc1Plane);
    const liveDrivers = [];
    if (!isSpecView && st.rawEmbedding && neuronAtlas && neuronAtlas.fc2_weights) {
      const wRow = neuronAtlas.fc2_weights[atlasClassIdx];
      if (wRow) {
        for (let k = 0; k < fc1Count; k++) {
          const eVal = st.rawEmbedding[k];
          if (eVal <= 1e-5) continue;
          const w = wRow[k];
          const contrib = w * eVal;
          liveDrivers.push({ k, contrib });
          if (st.fc1Spatial) {
            const baseOff = k * fc1Plane;
            for (let p = 0; p < fc1Plane; p++) {
              classGrid[p] += w * st.fc1Spatial[baseOff + p];
            }
          }
        }
      }
      if (st.fc1Spatial) {
        drawLiveSignedEvidenceCanvas(ctx, st.img01, classGrid, fc1GridSize);
        tileCaption.textContent = "For + / Against −";
      } else {
        XRAY.renderGrayDigit(canvas, st.img01);
        tileCaption.textContent = `Your ${c.itemSingular}`;
      }
    } else {
      XRAY.renderGrayDigit(canvas, st.img01);
      tileCaption.textContent = `Your ${c.itemSingular}`;
    }

    const posGrid = new Float32Array(fc1Plane);
    const negGrid = new Float32Array(fc1Plane);
    for (let p = 0; p < fc1Plane; p++) {
      if (classGrid[p] > 0) posGrid[p] = classGrid[p];
      else negGrid[p] = -classGrid[p];
    }
    const posFocus = computeGridFocus(posGrid, fc1GridSize, true);
    const negFocus = computeGridFocus(negGrid, fc1GridSize, true);

    const topPos = liveDrivers.filter((x) => x.contrib > 0.1).sort((a, b) => b.contrib - a.contrib).slice(0, 2);
    const topNeg = liveDrivers.filter((x) => x.contrib < -0.1).sort((a, b) => a.contrib - b.contrib).slice(0, 2);
    const posTxt = topPos.map((x) => `FC1 #${x.k} (+${x.contrib.toFixed(1)})`).join(", ");
    const negTxt = topNeg.map((x) => `FC1 #${x.k} (${x.contrib.toFixed(1)})`).join(", ");

    if (isSpecView) {
      howText = `Weighted Specialist scored ${clsName} at ${(prob * 100).toFixed(1)}% (#${rankInfo ? rankInfo.rank : "—"} of 3 focus classes).`;
    } else {
      howText = `Scored ${(prob * 100).toFixed(1)}% (#${rankInfo ? rankInfo.rank : "—"} of ${totalOut}). ${
        posTxt ? `Supported by ${posTxt}` : "Minimal FC1 support"
      }${negTxt ? `; opposed by ${negTxt}` : ""}.`;
    }

    if (isTop) {
      const z = !isSpecView && posFocus.label !== "none" ? ` (strongest match in the ${posFocus.label} zone)` : "";
      saysText = `Winning prediction (${(prob * 100).toFixed(1)}%) — your ${c.itemSingular}'s active features strongly align with ${clsName}${z}.`;
    } else if (prob >= 0.08) {
      saysText = `Close runner-up (${(prob * 100).toFixed(1)}%) — shares traits with ${clsName}, but other cues favored ${st.predLabel}.`;
    } else {
      const oppZone = !isSpecView && negFocus.label !== "none" ? `the ${negFocus.label} of your ${c.itemSingular}` : "your item's active concepts";
      saysText = `Ruled out (${(prob * 100).toFixed(1)}%) — ${oppZone} contradicts ${clsName} in favor of ${st.predLabel}.`;
    }
  }

  tileWrap.append(canvas, tileCaption);
  appendLivePoint(pointsWrap, "How your drawing influenced it", howText);
  appendLivePoint(pointsWrap, `What it says about your ${c.itemSingular}`, saysText);
  liveBodyEl.append(tileWrap, pointsWrap);
}

function renderNeuronInspector(selection) {
  if (!nnInspectorEl) return;
  if (!selection) {
    nnInspectorEl.hidden = true;
    syncNeuronRail(null);
    return;
  }

  const c = cfg();
  const modeSt = store();
  const neuronAtlas = modeSt.neuronAtlas;
  const neuronSpritesImg = modeSt.neuronSpritesImg;
  const layerNames = getLayerNames();
  const isFashion = activeMode === "fashion";
  const isSpecView = isFashion && fashionStage === "specialist";

  const { layerIdx, realIdx } = selection;
  // In Specialist view, Output node 0..2 maps to Fashion class 0 (T-shirt/top), 4 (Coat), 6 (Shirt)
  const atlasClassIdx =
    layerIdx === 5 && isSpecView ? (FASHION_FOCUS_IDS[realIdx] ?? 0) : realIdx;

  nnInspectorEl.hidden = false;
  nnInspectorEl.classList.toggle("is-right", layerIdx <= 2);
  nnInspectorEl.classList.toggle("is-left", layerIdx >= 3);

  const swatchEl = document.getElementById("nn-ins-swatch");
  const idEl = document.getElementById("nn-ins-id");
  const actEl = document.getElementById("nn-ins-act");
  const specNoteEl = document.getElementById("nn-ins-specialist-note");
  const kindEl = document.getElementById("nn-ins-kind");
  const rfEl = document.getElementById("nn-ins-rf");
  const titleEl = document.getElementById("nn-ins-title");
  const summaryEl = document.getElementById("nn-ins-summary");

  const liveSec = document.getElementById("nn-ins-live-sec");
  const liveMeta = document.getElementById("nn-ins-live-meta");
  const liveBody = document.getElementById("nn-ins-live-body");

  const visualsSec = document.getElementById("nn-ins-visuals-sec");
  const visualsLabel = document.getElementById("nn-ins-visuals-label");
  const visualsMeta = document.getElementById("nn-ins-visuals-meta");
  const visualsEl = document.getElementById("nn-ins-visuals");

  const selSec = document.getElementById("nn-ins-selectivity-sec");
  const selLabel = document.getElementById("nn-ins-selectivity-label");
  const activeMeta = document.getElementById("nn-ins-active-meta");
  const barsEl = document.getElementById("nn-ins-bars");

  const inputsSec = document.getElementById("nn-ins-inputs-sec");
  const inputsLabel = document.getElementById("nn-ins-inputs-label");
  const inputsMeta = document.getElementById("nn-ins-inputs-meta");
  const inputsEl = document.getElementById("nn-ins-inputs");

  const outputsSec = document.getElementById("nn-ins-outputs-sec");
  const outputsLabel = document.getElementById("nn-ins-outputs-label");
  const outputsMeta = document.getElementById("nn-ins-outputs-meta");
  const outputsEl = document.getElementById("nn-ins-outputs");

  if (specNoteEl) {
    specNoteEl.hidden = !isSpecView || layerIdx === 0;
  }

  const liveAct = getLiveNeuronActivation(layerIdx, realIdx);
  const st = nnGraph ? nnGraph.state : null;
  swatchEl.style.backgroundColor = getNeuronSwatchColor(layerIdx, realIdx);
  actEl.textContent =
    liveAct !== null ? `${(liveAct * 100).toFixed(layerIdx === 5 ? 1 : 0)}%` : "idle";

  // Case 0: Minimized Input Strip (not a learned neuron)
  if (layerIdx === 0) {
    const r0 = realIdx * 2;
    const r1 = r0 + 1;
    const c1Count = c.layerSizes[1];
    idEl.textContent = `Input · strip #${realIdx + 1}/14`;
    kindEl.textContent = "Raw input pixels (not a learned feature)";
    kindEl.className = "nn-ins__kind is-input";
    rfEl.textContent = "56 / 784 px";
    titleEl.textContent = `Horizontal pixel band · rows ${r0}–${r1}`;
    summaryEl.textContent =
      `Represents rows ${r0} and ${r1} of the 28×28 ${isFashion ? "raw [0,1]" : "normalized"} canvas (grouped into 14 strips so the 784-pixel input stays compact). Feeds pixel intensity directly into all ${c1Count} ${layerNames[1]} 3×3 filters.`;

    liveSec.hidden = false;
    renderLiveDrawingSpotlight(liveBody, liveMeta, 0, realIdx, 0, null, st);

    visualsSec.hidden = true;
    selSec.hidden = true;
    inputsSec.hidden = true;

    outputsSec.hidden = false;
    outputsLabel.textContent = st ? `Top firing ${layerNames[1]} filters right now` : `Feeds into ${layerNames[1]} filters`;
    outputsMeta.textContent = "click to trace";
    outputsEl.innerHTML = "";
    const conv1Order = Array.from({ length: c1Count }, (_, idx) => ({
      idx,
      act: st && st.conv1Energy ? st.conv1Energy[idx] : 0,
    })).sort((a, b) => b.act - a.act);
    conv1Order.slice(0, 6).forEach(({ idx, act }) => {
      const c1Meta = neuronAtlas && neuronAtlas.layers["1"] ? neuronAtlas.layers["1"][idx] : null;
      outputsEl.append(
        createWiringChip({
          layer: 1,
          idx,
          sign: "+",
          text: `${layerNames[1]} #${idx}`,
          subText: st ? `${Math.round(act * 100)}%` : "",
          title: c1Meta ? c1Meta.title : `Inspect ${layerNames[1]} #${idx}`,
        })
      );
    });
    return;
  }

  // Case 1..5: Learned neurons from neuron_atlas.json / fashion_neuron_atlas.json
  const layerKey = String(layerIdx);
  const atlasIdx = layerIdx === 5 ? atlasClassIdx : realIdx;
  const entry =
    neuronAtlas && neuronAtlas.layers && neuronAtlas.layers[layerKey]
      ? neuronAtlas.layers[layerKey][atlasIdx]
      : null;

  const idPrefix =
    layerIdx === 5
      ? `${isSpecView ? "Specialist" : "Output"} · ${getClassName(atlasClassIdx)}`
      : layerIdx === 4
        ? `${layerNames[4]} · dim #${realIdx}`
        : `${layerNames[layerIdx]} · ch #${realIdx}`;
  idEl.textContent = idPrefix;

  if (!entry) {
    kindEl.textContent = layerIdx === 1 ? "Single primitive feature" : "Feature combination";
    kindEl.className = `nn-ins__kind ${layerIdx === 1 ? "is-primitive" : "is-combination"}`;
    rfEl.textContent = "Loading atlas…";
    titleEl.textContent = "Loading neuron representation";
    summaryEl.textContent = `Fetching learned kernels, wiring weights, and 10k ${c.datasetName} selectivity profiles…`;
    liveSec.hidden = true;
    visualsSec.hidden = true;
    selSec.hidden = true;
    inputsSec.hidden = true;
    outputsSec.hidden = true;
    return;
  }

  kindEl.textContent = entry.is_combination
    ? entry.role_badge
    : "Single primitive feature";
  kindEl.className = `nn-ins__kind ${entry.is_combination ? "is-combination" : "is-primitive"}`;
  rfEl.textContent = `RF ${entry.rf}`;
  titleEl.textContent = entry.title;
  summaryEl.textContent = entry.summary;

  // Live "On your drawing" breakdown
  liveSec.hidden = false;
  renderLiveDrawingSpotlight(liveBody, liveMeta, layerIdx, realIdx, atlasClassIdx, entry, st);

  // Learned Reference Visuals Strip (prototype + top-3 activating examples)
  visualsSec.hidden = false;
  visualsEl.innerHTML = "";
  const tileSize = neuronAtlas.tile_size || 28;
  const drawSprite = (ctx, slot) => {
    ctx.fillStyle = "#0f0f10";
    ctx.fillRect(0, 0, tileSize, tileSize);
    if (neuronSpritesImg) {
      ctx.drawImage(
        neuronSpritesImg,
        slot * tileSize,
        entry.sprite_row * tileSize,
        tileSize,
        tileSize,
        0,
        0,
        tileSize,
        tileSize
      );
    }
  };

  if (layerIdx === 1) {
    visualsLabel.textContent = `Learned reference (kernel & ${c.datasetName})`;
    visualsMeta.textContent = `bias ${entry.bias >= 0 ? "+" : ""}${entry.bias.toFixed(2)}`;
    visualsEl.append(
      createInspectorTile("3×3 kernel", (ctx, w, h) => drawConv1KernelCanvas(ctx, w, h, entry.kernel), 54, 54)
    );
    visualsEl.append(createInspectorTile("Prototype", (ctx) => drawSprite(ctx, 0), 28, 28));
    (entry.example_labels || []).slice(0, 3).forEach((lbl, k) => {
      visualsEl.append(
        createInspectorTile(`${c.datasetShort} ${getClassName(lbl)}`, (ctx) => drawSprite(ctx, k + 1), 28, 28)
      );
    });
  } else {
    const mapLabel = `${c.fc1SpatialSize}×${c.fc1SpatialSize}`;
    visualsLabel.textContent = entry.dormant
      ? `Learned reference (${mapLabel} weight map)`
      : `Learned reference (prototype & ${c.datasetName})`;
    visualsMeta.textContent = entry.spatial_focus ? `focus: ${entry.spatial_focus.label}` : "";
    visualsEl.append(
      createInspectorTile(entry.dormant ? "Weight map" : "Prototype", (ctx) => drawSprite(ctx, 0), 28, 28)
    );
    if (entry.example_labels && entry.example_labels.length > 0) {
      entry.example_labels.slice(0, 3).forEach((lbl, k) => {
        visualsEl.append(
          createInspectorTile(`${c.datasetShort} ${getClassName(lbl)}`, (ctx) => drawSprite(ctx, k + 1), 28, 28)
        );
      });
    } else if (entry.dormant) {
      const note = document.createElement("p");
      note.className = "nn-ins__note";
      note.textContent =
        `0% active across 10k ${c.datasetName} test items (dormant ReLU unit). Blue = excitatory weight zone, rose = inhibitory.`;
      visualsEl.append(note);
    }
  }

  // 10-Class Selectivity Bar Chart
  selSec.hidden = false;
  if (selLabel) {
    selLabel.textContent = isFashion
      ? "Garment selectivity (10k Fashion-MNIST)"
      : "Digit selectivity (10k MNIST)";
  }
  activeMeta.textContent =
    layerIdx === 5
      ? `target ${getClassName(atlasClassIdx)}`
      : `active on ${entry.active_pct.toFixed(0)}% of ${c.itemPlural}`;
  barsEl.innerHTML = "";
  barsEl.classList.toggle("is-fashion", isFashion);
  const prefSet = new Set(entry.preferred_digits || []);
  for (let d = 0; d < 10; d++) {
    const val = entry.class_profile ? entry.class_profile[d] || 0 : 0;
    const col = document.createElement("div");
    col.className = `nn-ins__bar-col${prefSet.has(d) ? " is-pref" : ""}`;
    col.title = `${getClassName(d)}: ${Math.round(val * 100)}% of peak class activation`;

    const track = document.createElement("div");
    track.className = "nn-ins__bar-track";
    const fill = document.createElement("div");
    fill.className = "nn-ins__bar-fill";
    fill.style.height = `${Math.round(val * 100)}%`;
    track.append(fill);

    const lbl = document.createElement("span");
    lbl.className = "nn-ins__bar-digit mono";
    lbl.textContent = getShortName(d);

    col.append(track, lbl);
    barsEl.append(col);
  }

  // Upstream wiring ("Combines features from ...")
  inputsSec.hidden = false;
  inputsEl.innerHTML = "";
  const fc1Count = c.layerSizes[4];
  if (layerIdx === 1) {
    inputsLabel.textContent = "Source";
    inputsMeta.textContent = "direct pixel filter";
    const note = document.createElement("div");
    note.className = "nn-ins__note";
    note.textContent =
      "Not a combination of prior features — this neuron convolves its 3×3 kernel directly over raw 28×28 input pixels.";
    inputsEl.append(note);
  } else if (layerIdx === 5 && !isSpecView && st && st.rawEmbedding && neuronAtlas.fc2_weights) {
    const weights = neuronAtlas.fc2_weights[atlasClassIdx];
    const contribs = [];
    for (let k = 0; k < fc1Count; k++) {
      const cv = weights[k] * st.rawEmbedding[k];
      if (Math.abs(cv) > 0.05) contribs.push({ idx: k, c: cv, w: weights[k] });
    }
    const posLive = contribs.filter((x) => x.c > 0).sort((a, b) => b.c - a.c).slice(0, 5);
    const negLive = contribs.filter((x) => x.c < 0).sort((a, b) => a.c - b.c).slice(0, 3);
    const liveChips = [...posLive, ...negLive];

    inputsLabel.textContent = "Live FC1 drivers on your drawing";
    inputsMeta.textContent = "w × emb · click to trace";
    if (liveChips.length > 0) {
      liveChips.forEach(({ idx, c: cv }) => {
        const fcMeta = neuronAtlas.layers["4"] ? neuronAtlas.layers["4"][idx] : null;
        inputsEl.append(
          createWiringChip({
            layer: 4,
            idx,
            sign: cv >= 0 ? "+" : "−",
            text: `FC1 #${idx}`,
            subText: `${cv >= 0 ? "+" : ""}${cv.toFixed(1)}`,
            title: fcMeta ? `${fcMeta.title} (live logit contribution ${cv.toFixed(2)})` : `FC1 #${idx}`,
          })
        );
      });
    } else {
      (entry.top_inputs || []).forEach((lnk) => {
        const fcMeta = neuronAtlas.layers["4"] ? neuronAtlas.layers["4"][lnk.idx] : null;
        inputsEl.append(
          createWiringChip({
            layer: lnk.layer,
            idx: lnk.idx,
            sign: lnk.w >= 0 ? "+" : "−",
            text: `FC1 #${lnk.idx}`,
            subText: `${lnk.w >= 0 ? "+" : ""}${lnk.w.toFixed(2)}`,
            title: fcMeta ? fcMeta.title : `FC1 #${lnk.idx}`,
          })
        );
      });
    }
  } else {
    const prevName = layerNames[layerIdx - 1];
    inputsLabel.textContent = `Combines ${prevName} features`;
    inputsMeta.textContent = "click to trace";
    (entry.top_inputs || []).forEach((lnk) => {
      const srcMeta =
        neuronAtlas.layers[String(lnk.layer)] ? neuronAtlas.layers[String(lnk.layer)][lnk.idx] : null;
      const liveSrc = getLiveNeuronActivation(lnk.layer, lnk.idx);
      const subParts = [];
      if (lnk.region && lnk.region !== "full-digit" && lnk.region !== "full-frame" && lnk.region !== "diffuse") {
        subParts.push(lnk.region);
      } else if (liveSrc !== null && liveSrc > 0.15) {
        subParts.push(`${Math.round(liveSrc * 100)}%`);
      }
      inputsEl.append(
        createWiringChip({
          layer: lnk.layer,
          idx: lnk.idx,
          sign: lnk.w >= 0 ? "+" : "−",
          text: `${prevName} #${lnk.idx}`,
          subText: subParts.join(" · "),
          title: srcMeta ? `${srcMeta.title} (net weight ${lnk.w >= 0 ? "+" : ""}${lnk.w.toFixed(2)})` : "",
        })
      );
    });
  }

  // Downstream wiring ("Feeds into ..." / "Votes on ...")
  if (layerIdx === 5 || !entry.top_outputs || entry.top_outputs.length === 0) {
    outputsSec.hidden = true;
  } else {
    outputsSec.hidden = false;
    outputsEl.innerHTML = "";
    const nextName = layerNames[layerIdx + 1];
    outputsLabel.textContent =
      layerIdx === 4 ? `Votes on Output ${c.itemPlural}` : `Feeds into ${nextName}`;
    outputsMeta.textContent = "click to trace";
    entry.top_outputs.forEach((lnk) => {
      // If in Specialist view and lnk.layer === 5, only focus classes {0,4,6} are clickable on graph
      let targetIdx = lnk.idx;
      let clickableLayer = lnk.layer;
      if (lnk.layer === 5 && isSpecView) {
        const focusPos = FASHION_FOCUS_IDS.indexOf(lnk.idx);
        if (focusPos >= 0) {
          targetIdx = focusPos;
        } else {
          clickableLayer = null;
        }
      }
      const dstMeta =
        neuronAtlas.layers[String(lnk.layer)] ? neuronAtlas.layers[String(lnk.layer)][lnk.idx] : null;
      const labelTxt =
        lnk.layer === 5
          ? isFashion
            ? getClassName(lnk.idx)
            : `Digit ${lnk.idx}`
          : `${nextName} #${lnk.idx}`;
      const subTxt = lnk.layer === 5 ? `${lnk.w >= 0 ? "+" : ""}${lnk.w.toFixed(2)}` : "";
      const chip = createWiringChip({
        layer: clickableLayer !== null ? clickableLayer : 4,
        idx: clickableLayer !== null ? targetIdx : realIdx,
        sign: lnk.w >= 0 ? "+" : "−",
        text: labelTxt,
        subText: subTxt,
        title: dstMeta ? `${dstMeta.title} (weight ${lnk.w >= 0 ? "+" : ""}${lnk.w.toFixed(2)})` : "",
      });
      if (clickableLayer === null) {
        chip.disabled = true;
        chip.style.opacity = "0.55";
        chip.style.cursor = "default";
      }
      outputsEl.append(chip);
    });
  }

  syncNeuronRail(selection);
}

// ---------------------------------------------------------------------------
// Vertical Neuron Focus Scroll Bar (PC & Mobile)
// ---------------------------------------------------------------------------
const nnNeuronRailEl = document.getElementById("nn-neuron-rail");
const nnRailScrollEl = document.getElementById("nn-rail-scroll");
const nnRailPosEl = document.getElementById("nn-rail-pos");
const nnRailPrevLayerBtn = document.getElementById("nn-rail-prev-layer");
const nnRailNextLayerBtn = document.getElementById("nn-rail-next-layer");

const NN_RAIL_ROW_H = 26;
let nnRailLayerIdx = -1;
let nnRailNodesKey = "";
let nnRailNodes = [];
let nnRailSyncing = false;
let nnRailScrollActive = false;
let nnRailScrollIdleTimer = 0;

function formatRailNodeLabel(layerIdx, realIdx) {
  const c = cfg();
  const isSpecView = Boolean(nnGraph && nnGraph.state && nnGraph.state.isSpecialistView);
  if (layerIdx === 5) {
    if (activeMode === "fashion") {
      const clsIdx = isSpecView ? (FASHION_FOCUS_IDS[realIdx] ?? realIdx) : realIdx;
      const shortName = c.shortNames ? c.shortNames[clsIdx] : c.classNames[clsIdx];
      return String(shortName || clsIdx).slice(0, 4);
    }
    return String(realIdx);
  }
  if (layerIdx === 0) return `i${realIdx + 1}`;
  return `#${realIdx}`;
}

function syncNeuronRail(selection, { forceRebuild = false } = {}) {
  if (!nnNeuronRailEl || !nnRailScrollEl || !nnGraph) return;
  if (!selection) {
    nnNeuronRailEl.hidden = true;
    nnRailLayerIdx = -1;
    nnRailNodes = [];
    nnRailNodesKey = "";
    return;
  }

  const layerIdx = selection.layerIdx;
  const nodes = nnGraph.getVisibleLayerNodes(layerIdx);
  if (!nodes.length) {
    nnNeuronRailEl.hidden = true;
    return;
  }

  nnNeuronRailEl.hidden = false;
  nnNeuronRailEl.classList.remove("is-left");
  nnNeuronRailEl.classList.add("is-right");

  if (nnRailPrevLayerBtn) nnRailPrevLayerBtn.disabled = layerIdx <= 0;
  if (nnRailNextLayerBtn) nnRailNextLayerBtn.disabled = layerIdx >= 5;

  let activeNodeIdx = nodes.findIndex((n) => n.realIdx === selection.realIdx);
  if (activeNodeIdx < 0) {
    activeNodeIdx = nodes.reduce(
      (best, n, i) =>
        Math.abs(n.realIdx - selection.realIdx) < Math.abs(nodes[best].realIdx - selection.realIdx)
          ? i
          : best,
      0
    );
  }

  if (nnRailPosEl) {
    nnRailPosEl.textContent = `${activeNodeIdx + 1}/${nodes.length}`;
  }

  const viewH = nnRailScrollEl.clientHeight || 160;
  const pad = Math.max(0, Math.floor((viewH - NN_RAIL_ROW_H) / 2));
  const key = `${activeMode}:${fashionStage}:${layerIdx}:${nodes.length}:${nodes[0].realIdx}:${nodes[nodes.length - 1].realIdx}:${viewH}`;

  nnRailLayerIdx = layerIdx;
  nnRailNodes = nodes;

  if (forceRebuild || key !== nnRailNodesKey) {
    nnRailNodesKey = key;
    nnRailScrollEl.innerHTML = "";

    const frag = document.createDocumentFragment();
    const topSpacer = document.createElement("div");
    topSpacer.className = "nn-rail__spacer";
    topSpacer.style.height = `${pad}px`;
    frag.appendChild(topSpacer);

    for (let i = 0; i < nodes.length; i++) {
      const node = nodes[i];
      const row = document.createElement("button");
      row.type = "button";
      row.className = `nn-rail__row${i === activeNodeIdx ? " is-active" : ""}`;
      row.dataset.nodeIdx = String(i);
      row.dataset.realIdx = String(node.realIdx);
      row.title = node.label || `Neuron #${node.realIdx}`;

      const dot = document.createElement("span");
      dot.className = "nn-rail__dot";
      const intensity = Math.max(0, Math.min(1, node.act || 0));
      if (i !== activeNodeIdx) {
        dot.style.backgroundColor = `rgba(226, 232, 240, ${(0.14 + 0.72 * intensity).toFixed(2)})`;
      }

      const idxEl = document.createElement("span");
      idxEl.className = "nn-rail__idx";
      idxEl.textContent = formatRailNodeLabel(layerIdx, node.realIdx);

      row.append(dot, idxEl);
      row.addEventListener("click", (e) => {
        e.stopPropagation();
        nnRailScrollActive = false;
        nnGraph.selectNeuron(layerIdx, node.realIdx);
      });
      frag.appendChild(row);
    }

    const botSpacer = document.createElement("div");
    botSpacer.className = "nn-rail__spacer";
    botSpacer.style.height = `${pad}px`;
    frag.appendChild(botSpacer);

    nnRailScrollEl.appendChild(frag);
  } else {
    const rows = nnRailScrollEl.querySelectorAll(".nn-rail__row");
    for (let i = 0; i < rows.length; i++) {
      const isAct = i === activeNodeIdx;
      rows[i].classList.toggle("is-active", isAct);
      const dot = rows[i].firstElementChild;
      if (dot) {
        if (isAct) {
          dot.style.backgroundColor = "";
        } else {
          const intensity = Math.max(0, Math.min(1, (nodes[i] && nodes[i].act) || 0));
          dot.style.backgroundColor = `rgba(226, 232, 240, ${(0.14 + 0.72 * intensity).toFixed(2)})`;
        }
      }
    }
  }

  if (!nnRailScrollActive) {
    nnRailSyncing = true;
    nnRailScrollEl.scrollTop = activeNodeIdx * NN_RAIL_ROW_H;
    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        nnRailSyncing = false;
      });
    });
  }
}

if (nnNeuronRailEl) {
  nnNeuronRailEl.addEventListener("pointerdown", (e) => e.stopPropagation());
}

if (nnRailPrevLayerBtn && nnGraph) {
  nnRailPrevLayerBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    nnRailScrollActive = false;
    nnGraph.stepLayer(-1);
  });
}

if (nnRailNextLayerBtn && nnGraph) {
  nnRailNextLayerBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    nnRailScrollActive = false;
    nnGraph.stepLayer(1);
  });
}

if (nnRailScrollEl && nnGraph) {
  let railTouchY = 0;

  nnRailScrollEl.addEventListener(
    "scroll",
    () => {
      if (nnRailSyncing || !currentNeuronSelection || nnRailLayerIdx < 0 || !nnRailNodes.length) {
        return;
      }
      nnRailScrollActive = true;
      clearTimeout(nnRailScrollIdleTimer);
      nnRailScrollIdleTimer = setTimeout(() => {
        nnRailScrollActive = false;
      }, 150);

      const targetIdx = Math.max(
        0,
        Math.min(nnRailNodes.length - 1, Math.round(nnRailScrollEl.scrollTop / NN_RAIL_ROW_H))
      );
      const targetNode = nnRailNodes[targetIdx];
      if (
        targetNode &&
        (currentNeuronSelection.layerIdx !== nnRailLayerIdx ||
          currentNeuronSelection.realIdx !== targetNode.realIdx)
      ) {
        nnGraph.selectNeuron(nnRailLayerIdx, targetNode.realIdx);
      }
    },
    { passive: true }
  );

  nnRailScrollEl.addEventListener(
    "touchstart",
    (e) => {
      e.stopPropagation();
      if (e.touches.length === 1) railTouchY = e.touches[0].clientY;
    },
    { passive: true }
  );

  nnRailScrollEl.addEventListener(
    "touchmove",
    (e) => {
      e.stopPropagation();
      if (e.touches.length !== 1) return;
      const curY = e.touches[0].clientY;
      const dy = curY - railTouchY;
      railTouchY = curY;
      const maxScroll = nnRailScrollEl.scrollHeight - nnRailScrollEl.clientHeight;
      if (maxScroll <= 0) {
        e.preventDefault();
        return;
      }
      if ((nnRailScrollEl.scrollTop <= 0 && dy > 0) || (nnRailScrollEl.scrollTop >= maxScroll && dy < 0)) {
        e.preventDefault();
      }
    },
    { passive: false }
  );

  nnRailScrollEl.addEventListener(
    "wheel",
    (e) => {
      const maxScroll = nnRailScrollEl.scrollHeight - nnRailScrollEl.clientHeight;
      if (
        maxScroll <= 0 ||
        (nnRailScrollEl.scrollTop <= 0 && e.deltaY < 0) ||
        (nnRailScrollEl.scrollTop >= maxScroll && e.deltaY > 0)
      ) {
        e.preventDefault();
      }
      e.stopPropagation();
    },
    { passive: false }
  );

  window.addEventListener("resize", () => {
    if (currentNeuronSelection && !nnNeuronRailEl.hidden) {
      syncNeuronRail(currentNeuronSelection, { forceRebuild: true });
    }
  });
}

if (nnInspectorEl) {
  let insTouchY = 0;
  nnInspectorEl.addEventListener("pointerdown", (e) => e.stopPropagation());
  nnInspectorEl.addEventListener(
    "touchstart",
    (e) => {
      e.stopPropagation();
      if (e.touches.length === 1) insTouchY = e.touches[0].clientY;
    },
    { passive: true }
  );
  nnInspectorEl.addEventListener(
    "touchmove",
    (e) => {
      e.stopPropagation();
      if (e.touches.length !== 1) return;
      const curY = e.touches[0].clientY;
      const dy = curY - insTouchY;
      insTouchY = curY;
      const maxScroll = nnInspectorEl.scrollHeight - nnInspectorEl.clientHeight;
      if (maxScroll <= 0) {
        e.preventDefault();
        return;
      }
      if ((nnInspectorEl.scrollTop <= 0 && dy > 0) || (nnInspectorEl.scrollTop >= maxScroll && dy < 0)) {
        e.preventDefault();
      }
    },
    { passive: false }
  );
  nnInspectorEl.addEventListener(
    "wheel",
    (e) => {
      const maxScroll = nnInspectorEl.scrollHeight - nnInspectorEl.clientHeight;
      if (
        maxScroll <= 0 ||
        (nnInspectorEl.scrollTop <= 0 && e.deltaY < 0) ||
        (nnInspectorEl.scrollTop >= maxScroll && e.deltaY > 0)
      ) {
        e.preventDefault();
      }
      e.stopPropagation();
    },
    { passive: false }
  );
}

if (nnInsCloseBtn && nnGraph) {
  nnInsCloseBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    nnGraph.selectNeuron(null);
  });
}

function computeActiveNeuronTrace() {
  const st = nnGraph ? nnGraph.state : null;
  if (!st || !st.img01 || !st.probs) return null;

  const c = cfg();
  const modeSt = store();
  const neuronAtlas = modeSt.neuronAtlas;
  const layerNames = getLayerNames();
  const isSpecView = Boolean(st.isSpecialistView);
  const isFashion = activeMode === "fashion";

  const winLocal = argmax(st.probs);
  const winAtlasClass = isSpecView ? (FASHION_FOCUS_IDS[winLocal] ?? 0) : winLocal;
  const winName = getClassName(winAtlasClass);
  const winProb = st.probs[winLocal] || 0;

  let runnerLocal = winLocal === 0 ? 1 : 0;
  for (let i = 0; i < st.probs.length; i++) {
    if (i !== winLocal && st.probs[i] > st.probs[runnerLocal]) {
      runnerLocal = i;
    }
  }
  const runnerAtlasClass = isSpecView ? (FASHION_FOCUS_IDS[runnerLocal] ?? 0) : runnerLocal;
  const runnerName = getClassName(runnerAtlasClass);
  const runnerProb = st.probs[runnerLocal] || 0;

  const trace = [];

  // Layer 0: Input (most active horizontal pixel strip)
  const inputActs =
    XRAY && typeof XRAY.sampleInputNodes === "function"
      ? XRAY.sampleInputNodes(st.img01)
      : new Float32Array(14);
  const inIdx = argmax(inputActs);
  const r0 = inIdx * 2;
  const r1 = r0 + 1;
  let litCount = 0;
  let inkSum = 0;
  let xWeighted = 0;
  for (let r = r0; r <= r1; r++) {
    for (let x = 0; x < 28; x++) {
      const px = st.img01[r * 28 + x];
      inkSum += px;
      if (px > 0.15) litCount++;
      xWeighted += px * ((x + 0.5) / 28);
    }
  }
  const vBand = inIdx < 5 ? "upper" : inIdx < 9 ? "middle" : "lower";
  const hPos =
    inkSum > 1e-5
      ? xWeighted / inkSum < 0.42
        ? "left side"
        : xWeighted / inkSum > 0.58
          ? "right side"
          : "center"
      : "center";

  trace.push({
    layerIdx: 0,
    realIdx: inIdx,
    atlasClassIdx: inIdx,
    layerName: layerNames[0],
    idLabel: `Input · strip #${inIdx + 1}/14`,
    title: `Peak ink band · rows ${r0}–${r1}`,
    actPct: Math.round((inputActs[inIdx] || 0) * 100),
    rawAct: inputActs[inIdx] || 0,
    swatchColor: getNeuronSwatchColor(0, inIdx),
    whatFired: `${litCount}/56 pixels lit on the ${hPos} of the ${vBand} band (rows ${r0}–${r1}), making it the strongest raw input slice.`,
    whyItMatters: `These bright pixels directly excite ${layerNames[1]}'s 3×3 edge filters across the ${vBand} of your ${c.itemSingular}.`,
    drawThumb: (canvas) => {
      const ctx = canvas.getContext("2d");
      drawInputStripCanvas(ctx, st.img01, inIdx);
    },
  });

  // Layers 1..3: Conv / Block layers (highest energy channel per layer)
  const convConfigs = [
    {
      layerIdx: 1,
      energy: st.conv1Energy,
      maps: st.conv1Maps,
      mapSize: c.conv1Size,
      roleFallback: "Primary edge detector",
    },
    {
      layerIdx: 2,
      energy: st.conv2Energy,
      maps: st.conv2Maps,
      mapSize: c.conv2Size,
      roleFallback: "Pooled contour & texture combiner",
    },
    {
      layerIdx: 3,
      energy: st.conv3Energy,
      maps: st.conv3Maps,
      mapSize: c.conv3Size,
      roleFallback: "High-level structural part detector",
    },
  ];

  convConfigs.forEach((cfgL) => {
    const lIdx = cfgL.layerIdx;
    const energy = cfgL.energy || new Float32Array(c.layerSizes[lIdx]);
    const chIdx = argmax(energy);
    const act = energy[chIdx] || 0;
    const entry =
      neuronAtlas && neuronAtlas.layers && neuronAtlas.layers[String(lIdx)]
        ? neuronAtlas.layers[String(lIdx)][chIdx]
        : null;
    const col = getNeuronPaletteTuple(lIdx, chIdx);
    const mapPlane = cfgL.mapSize * cfgL.mapSize;
    const mapSlice = cfgL.maps
      ? cfgL.maps.subarray(chIdx * mapPlane, (chIdx + 1) * mapPlane)
      : null;
    const focus = mapSlice ? computeGridFocus(mapSlice, cfgL.mapSize, true) : { label: "full-frame" };
    const zoneTxt =
      focus.label === "full-frame" || focus.label === "none"
        ? `across your ${c.itemSingular}`
        : `in the ${focus.label} of your ${c.itemSingular}`;

    let parentClause = "";
    if (lIdx >= 2 && entry && entry.top_inputs && entry.top_inputs.length > 0) {
      const activeParents = entry.top_inputs
        .filter((lnk) => lnk.w > 0)
        .map((lnk) => ({ idx: lnk.idx, act: getLiveNeuronActivation(lnk.layer, lnk.idx) || 0 }))
        .filter((p) => p.act > 0.2)
        .sort((a, b) => b.act - a.act)
        .slice(0, 2);
      if (activeParents.length > 0) {
        parentClause = ` Driven by ${activeParents
          .map((p) => `${layerNames[lIdx - 1]} #${p.idx} (${Math.round(p.act * 100)}%)`)
          .join(" & ")}.`;
      }
    }

    const prefNames =
      entry && entry.preferred_digits
        ? entry.preferred_digits.slice(0, 3).map((d) => getClassName(d)).join(", ")
        : "";
    const title = entry ? entry.title : cfgL.roleFallback;

    let whyItMatters = "";
    if (lIdx === 1) {
      whyItMatters = `Extracts "${title.toLowerCase()}" ${zoneTxt}, passing this primary stroke cue forward into ${layerNames[2]}.`;
    } else if (lIdx === 2) {
      whyItMatters = prefNames
        ? `Combines earlier edges into "${title.toLowerCase()}", reinforcing ${prefNames} candidates before ${layerNames[3]}.`
        : `Combines earlier edges into "${title.toLowerCase()}" ${zoneTxt}, feeding ${layerNames[3]}.`;
    } else {
      whyItMatters = prefNames
        ? `Recognizes "${title.toLowerCase()}" ${zoneTxt} — strongly associated with ${prefNames} — feeding the ${layerNames[4]} concept layer.`
        : `Recognizes "${title.toLowerCase()}" ${zoneTxt}, passing high-level part evidence to ${layerNames[4]}.`;
    }

    trace.push({
      layerIdx: lIdx,
      realIdx: chIdx,
      atlasClassIdx: chIdx,
      layerName: layerNames[lIdx],
      idLabel: `${layerNames[lIdx]} · ch #${chIdx}`,
      title,
      actPct: Math.round(act * 100),
      rawAct: act,
      swatchColor: getNeuronSwatchColor(lIdx, chIdx),
      whatFired: `Top channel in ${layerNames[lIdx]} at ${Math.round(act * 100)}% — peaked ${zoneTxt}.${parentClause}`,
      whyItMatters,
      drawThumb: (canvas) => {
        const ctx = canvas.getContext("2d");
        if (mapSlice) {
          drawLiveSpatialOverlayCanvas(ctx, st.img01, mapSlice, cfgL.mapSize, col);
        } else if (lIdx === 1 && !isSpecView && entry && entry.kernel) {
          drawLiveConv1ResponseCanvas(ctx, st.img01, entry.kernel, entry.bias, col, c.normalizeInput);
        } else if (XRAY) {
          XRAY.renderGrayDigit(canvas, st.img01);
        }
      },
    });
  });

  // Layer 4: FC1 concept unit with strongest positive logit push toward the winning class
  const fc1Count = c.layerSizes[4];
  const fc1GridSize = c.fc1SpatialSize;
  const fc1Plane = fc1GridSize * fc1GridSize;
  let fc1Idx = st.embedding ? argmax(st.embedding) : 0;
  let bestVote = -Infinity;
  if (!isSpecView && st.rawEmbedding && neuronAtlas && neuronAtlas.fc2_weights && neuronAtlas.fc2_weights[winAtlasClass]) {
    const wRow = neuronAtlas.fc2_weights[winAtlasClass];
    for (let k = 0; k < fc1Count; k++) {
      const vote = wRow[k] * st.rawEmbedding[k];
      if (vote > bestVote) {
        bestVote = vote;
        fc1Idx = k;
      }
    }
    if (bestVote <= 0 && st.embedding) {
      fc1Idx = argmax(st.embedding);
    }
  }
  const fc1Entry =
    neuronAtlas && neuronAtlas.layers && neuronAtlas.layers["4"]
      ? neuronAtlas.layers["4"][fc1Idx]
      : null;
  const fc1Act = st.embedding ? st.embedding[fc1Idx] || 0 : 0;
  const fc1Raw = st.rawEmbedding ? st.rawEmbedding[fc1Idx] || 0 : 0;
  const fc1Grid = st.fc1Spatial ? st.fc1Spatial.subarray(fc1Idx * fc1Plane, (fc1Idx + 1) * fc1Plane) : null;
  const posGrid = new Float32Array(fc1Plane);
  if (fc1Grid) {
    for (let p = 0; p < fc1Plane; p++) {
      if (fc1Grid[p] > 0) posGrid[p] = fc1Grid[p];
    }
  }
  const fc1PosFocus = computeGridFocus(posGrid, fc1GridSize, true);
  const fc1Zone =
    fc1PosFocus.label === "none" || fc1PosFocus.label === "full-frame"
      ? "overall features"
      : `${fc1PosFocus.label} region`;

  let fc1VoteText = `Votes strongly forward for ${winName} in the Output layer.`;
  if (!isSpecView && neuronAtlas && neuronAtlas.fc2_weights && fc1Raw > 1e-4) {
    const winVote = neuronAtlas.fc2_weights[winAtlasClass][fc1Idx] * fc1Raw;
    let worstCls = -1;
    let worstVote = -0.2;
    for (let d = 0; d < 10; d++) {
      if (d === winAtlasClass) continue;
      const v = neuronAtlas.fc2_weights[d][fc1Idx] * fc1Raw;
      if (v < worstVote) {
        worstVote = v;
        worstCls = d;
      }
    }
    const agClause = worstCls >= 0 ? ` while pushing against ${getClassName(worstCls)} (${worstVote.toFixed(1)})` : "";
    fc1VoteText = `Strongest decision driver for ${winName} — casts a +${winVote.toFixed(1)} logit vote toward ${winName}${agClause}.`;
  }

  trace.push({
    layerIdx: 4,
    realIdx: fc1Idx,
    atlasClassIdx: fc1Idx,
    layerName: layerNames[4],
    idLabel: `${layerNames[4]} · dim #${fc1Idx}`,
    title: fc1Entry ? fc1Entry.title : `Concept unit #${fc1Idx}`,
    actPct: Math.round(fc1Act * 100),
    rawAct: fc1Act,
    swatchColor: getNeuronSwatchColor(4, fc1Idx),
    whatFired: `Fired at ${Math.round(fc1Act * 100)}% (raw ${fc1Raw.toFixed(2)}), excited by the ${fc1Zone} of your ${c.itemSingular}.`,
    whyItMatters: fc1VoteText,
    drawThumb: (canvas) => {
      const ctx = canvas.getContext("2d");
      if (fc1Grid) {
        drawLiveSignedEvidenceCanvas(ctx, st.img01, fc1Grid, fc1GridSize);
      } else if (XRAY) {
        XRAY.renderGrayDigit(canvas, st.img01);
      }
    },
  });

  // Layer 5: Winning Output class
  const classGrid = new Float32Array(fc1Plane);
  const liveDrivers = [];
  if (!isSpecView && st.rawEmbedding && neuronAtlas && neuronAtlas.fc2_weights && neuronAtlas.fc2_weights[winAtlasClass]) {
    const wRow = neuronAtlas.fc2_weights[winAtlasClass];
    for (let k = 0; k < fc1Count; k++) {
      const eVal = st.rawEmbedding[k];
      if (eVal <= 1e-5) continue;
      const w = wRow[k];
      liveDrivers.push({ k, contrib: w * eVal });
      if (st.fc1Spatial) {
        const baseOff = k * fc1Plane;
        for (let p = 0; p < fc1Plane; p++) {
          classGrid[p] += w * st.fc1Spatial[baseOff + p];
        }
      }
    }
  }
  const topDrivers = liveDrivers
    .filter((x) => x.contrib > 0.1)
    .sort((a, b) => b.contrib - a.contrib)
    .slice(0, 3);
  const driversText = topDrivers.length
    ? topDrivers.map((x) => `${layerNames[4]} #${x.k} (+${x.contrib.toFixed(1)})`).join(", ")
    : `combined ${layerNames[4]} concept votes`;

  const cascadeNote =
    isFashion && st.cascadeRouted
      ? isSpecView
        ? " The 3-class Weighted Specialist refined this decision among T-shirt/top, Coat, and Shirt."
        : " Because the base model picked a focus garment, the Weighted Cascade Specialist also ran to confirm."
      : "";

  trace.push({
    layerIdx: 5,
    realIdx: winLocal,
    atlasClassIdx: winAtlasClass,
    layerName: layerNames[5],
    idLabel: `${isSpecView ? "Specialist" : "Output"} · ${winName}`,
    title: `Winning prediction: ${winName}`,
    actPct: Math.round(winProb * 100),
    rawAct: winProb,
    swatchColor: "#47a8ff",
    whatFired: `${winName} won at ${(winProb * 100).toFixed(1)}%, ahead of runner-up ${runnerName} (${(runnerProb * 100).toFixed(1)}%).`,
    whyItMatters: `Driven by ${driversText}, your ${c.itemSingular}'s active features aligned strongest with ${winName}.${cascadeNote}`,
    drawThumb: (canvas) => {
      const ctx = canvas.getContext("2d");
      if (!isSpecView && st.fc1Spatial && neuronAtlas && neuronAtlas.fc2_weights) {
        drawLiveSignedEvidenceCanvas(ctx, st.img01, classGrid, fc1GridSize);
      } else if (XRAY) {
        XRAY.renderGrayDigit(canvas, st.img01);
      }
    },
  });

  return trace;
}

window.addEventListener("keydown", (e) => {
  if (
    (e.ctrlKey || e.metaKey) &&
    !e.shiftKey &&
    !e.altKey &&
    e.key.toLowerCase() === "z"
  ) {
    const tag = e.target && e.target.tagName ? e.target.tagName.toLowerCase() : "";
    if (tag === "input" || tag === "textarea" || tag === "select" || (e.target && e.target.isContentEditable)) {
      return;
    }
    if (
      document.body.classList.contains("intro-active") ||
      isSampleListModalOpen() ||
      isUmapFullscreenFn() ||
      document.fullscreenElement === nnGraphWrap ||
      (nnGraphWrap && nnGraphWrap.classList.contains("is-fullscreen"))
    ) {
      return;
    }
    const serverModal = document.getElementById("server-modal");
    if (serverModal && !serverModal.hidden) return;
    if (undoCanvasEdit()) {
      e.preventDefault();
    }
    return;
  }

  if (
    e.key === "Escape" &&
    currentNeuronSelection &&
    nnGraph &&
    !isUmapFullscreenFn() &&
    document.fullscreenElement !== nnGraphWrap &&
    !(nnGraphWrap && nnGraphWrap.classList.contains("is-fullscreen"))
  ) {
    nnGraph.selectNeuron(null);
  }
});

// ---------------------------------------------------------------------------
// 9. Cockpit Workbench Tabs, Collapsible Hero & Boot
// ---------------------------------------------------------------------------
let activeLeftTab = "samples";
let activeStudioTab = "xray";
let distortDemoRafId = null;

function setLeftDrawerTab(tabName) {
  const valid = tabName === "distort" || tabName === "probs" ? tabName : "samples";
  activeLeftTab = valid;
  document.querySelectorAll("#left-drawer-tabs [data-left-tab]").forEach((btn) => {
    const active = btn.dataset.leftTab === valid;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-selected", String(active));
  });
  const panes = {
    samples: document.getElementById("left-pane-samples"),
    distort: document.getElementById("left-pane-distort"),
    probs: document.getElementById("left-pane-probs"),
  };
  Object.entries(panes).forEach(([key, el]) => {
    if (el) el.hidden = key !== valid;
  });
}

function setStudioTab(tabName) {
  const valid = ["xray", "umap", "maps", "atlas"].includes(tabName) ? tabName : "xray";
  activeStudioTab = valid;
  document.querySelectorAll("#studio-view-tabs [data-studio-tab]").forEach((btn) => {
    const active = btn.dataset.studioTab === valid;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-selected", String(active));
  });
  const panes = {
    xray: document.getElementById("studio-pane-xray"),
    umap: document.getElementById("studio-pane-umap"),
    maps: document.getElementById("studio-pane-maps"),
    atlas: document.getElementById("studio-pane-atlas"),
  };
  Object.entries(panes).forEach(([key, el]) => {
    if (el) el.hidden = key !== valid;
  });
  document.querySelectorAll("#mobile-workbench-nav [data-wb-jump]").forEach((btn) => {
    btn.classList.toggle("is-active", btn.dataset.wbJump === valid);
  });

  if (valid === "xray") {
    requestAnimationFrame(() => {
      if (nnGraph) nnGraph.draw();
    });
  } else if (valid === "umap") {
    requestAnimationFrame(() => {
      renderUmapPoints(lastUmapPoints, lastUmapActiveIdx);
      if (umap3dViewer) umap3dViewer.resize();
    });
  } else if (valid === "atlas") {
    renderConfusionMatrixAndMistakes(activeCmFilter.actual, activeCmFilter.pred);
  }
  if (lenisInstance && typeof lenisInstance.resize === "function") {
    requestAnimationFrame(() => lenisInstance.resize());
  }
}

document.querySelectorAll("#left-drawer-tabs [data-left-tab]").forEach((btn) => {
  btn.addEventListener("click", () => {
    if (btn.dataset.leftTab) setLeftDrawerTab(btn.dataset.leftTab);
  });
});

document.querySelectorAll("#studio-view-tabs [data-studio-tab]").forEach((btn) => {
  btn.addEventListener("click", () => {
    if (btn.dataset.studioTab) setStudioTab(btn.dataset.studioTab);
  });
});

document.querySelectorAll("#mobile-workbench-nav [data-wb-jump]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const target = btn.dataset.wbJump;
    if (!target) return;
    if (target === "draw") {
      document.querySelectorAll("#mobile-workbench-nav [data-wb-jump]").forEach((b) => {
        b.classList.toggle("is-active", b === btn);
      });
      if (lenisInstance) lenisInstance.scrollTo("#panel-canvas", { offset: -64 });
      else document.getElementById("panel-canvas")?.scrollIntoView({ behavior: "smooth" });
      return;
    }
    setStudioTab(target);
    if (lenisInstance) lenisInstance.scrollTo("#xray-panel", { offset: -64 });
    else document.getElementById("xray-panel")?.scrollIntoView({ behavior: "smooth" });
  });
});

const heroDetailsToggleEl = document.getElementById("hero-details-toggle");
const heroDetailsEl = document.getElementById("hero-details");
if (heroDetailsToggleEl && heroDetailsEl) {
  heroDetailsToggleEl.addEventListener("click", () => {
    const nextOpen = heroDetailsEl.hidden;
    heroDetailsEl.hidden = !nextOpen;
    heroDetailsToggleEl.setAttribute("aria-expanded", String(nextOpen));
    if (lenisInstance && typeof lenisInstance.resize === "function") {
      requestAnimationFrame(() => lenisInstance.resize());
    }
  });
}

// Clickable 5-stage decomposition cards in Full Studio
document.querySelectorAll("#decomp-strip .decomp-card").forEach((card) => {
  card.addEventListener("click", () => {
    if (window.FeatureScopeTour && window.FeatureScopeTour.isActive()) return;
    const stageIdx = Number(card.dataset.decompStage || 0);
    document.querySelectorAll("#decomp-strip .decomp-card").forEach((cEl) => {
      cEl.classList.toggle("is-selected", cEl === card);
    });
    if (stageIdx >= 1 && stageIdx <= 3 && activeStudioTab !== "maps") {
      setStudioTab("xray");
      if (nnGraph) {
        const trace = computeActiveNeuronTrace();
        const match = trace && trace.find((t) => t.layerIdx === stageIdx);
        nnGraph.selectNeuron(stageIdx, match ? match.realIdx : 0, { notify: false });
      }
    }
  });
});

function animateDistortionDemo() {
  if (distortDemoRafId) {
    cancelAnimationFrame(distortDemoRafId);
    distortDemoRafId = null;
  }
  if (activeMode === "fashion") {
    sampleRealFashionItem();
    return;
  }
  drawPreset("tilted7");
  const rotEl = document.getElementById("distort-rot");
  const rotValEl = document.getElementById("distort-rot-val");
  const sxEl = document.getElementById("distort-sx");
  const sxValEl = document.getElementById("distort-sx-val");
  if (!rotEl || !rotValEl) return;
  const start = performance.now();
  const duration = 1150;
  const fromDeg = 0;
  const toDeg = -34;
  const fromSx = 0;
  const toSx = 4;
  const tick = (now) => {
    const t = Math.min(1, (now - start) / duration);
    const eased = 1 - Math.pow(1 - t, 3);
    const deg = Math.round(fromDeg + (toDeg - fromDeg) * eased);
    const sx = Math.round(fromSx + (toSx - fromSx) * eased);
    rotEl.value = String(deg);
    rotValEl.textContent = `${deg}°`;
    if (sxEl && sxValEl) {
      sxEl.value = String(sx);
      sxValEl.textContent = `${sx}px`;
    }
    syncDistortActiveDot();
    scheduleInference(t >= 1);
    if (t < 1) {
      distortDemoRafId = requestAnimationFrame(tick);
    } else {
      distortDemoRafId = null;
    }
  };
  distortDemoRafId = requestAnimationFrame(tick);
}

syncStaticModeCopy();
if (nnGraph) nnGraph.setArchitecture(getActiveArchConfig());
clearAll();
initSmoothScrollAndAnimations();
ensureModeLoaded("digits");

const studioApi = {
  getState: () => ({
    activeMode,
    fashionStage,
    hasInk,
    activeItemIdx,
    segmentedCount: segmentedItems.length,
    lastBatchResult,
    cfg: cfg(),
    store: store(),
    isFullscreen: isNnFullscreenFn(),
    isUmapFullscreen: isUmapFullscreenFn(),
    isInspectorOpen: Boolean(currentNeuronSelection && nnInspectorEl && !nnInspectorEl.hidden),
  }),
  switchMode,
  ensureModeLoaded,
  drawPreset,
  sampleRealFashionItem,
  openSampleListModal,
  closeSampleListModal,
  scheduleInference,
  selectActiveItem,
  setFashionStage,
  setUmapViewMode,
  setUmapDisplayMode,
  setUmapAutoSpin: (enabled) => {
    if (umap3dViewer && typeof umap3dViewer.setAutoSpin === "function") {
      umap3dViewer.setAutoSpin(Boolean(enabled));
    }
  },
  animateDistortionDemo,
  setStudioTab,
  setLeftDrawerTab,
  setUiComplexity,
  getUiComplexity: () => uiComplexity,
  resetUmap2dView,
  clearAll,
  renderUmap: () => renderUmapPoints(lastUmapPoints, lastUmapActiveIdx),
  renderAtlas: () => renderConfusionMatrixAndMistakes(activeCmFilter.actual, activeCmFilter.pred),
  computeActiveNeuronTrace,
  highlightNeuronSilent: (layerIdx, realIdx) => {
    if (nnGraph) {
      nnGraph.selectNeuron(layerIdx, realIdx, { notify: false });
      currentNeuronSelection = null;
      if (nnInspectorEl) nnInspectorEl.hidden = true;
      syncNeuronRail(null);
    }
  },
  inspectNeuron: (layerIdx, realIdx) => {
    if (nnGraph) nnGraph.selectNeuron(layerIdx, realIdx, { notify: true });
  },
  clearNeuronSelection: () => {
    if (nnGraph) nnGraph.selectNeuron(null, null, { notify: true });
  },
  exitNnFullscreen: () => exitNnFullscreenFn(),
  exitUmapFullscreen: () => exitUmapFullscreenFn(),
  setLenisEnabled: (enabled) => {
    if (!lenisInstance) return;
    if (enabled) {
      lenisInstance.start();
      lenisInstance.resize();
    } else {
      lenisInstance.stop();
    }
  },
  syncScrollLayout: ({ resetTop = false } = {}) => {
    if (resetTop) {
      if (lenisInstance) lenisInstance.scrollTo(0, { immediate: true });
      window.scrollTo({ top: 0, behavior: "auto" });
    }
    requestAnimationFrame(() => {
      if (lenisInstance) lenisInstance.resize();
    });
  },
  setAmbientContext: (ctxName) => {
    if (ambientEngine) ambientEngine.setSceneContext(ctxName);
  },
  triggerAmbientSting: (fromStep, toStep) => {
    if (ambientEngine) ambientEngine.triggerPhaseSting(fromStep, toStep);
  },
  revealFullStudio: () => {
    if (ambientEngine) ambientEngine.setSceneContext("studio");
    playHeroReveal();
    requestAnimationFrame(() => {
      renderUmapPoints(lastUmapPoints, lastUmapActiveIdx);
      if (nnGraph) nnGraph.draw();
    });
  },
};

// Initialize Living Ambient Specimen Background + "Pick Up & Drop" Physics Engine
if (window.FeatureScopeAmbient) {
  const bgCanvas = document.getElementById("ambient-bg-canvas");
  const pickupCanvas = document.getElementById("ambient-pickup-canvas");
  ambientEngine = window.FeatureScopeAmbient.createAmbientEngine({
    bgCanvas,
    pickupCanvas,
    classColors: CLASS_COLORS,
    getClassName,
    getCanvasDropAction: (clientX, clientY, mode) =>
      planSpecimenCanvasDrop(clientX, clientY, mode).action,
    onDropToCanvas: async (mode, item, img, meta, dropPos) => {
      await drawSpriteSampleToCanvas(mode, item, img, meta, dropPos);
    },
  });

  if (ambientEngine) {
    ambientEngine.setMode(activeMode);

    // Lightweight prefetch so floating Digits + Fashion specimens appear immediately
    Promise.all([
      ensureUmapSpritesLoaded("digits"),
      ensureUmapSpritesLoaded("fashion"),
    ]).then(([digRes, fashRes]) => {
      if (!ambientEngine) return;
      if (digRes) ambientEngine.registerSprites("digits", digRes.meta, digRes.image);
      if (fashRes) ambientEngine.registerSprites("fashion", fashRes.meta, fashRes.image);
    });
  }
}

if (window.FeatureScopeTour) {
  window.FeatureScopeTour.init(studioApi);
}

// ---------------------------------------------------------------------------
// 10. FastAPI Backend Server Config Modal
// ---------------------------------------------------------------------------
const serverModalEl = document.getElementById("server-modal");
const serverModalBackdropEl = document.getElementById("server-modal-backdrop");
const serverModalCloseBtn = document.getElementById("server-modal-close-btn");
const serverUrlInputEl = document.getElementById("server-url-input");
const serverConnectBtn = document.getElementById("server-connect-btn");
const serverWasmBtn = document.getElementById("server-wasm-btn");
const serverModalEngineEl = document.getElementById("server-modal-engine");
const serverModalStatusEl = document.getElementById("server-modal-status");
let serverModalWasLenisStopped = false;

function refreshServerModalReadout() {
  if (!serverModalEngineEl || !serverModalStatusEl) return;
  if (apiState.connected) {
    const target = apiState.baseUrl || (isRenderApiTarget("") ? DEFAULT_API_URL : "same-origin (/api)");
    serverModalEngineEl.textContent = isRenderApiTarget(apiState.baseUrl)
      ? "Render Server · Native ONNX (Default)"
      : "FastAPI Server · Native ONNX";
    serverModalStatusEl.className = "server-modal__status mono is-ok";
    serverModalStatusEl.textContent = `Connected to ${target}`;
  } else if (apiState.waking) {
    serverModalEngineEl.textContent = "Waking Render Server…";
    serverModalStatusEl.className = "server-modal__status mono";
    serverModalStatusEl.textContent = `Waking ${apiState.baseUrl || DEFAULT_API_URL} — using Browser WASM until Render responds.`;
  } else {
    serverModalEngineEl.textContent = "Browser WASM";
    serverModalStatusEl.className = "server-modal__status mono";
    serverModalStatusEl.textContent = apiState.baseUrl
      ? `Server unreachable (${apiState.baseUrl}) — using Browser WASM fallback.`
      : `Running locally in Browser WASM. Default server is ${DEFAULT_API_URL}.`;
  }
}

function openServerModal() {
  if (!serverModalEl) return;
  setTopbarMenuOpen(false);
  if (serverUrlInputEl) {
    serverUrlInputEl.value = apiState.baseUrl || (isApiOptedOutToWasm() ? "" : DEFAULT_API_URL);
  }
  refreshServerModalReadout();
  serverModalEl.hidden = false;
  if (
    lenisInstance &&
    typeof lenisInstance.stop === "function" &&
    !lenisInstance.isStopped
  ) {
    lenisInstance.stop();
    serverModalWasLenisStopped = true;
  }
}

function closeServerModal() {
  if (!serverModalEl || serverModalEl.hidden) return;
  serverModalEl.hidden = true;
  if (
    serverModalWasLenisStopped &&
    lenisInstance &&
    typeof lenisInstance.start === "function" &&
    !document.body.classList.contains("intro-active")
  ) {
    lenisInstance.start();
    if (typeof lenisInstance.resize === "function") {
      lenisInstance.resize();
    }
  }
  serverModalWasLenisStopped = false;
}

if (statusPillEl) {
  statusPillEl.addEventListener("click", openServerModal);
  statusPillEl.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      openServerModal();
    }
  });
}

document.getElementById("open-server-modal-btn")?.addEventListener("click", openServerModal);
serverModalCloseBtn?.addEventListener("click", closeServerModal);
serverModalBackdropEl?.addEventListener("click", closeServerModal);

serverConnectBtn?.addEventListener("click", async () => {
  const url = normalizeApiBaseUrl(serverUrlInputEl ? serverUrlInputEl.value : "") || DEFAULT_API_URL;
  apiState.optedOutWasm = false;
  if (serverUrlInputEl) serverUrlInputEl.value = url;
  if (serverModalStatusEl) {
    serverModalStatusEl.className = "server-modal__status mono";
    serverModalStatusEl.textContent = `Connecting to ${url}…`;
  }
  const ok = await probeBackendApi(url);
  if (ok) {
    try {
      if (url && url !== DEFAULT_API_URL) localStorage.setItem(API_STORAGE_KEY, url);
      else localStorage.removeItem(API_STORAGE_KEY);
    } catch (_) {
      // ignore
    }
    modeStore.digits.umapDenseMeta = null;
    modeStore.fashion.umapDenseMeta = null;
    updateStatusIndicator();
    refreshServerModalReadout();
    if (hasInk) scheduleInference(true);
  } else {
    updateStatusIndicator();
    if (serverModalStatusEl) {
      serverModalStatusEl.className = "server-modal__status mono is-err";
      serverModalStatusEl.textContent = `Could not reach ${url}/api/health. Staying on Browser WASM.`;
    }
  }
});

serverWasmBtn?.addEventListener("click", async () => {
  apiState.optedOutWasm = true;
  apiState.waking = false;
  apiState.baseUrl = "";
  apiState.connected = false;
  apiState.health = null;
  if (serverUrlInputEl) serverUrlInputEl.value = "";
  await ensureWasmSessionsForMode(activeMode);
  updateStatusIndicator();
  refreshServerModalReadout();
  if (hasInk) scheduleInference(true);
});

document.getElementById("start-tour-btn")?.addEventListener("click", () => {
  if (window.FeatureScopeTour) {
    window.FeatureScopeTour.start({ markSeenOnExit: false });
  }
});

const onInitialIntroReveal = () => {
  if (window.FeatureScopeTour && window.FeatureScopeTour.shouldAutoStart()) {
    window.FeatureScopeTour.start({ markSeenOnExit: true });
  } else {
    playHeroReveal();
  }
};

if (window.DigitScopeIntro) {
  window.DigitScopeIntro.runIntro({ onReveal: onInitialIntroReveal });
  document.getElementById("replay-intro-btn")?.addEventListener("click", () => {
    if (window.FeatureScopeTour && window.FeatureScopeTour.isActive()) {
      window.FeatureScopeTour.stop({ revealStudio: false, markSeen: false });
    }
    if (lenisInstance) lenisInstance.stop();
    window.DigitScopeIntro.runIntro({
      onReveal: () => {
        if (lenisInstance) lenisInstance.start();
        if (typeof ScrollTrigger !== "undefined") ScrollTrigger.refresh();
      },
    });
  });
} else {
  document.body.classList.remove("intro-active");
  onInitialIntroReveal();
}

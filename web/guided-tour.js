/* FeatureScope — Compact 8-Step First-Visit Guided Presentation
 * Runs after the 3D WebGL dataset tunnel intro on first visit (or via "Guided tour").
 * Reparents live studio DOM nodes into a compact centered card using Comment placeholders,
 * then restores every node cleanly to its original DOM home when exiting to the full studio.
 */
(function (root) {
  const STORAGE_KEY = "featurescope_tour_done_v1";
  const TOTAL_STEPS = 8;

  let studio = null;
  let active = false;
  let currentStep = 1;
  let markSeenOnExit = true;

  // Placeholder DOM portal map: Element -> Comment placeholder
  const mountedHomes = new Map();

  // Step 5 (decomposition) state
  let decompStage = 0; // 0..4
  let decompAutoTimer = null;
  let decompPlaying = false;
  let decompSpotlightCanvas = null;

  // Step 6 (X-Ray left-to-right active neuron trace) state
  let traceData = null;
  let traceLayer = 0; // 0..5
  let traceAutoTimer = null;
  let tracePlaying = false;
  let isProgrammaticNeuronSelect = false;

  // Step 3 (Distortion preview) mirror canvas
  let distortMirrorCanvas = null;

  // Step 1: Dataset comparison & class-examples cache
  const DATASET_CARDS = {
    digits: {
      title: "Digits · MNIST",
      meta: "10 classes (0–9) · 28×28 handwritten digits · BaselineCNN vs. HardenedCNN",
      jsonUrl: "./assets/mnist_samples.json?v=fs3",
      imgUrl: "./assets/mnist_samples.png?v=fs3",
      labels: ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
      fullLabels: [
        "Digit 0",
        "Digit 1",
        "Digit 2",
        "Digit 3",
        "Digit 4",
        "Digit 5",
        "Digit 6",
        "Digit 7",
        "Digit 8",
        "Digit 9",
      ],
    },
    fashion: {
      title: "Fashion · Apparel",
      meta: "10 classes · 28×28 apparel silhouettes · BaseLineFashionCNN vs. Hardened Fashion Cascade",
      jsonUrl: "./assets/fashion_samples.json?v=fs3",
      imgUrl: "./assets/fashion_samples.png?v=fs3",
      labels: ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Boot"],
      fullLabels: [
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
      ],
    },
  };
  const datasetPreviewCache = { digits: null, fashion: null };
  const datasetPreviewPromises = { digits: null, fashion: null };
  const datasetSampleOffset = { digits: 0, fashion: 0 };

  function loadDatasetPreview(mode) {
    if (datasetPreviewCache[mode]) return Promise.resolve(datasetPreviewCache[mode]);
    if (datasetPreviewPromises[mode]) return datasetPreviewPromises[mode];
    const cfg = DATASET_CARDS[mode];
    if (!cfg || typeof fetch !== "function" || typeof Image !== "function") {
      return Promise.resolve(null);
    }

    datasetPreviewPromises[mode] = Promise.all([
      fetch(cfg.jsonUrl).then((r) => (r.ok ? r.json() : [])),
      new Promise((resolve, reject) => {
        const img = new Image();
        img.crossOrigin = "anonymous";
        img.onload = () => resolve(img);
        img.onerror = reject;
        img.src = cfg.imgUrl;
      }),
    ])
      .then(([items, img]) => {
        const byClass = Array.from({ length: 10 }, () => []);
        if (Array.isArray(items)) {
          items.forEach((item, slotIdx) => {
            const lbl = Number(item && item.label);
            if (lbl >= 0 && lbl < 10) byClass[lbl].push(slotIdx);
          });
        }
        const entry = { img, byClass };
        datasetPreviewCache[mode] = entry;
        return entry;
      })
      .catch(() => null);

    return datasetPreviewPromises[mode];
  }

  function drawDatasetPreviewCanvases(mode, container) {
    const data = datasetPreviewCache[mode];
    if (!data || !data.img || !container) return;
    const offset = datasetSampleOffset[mode] || 0;
    container.querySelectorAll("canvas[data-ds-class]").forEach((canvas) => {
      const cls = Number(canvas.dataset.dsClass);
      const slots = data.byClass[cls];
      if (!slots || slots.length === 0) return;
      const slot = slots[offset % slots.length];
      const sx = (slot % 8) * 28;
      const sy = Math.floor(slot / 8) * 28;
      const ctx = canvas.getContext("2d");
      ctx.fillStyle = "#000000";
      ctx.fillRect(0, 0, 28, 28);
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(data.img, sx, sy, 28, 28, 0, 0, 28, 28);
    });
  }

  function syncDatasetCardsSelection() {
    if (!bodyEl) return;
    const activeMode = studio ? studio.getState().activeMode : "digits";
    bodyEl.querySelectorAll(".tour-ds-card[data-dataset-choice]").forEach((card) => {
      const isSel = card.dataset.datasetChoice === activeMode;
      card.classList.toggle("is-selected", isSel);
      card.setAttribute("aria-checked", String(isSel));
      const badge = card.querySelector(".tour-ds-badge");
      if (badge) badge.textContent = isSel ? "Selected" : "Select";
    });
  }

  // Cached DOM refs
  let shellEl = null;
  let cardEl = null;
  let stepPillEl = null;
  let modePillEl = null;
  let progressEl = null;
  let titleEl = null;
  let descEl = null;
  let bodyEl = null;
  let prevBtn = null;
  let nextBtn = null;
  let skipBtn = null;
  let topbarSkipBtn = null;
  let footHintEl = null;

  // Phase interstitial overlay state
  let interstitialEl = null;
  let interstitialKickerEl = null;
  let interstitialTitleEl = null;
  let interstitialSubEl = null;
  let interstitialBtn = null;
  let interstitialCoverTimer = null;
  let interstitialFadeTimer = null;
  let interstitialOnCovered = null;
  let interstitialOnReveal = null;
  let interstitialVisible = false;

  function queryShellRefs() {
    shellEl = document.getElementById("tour-shell");
    cardEl = document.getElementById("tour-card");
    stepPillEl = document.getElementById("tour-step-pill");
    modePillEl = document.getElementById("tour-mode-pill");
    progressEl = document.getElementById("tour-progress");
    titleEl = document.getElementById("tour-title");
    descEl = document.getElementById("tour-desc");
    bodyEl = document.getElementById("tour-body");
    prevBtn = document.getElementById("tour-prev-btn");
    nextBtn = document.getElementById("tour-next-btn");
    skipBtn = document.getElementById("tour-skip-btn");
    topbarSkipBtn = document.getElementById("tour-topbar-skip");
    footHintEl = document.getElementById("tour-foot-hint");
    interstitialEl = document.getElementById("tour-interstitial");
    interstitialKickerEl = document.getElementById("tour-interstitial-kicker");
    interstitialTitleEl = document.getElementById("tour-interstitial-title");
    interstitialSubEl = document.getElementById("tour-interstitial-sub");
    interstitialBtn = document.getElementById("tour-interstitial-btn");
  }

  function safeGetStorage(key) {
    try {
      return window.localStorage.getItem(key);
    } catch {
      return null;
    }
  }

  function safeSetStorage(key, val) {
    try {
      window.localStorage.setItem(key, val);
    } catch {
      // Ignore storage restrictions
    }
  }

  function shouldAutoStart() {
    try {
      const param = new URLSearchParams(window.location.search).get("tour");
      if (param === "1") return true;
      if (param === "0") return false;
    } catch {
      // Ignore URLSearchParams errors
    }
    return safeGetStorage(STORAGE_KEY) !== "1";
  }

  function markSeen() {
    safeSetStorage(STORAGE_KEY, "1");
  }

  // ---------------------------------------------------------------------------
  // Live DOM Portal (Placeholder-based mount / restore)
  // ---------------------------------------------------------------------------
  function mountNode(idOrEl, targetParent) {
    const el = typeof idOrEl === "string" ? document.getElementById(idOrEl) : idOrEl;
    if (!el || !targetParent) return null;
    if (!mountedHomes.has(el) && el.parentNode) {
      const placeholder = document.createComment(`tour-home:${el.id || el.className}`);
      el.parentNode.insertBefore(placeholder, el);
      mountedHomes.set(el, placeholder);
    }
    targetParent.appendChild(el);
    return el;
  }

  function restoreNode(idOrEl) {
    const el = typeof idOrEl === "string" ? document.getElementById(idOrEl) : idOrEl;
    if (!el || !mountedHomes.has(el)) return;
    const placeholder = mountedHomes.get(el);
    if (placeholder.parentNode) {
      placeholder.parentNode.insertBefore(el, placeholder);
      placeholder.parentNode.removeChild(placeholder);
    }
    mountedHomes.delete(el);
  }

  function restoreAllNodes() {
    Array.from(mountedHomes.keys()).forEach((el) => restoreNode(el));
  }

  // ---------------------------------------------------------------------------
  // Timers & Sub-step Cleanup
  // ---------------------------------------------------------------------------
  function stopDecompAuto() {
    if (decompAutoTimer) {
      clearInterval(decompAutoTimer);
      decompAutoTimer = null;
    }
    decompPlaying = false;
  }

  function stopTraceAuto() {
    if (traceAutoTimer) {
      clearInterval(traceAutoTimer);
      traceAutoTimer = null;
    }
    tracePlaying = false;
  }

  function clearStepTimers() {
    stopDecompAuto();
    stopTraceAuto();
  }

  // ---------------------------------------------------------------------------
  // Canvas Mirroring Helpers
  // ---------------------------------------------------------------------------
  function syncMirrorCanvas(targetCanvas, sourceCanvasId) {
    if (!targetCanvas) return;
    const src = document.getElementById(sourceCanvasId);
    if (!src) return;
    if (targetCanvas.width !== src.width || targetCanvas.height !== src.height) {
      targetCanvas.width = src.width;
      targetCanvas.height = src.height;
    }
    const ctx = targetCanvas.getContext("2d");
    ctx.clearRect(0, 0, targetCanvas.width, targetCanvas.height);
    ctx.drawImage(src, 0, 0);
  }

  function renderDistortPreview() {
    if (!distortMirrorCanvas || !studio) return;
    const st = studio.getState();
    const batch = st.lastBatchResult;
    const ctx = distortMirrorCanvas.getContext("2d");
    ctx.fillStyle = "#000000";
    ctx.fillRect(0, 0, 28, 28);
    if (!batch || !batch.processed || !batch.processed[st.activeItemIdx]) return;
    const img01 = batch.processed[st.activeItemIdx].img01;
    const imgData = ctx.createImageData(28, 28);
    for (let i = 0; i < 784; i++) {
      const v = Math.round(Math.max(0, Math.min(1, img01[i])) * 255);
      imgData.data[i * 4] = v;
      imgData.data[i * 4 + 1] = v;
      imgData.data[i * 4 + 2] = v;
      imgData.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(imgData, 0, 0);
  }

  // ---------------------------------------------------------------------------
  // Ensure Sample Exists Before Moving Past Step 2
  // ---------------------------------------------------------------------------
  async function ensureSampleLoadedIfEmpty() {
    if (!studio) return;
    const st = studio.getState();
    if (st.hasInk) return;
    if (st.activeMode === "fashion") {
      await studio.sampleRealFashionItem();
    } else {
      studio.drawPreset("tilted7");
    }
  }

  // ---------------------------------------------------------------------------
  // Step Metadata & Progress Bar
  // ---------------------------------------------------------------------------
  function getStepMeta(step) {
    const st = studio ? studio.getState() : { activeMode: "digits" };
    const isFashion = st.activeMode === "fashion";
    const baseName = isFashion ? "BaseLineFashionCNN" : "BaselineCNN";
    const hardName = isFashion ? "Hardened Fashion Cascade" : "HardenedCNN";

    const metas = {
      1: {
        title: "Choose your dataset",
        desc: "Compare all 10 classes in Digits · MNIST and Fashion · Apparel below, then pick which dataset you want to explore. Both run locally in WebAssembly.",
      },
      2: {
        title: isFashion ? "Sketch a garment or sample Fashion-MNIST" : "Draw a digit or load a preset",
        desc: isFashion
          ? "Paint your own garment, load a preset silhouette, or sample a real 28×28 Fashion-MNIST test item."
          : "Draw single or multi-digit numbers (like 2026) or click a challenge preset to see how strokes frame into 28×28 tiles.",
      },
      3: {
        title: "Distortion stress-test",
        desc: "Rotate, shift, thicken/thin strokes, or add noise to watch how framing and model predictions react in real time.",
      },
      4: {
        title: "Live model duel",
        desc: `Compare ${baseName} against ${hardName} side-by-side across top predictions, confidence, and all 10 class probabilities.`,
      },
      5: {
        title: "Inside the layers: input → conv → occlusion",
        desc: isFashion
          ? "Watch your garment pass through Input, Block1 edges, Block2+pool textures, Block3+pool parts, and 49-patch occlusion sensitivity."
          : "Watch your digit pass through Input, Conv1 edges, Conv2+pool, Conv3+pool, and 49-patch occlusion sensitivity.",
      },
      6: {
        title: "Neural network X-ray",
        desc: "Follow the strongest neurons left to right to see what drove the prediction. Click Full screen anytime to inspect all hidden units.",
      },
      7: {
        title: isFashion ? "10,000-garment UMAP projection" : "10,000-digit UMAP projection",
        desc: "Pan and zoom in 2D, switch to 3D to orbit the embedding space, or toggle Dots / Images to inspect 30 representative samples per class.",
      },
      8: {
        title: "Dual 10×10 error atlas",
        desc: `Compare ${baseName} vs. ${hardName} on 10,000 test items. Click any off-diagonal cell to inspect highest-confidence mistakes.`,
      },
    };
    return metas[step] || metas[1];
  }

  function getInterstitialMeta(step) {
    const st = studio ? studio.getState() : { activeMode: "digits" };
    const isFashion = st.activeMode === "fashion";
    const item = isFashion ? "garment" : "digit";
    const items = {
      1: {
        title: "Choose your dataset",
        sub: "Compare handwritten Digits (MNIST) and Fashion garments (Fashion-MNIST) — both run live in your browser.",
      },
      2: {
        title: isFashion ? "Sketch or sample a garment" : "Draw or load a digit",
        sub: `Hold left-click to draw, hold right-click to erase, or pick a ready-made ${item}.`,
      },
      3: {
        title: "Stress-test with distortions",
        sub: `Rotate, shift, or add noise to see how the framing and neural network handle messy ${item}s.`,
      },
      4: {
        title: "Two models go head-to-head",
        sub: isFashion
          ? "Watch BaseLineFashionCNN duel the Hardened Fashion Cascade and its Weighted Specialist."
          : "Watch a simple BaselineCNN duel a HardenedCNN on your exact drawing.",
      },
      5: {
        title: "See inside every layer",
        sub: `Watch your ${item} break down into edges, shapes, parts, and key regions.`,
      },
      6: {
        title: "Follow the active neurons",
        sub: "Trace the strongest neurons left to right to see what drove the final answer.",
      },
      7: {
        title: "Explore the 10,000-item map",
        sub: `See where your ${item} lands in 2D or 3D, or switch from dots to real sample images.`,
      },
      8: {
        title: "Inspect real test mistakes",
        sub: "Compare where each model got tricked on 10,000 test examples side by side.",
      },
    };
    return items[step] || items[1];
  }

  function clearInterstitialTimers() {
    if (interstitialCoverTimer) {
      clearTimeout(interstitialCoverTimer);
      interstitialCoverTimer = null;
    }
    if (interstitialFadeTimer) {
      clearTimeout(interstitialFadeTimer);
      interstitialFadeTimer = null;
    }
  }

  function hidePhaseInterstitial({ immediate = false, triggerReveal = false } = {}) {
    clearInterstitialTimers();
    const coveredCb = interstitialOnCovered;
    const cb = interstitialOnReveal;
    interstitialOnCovered = null;
    interstitialOnReveal = null;
    interstitialVisible = false;

    // If the user dismissed before the fade-in cover timer completed, switch behind the overlay now
    if (triggerReveal && coveredCb) {
      coveredCb();
    }

    if (!interstitialEl) {
      if (studio && studio.syncScrollLayout) studio.syncScrollLayout({ resetTop: true });
      if (triggerReveal && cb) cb();
      return;
    }

    if (immediate) {
      interstitialEl.classList.remove("is-visible");
      interstitialEl.hidden = true;
      if (studio && studio.syncScrollLayout) studio.syncScrollLayout({ resetTop: true });
      if (triggerReveal && cb) cb();
      return;
    }

    interstitialEl.classList.remove("is-visible");
    interstitialFadeTimer = setTimeout(() => {
      interstitialFadeTimer = null;
      if (interstitialEl) interstitialEl.hidden = true;
      if (studio && studio.syncScrollLayout) studio.syncScrollLayout({ resetTop: true });
      if (triggerReveal && cb) cb();
    }, 450);
  }

  function showPhaseInterstitial(step, { onCovered, onReveal } = {}) {
    clearInterstitialTimers();
    if (!interstitialEl) {
      if (onCovered) onCovered();
      if (onReveal) onReveal();
      return;
    }

    const meta = getInterstitialMeta(step);
    interstitialKickerEl.textContent = `PHASE ${String(step).padStart(2, "0")} OF 0${TOTAL_STEPS}`;
    interstitialTitleEl.textContent = meta.title;
    interstitialSubEl.textContent = meta.sub;
    interstitialOnCovered = onCovered || null;
    interstitialOnReveal = onReveal || null;
    interstitialVisible = true;

    interstitialEl.classList.remove("is-visible");
    interstitialEl.hidden = false;

    // Force reflow so opacity transition starts cleanly
    void interstitialEl.offsetWidth;
    interstitialEl.classList.add("is-visible");

    if (interstitialOnCovered) {
      interstitialCoverTimer = setTimeout(() => {
        interstitialCoverTimer = null;
        const coveredCb = interstitialOnCovered;
        interstitialOnCovered = null;
        if (coveredCb) coveredCb();
      }, 450);
    }

    requestAnimationFrame(() => {
      interstitialBtn?.focus({ preventScroll: true });
    });
  }

  function renderProgressAndHeader() {
    if (!cardEl) return;
    const st = studio ? studio.getState() : { activeMode: "digits", hasInk: false, segmentedCount: 0, cfg: { itemSingular: "digit", itemPlural: "digits" } };
    const isFashion = st.activeMode === "fashion";
    const meta = getStepMeta(currentStep);

    cardEl.dataset.step = String(currentStep);
    stepPillEl.textContent = `${String(currentStep).padStart(2, "0")} / 0${TOTAL_STEPS}`;
    modePillEl.textContent = isFashion ? "Fashion · Apparel" : "Digits · MNIST";
    titleEl.textContent = meta.title;
    descEl.textContent = meta.desc;

    if (progressEl) {
      progressEl.innerHTML = "";
      for (let s = 1; s <= TOTAL_STEPS; s++) {
        const dot = document.createElement("button");
        dot.type = "button";
        dot.className = `tour-progress__step${s === currentStep ? " is-active" : s < currentStep ? " is-done" : ""}`;
        dot.title = `Step ${s}: ${getStepMeta(s).title}`;
        dot.setAttribute("aria-label", `Go to step ${s}`);
        dot.addEventListener("click", () => goToStep(s));
        progressEl.appendChild(dot);
      }
    }

    prevBtn.disabled = currentStep <= 1;
    nextBtn.textContent = currentStep >= TOTAL_STEPS ? "Open full studio" : "Next";

    if (currentStep === 1) {
      footHintEl.textContent = isFashion
        ? "Selected: Fashion · Apparel · Press Next to sketch"
        : "Selected: Digits · MNIST · Press Next to draw";
    } else if (currentStep === 2) {
      footHintEl.textContent = st.hasInk
        ? `Ready · ${st.segmentedCount} ${st.segmentedCount === 1 ? st.cfg.itemSingular : st.cfg.itemPlural} framed`
        : "Draw or pick a preset · Next auto-loads a sample";
    } else if (currentStep === 6) {
      footHintEl.textContent = "Click any neuron or press Full screen";
    } else if (currentStep === 7) {
      footHintEl.textContent = "Toggle Dots / Images & 2D / 3D · Drag & scroll to navigate";
    } else if (currentStep === 8) {
      footHintEl.textContent = "Click any matrix cell to filter mistakes";
    } else {
      footHintEl.textContent = "";
    }
  }

  // ---------------------------------------------------------------------------
  // Step 5: Progressive Decomposition & Occlusion Spotlight
  // ---------------------------------------------------------------------------
  function getDecompStageSpecs() {
    const st = studio ? studio.getState() : { activeMode: "digits" };
    const isFashion = st.activeMode === "fashion";
    return [
      {
        idx: 0,
        canvasId: "decomp-input",
        gridBlockId: null,
        label: "Input (28×28)",
        desc: `Your ${isFashion ? "garment" : "digit"} after center-of-mass framing and scaling to a clean 28×28 grayscale grid.`,
      },
      {
        idx: 1,
        canvasId: "decomp-conv1",
        gridBlockId: "conv1-grid-block",
        label: isFashion ? "Block1 edges (32 @ 28×28)" : "Conv1 edges (24 @ 28×28)",
        desc: "3×3 filters scan raw pixels to light up directional edges, corners, and stroke boundaries.",
      },
      {
        idx: 2,
        canvasId: "decomp-conv2",
        gridBlockId: "conv2-grid-block",
        label: isFashion ? "Block2 + pool (64 @ 14×14)" : "Conv2 + pool (24 @ 14×14)",
        desc: "Downsampled 14×14 maps combine simple edges into curves, junctions, and local textures.",
      },
      {
        idx: 3,
        canvasId: "decomp-conv3",
        gridBlockId: "conv3-grid-block",
        label: isFashion ? "Block3 + pool (128 @ 7×7)" : "Conv3 + pool (48 @ 7×7)",
        desc: "High-level 7×7 feature detectors encode structural parts (loops, collars, sleeves, soles).",
      },
      {
        idx: 4,
        canvasId: "occlusion-canvas",
        gridBlockId: null,
        label: "49-patch Occlusion",
        desc: "Masks each 4×4 patch in turn: green regions were essential for the prediction; red regions opposed it.",
      },
    ];
  }

  function applyDecompStage(stageIdx, { manual = false } = {}) {
    if (manual) stopDecompAuto();
    decompStage = Math.max(0, Math.min(4, stageIdx));

    const specs = getDecompStageSpecs();
    const spec = specs[decompStage];

    // Update strip card classes
    const strip = document.getElementById("decomp-strip");
    if (strip) {
      strip.querySelectorAll(".decomp-card").forEach((card, i) => {
        card.classList.toggle("is-active-stage", i === decompStage);
        card.classList.toggle("is-revealed", i <= decompStage);
        card.classList.toggle("is-upcoming", i > decompStage);
      });
    }

    // Update spotlight text & mirror canvas
    const stageBadge = document.getElementById("tour-decomp-badge");
    const stageTitle = document.getElementById("tour-decomp-title");
    const stageDesc = document.getElementById("tour-decomp-desc");
    const playBtn = document.getElementById("tour-decomp-play");
    const prevStageBtn = document.getElementById("tour-decomp-prev");
    const nextStageBtn = document.getElementById("tour-decomp-next");

    if (stageBadge) stageBadge.textContent = `Stage ${decompStage + 1} / 5`;
    if (stageTitle) stageTitle.textContent = spec.label;
    if (stageDesc) stageDesc.textContent = spec.desc;
    if (prevStageBtn) prevStageBtn.disabled = decompStage === 0;
    if (nextStageBtn) nextStageBtn.disabled = decompStage === 4;
    if (playBtn) {
      playBtn.textContent = decompPlaying
        ? "Pause"
        : decompStage >= 4
          ? "Replay sequence"
          : "Play sequence";
    }

    syncMirrorCanvas(decompSpotlightCanvas, spec.canvasId);

    // Mount matching top-8 feature map grid underneath (restoring others cleanly)
    const gridSlot = document.getElementById("tour-decomp-grid-slot");
    if (gridSlot) {
      ["conv1-grid-block", "conv2-grid-block", "conv3-grid-block"].forEach((id) => {
        if (id !== spec.gridBlockId) restoreNode(id);
      });
      if (spec.gridBlockId) {
        gridSlot.hidden = false;
        mountNode(spec.gridBlockId, gridSlot);
      } else {
        gridSlot.hidden = true;
      }
      if (studio && studio.syncScrollLayout) studio.syncScrollLayout();
    }
  }

  function startDecompAuto() {
    stopDecompAuto();
    if (decompStage >= 4) decompStage = 0;
    decompPlaying = true;
    applyDecompStage(decompStage);
    decompAutoTimer = setInterval(() => {
      if (!active || currentStep !== 5) {
        stopDecompAuto();
        return;
      }
      if (decompStage >= 4) {
        stopDecompAuto();
        applyDecompStage(4);
        return;
      }
      applyDecompStage(decompStage + 1);
    }, 2300);
  }

  // ---------------------------------------------------------------------------
  // Step 6: Left-to-Right Active Neuron Decision Trace
  // ---------------------------------------------------------------------------
  function renderTraceLayer(layerIdx, { manual = false } = {}) {
    if (manual) stopTraceAuto();
    traceData = studio ? studio.computeActiveNeuronTrace() : null;
    const traceCard = document.getElementById("tour-xray-trace");
    if (!traceCard) return;

    if (!traceData || traceData.length === 0) {
      traceCard.innerHTML =
        '<div class="empty-note mono">Run a drawing or preset to trace active neurons left to right.</div>';
      return;
    }

    traceLayer = Math.max(0, Math.min(traceData.length - 1, layerIdx));
    const item = traceData[traceLayer];

    // Silently highlight the winning neuron in the graph (without covering the compact graph with the drawer)
    if (studio && !studio.getState().isInspectorOpen) {
      isProgrammaticNeuronSelect = true;
      studio.highlightNeuronSilent(item.layerIdx, item.realIdx);
      isProgrammaticNeuronSelect = false;
    }

    // Update breadcrumb pills
    const pillsEl = document.getElementById("tour-trace-pills");
    if (pillsEl) {
      pillsEl.innerHTML = "";
      traceData.forEach((node, idx) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = `tour-trace-pill mono${idx === traceLayer ? " is-active" : idx < traceLayer ? " is-visited" : ""}`;
        btn.innerHTML = `<span>${node.layerName}</span><strong>${node.actPct}%</strong>`;
        btn.title = `${node.idLabel}: ${node.title}`;
        btn.addEventListener("click", () => renderTraceLayer(idx, { manual: true }));
        pillsEl.appendChild(btn);
      });
    }

    // Update explanation row
    const thumbCanvas = document.getElementById("tour-trace-thumb");
    const idEl = document.getElementById("tour-trace-id");
    const actEl = document.getElementById("tour-trace-act");
    const titleElNode = document.getElementById("tour-trace-title");
    const firedEl = document.getElementById("tour-trace-fired");
    const whyEl = document.getElementById("tour-trace-why");
    const swatchEl = document.getElementById("tour-trace-swatch");
    const prevLBtn = document.getElementById("tour-trace-prev");
    const nextLBtn = document.getElementById("tour-trace-next");
    const playLBtn = document.getElementById("tour-trace-play");

    if (swatchEl) swatchEl.style.backgroundColor = item.swatchColor;
    if (idEl) idEl.textContent = item.idLabel;
    if (actEl) actEl.textContent = `${item.actPct}%`;
    if (titleElNode) titleElNode.textContent = item.title;
    if (firedEl) firedEl.textContent = item.whatFired;
    if (whyEl) whyEl.textContent = item.whyItMatters;
    if (thumbCanvas && typeof item.drawThumb === "function") {
      item.drawThumb(thumbCanvas);
    }

    if (prevLBtn) prevLBtn.disabled = traceLayer === 0;
    if (nextLBtn) nextLBtn.disabled = traceLayer === traceData.length - 1;
    if (playLBtn) {
      playLBtn.textContent = tracePlaying
        ? "Pause"
        : traceLayer >= traceData.length - 1
          ? "Replay L→R"
          : "Play L→R";
    }
  }

  function startTraceAuto() {
    stopTraceAuto();
    if (traceLayer >= 5) traceLayer = 0;
    tracePlaying = true;
    renderTraceLayer(traceLayer);
    traceAutoTimer = setInterval(() => {
      if (!active || currentStep !== 6) {
        stopTraceAuto();
        return;
      }
      if (traceLayer >= 5) {
        stopTraceAuto();
        renderTraceLayer(5);
        return;
      }
      renderTraceLayer(traceLayer + 1);
    }, 2800);
  }

  // ---------------------------------------------------------------------------
  // Step Rendering (Mount Live Elements into Compact Card)
  // ---------------------------------------------------------------------------
  function buildStepBody(step, { deferAutoStart = false } = {}) {
    bodyEl.innerHTML = "";

    if (step === 1) {
      const grid = document.createElement("div");
      grid.className = "tour-ds-grid";
      grid.setAttribute("role", "radiogroup");
      grid.setAttribute("aria-label", "Choose dataset");

      ["digits", "fashion"].forEach((mode) => {
        const cfg = DATASET_CARDS[mode];
        const card = document.createElement("div");
        card.className = "tour-ds-card";
        card.setAttribute("role", "radio");
        card.setAttribute("tabindex", "0");
        card.dataset.datasetChoice = mode;

        const head = document.createElement("div");
        head.className = "tour-ds-card__head";

        const titleElCard = document.createElement("h3");
        titleElCard.className = "tour-ds-card__title";
        titleElCard.textContent = cfg.title;

        const headActions = document.createElement("div");
        headActions.className = "tour-ds-card__actions";

        const shuffleBtn = document.createElement("button");
        shuffleBtn.type = "button";
        shuffleBtn.className = "tour-ds-shuffle mono";
        shuffleBtn.textContent = "New examples";
        shuffleBtn.addEventListener("click", (e) => {
          e.stopPropagation();
          datasetSampleOffset[mode] = (datasetSampleOffset[mode] || 0) + 1;
          drawDatasetPreviewCanvases(mode, samplesGrid);
        });

        const badge = document.createElement("span");
        badge.className = "tour-ds-badge mono";
        badge.textContent = "Select";

        headActions.append(shuffleBtn, badge);
        head.append(titleElCard, headActions);

        const metaEl = document.createElement("p");
        metaEl.className = "tour-ds-meta mono";
        metaEl.textContent = cfg.meta;

        const samplesGrid = document.createElement("div");
        samplesGrid.className = "tour-ds-samples";

        for (let c = 0; c < 10; c++) {
          const tile = document.createElement("div");
          tile.className = "tour-ds-tile";
          tile.title = cfg.fullLabels[c];

          const cvs = document.createElement("canvas");
          cvs.width = 28;
          cvs.height = 28;
          cvs.dataset.dsClass = String(c);

          const lbl = document.createElement("span");
          lbl.className = "tour-ds-tile__lbl mono";
          lbl.textContent = cfg.labels[c];

          tile.append(cvs, lbl);
          samplesGrid.appendChild(tile);
        }

        const selectDataset = () => {
          if (studio) studio.switchMode(mode);
          syncDatasetCardsSelection();
        };

        card.addEventListener("click", selectDataset);
        card.addEventListener("keydown", (e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            e.stopPropagation();
            selectDataset();
          }
        });

        card.append(head, metaEl, samplesGrid);
        grid.appendChild(card);

        loadDatasetPreview(mode).then((loaded) => {
          if (loaded && active && currentStep === 1) {
            drawDatasetPreviewCanvases(mode, samplesGrid);
          }
        });
      });

      bodyEl.appendChild(grid);
      syncDatasetCardsSelection();
      return;
    }

    if (step === 2) {
      const grid = document.createElement("div");
      grid.className = "tour-two-col";

      const left = document.createElement("div");
      left.className = "tour-stack";
      mountNode("canvas-panel-head", left);
      mountNode("canvas-frame", left);
      mountNode("canvas-brush-controls", left);

      const right = document.createElement("div");
      right.className = "tour-stack";
      mountNode("block-presets", right);
      mountNode("block-seg-strip", right);

      grid.append(left, right);
      bodyEl.appendChild(grid);
      return;
    }

    if (step === 3) {
      const grid = document.createElement("div");
      grid.className = "tour-two-col";

      const left = document.createElement("div");
      left.className = "tour-stack";
      const previewBox = document.createElement("div");
      previewBox.className = "tour-distort-preview";
      const lbl = document.createElement("div");
      lbl.className = "subblock__label";
      lbl.innerHTML = '<span>Live 28×28 model input</span><span class="mono">Distorted tensor</span>';
      distortMirrorCanvas = document.createElement("canvas");
      distortMirrorCanvas.width = 28;
      distortMirrorCanvas.height = 28;
      distortMirrorCanvas.className = "tour-distort-preview__canvas";
      previewBox.append(lbl, distortMirrorCanvas);
      left.appendChild(previewBox);
      mountNode("block-seg-strip", left);

      const right = document.createElement("div");
      right.className = "tour-stack";
      mountNode("block-distort", right);

      grid.append(left, right);
      bodyEl.appendChild(grid);
      renderDistortPreview();
      return;
    }

    if (step === 4) {
      const wrap = document.createElement("div");
      wrap.className = "tour-stack";
      const pillsSlot = document.createElement("div");
      pillsSlot.className = "tour-inline-pills";
      mountNode("xray-digit-pills", pillsSlot);
      wrap.appendChild(pillsSlot);
      mountNode("panel-duel", wrap);
      bodyEl.appendChild(wrap);
      return;
    }

    if (step === 5) {
      const wrap = document.createElement("div");
      wrap.className = "tour-stack";

      const pillsSlot = document.createElement("div");
      pillsSlot.className = "tour-inline-pills";
      mountNode("xray-digit-pills", pillsSlot);
      wrap.appendChild(pillsSlot);

      const strip = mountNode("decomp-strip", wrap);
      if (strip) {
        strip.querySelectorAll(".decomp-card").forEach((card, i) => {
          card.onclick = () => applyDecompStage(i, { manual: true });
        });
      }

      const spotlight = document.createElement("div");
      spotlight.className = "tour-decomp-spotlight";
      decompSpotlightCanvas = document.createElement("canvas");
      decompSpotlightCanvas.width = 28;
      decompSpotlightCanvas.height = 28;
      decompSpotlightCanvas.className = "tour-decomp-spotlight__canvas";

      const info = document.createElement("div");
      info.className = "tour-decomp-spotlight__info";
      info.innerHTML = `
        <div class="tour-decomp-spotlight__head">
          <span class="tour-step-pill mono" id="tour-decomp-badge">Stage 1 / 5</span>
          <h3 class="tour-decomp-spotlight__title" id="tour-decomp-title">Input (28×28)</h3>
        </div>
        <p class="tour-decomp-spotlight__desc" id="tour-decomp-desc"></p>
        <div class="tour-decomp-spotlight__actions">
          <button class="btn btn--sm" id="tour-decomp-prev" type="button">Prev stage</button>
          <button class="btn btn--sm btn--accent-soft" id="tour-decomp-play" type="button">Pause</button>
          <button class="btn btn--sm" id="tour-decomp-next" type="button">Next stage</button>
        </div>
      `;
      spotlight.append(decompSpotlightCanvas, info);
      wrap.appendChild(spotlight);

      const gridSlot = document.createElement("div");
      gridSlot.id = "tour-decomp-grid-slot";
      gridSlot.className = "tour-decomp-grid-slot";
      gridSlot.hidden = true;
      wrap.appendChild(gridSlot);

      bodyEl.appendChild(wrap);

      document.getElementById("tour-decomp-prev")?.addEventListener("click", () => {
        applyDecompStage(decompStage - 1, { manual: true });
      });
      document.getElementById("tour-decomp-next")?.addEventListener("click", () => {
        applyDecompStage(decompStage + 1, { manual: true });
      });
      document.getElementById("tour-decomp-play")?.addEventListener("click", () => {
        if (decompPlaying) {
          stopDecompAuto();
          applyDecompStage(decompStage);
        } else {
          startDecompAuto();
        }
      });

      decompStage = 0;
      if (deferAutoStart) {
        applyDecompStage(0);
      } else {
        startDecompAuto();
      }
      return;
    }

    if (step === 6) {
      const wrap = document.createElement("div");
      wrap.className = "tour-stack";

      const toolbar = document.createElement("div");
      toolbar.className = "tour-xray-toolbar";
      mountNode("xray-digit-pills", toolbar);
      mountNode("fashion-stage-controls", toolbar);
      wrap.appendChild(toolbar);

      mountNode("xray-specialist-note", wrap);
      mountNode("nn-graph-wrap", wrap);

      const traceCard = document.createElement("div");
      traceCard.id = "tour-xray-trace";
      traceCard.className = "tour-xray-trace";
      traceCard.innerHTML = `
        <div class="tour-trace-pills" id="tour-trace-pills"></div>
        <div class="tour-trace-detail">
          <canvas class="tour-trace-thumb" id="tour-trace-thumb" width="28" height="28"></canvas>
          <div class="tour-trace-copy">
            <div class="tour-trace-copy__head">
              <span class="nn-ins__swatch" id="tour-trace-swatch"></span>
              <span class="mono tour-trace-id" id="tour-trace-id"></span>
              <span class="nn-ins__act mono" id="tour-trace-act"></span>
              <strong class="tour-trace-title" id="tour-trace-title"></strong>
            </div>
            <div class="tour-trace-point"><span class="tour-trace-k mono">On your drawing:</span> <span id="tour-trace-fired"></span></div>
            <div class="tour-trace-point"><span class="tour-trace-k mono">Why it drove output:</span> <span id="tour-trace-why"></span></div>
          </div>
        </div>
        <div class="tour-trace-actions">
          <button class="btn btn--sm" id="tour-trace-prev" type="button">Prev layer</button>
          <button class="btn btn--sm btn--accent-soft" id="tour-trace-play" type="button">Pause</button>
          <button class="btn btn--sm" id="tour-trace-next" type="button">Next layer</button>
          <button class="btn btn--sm btn--ghost" id="tour-trace-inspect" type="button">Inspect full details</button>
        </div>
      `;
      wrap.appendChild(traceCard);
      bodyEl.appendChild(wrap);

      document.getElementById("tour-trace-prev")?.addEventListener("click", () => {
        renderTraceLayer(traceLayer - 1, { manual: true });
      });
      document.getElementById("tour-trace-next")?.addEventListener("click", () => {
        renderTraceLayer(traceLayer + 1, { manual: true });
      });
      document.getElementById("tour-trace-play")?.addEventListener("click", () => {
        if (tracePlaying) {
          stopTraceAuto();
          renderTraceLayer(traceLayer);
        } else {
          startTraceAuto();
        }
      });
      document.getElementById("tour-trace-inspect")?.addEventListener("click", () => {
        stopTraceAuto();
        if (traceData && traceData[traceLayer] && studio) {
          const item = traceData[traceLayer];
          studio.inspectNeuron(item.layerIdx, item.realIdx);
        }
      });

      traceLayer = 0;
      if (deferAutoStart) {
        renderTraceLayer(0);
      } else {
        startTraceAuto();
      }
      return;
    }

    if (step === 7) {
      const wrap = document.createElement("div");
      wrap.className = "tour-stack";
      const pillsSlot = document.createElement("div");
      pillsSlot.className = "tour-inline-pills";
      mountNode("xray-digit-pills", pillsSlot);
      wrap.appendChild(pillsSlot);
      mountNode("umap-block", wrap);
      bodyEl.appendChild(wrap);
      requestAnimationFrame(() => {
        if (studio) studio.renderUmap();
      });
      return;
    }

    if (step === 8) {
      const wrap = document.createElement("div");
      wrap.className = "tour-stack";
      mountNode("atlas-toolbar", wrap);
      mountNode("dual-atlas-grid", wrap);
      bodyEl.appendChild(wrap);
      if (studio) studio.renderAtlas();
    }
  }

  async function goToStep(step) {
    if (!active) return;
    const clamped = Math.max(1, Math.min(TOTAL_STEPS, step));

    if (clamped >= 3 && studio && !studio.getState().hasInk) {
      await ensureSampleLoadedIfEmpty();
    }

    if (studio && studio.getState().isFullscreen) {
      await studio.exitNnFullscreen();
    }
    if (studio && studio.getState().isUmapFullscreen && studio.exitUmapFullscreen) {
      await studio.exitUmapFullscreen();
    }

    const previousStep = currentStep;
    showPhaseInterstitial(clamped, {
      onCovered: () => {
        if (!active || currentStep !== previousStep) return;
        revealStep(clamped, { deferAutoStart: true });
      },
      onReveal: () => {
        if (!active || currentStep !== clamped) return;
        startStepAutoPlay(clamped);
      },
    });
  }

  function startStepAutoPlay(step) {
    if (step === 5) startDecompAuto();
    else if (step === 6) startTraceAuto();
  }

  function revealStep(step, { deferAutoStart = false } = {}) {
    clearStepTimers();
    if (currentStep === 6 && step !== 6 && studio) {
      studio.clearNeuronSelection();
    }

    // Clear onclick handlers attached to #decomp-strip cards
    const strip = document.getElementById("decomp-strip");
    if (strip) {
      strip.querySelectorAll(".decomp-card").forEach((card) => {
        card.onclick = null;
        card.classList.remove("is-active-stage", "is-revealed", "is-upcoming");
      });
    }

    distortMirrorCanvas = null;
    decompSpotlightCanvas = null;

    const wasStep7 = currentStep === 7;
    restoreAllNodes();
    if (wasStep7 && step !== 7 && studio) {
      requestAnimationFrame(() => studio.renderUmap());
    }
    currentStep = step;
    renderProgressAndHeader();
    buildStepBody(currentStep, { deferAutoStart });
    if (studio && studio.setLenisEnabled) studio.setLenisEnabled(true);
    if (studio && studio.syncScrollLayout) studio.syncScrollLayout({ resetTop: true });

    // Ensure occlusion map is fresh when entering Step 5
    if (currentStep === 5 && studio && studio.getState().hasInk) {
      studio.scheduleInference(true);
    }

    if (!deferAutoStart) {
      startStepAutoPlay(currentStep);
    }
  }

  // ---------------------------------------------------------------------------
  // Lifecycle: Start / Stop / Events
  // ---------------------------------------------------------------------------
  async function start(options = {}) {
    if (!shellEl) queryShellRefs();
    if (!shellEl || !studio) return;

    markSeenOnExit = options.markSeenOnExit !== false;
    active = true;
    currentStep = 1;

    document.body.classList.remove("intro-active");
    document.body.classList.add("tour-active");
    shellEl.hidden = false;
    if (studio) studio.setLenisEnabled(true);

    renderProgressAndHeader();
    buildStepBody(1, { deferAutoStart: true });
    if (studio && studio.syncScrollLayout) {
      studio.syncScrollLayout({ resetTop: true });
    } else {
      window.scrollTo({ top: 0, behavior: "auto" });
    }
    showPhaseInterstitial(1);
  }

  async function stop({ revealStudio = true, markSeen: shouldMark = true } = {}) {
    if (!active) return;
    active = false;
    clearStepTimers();
    hidePhaseInterstitial({ immediate: true, triggerReveal: false });

    if (studio && studio.getState().isFullscreen) {
      await studio.exitNnFullscreen();
    }
    if (studio && studio.getState().isUmapFullscreen && studio.exitUmapFullscreen) {
      await studio.exitUmapFullscreen();
    }
    if (studio) {
      studio.clearNeuronSelection();
    }

    const strip = document.getElementById("decomp-strip");
    if (strip) {
      strip.querySelectorAll(".decomp-card").forEach((card) => {
        card.onclick = null;
        card.classList.remove("is-active-stage", "is-revealed", "is-upcoming");
      });
    }

    distortMirrorCanvas = null;
    decompSpotlightCanvas = null;
    const wasStep7 = currentStep === 7;
    restoreAllNodes();
    if (wasStep7 && studio) {
      requestAnimationFrame(() => studio.renderUmap());
    }

    if (shellEl) shellEl.hidden = true;
    document.body.classList.remove("tour-active");

    if (shouldMark && markSeenOnExit) {
      markSeen();
    }

    if (revealStudio && studio) {
      studio.setLenisEnabled(true);
      if (studio.syncScrollLayout) studio.syncScrollLayout({ resetTop: true });
      studio.revealFullStudio();
    }
  }

  function bindGlobalEvents() {
    prevBtn?.addEventListener("click", () => {
      if (currentStep > 1) goToStep(currentStep - 1);
    });

    nextBtn?.addEventListener("click", () => {
      if (currentStep >= TOTAL_STEPS) {
        stop({ revealStudio: true, markSeen: true });
      } else {
        goToStep(currentStep + 1);
      }
    });

    skipBtn?.addEventListener("click", () => {
      stop({ revealStudio: true, markSeen: true });
    });

    topbarSkipBtn?.addEventListener("click", () => {
      stop({ revealStudio: true, markSeen: true });
    });

    interstitialBtn?.addEventListener("click", (e) => {
      e.stopPropagation();
      if (interstitialVisible) {
        hidePhaseInterstitial({ immediate: false, triggerReveal: true });
      }
    });

    const IGNORED_INTERSTITIAL_KEYS = new Set([
      "Shift",
      "Control",
      "Alt",
      "Meta",
      "CapsLock",
      "NumLock",
      "ScrollLock",
      "Dead",
      "OS",
      "Fn",
      "AltGraph",
    ]);

    window.addEventListener(
      "keydown",
      (e) => {
        if (!active) return;
        if (interstitialVisible) {
          if (e.repeat || IGNORED_INTERSTITIAL_KEYS.has(e.key)) return;
          e.preventDefault();
          e.stopPropagation();
          hidePhaseInterstitial({ immediate: false, triggerReveal: true });
          return;
        }
        if (e.altKey || e.ctrlKey || e.metaKey) return;
        if (studio && studio.getState().isFullscreen) return;

        const tag = document.activeElement ? document.activeElement.tagName : "";
        if (
          document.activeElement &&
          (document.activeElement.id === "nn-graph-canvas" ||
            tag === "INPUT" ||
            tag === "TEXTAREA" ||
            tag === "SELECT")
        ) {
          return;
        }

        if (e.key === "ArrowRight") {
          e.preventDefault();
          if (currentStep < TOTAL_STEPS) goToStep(currentStep + 1);
        } else if (e.key === "ArrowLeft") {
          e.preventDefault();
          if (currentStep > 1) goToStep(currentStep - 1);
        }
      },
      true
    );

    // Reactive updates from app.js
    window.addEventListener("featurescope:inference", () => {
      if (!active) return;
      renderProgressAndHeader();
      if (currentStep === 3) renderDistortPreview();
      if (currentStep === 5) applyDecompStage(decompStage);
      if (currentStep === 6) renderTraceLayer(traceLayer);
      if (currentStep === 7 && studio) requestAnimationFrame(() => studio.renderUmap());
    });

    window.addEventListener("featurescope:occlusion", () => {
      if (!active || currentStep !== 5) return;
      const spec = getDecompStageSpecs()[decompStage];
      if (spec && spec.canvasId === "occlusion-canvas") {
        syncMirrorCanvas(decompSpotlightCanvas, "occlusion-canvas");
      }
    });

    window.addEventListener("featurescope:modechange", () => {
      if (!active) return;
      renderProgressAndHeader();
      if (currentStep === 1) syncDatasetCardsSelection();
      if (currentStep === 5) applyDecompStage(decompStage);
      if (currentStep === 6) {
        traceLayer = 0;
        renderTraceLayer(0);
      }
      if (currentStep === 7 && studio) requestAnimationFrame(() => studio.renderUmap());
      if (currentStep === 8 && studio) studio.renderAtlas();
      if (studio && studio.syncScrollLayout) studio.syncScrollLayout();
    });

    window.addEventListener("featurescope:stagechange", () => {
      if (!active || currentStep !== 6) return;
      renderTraceLayer(traceLayer);
    });

    window.addEventListener("featurescope:atlasready", () => {
      if (!active) return;
      if (currentStep === 6) renderTraceLayer(traceLayer);
      if (currentStep === 7 && studio) requestAnimationFrame(() => studio.renderUmap());
      if (currentStep === 8 && studio) studio.renderAtlas();
      if (studio && studio.syncScrollLayout) studio.syncScrollLayout();
    });

    window.addEventListener("featurescope:neuronselect", (e) => {
      if (!active || currentStep !== 6 || isProgrammaticNeuronSelect) return;
      const sel = e.detail && e.detail.selection;
      if (sel) stopTraceAuto();
    });
  }

  function init(studioApi) {
    studio = studioApi;
    queryShellRefs();
    bindGlobalEvents();
  }

  root.FeatureScopeTour = {
    init,
    start,
    stop,
    shouldAutoStart,
    isActive: () => active,
  };
})(window);

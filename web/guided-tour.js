/* FeatureScope — Kinetic 5-Phase Guided Presentation
 * Runs after the 3D WebGL dataset tunnel intro on first visit (or via "Guided tour").
 * Reparents live studio DOM nodes into a responsive card using Comment placeholders,
 * then restores every node cleanly to its original DOM home when exiting to the full studio.
 */
(function (root) {
  const STORAGE_KEY = "featurescope_tour_done_v1";
  const TOTAL_STEPS = 5;

  const CHAPTER_LABELS = {
    1: "1. Concept",
    2: "2. Draw & Duel",
    3: "3. AI Brain",
    4: "4. 3D Map",
    5: "5. Mistakes",
  };

  let studio = null;
  let active = false;
  let currentStep = 1;
  let markSeenOnExit = true;

  // Placeholder DOM portal map: Element -> Comment placeholder
  const mountedHomes = new Map();

  // Phase 3 (Synchronized Decomposition + X-Ray L->R trace) state
  let traceData = null;
  let traceLayer = 0; // 0..5
  let traceAutoTimer = null;
  let tracePlaying = false;
  let isProgrammaticNeuronSelect = false;

  // Phase 1: Dataset comparison & class-examples cache
  const DATASET_CARDS = {
    digits: {
      title: "Digits · MNIST",
      beginnerMeta: "10 handwritten digits (0–9) · Simple AI vs. Hardened AI",
      techMeta: "10 classes (0–9) · 28×28 handwritten digits · BaselineCNN vs. HardenedCNN",
      cta: "Start with Digits →",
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
      beginnerMeta: "10 clothing items (T-shirt to Boot) · Simple AI vs. Smart Cascade AI",
      techMeta: "10 classes · 28×28 apparel silhouettes · BaseLineFashionCNN vs. Hardened Fashion Cascade",
      cta: "Start with Fashion →",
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
  let stingBannerEl = null;
  let stingTimer = null;

  const STING_LABELS = {
    1: "01 / 05 · Concept & datasets",
    2: "02 / 05 · Draw, tilt & duel",
    3: "03 / 05 · X-ray scan · Inside the AI brain",
    4: "04 / 05 · 3D memory subspace",
    5: "05 / 05 · Error atlas · High-confidence mistakes",
  };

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
    stingBannerEl = document.getElementById("tour-sting-banner");
  }

  function playPhaseSting(fromStep, toStep) {
    if (studio && typeof studio.triggerAmbientSting === "function") {
      studio.triggerAmbientSting(fromStep, toStep);
    }
    if (stingTimer) {
      clearTimeout(stingTimer);
      stingTimer = null;
    }
    const isReticle = toStep === 5;
    if (cardEl) {
      cardEl.classList.remove("is-sting-flash", "is-sting-reticle");
      void cardEl.offsetWidth;
      cardEl.classList.add(isReticle ? "is-sting-reticle" : "is-sting-flash");
    }
    if (stingBannerEl) {
      stingBannerEl.textContent = STING_LABELS[toStep] || "";
      stingBannerEl.classList.toggle("is-reticle", isReticle);
      stingBannerEl.classList.add("is-visible");
    }
    stingTimer = setTimeout(() => {
      if (cardEl) cardEl.classList.remove("is-sting-flash", "is-sting-reticle");
      if (stingBannerEl) stingBannerEl.classList.remove("is-visible");
      stingTimer = null;
    }, 680);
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

  function isBeginnerMode() {
    if (studio && typeof studio.getUiComplexity === "function") {
      return studio.getUiComplexity() === "beginner";
    }
    return true;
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
  function stopTraceAuto() {
    if (traceAutoTimer) {
      clearInterval(traceAutoTimer);
      traceAutoTimer = null;
    }
    tracePlaying = false;
  }

  function clearStepTimers() {
    stopTraceAuto();
  }

  // ---------------------------------------------------------------------------
  // Ensure Sample Exists Before Moving Past Step 1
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
  // Step Metadata & Labeled Chapter Progress
  // ---------------------------------------------------------------------------
  function getStepMeta(step) {
    const st = studio ? studio.getState() : { activeMode: "digits" };
    const isFashion = st.activeMode === "fashion";
    const beginner = isBeginnerMode();
    const baseName = beginner ? "Simple AI" : isFashion ? "BaseLineFashionCNN" : "BaselineCNN";
    const hardName = beginner
      ? isFashion
        ? "Smart Cascade AI"
        : "Hardened AI"
      : isFashion
        ? "Hardened Fashion Cascade"
        : "HardenedCNN";

    const metas = {
      1: {
        title: "What FeatureScope does — pick a dataset",
        desc: beginner
          ? "See how two AIs read your drawing and open up the layers inside the network's brain. Click either card below to jump straight in."
          : "Compare 10-class MNIST digits (BaselineCNN vs. HardenedCNN) and Fashion-MNIST apparel (TinyVGG vs. Weighted Cascade). Click either card to launch.",
      },
      2: {
        title: isFashion
          ? "Sketch, stress-test & watch both AIs duel"
          : "Draw, distort & watch both AIs duel",
        desc: beginner
          ? `Draw on the left, test messy angles or thickness with the sliders, and watch ${baseName} vs. ${hardName} guess live on the right.`
          : `Sketch or pick a sample on the left, apply affine/stroke distortions, and watch ${baseName} duel ${hardName} in real time.`,
      },
      3: {
        title: "Inside the AI brain: layers + live X-ray",
        desc: beginner
          ? "Follow your drawing from raw pixels → edges → shapes → parts → final answer, synced live with the strongest neurons."
          : "Trace how your input decomposes across Conv1–Conv3, 49-patch occlusion, and all six layers of the interactive network X-ray.",
      },
      4: {
        title: isFashion ? "3D AI memory map (1,000 garments)" : "3D AI memory map (1,000 digits)",
        desc: beginner
          ? "Every thumbnail is a real test example. Similar shapes cluster together — the glowing blue tile shows where your drawing landed."
          : "Orbit the 1,000-image 3D Parametric UMAP projection (100/class) and inspect where your live embedding lands.",
      },
      5: {
        title: "Where AI gets fooled",
        desc: beginner
          ? `Compare real test mistakes made by ${baseName} vs. ${hardName}. Click any cell or image to see what tricked the model.`
          : `Inspect the dual 10×10 confusion matrices and highest-confidence mistakes across 10,000 test items.`,
      },
    };
    return metas[step] || metas[1];
  }

  function renderProgressAndHeader() {
    if (!cardEl) return;
    const st = studio
      ? studio.getState()
      : { activeMode: "digits", hasInk: false, segmentedCount: 0, cfg: { itemSingular: "digit", itemPlural: "digits" } };
    const isFashion = st.activeMode === "fashion";
    const meta = getStepMeta(currentStep);

    cardEl.dataset.step = String(currentStep);
    stepPillEl.textContent = `0${currentStep} / 0${TOTAL_STEPS}`;
    modePillEl.textContent = isFashion ? "Fashion · Apparel" : "Digits · MNIST";
    titleEl.textContent = meta.title;
    descEl.textContent = meta.desc;

    if (progressEl) {
      progressEl.innerHTML = "";
      for (let s = 1; s <= TOTAL_STEPS; s++) {
        const dot = document.createElement("button");
        dot.type = "button";
        dot.className = `tour-progress__step${s === currentStep ? " is-active" : s < currentStep ? " is-done" : ""}`;
        dot.textContent = CHAPTER_LABELS[s] || `Phase ${s}`;
        dot.title = `${CHAPTER_LABELS[s]}: ${getStepMeta(s).title}`;
        dot.setAttribute("aria-label", `Go to ${CHAPTER_LABELS[s]}`);
        dot.addEventListener("click", () => goToStep(s));
        progressEl.appendChild(dot);
      }
    }

    prevBtn.disabled = currentStep <= 1;
    nextBtn.textContent = currentStep >= TOTAL_STEPS ? "Open full studio" : "Next →";

    if (currentStep === 1) {
      footHintEl.textContent = "Click a dataset card button to start in 1 click";
    } else if (currentStep === 2) {
      footHintEl.textContent = st.hasInk
        ? `Live · ${st.segmentedCount} ${st.segmentedCount === 1 ? st.cfg.itemSingular : st.cfg.itemPlural} framed`
        : "Draw, pick a preset, or try the 1-click challenge";
    } else if (currentStep === 3) {
      footHintEl.textContent = "Click any top stage card or neuron · Full screen shows all units";
    } else if (currentStep === 4) {
      footHintEl.textContent = "Drag to orbit · Scroll to zoom · Toggle 3D/2D or Images/Dots";
    } else if (currentStep === 5) {
      footHintEl.textContent = "Click any matrix cell to filter mistakes";
    } else {
      footHintEl.textContent = "";
    }
  }

  // ---------------------------------------------------------------------------
  // Phase 3: Synchronized 5-Stage Strip + Left-to-Right X-Ray Trace
  // ---------------------------------------------------------------------------
  function syncPhase3StageHighlight(layerIdx) {
    // Map X-ray layers 0..5 onto 5-stage decomposition cards 0..4 (layer 4 FC1 & 5 Output map to stage 4 Key Spot)
    const stageIdx = Math.max(0, Math.min(4, layerIdx));
    const strip = document.getElementById("decomp-strip");
    if (strip) {
      strip.querySelectorAll(".decomp-card").forEach((card, i) => {
        card.classList.toggle("is-active-stage", i === stageIdx);
        card.classList.toggle("is-revealed", i <= stageIdx);
        card.classList.toggle("is-upcoming", i > stageIdx);
      });
    }
    const syncBar = document.getElementById("tour-brain-sync");
    if (syncBar) {
      syncBar.querySelectorAll(".tour-brain-sync__node").forEach((node, i) => {
        node.classList.toggle("is-active", i === stageIdx);
        node.classList.toggle("is-done", i < stageIdx);
      });
    }
  }

  function renderTraceLayer(layerIdx, { manual = false } = {}) {
    if (manual) stopTraceAuto();
    traceData = studio ? studio.computeActiveNeuronTrace() : null;
    const traceCard = document.getElementById("tour-xray-trace");
    if (!traceCard) return;

    if (!traceData || traceData.length === 0) {
      traceCard.innerHTML =
        '<div class="empty-note mono">Draw or pick a sample to trace active neurons left to right.</div>';
      return;
    }

    traceLayer = Math.max(0, Math.min(traceData.length - 1, layerIdx));
    const item = traceData[traceLayer];
    syncPhase3StageHighlight(traceLayer);

    if (studio && !studio.getState().isInspectorOpen) {
      isProgrammaticNeuronSelect = true;
      studio.highlightNeuronSilent(item.layerIdx, item.realIdx);
      isProgrammaticNeuronSelect = false;
    }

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
      if (!active || currentStep !== 3) {
        stopTraceAuto();
        return;
      }
      if (traceLayer >= 5) {
        stopTraceAuto();
        renderTraceLayer(5);
        return;
      }
      renderTraceLayer(traceLayer + 1);
    }, 2400);
  }

  // ---------------------------------------------------------------------------
  // Step Rendering (Mount Live Elements into 5-Phase Tour Card)
  // ---------------------------------------------------------------------------
  function buildStepBody(step) {
    bodyEl.innerHTML = "";

    // PHASE 1: Concept + Dataset Chooser (1-click launch)
    if (step === 1) {
      const conceptStrip = document.createElement("div");
      conceptStrip.className = "tour-concept-strip";
      conceptStrip.innerHTML = `
        <div class="tour-concept-step">
          <span class="tour-concept-num mono">1</span>
          <div class="tour-concept-text">
            <strong>Draw or pick</strong>
            <span>Sketch a digit or garment (or pick a real test example).</span>
          </div>
        </div>
        <div class="tour-concept-step">
          <span class="tour-concept-num mono">2</span>
          <div class="tour-concept-text">
            <strong>Two AIs duel</strong>
            <span>See a simple AI vs. a hardened AI try to recognize it live.</span>
          </div>
        </div>
        <div class="tour-concept-step">
          <span class="tour-concept-num mono">3</span>
          <div class="tour-concept-text">
            <strong>Look inside the brain</strong>
            <span>Trace edges, parts, and neurons to see why the AI guessed that.</span>
          </div>
        </div>
      `;
      bodyEl.appendChild(conceptStrip);

      const grid = document.createElement("div");
      grid.className = "tour-ds-grid";
      grid.setAttribute("role", "radiogroup");
      grid.setAttribute("aria-label", "Choose dataset");

      const beginner = isBeginnerMode();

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
        metaEl.textContent = beginner ? cfg.beginnerMeta : cfg.techMeta;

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

        const ctaBtn = document.createElement("button");
        ctaBtn.type = "button";
        ctaBtn.className = "btn btn--sm btn--primary tour-ds-cta";
        ctaBtn.textContent = cfg.cta;
        ctaBtn.addEventListener("click", (e) => {
          e.stopPropagation();
          if (studio) studio.switchMode(mode);
          goToStep(2);
        });

        const selectDataset = () => {
          if (studio) studio.switchMode(mode);
          syncDatasetCardsSelection();
        };

        card.addEventListener("click", selectDataset);
        card.addEventListener("keydown", (e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            e.stopPropagation();
            if (studio) studio.switchMode(mode);
            goToStep(2);
          }
        });

        card.append(head, metaEl, samplesGrid, ctaBtn);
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

    // PHASE 2: Merged Canvas + Stress-Test + Live Model Duel
    if (step === 2) {
      const grid = document.createElement("div");
      grid.className = "tour-two-col";

      const left = document.createElement("div");
      left.className = "tour-stack";
      mountNode("canvas-panel-head", left);
      mountNode("canvas-frame", left);
      mountNode("canvas-brush-controls", left);
      mountNode("block-presets", left);
      mountNode("block-seg-strip", left);
      mountNode("block-distort", left);

      const right = document.createElement("div");
      right.className = "tour-stack";
      const isFashion = studio ? studio.getState().activeMode === "fashion" : false;
      const ahaBar = document.createElement("div");
      ahaBar.className = "tour-aha-bar";
      ahaBar.innerHTML = `
        <div class="tour-aha-copy">
          <strong>${isFashion ? "Try a tricky garment" : "See why Hardened AI wins"}</strong>
          <div>${isFashion ? "Load a real Shirt/Coat example and watch the Specialist gate." : "Watch a tilted 7 break Simple AI while Hardened AI holds steady."}</div>
        </div>
        <button class="btn btn--sm btn--accent-soft" id="tour-aha-btn" type="button">
          ${isFashion ? "⚡ Try tricky garment" : "⚡ Watch tilt break Simple AI"}
        </button>
      `;
      right.appendChild(ahaBar);
      mountNode("panel-duel", right);
      mountNode("duel-probs-wrap", right);

      grid.append(left, right);
      bodyEl.appendChild(grid);

      document.getElementById("tour-aha-btn")?.addEventListener("click", () => {
        if (studio && typeof studio.animateDistortionDemo === "function") {
          studio.animateDistortionDemo();
        }
      });
      return;
    }

    // PHASE 3: Merged 5-Stage Decomposition + Neural Network X-Ray + Optional Filter Drawer
    if (step === 3) {
      const wrap = document.createElement("div");
      wrap.className = "tour-stack";

      const toolbar = document.createElement("div");
      toolbar.className = "tour-xray-toolbar";
      mountNode("xray-digit-pills", toolbar);
      mountNode("fashion-stage-controls", toolbar);
      wrap.appendChild(toolbar);

      mountNode("xray-specialist-note", wrap);

      const strip = mountNode("decomp-strip", wrap);
      if (strip) {
        strip.querySelectorAll(".decomp-card").forEach((card, i) => {
          card.onclick = () => renderTraceLayer(i, { manual: true });
        });
      }

      const syncTrack = document.createElement("div");
      syncTrack.id = "tour-brain-sync";
      syncTrack.className = "tour-brain-sync";
      syncTrack.setAttribute("aria-hidden", "true");
      syncTrack.innerHTML = '<div class="tour-brain-sync__node"></div>'.repeat(5);
      wrap.appendChild(syncTrack);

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

      const mapsDrawer = document.createElement("details");
      mapsDrawer.className = "tour-maps-drawer";
      const summary = document.createElement("summary");
      summary.textContent = "Inspect top-8 filter maps (Layers 1–3)";
      const mapsGrid = document.createElement("div");
      mapsGrid.className = "xray-maps-row";
      mountNode("conv1-grid-block", mapsGrid);
      mountNode("conv2-grid-block", mapsGrid);
      mountNode("conv3-grid-block", mapsGrid);
      mapsDrawer.append(summary, mapsGrid);
      wrap.appendChild(mapsDrawer);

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
      startTraceAuto();
      return;
    }

    // PHASE 4: 3D AI Memory Map (auto-orbiting 1,000-image UMAP)
    if (step === 4) {
      const wrap = document.createElement("div");
      wrap.className = "tour-stack";
      const callout = document.createElement("div");
      callout.className = "tour-umap-callout";
      callout.textContent =
        "Similar shapes cluster together in 3D space — the glowing blue tile shows exactly where your drawing landed.";
      wrap.appendChild(callout);

      const pillsSlot = document.createElement("div");
      pillsSlot.className = "tour-inline-pills";
      mountNode("xray-digit-pills", pillsSlot);
      wrap.appendChild(pillsSlot);
      mountNode("umap-block", wrap);
      bodyEl.appendChild(wrap);
      requestAnimationFrame(() => {
        if (studio) {
          studio.renderUmap();
          if (typeof studio.setUmapAutoSpin === "function") {
            studio.setUmapAutoSpin(true);
          }
        }
      });
      return;
    }

    // PHASE 5: Compact Error Atlas
    if (step === 5) {
      const wrap = document.createElement("div");
      wrap.className = "tour-stack";
      mountNode("atlas-toolbar", wrap);
      mountNode("dual-atlas-grid", wrap);
      bodyEl.appendChild(wrap);
      if (studio) studio.renderAtlas();
    }
  }

  function animateStepTransition(direction) {
    if (!bodyEl || typeof window.gsap === "undefined") return;
    if (currentStep === 5) {
      window.gsap.fromTo(
        bodyEl,
        { opacity: 0 },
        { opacity: 1, duration: 0.18, ease: "power2.out", clearProps: "opacity" }
      );
      return;
    }
    const dx = direction < 0 ? -18 : 18;
    window.gsap.fromTo(
      bodyEl,
      { opacity: 0, x: dx },
      { opacity: 1, x: 0, duration: 0.24, ease: "power2.out", clearProps: "transform,opacity" }
    );
  }

  async function goToStep(step) {
    if (!active) return;
    const prevStep = currentStep;
    const clamped = Math.max(1, Math.min(TOTAL_STEPS, step));
    const direction = clamped >= currentStep ? 1 : -1;

    if (clamped >= 2 && studio && !studio.getState().hasInk) {
      await ensureSampleLoadedIfEmpty();
    }

    if (studio && studio.getState().isFullscreen) {
      await studio.exitNnFullscreen();
    }
    if (studio && studio.getState().isUmapFullscreen && studio.exitUmapFullscreen) {
      await studio.exitUmapFullscreen();
    }

    revealStep(clamped);
    animateStepTransition(direction);
    if (prevStep !== clamped) {
      playPhaseSting(prevStep, clamped);
    }
  }

  function revealStep(step) {
    clearStepTimers();
    if (currentStep === 3 && step !== 3 && studio) {
      studio.clearNeuronSelection();
    }
    if (currentStep === 4 && step !== 4 && studio && typeof studio.setUmapAutoSpin === "function") {
      studio.setUmapAutoSpin(false);
    }

    const strip = document.getElementById("decomp-strip");
    if (strip) {
      strip.querySelectorAll(".decomp-card").forEach((card) => {
        card.onclick = null;
        card.classList.remove("is-active-stage", "is-revealed", "is-upcoming");
      });
    }

    const wasStep4 = currentStep === 4;
    restoreAllNodes();
    if (wasStep4 && step !== 4 && studio) {
      requestAnimationFrame(() => studio.renderUmap());
    }
    currentStep = step;
    if (studio && typeof studio.setAmbientContext === "function") {
      studio.setAmbientContext(`tour-${step}`);
    }
    renderProgressAndHeader();
    buildStepBody(currentStep);
    if (studio && studio.setLenisEnabled) studio.setLenisEnabled(true);
    if (studio && studio.syncScrollLayout) studio.syncScrollLayout({ resetTop: true });

    if (currentStep === 3 && studio && studio.getState().hasInk) {
      studio.scheduleInference(true);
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
    buildStepBody(1);
    if (studio && typeof studio.setAmbientContext === "function") {
      studio.setAmbientContext("tour-1");
    }
    if (studio && studio.syncScrollLayout) {
      studio.syncScrollLayout({ resetTop: true });
    } else {
      window.scrollTo({ top: 0, behavior: "auto" });
    }
  }

  async function stop({ revealStudio = true, markSeen: shouldMark = true } = {}) {
    if (!active) return;
    active = false;
    clearStepTimers();

    if (studio && studio.getState().isFullscreen) {
      await studio.exitNnFullscreen();
    }
    if (studio && studio.getState().isUmapFullscreen && studio.exitUmapFullscreen) {
      await studio.exitUmapFullscreen();
    }
    if (studio && typeof studio.setUmapAutoSpin === "function") {
      studio.setUmapAutoSpin(false);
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

    const wasStep4 = currentStep === 4;
    restoreAllNodes();
    if (wasStep4 && studio) {
      requestAnimationFrame(() => studio.renderUmap());
    }

    if (shellEl) shellEl.hidden = true;
    document.body.classList.remove("tour-active");
    if (stingTimer) {
      clearTimeout(stingTimer);
      stingTimer = null;
    }
    if (stingBannerEl) stingBannerEl.classList.remove("is-visible");
    if (studio && typeof studio.setAmbientContext === "function") {
      studio.setAmbientContext("studio");
    }

    if (shouldMark && markSeenOnExit) {
      markSeen();
    }

    if (revealStudio && studio) {
      if (typeof studio.setLeftDrawerTab === "function") studio.setLeftDrawerTab("samples");
      if (typeof studio.setStudioTab === "function") studio.setStudioTab("xray");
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

    window.addEventListener(
      "keydown",
      (e) => {
        if (!active) return;
        if (e.altKey || e.ctrlKey || e.metaKey) return;
        if (studio && (studio.getState().isFullscreen || studio.getState().isUmapFullscreen)) return;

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
      if (currentStep === 3) renderTraceLayer(traceLayer);
      if (currentStep === 4 && studio) requestAnimationFrame(() => studio.renderUmap());
    });

    window.addEventListener("featurescope:modechange", () => {
      if (!active) return;
      renderProgressAndHeader();
      if (currentStep === 1) syncDatasetCardsSelection();
      if (currentStep === 3) {
        traceLayer = 0;
        renderTraceLayer(0);
      }
      if (currentStep === 4 && studio) requestAnimationFrame(() => studio.renderUmap());
      if (currentStep === 5 && studio) studio.renderAtlas();
      if (studio && studio.syncScrollLayout) studio.syncScrollLayout();
    });

    window.addEventListener("featurescope:complexitychange", () => {
      if (!active) return;
      renderProgressAndHeader();
      if (currentStep === 1) {
        const beginner = isBeginnerMode();
        bodyEl?.querySelectorAll(".tour-ds-card[data-dataset-choice]").forEach((card) => {
          const mode = card.dataset.datasetChoice;
          const metaEl = card.querySelector(".tour-ds-meta");
          if (metaEl && DATASET_CARDS[mode]) {
            metaEl.textContent = beginner ? DATASET_CARDS[mode].beginnerMeta : DATASET_CARDS[mode].techMeta;
          }
        });
      }
      if (currentStep === 3) renderTraceLayer(traceLayer);
    });

    window.addEventListener("featurescope:stagechange", () => {
      if (!active || currentStep !== 3) return;
      renderTraceLayer(traceLayer);
    });

    window.addEventListener("featurescope:atlasready", () => {
      if (!active) return;
      if (currentStep === 3) renderTraceLayer(traceLayer);
      if (currentStep === 4 && studio) requestAnimationFrame(() => studio.renderUmap());
      if (currentStep === 5 && studio) studio.renderAtlas();
      if (studio && studio.syncScrollLayout) studio.syncScrollLayout();
    });

    window.addEventListener("featurescope:neuronselect", (e) => {
      if (!active || currentStep !== 3 || isProgrammaticNeuronSelect) return;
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

/* FeatureScope — Ego-Centric High-D Similarity Radar & High-D Neighbor Engine
 * Computes exact cosine similarities in true 64-d (Digits) / 256-d (Fashion) embedding space
 * against 1,000 real test samples (100/class) with zero 2D/3D projection distortion.
 */
(function (global) {
  "use strict";

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function decodeBase64Int8(b64) {
    if (!b64) return null;
    const bin = atob(b64);
    const len = bin.length;
    const out = new Int8Array(len);
    for (let i = 0; i < len; i++) {
      const u = bin.charCodeAt(i);
      out[i] = u >= 128 ? u - 256 : u;
    }
    return out;
  }

  function ensureDecodedEmbeddings(meta) {
    if (!meta || !meta.emb_dim || !meta.emb_i8_b64) return false;
    if (!meta._embI8) {
      meta._embI8 = decodeBase64Int8(meta.emb_i8_b64);
    }
    if (!meta._centI8 && meta.centroids_i8_b64) {
      meta._centI8 = decodeBase64Int8(meta.centroids_i8_b64);
    }
    return Boolean(meta._embI8 && meta._embI8.length >= meta.count * meta.emb_dim);
  }

  /**
   * Compute exact cosine similarities between a live embedding vector (64-d or 256-d)
   * and all 1,000 dense UMAP test samples + 10 class centroids.
   */
  function computeHighDSimilarities(liveEmbedding, meta, topKGlobal = 6, perClassCap = 6) {
    if (!liveEmbedding || !meta || !ensureDecodedEmbeddings(meta)) return null;
    const dim = Number(meta.emb_dim);
    if (liveEmbedding.length < dim) return null;

    // L2-normalize the live embedding
    let normSq = 0;
    for (let d = 0; d < dim; d++) {
      const v = liveEmbedding[d];
      normSq += v * v;
    }
    const norm = Math.sqrt(normSq);
    if (norm < 1e-8) return null;

    const invNorm = 1.0 / norm;
    const q = new Float32Array(dim);
    for (let d = 0; d < dim; d++) {
      q[d] = liveEmbedding[d] * invNorm;
    }

    const scale = 1.0 / 127.0;

    // 1. Class centroids
    const centroidSims = new Float32Array(10);
    const centI8 = meta._centI8;
    if (centI8 && centI8.length >= 10 * dim) {
      for (let c = 0; c < 10; c++) {
        let dot = 0;
        const off = c * dim;
        for (let d = 0; d < dim; d++) {
          dot += q[d] * centI8[off + d];
        }
        centroidSims[c] = clamp(dot * scale, -1, 1);
      }
    }

    // 2. All 1,000 dense samples
    const count = Number(meta.count || 0);
    const embI8 = meta._embI8;
    const sampleSims = new Float32Array(count);
    const perClassBuckets = Array.from({ length: 10 }, () => []);

    for (let i = 0; i < count; i++) {
      let dot = 0;
      const off = i * dim;
      for (let d = 0; d < dim; d++) {
        dot += q[d] * embI8[off + d];
      }
      const sim = clamp(dot * scale, -1, 1);
      sampleSims[i] = sim;
      const t = meta.t[i];
      if (t >= 0 && t < 10) {
        perClassBuckets[t].push(i);
      }
    }

    // Sort each class bucket by descending similarity and keep top perClassCap
    const perClassTop = new Array(10);
    const globalCandidates = [];

    for (let c = 0; c < 10; c++) {
      const bucket = perClassBuckets[c];
      bucket.sort((a, b) => sampleSims[b] - sampleSims[a]);
      const slice = bucket.slice(0, perClassCap).map((pos) => ({
        pos,
        idx: meta.idx[pos],
        t: meta.t[pos],
        p: meta.p[pos],
        col: meta.col[pos],
        row: meta.row[pos],
        sim: sampleSims[pos],
        x2: meta.x2[pos],
        y2: meta.y2[pos],
        x3: meta.x3[pos],
        y3: meta.y3[pos],
        z3: meta.z3[pos],
      }));
      perClassTop[c] = slice;
      for (let k = 0; k < Math.min(slice.length, topKGlobal); k++) {
        globalCandidates.push(slice[k]);
      }
    }

    globalCandidates.sort((a, b) => b.sim - a.sim);
    const topNeighbors = globalCandidates.slice(0, topKGlobal);

    // Top 3 classes by highest similarity (centroid + top-1 blend)
    const classRanks = Array.from({ length: 10 }, (_, c) => ({
      cls: c,
      score: 0.55 * (perClassTop[c][0] ? perClassTop[c][0].sim : centroidSims[c]) + 0.45 * centroidSims[c],
    })).sort((a, b) => b.score - a.score);

    return {
      dim,
      centroidSims,
      sampleSims,
      perClassTop,
      topNeighbors,
      topClasses: classRanks.slice(0, 3).map((r) => r.cls),
    };
  }

  function createSimilarityRadar(options) {
    const {
      canvas,
      statusEl,
      classColors,
      getClassName,
      onPickSample,
      onToggleFocusClass,
    } = options;

    const ctx = canvas ? canvas.getContext("2d") : null;
    let cssW = 560;
    let cssH = 420;
    let dpr = 1;

    let currentMode = "digits";
    let spriteMeta = null;
    let spriteImg = null;
    let liveThumb = null;
    let liveLabel = "";
    let livePred = -1;
    let simData = null;
    let focusedClasses = null; // null = all 10, Set<number> = isolated classes

    let hitSprites = [];
    let hitLabels = [];
    let hoveredSprite = null;
    let hoveredLabel = -1;

    function isClassFocused(cls) {
      if (!focusedClasses || focusedClasses.size === 0) return true;
      return focusedClasses.has(cls);
    }

    function updateStatus() {
      if (!statusEl) return;
      const dim = spriteMeta && spriteMeta.emb_dim ? spriteMeta.emb_dim : currentMode === "fashion" ? 256 : 64;
      const focusTag =
        focusedClasses && focusedClasses.size > 0
          ? ` · Focus: ${focusedClasses.size} class${focusedClasses.size === 1 ? "" : "es"}`
          : "";
      if (simData && simData.topNeighbors.length) {
        const best = simData.topNeighbors[0];
        const clsName = getClassName ? getClassName(best.t, currentMode) : String(best.t);
        const pct = Math.round(Math.max(0, best.sim) * 100);
        statusEl.textContent = `True ${dim}-d cosine radar · Closest: ${clsName} (${pct}%)${focusTag} · Click any image to load`;
      } else {
        statusEl.textContent = `True ${dim}-d cosine radar · Zero 3D distortion${focusTag} · Draw or pick a sample`;
      }
    }

    function setData({ mode, meta, image }) {
      currentMode = mode || "digits";
      spriteMeta = meta || null;
      spriteImg = image || null;
      hoveredSprite = null;
      updateStatus();
      render();
    }

    function setLiveResult({ thumbCanvas, label, pred, similarities }) {
      liveThumb = thumbCanvas || null;
      liveLabel = label || "";
      livePred = typeof pred === "number" ? pred : -1;
      simData = similarities || null;
      updateStatus();
      render();
    }

    function setFocusedClasses(classSet) {
      focusedClasses = classSet && classSet.size > 0 ? new Set(classSet) : null;
      updateStatus();
      render();
    }

    function resize() {
      if (!canvas) return;
      const rect = canvas.getBoundingClientRect();
      cssW = rect.width > 20 ? Math.round(rect.width) : 560;
      cssH = rect.height > 20 ? Math.round(rect.height) : 400;
      dpr = Math.min(Math.max(window.devicePixelRatio || 1, 1), 2.5);
      const pw = Math.round(cssW * dpr);
      const ph = Math.round(cssH * dpr);
      if (canvas.width !== pw || canvas.height !== ph) {
        canvas.width = pw;
        canvas.height = ph;
      }
      render();
    }

    function render() {
      if (!ctx) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, cssW, cssH);

      // Background
      ctx.fillStyle = "#0f0f10";
      ctx.fillRect(0, 0, cssW, cssH);

      hitSprites = [];
      hitLabels = [];

      const isFashion = currentMode === "fashion";
      const padBottom = 60;
      const padTop = 34;
      const padSide = isFashion ? 78 : 48;
      const availW = Math.max(120, cssW - padSide * 2);
      const availH = Math.max(120, cssH - padTop - padBottom);
      const maxR = Math.min(availW, availH) * 0.45;
      const cx = cssW * 0.5;
      const cy = padTop + availH * 0.5;
      const innerR = Math.max(24, maxR * 0.19);
      const minThumbR = innerR + 18;

      // Compute dynamic similarity bounds so radial spacing is crisp and informative
      let simMax = 0.98;
      let simMin = 0.0;
      if (simData && simData.topNeighbors.length) {
        let hi = -1;
        let lo = 1;
        for (let c = 0; c < 10; c++) {
          const list = simData.perClassTop[c] || [];
          for (let k = 0; k < list.length; k++) {
            if (list[k].sim > hi) hi = list[k].sim;
            if (list[k].sim < lo) lo = list[k].sim;
          }
        }
        simMax = Math.max(0.65, Math.min(1.0, hi + 0.03));
        simMin = Math.max(-0.2, Math.min(lo - 0.08, simMax - 0.55));
      }

      const simToRadius = (sim) => {
        const t = clamp((simMax - sim) / Math.max(0.15, simMax - simMin), 0, 1);
        return minThumbR + Math.pow(t, 0.85) * Math.max(16, maxR - minThumbR);
      };

      const sectorStep = (Math.PI * 2) / 10;
      const topSet = new Set(simData ? simData.topClasses : []);

      // 1. Sector wedges (subtle highlight for top-3 / focused classes)
      for (let c = 0; c < 10; c++) {
        const midAngle = -Math.PI / 2 + c * sectorStep;
        const a0 = midAngle - sectorStep * 0.5;
        const a1 = midAngle + sectorStep * 0.5;
        const focused = isClassFocused(c);
        const isTop = topSet.has(c);

        if (focused && (isTop || (focusedClasses && focusedClasses.has(c)))) {
          ctx.beginPath();
          ctx.moveTo(cx, cy);
          ctx.arc(cx, cy, maxR, a0, a1);
          ctx.closePath();
          ctx.fillStyle = (classColors[c] || "#47a8ff") + (c === livePred ? "18" : "0d");
          ctx.fill();
        }

        // Radial spoke divider
        ctx.beginPath();
        ctx.moveTo(cx + Math.cos(a0) * innerR, cy + Math.sin(a0) * innerR);
        ctx.lineTo(cx + Math.cos(a0) * maxR, cy + Math.sin(a0) * maxR);
        ctx.strokeStyle = "rgba(255, 255, 255, 0.06)";
        ctx.lineWidth = 1;
        ctx.stroke();
      }

      // 2. Concentric similarity rings
      const rings = [0.25, 0.5, 0.75, 1.0];
      ctx.font = '500 9.5px "IBM Plex Mono", monospace';
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      for (let rIdx = 0; rIdx < rings.length; rIdx++) {
        const frac = rings[rIdx];
        const rad = innerR + frac * (maxR - innerR);
        ctx.beginPath();
        ctx.arc(cx, cy, rad, 0, Math.PI * 2);
        ctx.strokeStyle = rIdx === rings.length - 1 ? "rgba(255, 255, 255, 0.14)" : "rgba(255, 255, 255, 0.07)";
        ctx.setLineDash(rIdx === rings.length - 1 ? [] : [3, 4]);
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.setLineDash([]);

        if (simData && rIdx < 3) {
          const ringSim = simMax - Math.pow(frac, 1 / 0.85) * (simMax - simMin);
          const pct = Math.round(clamp(ringSim, -1, 1) * 100);
          // Place ring tick cleanly on the upper-right spoke divider so it never hides behind 12-o'clock thumbnails
          const tickAngle = -Math.PI / 2 + sectorStep * 0.5;
          const tx = cx + Math.cos(tickAngle) * rad;
          const ty = cy + Math.sin(tickAngle) * rad;
          ctx.fillStyle = "rgba(161, 161, 166, 0.62)";
          ctx.textAlign = "center";
          ctx.fillText(`${pct}%`, tx, ty);
        }
      }

      // 3. Draw real test thumbnails in each sector
      const tileSize = Number((spriteMeta && spriteMeta.tile_size) || 28);
      const baseThumbSz = clamp(Math.round(maxR * 0.145), 16, 28);
      const topNeighborIdxSet = new Set(
        simData ? simData.topNeighbors.map((n) => n.pos) : []
      );

      // First pass: tethers from center to top-6 global nearest neighbors
      const drawnPositions = new Map();
      const maxPerSector = maxR > 145 ? 5 : 3;

      for (let c = 0; c < 10; c++) {
        const midAngle = -Math.PI / 2 + c * sectorStep;
        const focused = isClassFocused(c);
        const list =
          simData && simData.perClassTop[c]
            ? simData.perClassTop[c].slice(0, maxPerSector)
            : spriteMeta
              ? (() => {
                  const fallback = [];
                  for (let i = 0; i < spriteMeta.count && fallback.length < 3; i++) {
                    if (spriteMeta.t[i] === c) {
                      fallback.push({
                        pos: i,
                        idx: spriteMeta.idx[i],
                        t: c,
                        p: spriteMeta.p[i],
                        col: spriteMeta.col[i],
                        row: spriteMeta.row[i],
                        sim: 0.52 - fallback.length * 0.12,
                      });
                    }
                  }
                  return fallback;
                })()
              : [];

        const angleOffsets = [0, -0.26, 0.26, -0.15, 0.15, 0.34];
        for (let k = 0; k < list.length; k++) {
          const item = list[k];
          const r = simData
            ? simToRadius(item.sim)
            : innerR + (0.34 + k * 0.24) * (maxR - innerR);
          const ang = midAngle + (angleOffsets[k] || 0) * sectorStep;
          const sx = cx + Math.cos(ang) * r;
          const sy = cy + Math.sin(ang) * r;
          const isGlobalTop = topNeighborIdxSet.has(item.pos);
          const sz = isGlobalTop ? Math.round(baseThumbSz * 1.18) : k === 0 ? Math.round(baseThumbSz * 1.05) : baseThumbSz;
          drawnPositions.set(item.pos, { sx, sy, sz, item, focused, isGlobalTop });
        }
      }

      // Draw glowing radial tethers to top-6 true high-D neighbors
      if (simData && simData.topNeighbors.length) {
        for (let i = 0; i < simData.topNeighbors.length; i++) {
          const nb = simData.topNeighbors[i];
          const pt = drawnPositions.get(nb.pos);
          if (!pt) continue;
          const isHov = hoveredSprite && hoveredSprite.pos === nb.pos;
          ctx.save();
          ctx.beginPath();
          ctx.moveTo(cx, cy);
          ctx.lineTo(pt.sx, pt.sy);
          ctx.strokeStyle = isHov
            ? "#ffffff"
            : pt.focused
              ? (classColors[nb.t] || "#47a8ff") + (i === 0 ? "cc" : "66")
              : "rgba(255,255,255,0.08)";
          ctx.lineWidth = isHov ? 2.2 : i === 0 ? 1.8 : 1.15;
          ctx.stroke();
          ctx.restore();
        }
      }

      // Draw hovered tether even if not in top-6
      if (hoveredSprite) {
        const pt = drawnPositions.get(hoveredSprite.pos);
        if (pt) {
          ctx.save();
          ctx.beginPath();
          ctx.moveTo(cx, cy);
          ctx.lineTo(pt.sx, pt.sy);
          ctx.strokeStyle = "rgba(71, 168, 255, 0.9)";
          ctx.lineWidth = 1.8;
          ctx.setLineDash([4, 3]);
          ctx.stroke();
          ctx.restore();
        }
      }

      // Draw sprites back-to-front (unfocused first, then focused, then global top, then hovered)
      const allPts = Array.from(drawnPositions.values()).sort((a, b) => {
        const aHov = hoveredSprite && hoveredSprite.pos === a.item.pos ? 1 : 0;
        const bHov = hoveredSprite && hoveredSprite.pos === b.item.pos ? 1 : 0;
        if (aHov !== bHov) return aHov - bHov;
        if (a.focused !== b.focused) return a.focused ? 1 : -1;
        if (a.isGlobalTop !== b.isGlobalTop) return a.isGlobalTop ? 1 : -1;
        return a.item.sim - b.item.sim;
      });

      for (let i = 0; i < allPts.length; i++) {
        const pt = allPts[i];
        const { sx, sy, sz, item, focused, isGlobalTop } = pt;
        const isHov = hoveredSprite && hoveredSprite.pos === item.pos;
        const drawSz = isHov ? Math.round(sz * 1.28) : sz;
        const half = drawSz * 0.5;

        ctx.save();
        ctx.globalAlpha = isHov ? 1 : focused ? (isGlobalTop ? 1 : 0.88) : 0.14;

        ctx.fillStyle = "#0b0b0c";
        ctx.fillRect(sx - half, sy - half, drawSz, drawSz);

        if (spriteImg && spriteImg.complete && spriteImg.naturalWidth > 0) {
          ctx.imageSmoothingEnabled = false;
          ctx.drawImage(
            spriteImg,
            item.col * tileSize,
            item.row * tileSize,
            tileSize,
            tileSize,
            sx - half,
            sy - half,
            drawSz,
            drawSz
          );
        }

        const isMis = item.p !== item.t;
        ctx.strokeStyle = isHov
          ? "#ffffff"
          : isMis
            ? "#e5484d"
            : isGlobalTop
              ? "#47a8ff"
              : (classColors[item.t] || "#a1a1a6") + "cc";
        ctx.lineWidth = isHov ? 2.2 : isGlobalTop ? 1.8 : 1.1;
        ctx.strokeRect(sx - half + 0.5, sy - half + 0.5, drawSz - 1, drawSz - 1);
        ctx.restore();

        hitSprites.push({ x: sx - half, y: sy - half, w: drawSz, h: drawSz, sx, sy, item });
      }

      // 4. Outer class labels with live similarity readout
      const labelR = maxR + (isFashion ? 22 : 18);
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      for (let c = 0; c < 10; c++) {
        const midAngle = -Math.PI / 2 + c * sectorStep;
        const lx = cx + Math.cos(midAngle) * labelR;
        const ly = cy + Math.sin(midAngle) * labelR;
        const focused = isClassFocused(c);
        const isTop = topSet.has(c);
        const isHovLbl = hoveredLabel === c;
        const name = getClassName ? getClassName(c, currentMode) : String(c);
        const bestSim =
          simData && simData.perClassTop[c] && simData.perClassTop[c][0]
            ? Math.round(Math.max(0, simData.perClassTop[c][0].sim) * 100)
            : null;
        const text = bestSim !== null ? `${name} ${bestSim}%` : name;

        ctx.save();
        ctx.globalAlpha = focused || isHovLbl ? 1 : 0.3;
        ctx.font = `${isTop || isHovLbl ? "700" : "600"} ${isFashion ? 10.5 : 11.5}px "IBM Plex Mono", monospace`;
        const tw = Math.ceil(ctx.measureText(text).width) + 12;
        const th = 19;
        const bx = clamp(lx - tw * 0.5, 4, cssW - tw - 4);
        const by = clamp(ly - th * 0.5, 4, cssH - th - 36);

        ctx.fillStyle = isHovLbl || c === livePred ? "rgba(71, 168, 255, 0.22)" : "rgba(18, 18, 20, 0.92)";
        ctx.fillRect(bx, by, tw, th);
        ctx.strokeStyle =
          isHovLbl || c === livePred
            ? "#47a8ff"
            : (classColors[c] || "#a1a1a6") + (isTop ? "dd" : "66");
        ctx.lineWidth = isTop || isHovLbl ? 1.4 : 1;
        ctx.strokeRect(bx + 0.5, by + 0.5, tw - 1, th - 1);

        ctx.fillStyle = isTop || isHovLbl ? "#ffffff" : "#d0d0d5";
        ctx.fillText(text, bx + tw * 0.5, by + th * 0.5 + 0.5);
        ctx.restore();

        hitLabels.push({ x: bx, y: by, w: tw, h: th, cls: c });
      }

      // 5. Center reticle: user's live drawing
      ctx.save();
      ctx.beginPath();
      ctx.arc(cx, cy, innerR, 0, Math.PI * 2);
      ctx.fillStyle = "#121214";
      ctx.fill();
      ctx.strokeStyle = "#47a8ff";
      ctx.lineWidth = 2;
      ctx.stroke();

      if (liveThumb) {
        const imgSz = Math.round(innerR * 1.32);
        const ih = imgSz * 0.5;
        ctx.save();
        ctx.beginPath();
        ctx.arc(cx, cy, innerR - 2, 0, Math.PI * 2);
        ctx.clip();
        ctx.imageSmoothingEnabled = false;
        ctx.drawImage(liveThumb, 0, 0, 28, 28, cx - ih, cy - ih, imgSz, imgSz);
        ctx.restore();

        if (liveLabel) {
          const tag = `YOU · ${liveLabel}`;
          ctx.font = '600 9.5px "IBM Plex Mono", monospace';
          const tw = Math.ceil(ctx.measureText(tag).width) + 10;
          const th = 15;
          const ty = cy + innerR + 4;
          ctx.fillStyle = "rgba(15, 15, 16, 0.94)";
          ctx.fillRect(cx - tw * 0.5, ty, tw, th);
          ctx.strokeStyle = "rgba(71, 168, 255, 0.85)";
          ctx.lineWidth = 1;
          ctx.strokeRect(cx - tw * 0.5 + 0.5, ty + 0.5, tw - 1, th - 1);
          ctx.fillStyle = "#ededed";
          ctx.fillText(tag, cx, ty + th * 0.5 + 0.5);
        }
      } else {
        ctx.font = '600 10px "IBM Plex Mono", monospace';
        ctx.fillStyle = "#a1a1a6";
        ctx.fillText("YOU", cx, cy + 0.5);
      }
      ctx.restore();

      // 6. Floating hover tooltip
      if (hoveredSprite) {
        const clsName = getClassName ? getClassName(hoveredSprite.t, currentMode) : String(hoveredSprite.t);
        const pct = Math.round(Math.max(0, hoveredSprite.sim) * 1000) / 10;
        const tip = `Real #${hoveredSprite.idx} · ${clsName} · ${pct}% high-D match · Click to load`;
        ctx.save();
        ctx.font = '600 10.5px "IBM Plex Mono", monospace';
        const tw = Math.ceil(ctx.measureText(tip).width) + 16;
        const th = 22;
        const tx = clamp(cx - tw * 0.5, 8, cssW - tw - 8);
        const ty = 6;
        ctx.fillStyle = "rgba(15, 15, 16, 0.95)";
        ctx.fillRect(tx, ty, tw, th);
        ctx.strokeStyle = "rgba(71, 168, 255, 0.75)";
        ctx.lineWidth = 1;
        ctx.strokeRect(tx + 0.5, ty + 0.5, tw - 1, th - 1);
        ctx.fillStyle = "#ededed";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(tip, tx + tw * 0.5, ty + th * 0.5 + 0.5);
        ctx.restore();
      }
    }

    function hitTest(clientX, clientY) {
      if (!canvas) return { sprite: null, label: -1 };
      const rect = canvas.getBoundingClientRect();
      const x = clientX - rect.left;
      const y = clientY - rect.top;

      for (let i = hitSprites.length - 1; i >= 0; i--) {
        const h = hitSprites[i];
        if (x >= h.x - 3 && x <= h.x + h.w + 3 && y >= h.y - 3 && y <= h.y + h.h + 3) {
          return { sprite: h.item, label: -1 };
        }
      }
      for (let i = 0; i < hitLabels.length; i++) {
        const h = hitLabels[i];
        if (x >= h.x && x <= h.x + h.w && y >= h.y && y <= h.y + h.h) {
          return { sprite: null, label: h.cls };
        }
      }
      return { sprite: null, label: -1 };
    }

    if (canvas) {
      canvas.addEventListener("pointermove", (e) => {
        const hit = hitTest(e.clientX, e.clientY);
        const nextSprite = hit.sprite;
        const nextLabel = hit.label;
        const changed =
          (nextSprite ? nextSprite.pos : -1) !== (hoveredSprite ? hoveredSprite.pos : -1) ||
          nextLabel !== hoveredLabel;
        hoveredSprite = nextSprite;
        hoveredLabel = nextLabel;
        canvas.style.cursor = nextSprite || nextLabel >= 0 ? "pointer" : "default";
        if (changed) render();
      });

      canvas.addEventListener("pointerleave", () => {
        if (hoveredSprite || hoveredLabel >= 0) {
          hoveredSprite = null;
          hoveredLabel = -1;
          canvas.style.cursor = "default";
          render();
        }
      });

      canvas.addEventListener("click", (e) => {
        const hit = hitTest(e.clientX, e.clientY);
        if (hit.sprite && onPickSample) {
          onPickSample(hit.sprite);
          return;
        }
        if (hit.label >= 0 && onToggleFocusClass) {
          onToggleFocusClass(hit.label);
        }
      });
    }

    return {
      setData,
      setLiveResult,
      setFocusedClasses,
      resize,
      render,
    };
  }

  global.FeatureScopeRadar = {
    computeHighDSimilarities,
    createSimilarityRadar,
  };
})(window);

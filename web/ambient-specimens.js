/* FeatureScope — Living Ambient Specimen Background + "Pick Up & Drop" Physics Engine
 * Renders drifting real 28x28 MNIST / Fashion-MNIST samples behind frosted UI panels,
 * reacts to Guided Tour phases & live predictions, and lets users literally grab any
 * drifting specimen with their mouse to inspect it — or drop it onto the drawing canvas!
 */
(function (global) {
  "use strict";

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function lerp(a, b, t) {
    return a + (b - a) * t;
  }

  function hexToRgba(hex, alpha) {
    const clean = (hex || "#47a8ff").replace("#", "");
    const n = parseInt(clean, 16);
    if (Number.isNaN(n)) return `rgba(71, 168, 255, ${alpha})`;
    const r = (n >> 16) & 255;
    const g = (n >> 8) & 255;
    const b = n & 255;
    return `rgba(${r}, ${g}, ${b}, ${alpha})`;
  }

  function isEmptyBackgroundTarget(el) {
    if (!el) return false;
    if (
      el === document.body ||
      el === document.documentElement ||
      el.id === "ambient-bg-canvas" ||
      el.id === "ambient-pickup-canvas"
    ) {
      return true;
    }
    if (typeof el.closest === "function" && el.closest("#hero") && !el.closest("button, a, input")) {
      return true;
    }
    return Boolean(
      el.classList &&
        (el.classList.contains("page") ||
          el.classList.contains("section") ||
          el.classList.contains("workbench-grid") ||
          el.classList.contains("tour-shell"))
    );
  }

  function createAmbientEngine(options) {
    const {
      bgCanvas,
      pickupCanvas,
      classColors = [],
      getClassName = (cls) => String(cls),
      onDropToCanvas = null,
      getCanvasDropAction = null,
    } = options || {};

    if (!bgCanvas || !pickupCanvas) return null;

    const bgCtx = bgCanvas.getContext("2d");
    const fgCtx = pickupCanvas.getContext("2d");

    // Sprite registries per dataset mode ('digits' | 'fashion')
    const spritePools = {
      digits: null, // { img, meta, items, mistakes }
      fashion: null,
    };

    let cssW = window.innerWidth || 1280;
    let cssH = window.innerHeight || 800;
    let dpr = Math.min(Math.max(window.devicePixelRatio || 1, 1), 2);

    let activeMode = "digits"; // 'digits' | 'fashion'
    let sceneContext = "studio"; // 'studio' | 'tour-1' | 'tour-2' | 'tour-3' | 'tour-4' | 'tour-5'
    let accentHex = "#47a8ff";
    let reducedMotion =
      typeof window.matchMedia === "function" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    let paused = false;
    let rafId = null;
    let lastTs = 0;

    // Active sting animation (non-blocking visual pulse between tour phases)
    let activeSting = null; // { kind, startTs, duration, color }
    let pulseWave = null; // { startTs, duration, x, y, color }

    // Particles (drifting background specimens)
    let particles = [];
    let nextId = 1;

    // Pointer & "Cat Pickup" state
    const pointer = {
      x: -9999,
      y: -9999,
      vx: 0,
      vy: 0,
      lastX: -9999,
      lastY: -9999,
      overInteractive: false,
      active: false,
    };
    let hoveredParticle = null;
    let held = null; // { particle, x, y, vx, vy, angle, angVel, scale, overCanvas, pointerId }
    let releasing = []; // Array of recently released specimens gliding back into the stream
    let dropRipples = []; // Canvas drop confirmation bursts

    function extractItems(meta) {
      if (!meta) return [];
      if (Array.isArray(meta.items)) return meta.items;
      const count = Number(meta.count || (meta.idx ? meta.idx.length : 0));
      const out = new Array(count);
      for (let i = 0; i < count; i++) {
        out[i] = {
          idx: meta.idx[i],
          t: meta.t[i],
          p: meta.p[i],
          col: meta.col[i],
          row: meta.row[i],
        };
      }
      return out;
    }

    function registerSprites(mode, meta, img) {
      if (!mode || !meta || !img) return;
      const items = extractItems(meta);
      if (!items.length) return;
      const mistakes = items.filter((it) => it.t !== it.p);
      spritePools[mode] = {
        mode,
        meta,
        img,
        tileSize: Number(meta.tile_size || 28),
        items,
        mistakes: mistakes.length ? mistakes : items,
      };
      if (particles.length === 0) {
        seedParticles();
      } else {
        // Refresh particles that belong to this mode (or backfill if mixed)
        for (let i = 0; i < particles.length; i++) {
          const p = particles[i];
          if (!p.pool || p.mode === mode) {
            assignSampleToParticle(p, pickPoolForParticle(i));
          }
        }
      }
    }

    function pickPoolForParticle(index) {
      if (sceneContext === "tour-1" && spritePools.digits && spritePools.fashion) {
        return index % 2 === 0 ? spritePools.digits : spritePools.fashion;
      }
      if (spritePools[activeMode]) return spritePools[activeMode];
      return spritePools.digits || spritePools.fashion || null;
    }

    function assignSampleToParticle(p, pool) {
      if (!pool) return;
      const preferMistake = sceneContext === "tour-5" && Math.random() < 0.65;
      const src = preferMistake ? pool.mistakes : pool.items;
      const item = src[Math.floor(Math.random() * src.length)];
      p.pool = pool;
      p.mode = pool.mode;
      p.item = item;
    }

    function targetParticleCount() {
      const area = cssW * cssH;
      if (cssW < 640) return 17;
      if (cssW < 1024) return 26;
      return clamp(Math.round(area / 38000), 29, 46);
    }

    function targetHeroParticleCount() {
      if (cssW < 640) return 9;
      if (cssW < 1024) return 16;
      return 28;
    }

    function getHeroRect() {
      if (document.body.classList.contains("tour-active")) return null;
      const heroEl = document.getElementById("hero");
      if (!heroEl) return null;
      const r = heroEl.getBoundingClientRect();
      if (r.width < 60 || r.height < 40) return null;
      if (r.bottom < -40 || r.top > cssH + 40) return null;
      return r;
    }

    function spawnHeroParticle(index, fromEdge = false, heroOrderIdx = -1, heroTotal = 28) {
      const depth = 0.55 + Math.random() * 0.45;
      // Dedicated right-side hero cluster (~65% of hero particles) keeps the open top-right area lushly populated
      const rightQuota = Math.round(heroTotal * 0.65);
      const rightZone =
        heroOrderIdx >= 0 ? heroOrderIdx < rightQuota : Math.random() < 0.65;
      const baseSize = Math.round(lerp(rightZone ? 32 : 30, rightZone ? 54 : 50, depth));

      let normX;
      let normY;
      if (fromEdge) {
        normX = rightZone ? 1.03 : Math.random() < 0.5 ? -0.04 : 1.04;
        normY = 0.1 + Math.random() * 0.8;
      } else if (rightZone && heroOrderIdx >= 0) {
        // Stratified jittered grid across open right half [0.46..0.98] x [0.10..0.90] so right side feels full & even
        const cols = Math.max(3, Math.ceil(Math.sqrt(rightQuota * 2.1)));
        const rows = Math.max(2, Math.ceil(rightQuota / cols));
        const col = heroOrderIdx % cols;
        const row = Math.floor(heroOrderIdx / cols) % rows;
        normX = clamp(0.46 + ((col + 0.15 + Math.random() * 0.7) / cols) * 0.52, 0.46, 0.98);
        normY = clamp(0.1 + ((row + 0.15 + Math.random() * 0.7) / rows) * 0.8, 0.1, 0.9);
      } else if (rightZone) {
        normX = 0.46 + Math.random() * 0.52;
        normY = 0.1 + Math.random() * 0.8;
      } else {
        // Full hero width (including behind the title & body text on the left so users can grab specimens there too)
        normX = 0.03 + Math.random() * 0.92;
        normY = 0.1 + Math.random() * 0.8;
      }

      const speed = lerp(8, 20, depth);
      const driftAngle = (Math.random() < 0.5 ? 0 : Math.PI) + (Math.random() - 0.5) * 0.95;
      const rect = getHeroRect();
      const x = rect ? rect.left + normX * rect.width : normX * cssW;
      const y = rect ? rect.top + normY * rect.height : 70 + normY * 180;

      const p = {
        id: nextId++,
        role: "hero",
        rightZone,
        heroRelX: normX,
        heroRelY: normY,
        x,
        y,
        vx: Math.cos(driftAngle) * speed,
        vy: Math.sin(driftAngle) * speed * 0.48,
        depth,
        size: baseSize,
        baseAlpha: rightZone ? lerp(0.44, 0.66, depth) : lerp(0.36, 0.56, depth),
        hoverMix: 0,
        rot: (Math.random() - 0.5) * 0.26,
        rotSpeed: (Math.random() - 0.5) * 0.14,
        phase: Math.random() * Math.PI * 2,
        pool: null,
        mode: activeMode,
        item: null,
      };
      assignSampleToParticle(p, pickPoolForParticle(index));
      return p;
    }

    function spawnParticle(index, fromEdge = false) {
      const depth = 0.45 + Math.random() * 0.55; // 0.45 (far) .. 1.0 (near)
      const baseSize = Math.round(lerp(28, 48, depth));
      let x = Math.random() * cssW;
      let y = Math.random() * cssH;

      // Gently bias 60% of initial spawn toward outer gutters so edges feel extra alive
      if (!fromEdge && Math.random() < 0.58 && cssW > 960) {
        const leftBand = Math.random() < 0.5;
        x = leftBand ? Math.random() * (cssW * 0.22) : cssW - Math.random() * (cssW * 0.22);
      }

      const speed = lerp(7, 20, depth);
      const driftAngle = (Math.random() < 0.5 ? 0 : Math.PI) + (Math.random() - 0.5) * 1.1;
      let vx = Math.cos(driftAngle) * speed;
      let vy = Math.sin(driftAngle) * speed * 0.65 - lerp(2, 6, depth);

      if (fromEdge) {
        const side = Math.floor(Math.random() * 4);
        if (side === 0) {
          x = -baseSize;
          y = Math.random() * cssH;
          vx = Math.abs(vx) + 4;
        } else if (side === 1) {
          x = cssW + baseSize;
          y = Math.random() * cssH;
          vx = -Math.abs(vx) - 4;
        } else if (side === 2) {
          x = Math.random() * cssW;
          y = cssH + baseSize;
          vy = -Math.abs(vy) - 4;
        } else {
          x = Math.random() * cssW;
          y = -baseSize;
          vy = Math.abs(vy) + 4;
        }
      }

      const p = {
        id: nextId++,
        x,
        y,
        vx,
        vy,
        depth,
        size: baseSize,
        baseAlpha: lerp(0.28, 0.50, depth),
        hoverMix: 0,
        rot: (Math.random() - 0.5) * 0.24,
        rotSpeed: (Math.random() - 0.5) * 0.14,
        phase: Math.random() * Math.PI * 2,
        pool: null,
        mode: activeMode,
        item: null,
      };
      assignSampleToParticle(p, pickPoolForParticle(index));
      return p;
    }

    function seedParticles() {
      const count = targetParticleCount();
      const heroCount = targetHeroParticleCount();
      particles = [];
      for (let i = 0; i < count; i++) {
        particles.push(spawnParticle(i, false));
      }
      for (let i = 0; i < heroCount; i++) {
        particles.push(spawnHeroParticle(count + i, false, i, heroCount));
      }
    }

    function resize() {
      cssW = window.innerWidth || 1280;
      cssH = window.innerHeight || 800;
      dpr = Math.min(Math.max(window.devicePixelRatio || 1, 1), 2);
      const pw = Math.round(cssW * dpr);
      const ph = Math.round(cssH * dpr);
      if (bgCanvas.width !== pw || bgCanvas.height !== ph) {
        bgCanvas.width = pw;
        bgCanvas.height = ph;
      }
      if (pickupCanvas.width !== pw || pickupCanvas.height !== ph) {
        pickupCanvas.width = pw;
        pickupCanvas.height = ph;
      }

      const wantGlobal = targetParticleCount();
      const wantHero = targetHeroParticleCount();
      let curGlobal = 0;
      let curHero = 0;
      for (let i = 0; i < particles.length; i++) {
        if (particles[i].role === "hero") curHero++;
        else curGlobal++;
      }
      for (let i = curGlobal; i < wantGlobal; i++) {
        particles.push(spawnParticle(i, false));
      }
      for (let i = curHero; i < wantHero; i++) {
        particles.push(spawnHeroParticle(wantGlobal + i, false, i, wantHero));
      }
    }

    function getDropCanvasRect() {
      const frame = document.getElementById("canvas-frame") || document.getElementById("draw-canvas");
      if (!frame) return null;
      const rect = frame.getBoundingClientRect();
      if (rect.width < 40 || rect.height < 40) return null;
      const style = window.getComputedStyle(frame);
      if (style.display === "none" || style.visibility === "hidden" || Number(style.opacity) === 0) {
        return null;
      }
      return { frame, rect };
    }

    function setCanvasDropHighlight(active, action = "") {
      const frame = document.getElementById("canvas-frame");
      if (!frame) return;
      frame.classList.toggle("is-specimen-drop-target", Boolean(active));
      if (active && action) {
        frame.dataset.dropAction = action;
      } else {
        delete frame.dataset.dropAction;
      }
    }

    function isPointInDropCanvas(x, y) {
      const info = getDropCanvasRect();
      if (!info) return false;
      const r = info.rect;
      const pad = 16;
      return x >= r.left - pad && x <= r.right + pad && y >= r.top - pad && y <= r.bottom + pad;
    }

    function findCatchableParticle(x, y) {
      if (document.body.classList.contains("intro-active")) return null;
      if (
        document.body.classList.contains("nn-fullscreen-open") ||
        document.body.classList.contains("umap-fullscreen-open")
      ) {
        return null;
      }
      if (document.fullscreenElement) return null;
      const modal = document.getElementById("sample-list-modal");
      if (modal && !modal.hidden) return null;

      const heroRect = getHeroRect();
      let best = null;
      let bestDist = Infinity;
      for (let i = particles.length - 1; i >= 0; i--) {
        const p = particles[i];
        if (!p.pool || !p.item) continue;
        if (p.role === "hero" && !heroRect) continue;
        const half = p.size * 0.5 + 12;
        const dx = x - p.x;
        const dy = y - p.y;
        if (Math.abs(dx) <= half && Math.abs(dy) <= half) {
          const d = Math.hypot(dx, dy);
          if (d < bestDist) {
            bestDist = d;
            best = p;
          }
        }
      }
      return best;
    }

    function drawSpecimenCard(ctx, pool, item, x, y, size, angle, alpha, opts = {}) {
      if (!pool || !pool.img || !pool.img.complete || pool.img.naturalWidth === 0 || !item) return;
      const {
        highlight = false,
        heldStyle = false,
        showTag = false,
        overCanvas = false,
        dropAction = "load",
        mistakeAccent = false,
      } = opts;
      const half = size * 0.5;
      const isMistake = item.t !== item.p;
      const clsCol = classColors[item.t] || "#47a8ff";
      const isAddDrop = overCanvas && dropAction === "add";
      const dropAccentHex = isAddDrop ? "#4cc38a" : "#47a8ff";

      ctx.save();
      ctx.globalAlpha = alpha;
      ctx.translate(x, y);
      ctx.rotate(angle);

      if (heldStyle) {
        // Tactile lifted drop-shadow
        ctx.shadowColor = overCanvas
          ? isAddDrop
            ? "rgba(76, 195, 138, 0.55)"
            : "rgba(71, 168, 255, 0.52)"
          : hexToRgba(clsCol, 0.42);
        ctx.shadowBlur = overCanvas ? 30 : 24;
        ctx.shadowOffsetY = 12;
      } else {
        // Subtle vibrant class-colored ambient halo on drifting specimens
        ctx.shadowColor = hexToRgba(
          mistakeAccent && isMistake ? "#e5484d" : clsCol,
          highlight ? 0.58 : 0.34
        );
        ctx.shadowBlur = highlight ? 16 : 9;
        ctx.shadowOffsetY = 0;
      }

      // Cool deep-slate tile backing
      ctx.fillStyle = heldStyle ? "#0a101b" : "#0b111d";
      ctx.beginPath();
      ctx.roundRect(-half - 3, -half - 3, size + 6, size + 6, heldStyle ? 10 : 5);
      ctx.fill();

      ctx.shadowColor = "transparent";
      ctx.shadowBlur = 0;
      ctx.shadowOffsetY = 0;

      // Crisp pixel-art 28x28 sprite
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(
        pool.img,
        item.col * pool.tileSize,
        item.row * pool.tileSize,
        pool.tileSize,
        pool.tileSize,
        -half,
        -half,
        size,
        size
      );

      // Subtle vibrant tint glaze along the card face so drifting pets pop against the dark slate
      if (!heldStyle) {
        ctx.fillStyle = hexToRgba(clsCol, highlight ? 0.1 : 0.06);
        ctx.beginPath();
        ctx.roundRect(-half - 2, -half - 2, size + 4, size + 4, 4);
        ctx.fill();
      }

      // Border frame
      ctx.strokeStyle = overCanvas
        ? dropAccentHex
        : heldStyle
          ? "rgba(235, 244, 255, 0.86)"
          : highlight
            ? "#5cb8ff"
            : mistakeAccent && isMistake
              ? "rgba(229, 72, 77, 0.85)"
              : hexToRgba(clsCol, 0.72);
      ctx.lineWidth = heldStyle ? 2.0 : highlight ? 1.7 : 1.25;
      ctx.beginPath();
      ctx.roundRect(-half - 3, -half - 3, size + 6, size + 6, heldStyle ? 10 : 5);
      ctx.stroke();

      // Class indicator corner dot
      ctx.beginPath();
      ctx.arc(half - 2, -half + 2, heldStyle ? 3.8 : highlight ? 2.6 : 1.7, 0, Math.PI * 2);
      ctx.fillStyle = isMistake ? "#e5484d" : clsCol;
      ctx.fill();

      ctx.restore();

      // Minimal, charming pill tucked beneath held specimen (upright, never upside down)
      if (showTag) {
        const clsName = getClassName(item.t, pool.mode);
        const prefix = pool.mode === "digits" ? `Digit ${clsName}` : clsName;
        const tag = overCanvas
          ? isAddDrop
            ? `Add next to drawing · ${prefix}`
            : dropAction === "replace"
              ? `Replace drawing · ${prefix}`
              : `Drop onto canvas · ${prefix}`
          : `${prefix} · #${item.idx}${isMistake ? " · tricky" : ""}`;

        ctx.save();
        ctx.globalAlpha = alpha;
        ctx.font = '600 11px "IBM Plex Mono", monospace';
        const tw = Math.ceil(ctx.measureText(tag).width) + 18;
        const th = 22;
        const tx = clamp(x - tw * 0.5, 8, cssW - tw - 8);
        const ty = clamp(y + half + 12, 8, cssH - th - 8);

        ctx.fillStyle = overCanvas
          ? isAddDrop
            ? "rgba(14, 42, 34, 0.96)"
            : "rgba(16, 36, 62, 0.96)"
          : "rgba(13, 19, 30, 0.95)";
        ctx.beginPath();
        ctx.roundRect(tx, ty, tw, th, 999);
        ctx.fill();
        ctx.strokeStyle = overCanvas ? dropAccentHex : "rgba(186, 212, 248, 0.28)";
        ctx.lineWidth = 1.2;
        ctx.stroke();

        ctx.fillStyle = overCanvas ? (isAddDrop ? "#d4fce8" : "#d6ecff") : "#edf3fc";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(tag, tx + tw * 0.5, ty + th * 0.5 + 0.5);

        if (!overCanvas) {
          const dropAvailable = Boolean(getDropCanvasRect());
          if (dropAvailable) {
            const sub = "Drag to canvas to load or add";
            ctx.font = '500 9.5px "IBM Plex Mono", monospace';
            ctx.fillStyle = "rgba(156, 176, 204, 0.88)";
            ctx.fillText(sub, tx + tw * 0.5, ty + th + 11);
          }
        }
        ctx.restore();
      }
    }

    function updateAndRender(ts) {
      if (!lastTs) lastTs = ts;
      const dt = Math.min(0.05, Math.max(0.001, (ts - lastTs) / 1000));
      lastTs = ts;

      // Clear background canvas
      bgCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
      bgCtx.clearRect(0, 0, cssW, cssH);

      // Clear foreground pickup canvas
      fgCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
      fgCtx.clearRect(0, 0, cssW, cssH);

      const isIntro = document.body.classList.contains("intro-active");
      if (!isIntro) {
        // 1. Vibrant breathing optical-bench ambient blooms (shifts gently with winning class)
        const breathe = 0.5 + 0.5 * Math.sin(ts * 0.00055);
        const gx = cssW * (0.24 + 0.05 * Math.sin(ts * 0.0003));
        const gy = cssH * (0.28 + 0.05 * Math.cos(ts * 0.00027));
        const g1 = bgCtx.createRadialGradient(gx, gy, 24, gx, gy, Math.max(cssW, cssH) * 0.64);
        g1.addColorStop(0, hexToRgba(accentHex, 0.11 + breathe * 0.045));
        g1.addColorStop(0.55, hexToRgba(accentHex, 0.045 + breathe * 0.02));
        g1.addColorStop(1, "rgba(12, 18, 30, 0)");
        bgCtx.fillStyle = g1;
        bgCtx.fillRect(0, 0, cssW, cssH);

        const gx2 = cssW * (0.78 - 0.04 * Math.cos(ts * 0.00024));
        const gy2 = cssH * (0.68 + 0.04 * Math.sin(ts * 0.00022));
        const g2 = bgCtx.createRadialGradient(gx2, gy2, 20, gx2, gy2, Math.max(cssW, cssH) * 0.58);
        g2.addColorStop(0, `rgba(68, 146, 255, ${0.085 + (1 - breathe) * 0.035})`);
        g2.addColorStop(0.55, `rgba(96, 118, 248, ${0.035 + (1 - breathe) * 0.015})`);
        g2.addColorStop(1, "rgba(12, 18, 30, 0)");
        bgCtx.fillStyle = g2;
        bgCtx.fillRect(0, 0, cssW, cssH);

        // Tour Phase 3 subtle scan shimmer behind X-ray
        if (sceneContext === "tour-3" && !paused && !reducedMotion) {
          const scanY = ((ts * 0.09) % (cssH + 160)) - 80;
          const sg = bgCtx.createLinearGradient(0, scanY - 60, 0, scanY + 60);
          sg.addColorStop(0, "rgba(71, 168, 255, 0)");
          sg.addColorStop(0.5, "rgba(71, 168, 255, 0.05)");
          sg.addColorStop(1, "rgba(71, 168, 255, 0)");
          bgCtx.fillStyle = sg;
          bgCtx.fillRect(0, scanY - 60, cssW, 120);
        }

        // Active between-phase visual sting on background
        let warpBoost = 0;
        let swirlPull = 0;
        if (activeSting) {
          const elapsed = ts - activeSting.startTs;
          const prog = clamp(elapsed / activeSting.duration, 0, 1);
          const ease = 1 - Math.pow(1 - prog, 3);
          if (activeSting.kind === "warp") {
            warpBoost = Math.sin(prog * Math.PI) * 260;
          } else if (activeSting.kind === "converge") {
            swirlPull = Math.sin(prog * Math.PI) * 180;
          } else if (activeSting.kind === "scan") {
            const beamY = lerp(-30, cssH + 30, ease);
            const bgBeam = fgCtx.createLinearGradient(0, beamY - 42, 0, beamY + 12);
            bgBeam.addColorStop(0, "rgba(71, 168, 255, 0)");
            bgBeam.addColorStop(0.82, `rgba(71, 168, 255, ${(1 - prog) * 0.34})`);
            bgBeam.addColorStop(1, "rgba(71, 168, 255, 0)");
            fgCtx.fillStyle = bgBeam;
            fgCtx.fillRect(0, beamY - 42, cssW, 54);
            fgCtx.fillStyle = `rgba(170, 224, 255, ${(1 - prog) * 0.78})`;
            fgCtx.fillRect(0, beamY, cssW, 2);
          } else if (activeSting.kind === "reticle") {
            const a = Math.sin(prog * Math.PI) * 0.16;
            bgCtx.fillStyle = `rgba(229, 72, 77, ${a})`;
            bgCtx.fillRect(0, 0, cssW, cssH);
          }
          if (prog >= 1) activeSting = null;
        }

        // Subtle pulse ring when user draws / runs inference
        if (pulseWave) {
          const prog = clamp((ts - pulseWave.startTs) / pulseWave.duration, 0, 1);
          const rad = lerp(24, Math.max(cssW, cssH) * 0.55, 1 - Math.pow(1 - prog, 2.5));
          bgCtx.save();
          bgCtx.beginPath();
          bgCtx.arc(pulseWave.x, pulseWave.y, rad, 0, Math.PI * 2);
          bgCtx.strokeStyle = hexToRgba(pulseWave.color || accentHex, (1 - prog) * 0.16);
          bgCtx.lineWidth = 1.5;
          bgCtx.stroke();
          bgCtx.restore();
          if (prog >= 1) pulseWave = null;
        }

        // 2. Update & draw drifting specimens
        const cx = cssW * 0.5;
        const cy = cssH * 0.5;
        const heroRect = getHeroRect();
        const isMistakeMood = sceneContext === "tour-5";
        const isOrbitMood = sceneContext === "tour-4";

        for (let i = 0; i < particles.length; i++) {
          const p = particles[i];
          if (held && held.particle === p) continue;

          if (p.role === "hero") {
            if (!heroRect) continue;
            const isHov = hoveredParticle === p && !held && !pointer.overInteractive;
            p.hoverMix = lerp(p.hoverMix, isHov ? 1 : 0, dt * 10);

            if (!paused && !reducedMotion) {
              const brake = 1 - p.hoverMix * 0.92;
              p.heroRelX += (p.vx * brake * dt) / Math.max(200, heroRect.width);
              p.heroRelY +=
                ((p.vy + Math.sin(ts * 0.0012 + p.phase) * 5.0) * brake * dt) /
                Math.max(120, heroRect.height);
              p.rot += p.rotSpeed * dt * brake;

              if (p.rightZone && heroRect.width >= 760) {
                if (p.heroRelX < 0.45) {
                  p.heroRelX = 0.45;
                  p.vx = Math.abs(p.vx);
                } else if (p.heroRelX > 0.99) {
                  p.heroRelX = 0.99;
                  p.vx = -Math.abs(p.vx);
                }
              } else {
                if (p.heroRelX < -0.06) p.heroRelX = 1.05;
                else if (p.heroRelX > 1.06) p.heroRelX = -0.05;
              }
              if (p.heroRelY < 0.08) {
                p.heroRelY = 0.08;
                p.vy = Math.abs(p.vy);
              } else if (p.heroRelY > 0.92) {
                p.heroRelY = 0.92;
                p.vy = -Math.abs(p.vy);
              }
            }

            p.x = heroRect.left + p.heroRelX * heroRect.width;
            p.y = heroRect.top + p.heroRelY * heroRect.height;

            const drawSize = p.size * (1 + p.hoverMix * 0.28);
            const drawAlpha = lerp(p.baseAlpha, 0.96, p.hoverMix);
            const drawRot = p.rot * (1 - p.hoverMix * 0.85);
            const targetCtx = p.hoverMix > 0.25 ? fgCtx : bgCtx;
            drawSpecimenCard(targetCtx, p.pool, p.item, p.x, p.y, drawSize, drawRot, drawAlpha, {
              highlight: p.hoverMix > 0.25,
              mistakeAccent: false,
            });
            continue;
          }

          const isHov = hoveredParticle === p && !held && !pointer.overInteractive;
          p.hoverMix = lerp(p.hoverMix, isHov ? 1 : 0, dt * 10);

          if (!paused && !reducedMotion) {
            // Brake gently when cursor approaches so it feels like the stray tile notices you!
            const brake = 1 - p.hoverMix * 0.92;
            let vx = p.vx * brake;
            let vy = p.vy * brake;

            if (isOrbitMood) {
              const dx = p.x - cx;
              const dy = p.y - cy;
              const dist = Math.max(60, Math.hypot(dx, dy));
              vx += (-dy / dist) * 14 * p.depth * brake;
              vy += (dx / dist) * 14 * p.depth * brake;
            }

            if (warpBoost > 0) {
              const dx = p.x - cx;
              const dy = p.y - cy;
              const dist = Math.max(40, Math.hypot(dx, dy));
              vx += (dx / dist) * warpBoost * p.depth;
              vy += (dy / dist) * warpBoost * p.depth;
            } else if (swirlPull > 0) {
              const dx = cx - p.x;
              const dy = cy - p.y;
              const dist = Math.max(40, Math.hypot(dx, dy));
              vx += (dx / dist) * swirlPull * 0.65 * p.depth + (-dy / dist) * swirlPull * 0.45;
              vy += (dy / dist) * swirlPull * 0.65 * p.depth + (dx / dist) * swirlPull * 0.45;
            }

            p.x += vx * dt;
            p.y += (vy + Math.sin(ts * 0.001 + p.phase) * 3.5 * brake) * dt;
            p.rot += p.rotSpeed * dt * brake;

            // Wrap seamlessly around viewport margins
            const pad = p.size + 36;
            if (p.x < -pad) p.x = cssW + pad * 0.7;
            else if (p.x > cssW + pad) p.x = -pad * 0.7;
            if (p.y < -pad) p.y = cssH + pad * 0.7;
            else if (p.y > cssH + pad) p.y = -pad * 0.7;
          }

          const drawSize = p.size * (1 + p.hoverMix * 0.28);
          const drawAlpha = lerp(p.baseAlpha, 0.95, p.hoverMix);
          const drawRot = p.rot * (1 - p.hoverMix * 0.85);

          // Draw hovered tile on foreground canvas so it peeks crisply when noticed!
          const targetCtx = p.hoverMix > 0.25 ? fgCtx : bgCtx;
          drawSpecimenCard(targetCtx, p.pool, p.item, p.x, p.y, drawSize, drawRot, drawAlpha, {
            highlight: p.hoverMix > 0.25,
            mistakeAccent: isMistakeMood,
          });
        }

        // 3. Releasing tiles softly coasting back into background stream
        for (let i = releasing.length - 1; i >= 0; i--) {
          const r = releasing[i];
          r.t += dt / 0.42;
          r.x += r.vx * dt;
          r.y += r.vy * dt;
          r.vx *= Math.pow(0.08, dt);
          r.vy *= Math.pow(0.08, dt);
          r.angle *= Math.pow(0.05, dt);
          const k = clamp(r.t, 0, 1);
          const ease = 1 - Math.pow(1 - k, 3);
          const sz = lerp(96, r.particle.size, ease);
          const al = lerp(0.96, r.particle.baseAlpha, ease);
          drawSpecimenCard(fgCtx, r.particle.pool, r.particle.item, r.x, r.y, sz, r.angle, al, {
            heldStyle: k < 0.4,
          });
          if (r.t >= 1) {
            r.particle.x = r.x;
            r.particle.y = r.y;
            r.particle.rot = r.angle;
            r.particle.hoverMix = 0;
            if (r.particle.role === "hero") {
              const hr = getHeroRect();
              if (hr && hr.width > 40 && hr.height > 40) {
                r.particle.heroRelX = clamp((r.x - hr.left) / hr.width, -0.04, 1.04);
                r.particle.heroRelY = clamp((r.y - hr.top) / hr.height, 0.08, 0.92);
              }
            }
            particles.push(r.particle);
            releasing.splice(i, 1);
          }
        }

        // 4. Held "Picked-Up Cat" Specimen (spring-pendulum physics!)
        if (held) {
          const targetX = pointer.x;
          const targetY = pointer.y;
          const dx = targetX - held.x;
          const dy = targetY - held.y;
          held.vx = held.vx * 0.62 + dx * 0.34;
          held.vy = held.vy * 0.62 + dy * 0.34;
          held.x += held.vx;
          held.y += held.vy;

          // Pendulum sway driven by horizontal acceleration (feels like holding a dangling specimen!)
          const targetAngle = clamp(held.vx * 0.022, -0.42, 0.42);
          held.angVel = (held.angVel + (targetAngle - held.angle) * 0.28) * 0.74;
          held.angle += held.angVel;
          held.scale = lerp(held.scale, 1.0, Math.min(1, dt * 16));

          const overCanvas = isPointInDropCanvas(held.x, held.y);
          const nextDropAction =
            overCanvas && typeof getCanvasDropAction === "function"
              ? getCanvasDropAction(held.x, held.y, held.particle.mode)
              : overCanvas
                ? "load"
                : "";
          if (overCanvas !== held.overCanvas || nextDropAction !== held.dropAction) {
            held.overCanvas = overCanvas;
            held.dropAction = nextDropAction;
            setCanvasDropHighlight(overCanvas, nextDropAction);
          }

          const size = lerp(held.particle.size, overCanvas ? 84 : 96, held.scale);
          drawSpecimenCard(
            fgCtx,
            held.particle.pool,
            held.particle.item,
            held.x,
            held.y,
            size,
            held.angle,
            0.98,
            {
              heldStyle: true,
              showTag: true,
              overCanvas,
              dropAction: held.dropAction || "load",
            }
          );
        }

        // 5. Canvas drop confirmation ripples
        for (let i = dropRipples.length - 1; i >= 0; i--) {
          const dr = dropRipples[i];
          const prog = clamp((ts - dr.startTs) / 520, 0, 1);
          const rad = lerp(18, 120, 1 - Math.pow(1 - prog, 3));
          fgCtx.save();
          fgCtx.beginPath();
          fgCtx.arc(dr.x, dr.y, rad, 0, Math.PI * 2);
          fgCtx.strokeStyle = `rgba(71, 168, 255, ${(1 - prog) * 0.85})`;
          fgCtx.lineWidth = 2.5 * (1 - prog * 0.6);
          fgCtx.stroke();
          fgCtx.restore();
          if (prog >= 1) dropRipples.splice(i, 1);
        }
      }

      rafId = requestAnimationFrame(updateAndRender);
    }

    // -------------------------------------------------------------------------
    // Pointer Listeners (Zero-interference catch & drag)
    // -------------------------------------------------------------------------
    function updateCursorState() {
      if (held) {
        document.body.classList.add("is-holding-specimen");
        document.body.classList.remove("is-hovering-specimen");
      } else if (hoveredParticle && !pointer.overInteractive) {
        document.body.classList.add("is-hovering-specimen");
        document.body.classList.remove("is-holding-specimen");
      } else {
        document.body.classList.remove("is-hovering-specimen", "is-holding-specimen");
      }
    }

    window.addEventListener(
      "pointermove",
      (e) => {
        pointer.vx = e.clientX - pointer.x;
        pointer.vy = e.clientY - pointer.y;
        pointer.x = e.clientX;
        pointer.y = e.clientY;
        pointer.active = true;

        if (held) {
          return;
        }
        pointer.overInteractive = !isEmptyBackgroundTarget(e.target);
        hoveredParticle = pointer.overInteractive ? null : findCatchableParticle(e.clientX, e.clientY);
        updateCursorState();
      },
      { passive: true }
    );

    window.addEventListener("pointerdown", (e) => {
      if (e.button !== 0 && e.pointerType === "mouse") return;
      if (held) return;
      if (!isEmptyBackgroundTarget(e.target)) return;

      const hit = findCatchableParticle(e.clientX, e.clientY);
      if (!hit) return;

      // Remove from active background array while held
      const idx = particles.indexOf(hit);
      if (idx >= 0) particles.splice(idx, 1);

      pointer.x = e.clientX;
      pointer.y = e.clientY;
      held = {
        particle: hit,
        x: hit.x,
        y: hit.y,
        vx: 0,
        vy: 0,
        angle: hit.rot,
        angVel: 0,
        scale: 0,
        overCanvas: false,
        dropAction: "",
        pointerId: e.pointerId,
      };
      hoveredParticle = null;
      updateCursorState();
      e.preventDefault();
    });

    function releaseHeld(e) {
      if (!held) return;
      if (e && typeof e.pointerId === "number" && e.pointerId !== held.pointerId) return;

      const cur = held;
      held = null;
      setCanvasDropHighlight(false, "");
      updateCursorState();

      const dropX = e && typeof e.clientX === "number" ? e.clientX : cur.x;
      const dropY = e && typeof e.clientY === "number" ? e.clientY : cur.y;

      if (isPointInDropCanvas(dropX, dropY) && onDropToCanvas && cur.particle.pool && cur.particle.item) {
        dropRipples.push({ x: dropX, y: dropY, startTs: performance.now() });
        onDropToCanvas(
          cur.particle.mode,
          cur.particle.item,
          cur.particle.pool.img,
          cur.particle.pool.meta,
          { clientX: dropX, clientY: dropY }
        );
        // Spawn a replacement tile at the screen edge so population stays steady
        if (cur.particle.role === "hero") {
          particles.push(spawnHeroParticle(particles.length, true));
        } else {
          particles.push(spawnParticle(particles.length, true));
        }
      } else {
        // Gently put the stray specimen back into the ambient drift with a soft toss
        releasing.push({
          particle: cur.particle,
          x: cur.x,
          y: cur.y,
          vx: clamp(cur.vx * 16, -240, 240),
          vy: clamp(cur.vy * 16, -240, 240),
          angle: cur.angle,
          t: 0,
        });
      }
    }

    window.addEventListener("pointerup", releaseHeld);
    window.addEventListener("pointercancel", releaseHeld);
    window.addEventListener("blur", () => releaseHeld(null));
    window.addEventListener("resize", resize);
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) {
        if (rafId) {
          cancelAnimationFrame(rafId);
          rafId = null;
        }
      } else if (!rafId) {
        lastTs = 0;
        rafId = requestAnimationFrame(updateAndRender);
      }
    });

    // -------------------------------------------------------------------------
    // Public Control API
    // -------------------------------------------------------------------------
    function setMode(mode) {
      activeMode = mode === "fashion" ? "fashion" : "digits";
      if (sceneContext !== "tour-1" && spritePools[activeMode]) {
        for (let i = 0; i < particles.length; i++) {
          assignSampleToParticle(particles[i], spritePools[activeMode]);
        }
      }
    }

    function setSceneContext(ctxName) {
      const next = ctxName || "studio";
      if (sceneContext === next) return;
      sceneContext = next;
      for (let i = 0; i < particles.length; i++) {
        const pool = pickPoolForParticle(i);
        if (pool) assignSampleToParticle(particles[i], pool);
      }
    }

    function setAccentColor(hex) {
      if (!hex) return;
      accentHex = hex;
      document.documentElement.style.setProperty("--ambient-glow", hexToRgba(hex, 0.14));
      document.documentElement.style.setProperty("--ambient-glow-border", hexToRgba(hex, 0.36));
    }

    function triggerPhaseSting(fromStep, toStep) {
      if (reducedMotion || paused) return;
      let kind = "warp";
      if (toStep === 3) kind = "scan";
      else if (toStep === 4) kind = "converge";
      else if (toStep === 5) kind = "reticle";
      else if (toStep === 2) kind = "warp";
      else kind = "warp";

      activeSting = {
        kind,
        startTs: performance.now(),
        duration: kind === "scan" ? 560 : 480,
      };
    }

    function triggerInferencePulse(colorHex) {
      if (reducedMotion || paused) return;
      if (colorHex) setAccentColor(colorHex);
      const info = getDropCanvasRect();
      const x = info ? info.rect.left + info.rect.width * 0.5 : cssW * 0.3;
      const y = info ? info.rect.top + info.rect.height * 0.5 : cssH * 0.45;
      pulseWave = {
        startTs: performance.now(),
        duration: 720,
        x,
        y,
        color: colorHex || accentHex,
      };
    }

    function setPaused(nextPaused) {
      paused = Boolean(nextPaused);
      document.body.classList.toggle("ambient-paused", paused);
    }

    resize();
    seedParticles();
    rafId = requestAnimationFrame(updateAndRender);

    return {
      registerSprites,
      setMode,
      setSceneContext,
      setAccentColor,
      triggerPhaseSting,
      triggerInferencePulse,
      setPaused,
      isPaused: () => paused,
      getParticleCount: () => particles.length,
      getParticles: () =>
        particles.map((p) => ({
          x: Math.round(p.x),
          y: Math.round(p.y),
          size: p.size,
          mode: p.mode,
          idx: p.item ? p.item.idx : null,
          cls: p.item ? p.item.t : null,
        })),
    };
  }

  global.FeatureScopeAmbient = {
    createAmbientEngine,
  };
})(window);

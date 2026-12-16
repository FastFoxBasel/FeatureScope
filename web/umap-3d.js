/* FeatureScope — Zero-dependency WebGL 3D Parametric UMAP Viewer
 * Renders all 10,000 test embeddings via WebGL point sprites (with automatic 3k Canvas 2D fallback),
 * plus crisp 2D HUD overlays for class centroids and live drawn 3D trajectories.
 */
(function (global) {
  "use strict";

  const DEFAULT_CAMERA = { yaw: 0.65, pitch: 0.38, distance: 3.2 };
  const FOV_RAD = (42 * Math.PI) / 180;
  const SPIN_RAD_PER_SEC = 0.18;

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function hexToRgb01(hex) {
    const clean = (hex || "#a1a1a6").replace("#", "");
    const n = parseInt(clean, 16);
    if (Number.isNaN(n)) return [0.63, 0.63, 0.65];
    return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
  }

  /**
   * Pure-JS forward pass of ParametricUMAPHead (Linear -> ReLU -> Linear -> ReLU -> Linear).
   * Runs in <0.05 ms on a single 64-d or 256-d embedding vector.
   */
  function projectEmbedding3D(embedding, head) {
    if (!embedding || !head || !head.w1 || !head.w2 || !head.w3) return null;
    const inDim = head.in_dim;
    const hid = head.hidden_dim;
    const outDim = head.out_dim || 3;
    const { w1, b1, w2, b2, w3, b3 } = head;

    const h1 = new Float32Array(hid);
    for (let j = 0; j < hid; j++) {
      let sum = b1[j];
      const off = j * inDim;
      for (let i = 0; i < inDim; i++) {
        sum += w1[off + i] * embedding[i];
      }
      h1[j] = sum > 0 ? sum : 0;
    }

    const h2 = new Float32Array(hid);
    for (let k = 0; k < hid; k++) {
      let sum = b2[k];
      const off = k * hid;
      for (let j = 0; j < hid; j++) {
        sum += w2[off + j] * h1[j];
      }
      h2[k] = sum > 0 ? sum : 0;
    }

    const out = new Float32Array(outDim);
    for (let m = 0; m < outDim; m++) {
      let sum = b3[m];
      const off = m * hid;
      for (let k = 0; k < hid; k++) {
        sum += w3[off + k] * h2[k];
      }
      out[m] = sum;
    }

    return { x: out[0], y: out[1], z: out[2] || 0 };
  }

  // Column-major 4x4 matrix helpers for WebGL
  function mat4Multiply(a, b) {
    const out = new Float32Array(16);
    for (let c = 0; c < 4; c++) {
      const b0 = b[c * 4];
      const b1 = b[c * 4 + 1];
      const b2 = b[c * 4 + 2];
      const b3 = b[c * 4 + 3];
      out[c * 4] = a[0] * b0 + a[4] * b1 + a[8] * b2 + a[12] * b3;
      out[c * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2 + a[13] * b3;
      out[c * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
      out[c * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
    }
    return out;
  }

  function mat4Perspective(fovy, aspect, near, far) {
    const f = 1.0 / Math.tan(fovy * 0.5);
    const nf = 1.0 / (near - far);
    const out = new Float32Array(16);
    out[0] = f / Math.max(0.05, aspect);
    out[5] = f;
    out[10] = (far + near) * nf;
    out[11] = -1;
    out[14] = 2 * far * near * nf;
    return out;
  }

  function mat4LookAt(eye, target, up) {
    let zx = eye[0] - target[0];
    let zy = eye[1] - target[1];
    let zz = eye[2] - target[2];
    let len = Math.hypot(zx, zy, zz) || 1;
    zx /= len;
    zy /= len;
    zz /= len;

    let xx = up[1] * zz - up[2] * zy;
    let xy = up[2] * zx - up[0] * zz;
    let xz = up[0] * zy - up[1] * zx;
    len = Math.hypot(xx, xy, xz) || 1;
    xx /= len;
    xy /= len;
    xz /= len;

    const yx = zy * xz - zz * xy;
    const yy = zz * xx - zx * xz;
    const yz = zx * xy - zy * xx;

    const out = new Float32Array(16);
    out[0] = xx;
    out[1] = yx;
    out[2] = zx;
    out[4] = xy;
    out[5] = yy;
    out[6] = zy;
    out[8] = xz;
    out[9] = yz;
    out[10] = zz;
    out[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
    out[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
    out[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
    out[15] = 1;
    return out;
  }

  function projectPoint(x, y, z, mvp, cssW, cssH) {
    const cx = mvp[0] * x + mvp[4] * y + mvp[8] * z + mvp[12];
    const cy = mvp[1] * x + mvp[5] * y + mvp[9] * z + mvp[13];
    const cz = mvp[2] * x + mvp[6] * y + mvp[10] * z + mvp[14];
    const cw = mvp[3] * x + mvp[7] * y + mvp[11] * z + mvp[15];
    if (cw <= 0.03) return null;
    const ndcX = cx / cw;
    const ndcY = cy / cw;
    const ndcZ = cz / cw;
    return {
      sx: (ndcX * 0.5 + 0.5) * cssW,
      sy: (0.5 - ndcY * 0.5) * cssH,
      ndcZ,
      w: cw,
    };
  }

  function compileShader(gl, type, source) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      const msg = gl.getShaderInfoLog(shader);
      gl.deleteShader(shader);
      throw new Error(`Shader compile error: ${msg}`);
    }
    return shader;
  }

  function createProgram(gl, vsSrc, fsSrc) {
    const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
    const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      const msg = gl.getProgramInfoLog(prog);
      gl.deleteProgram(prog);
      throw new Error(`Program link error: ${msg}`);
    }
    return prog;
  }

  const POINT_VS = `
    attribute vec3 aPos;
    attribute vec3 aColor;
    attribute float aSize;
    attribute float aAlpha;
    uniform mat4 uMvp;
    uniform mat4 uView;
    uniform float uDpr;
    varying vec3 vColor;
    varying float vAlpha;
    varying float vShade;
    void main() {
      vec4 viewPos = uView * vec4(aPos, 1.0);
      gl_Position = uMvp * vec4(aPos, 1.0);
      float dist = max(0.35, -viewPos.z);
      gl_PointSize = clamp(aSize * uDpr * (2.6 / dist), 1.5, 22.0);
      vColor = aColor;
      vAlpha = aAlpha;
      vShade = clamp(1.16 - (dist - 1.7) * 0.13, 0.56, 1.15);
    }
  `;

  const POINT_FS = `
    precision mediump float;
    varying vec3 vColor;
    varying float vAlpha;
    varying float vShade;
    void main() {
      vec2 d = gl_PointCoord - vec2(0.5);
      float r = length(d);
      if (r > 0.5) discard;
      float soft = 1.0 - smoothstep(0.32, 0.5, r);
      gl_FragColor = vec4(vColor * vShade, vAlpha * soft);
    }
  `;

  const LINE_VS = `
    attribute vec3 aPos;
    uniform mat4 uMvp;
    void main() {
      gl_Position = uMvp * vec4(aPos, 1.0);
    }
  `;

  const LINE_FS = `
    precision mediump float;
    uniform vec4 uColor;
    void main() {
      gl_FragColor = uColor;
    }
  `;

  const SPRITE_VS = `
    attribute vec3 aCenter;
    attribute vec2 aCorner;
    attribute vec2 aTileCR;
    attribute vec3 aBorderColor;
    uniform mat4 uMvp;
    uniform mat4 uView;
    uniform vec2 uGridSize;
    uniform float uTileWorldSize;
    varying vec2 vLocalUV;
    varying vec2 vAtlasUV;
    varying vec3 vBorderColor;
    void main() {
      vec3 right = vec3(uView[0][0], uView[1][0], uView[2][0]);
      vec3 up = vec3(uView[0][1], uView[1][1], uView[2][1]);
      vec4 viewCenter = uView * vec4(aCenter, 1.0);
      float dist = max(0.35, -viewCenter.z);
      float worldSz = clamp(uTileWorldSize * (0.65 + 0.16 * dist), 0.032, 0.17);
      vec3 worldPos = aCenter + (right * aCorner.x + up * aCorner.y) * worldSz;
      gl_Position = uMvp * vec4(worldPos, 1.0);
      vLocalUV = aCorner + vec2(0.5);
      vec2 flippedUV = vec2(vLocalUV.x, 1.0 - vLocalUV.y);
      vAtlasUV = (aTileCR + flippedUV) / uGridSize;
      vBorderColor = aBorderColor;
    }
  `;

  const SPRITE_FS = `
    precision mediump float;
    uniform sampler2D uSpriteTex;
    varying vec2 vLocalUV;
    varying vec2 vAtlasUV;
    varying vec3 vBorderColor;
    void main() {
      float edge = min(min(vLocalUV.x, 1.0 - vLocalUV.x), min(vLocalUV.y, 1.0 - vLocalUV.y));
      if (edge < 0.065) {
        gl_FragColor = vec4(vBorderColor, 0.96);
        return;
      }
      float lum = texture2D(uSpriteTex, vAtlasUV).r;
      vec3 bg = vec3(0.043, 0.043, 0.047);
      vec3 col = mix(bg, vec3(lum), 0.96);
      gl_FragColor = vec4(col, 1.0);
    }
  `;

  function extractSpriteItems(meta) {
    if (!meta) return [];
    if (Array.isArray(meta.items)) return meta.items;
    const n = Number(meta.count || (meta.idx ? meta.idx.length : 0));
    const items = new Array(n);
    for (let i = 0; i < n; i++) {
      items[i] = {
        idx: meta.idx[i],
        t: meta.t[i],
        p: meta.p[i],
        col: meta.col[i],
        row: meta.row[i],
        x2: meta.x2[i],
        y2: meta.y2[i],
        x3: meta.x3[i],
        y3: meta.y3[i],
        z3: meta.z3[i],
      };
    }
    return items;
  }

  function buildWireframeVertices() {
    const s = 1.04;
    const pts = [];
    const addEdge = (x0, y0, z0, x1, y1, z1) => {
      pts.push(x0, y0, z0, x1, y1, z1);
    };
    // Bounding cube (12 edges)
    addEdge(-s, -s, -s, s, -s, -s);
    addEdge(s, -s, -s, s, s, -s);
    addEdge(s, s, -s, -s, s, -s);
    addEdge(-s, s, -s, -s, -s, -s);

    addEdge(-s, -s, s, s, -s, s);
    addEdge(s, -s, s, s, s, s);
    addEdge(s, s, s, -s, s, s);
    addEdge(-s, s, s, -s, -s, s);

    addEdge(-s, -s, -s, -s, -s, s);
    addEdge(s, -s, -s, s, -s, s);
    addEdge(s, s, -s, s, s, s);
    addEdge(-s, s, -s, -s, s, s);

    // Subtle origin cross-axes
    addEdge(-s, 0, 0, s, 0, 0);
    addEdge(0, -s, 0, 0, s, 0);
    addEdge(0, 0, -s, 0, 0, s);

    return new Float32Array(pts);
  }

  function createUmap3DViewer(options) {
    const {
      glCanvas,
      hudCanvas,
      statusEl,
      classColors,
      getClassName,
      onSpinChange,
    } = options;

    let yaw = DEFAULT_CAMERA.yaw;
    let pitch = DEFAULT_CAMERA.pitch;
    let distance = DEFAULT_CAMERA.distance;
    let autoSpin = false;
    let spinRafId = null;
    let lastSpinTs = 0;

    let currentMode = "digits";
    let currentAtlas = null;
    let currentUmap3d = null;
    let normParams = null; // { cx, cy, cz, invHalfSpan }
    let centroids = []; // [{ cls, x, y, z }]
    let livePoints = [];
    let liveActiveIdx = 0;
    let statusMessage = null;
    let displayMode = "dots"; // "dots" | "images"
    let spriteMeta = null;
    let spriteImg = null;
    let normSamples = []; // [{ ...item, nx, ny, nz }]

    let cssW = 440;
    let cssH = 275;
    let dpr = 2;

    // WebGL resources
    let gl = null;
    let pointProg = null;
    let lineProg = null;
    let spriteProg = null;
    let pointVbo = null;
    let lineVbo = null;
    let spriteVbo = null;
    let spriteTex = null;
    let spriteTexReady = false;
    let spriteVertCount = 0;
    let lineVertCount = 0;
    let correctCount = 0;
    let mistakeCount = 0;
    let fallbackPoints = []; // Used only if WebGL is unavailable

    function initWebGL() {
      if (!glCanvas) return false;
      const attrs = { antialias: true, alpha: false, preserveDrawingBuffer: true };
      const ctx = glCanvas.getContext("webgl", attrs) || glCanvas.getContext("experimental-webgl", attrs);
      if (!ctx) return false;

      try {
        pointProg = createProgram(ctx, POINT_VS, POINT_FS);
        lineProg = createProgram(ctx, LINE_VS, LINE_FS);
        spriteProg = createProgram(ctx, SPRITE_VS, SPRITE_FS);
      } catch (err) {
        console.warn("3D UMAP WebGL shader init failed, using Canvas 2D fallback:", err);
        return false;
      }

      pointVbo = ctx.createBuffer();
      lineVbo = ctx.createBuffer();
      spriteVbo = ctx.createBuffer();
      spriteTex = ctx.createTexture();
      const wire = buildWireframeVertices();
      lineVertCount = wire.length / 3;
      ctx.bindBuffer(ctx.ARRAY_BUFFER, lineVbo);
      ctx.bufferData(ctx.ARRAY_BUFFER, wire, ctx.STATIC_DRAW);

      gl = ctx;
      return true;
    }

    const hasWebGL = initWebGL();

    function normalizeCoord(x, y, z) {
      if (!normParams) return { x: 0, y: 0, z: 0 };
      return {
        x: clamp((x - normParams.cx) * normParams.invHalfSpan, -1.45, 1.45),
        y: clamp((y - normParams.cy) * normParams.invHalfSpan, -1.45, 1.45),
        z: clamp((z - normParams.cz) * normParams.invHalfSpan, -1.45, 1.45),
      };
    }

    function uploadSpriteTexture() {
      if (!hasWebGL || !gl || !spriteTex || !spriteImg) {
        spriteTexReady = false;
        return;
      }
      gl.bindTexture(gl.TEXTURE_2D, spriteTex);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, spriteImg);
      spriteTexReady = true;
    }

    function rebuildSpriteBuffer() {
      spriteVertCount = 0;
      if (!hasWebGL || !gl || !spriteVbo || !normSamples.length) return;
      const rgbCache = classColors.map(hexToRgb01);
      const errRgb = hexToRgb01("#e5484d");
      const CORNERS = [
        [-0.5, -0.5],
        [0.5, -0.5],
        [0.5, 0.5],
        [-0.5, -0.5],
        [0.5, 0.5],
        [-0.5, 0.5],
      ];
      // 10 floats per vertex: [cx, cy, cz, cornerX, cornerY, col, row, r, g, b]
      const STRIDE = 10;
      const data = new Float32Array(normSamples.length * 6 * STRIDE);
      let cursor = 0;
      for (let i = 0; i < normSamples.length; i++) {
        const it = normSamples[i];
        const isMistake = it.t !== it.p;
        const rgb = isMistake ? errRgb : (rgbCache[it.t] || [0.63, 0.63, 0.65]);
        for (let v = 0; v < 6; v++) {
          data[cursor++] = it.nx;
          data[cursor++] = it.ny;
          data[cursor++] = it.nz;
          data[cursor++] = CORNERS[v][0];
          data[cursor++] = CORNERS[v][1];
          data[cursor++] = it.col;
          data[cursor++] = it.row;
          data[cursor++] = rgb[0];
          data[cursor++] = rgb[1];
          data[cursor++] = rgb[2];
        }
      }
      gl.bindBuffer(gl.ARRAY_BUFFER, spriteVbo);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
      spriteVertCount = normSamples.length * 6;
    }

    function rebuildNormSamples() {
      normSamples = [];
      const items = extractSpriteItems(spriteMeta);
      if (!items.length || !normParams) {
        spriteVertCount = 0;
        return;
      }
      for (let i = 0; i < items.length; i++) {
        const it = items[i];
        const n = normalizeCoord(it.x3, it.y3, it.z3);
        normSamples.push({ ...it, nx: n.x, ny: n.y, nz: n.z });
      }
      rebuildSpriteBuffer();
    }

    function updateStatusBadge() {
      if (!statusEl) return;
      if (statusMessage) {
        statusEl.textContent = statusMessage;
        return;
      }
      if (!currentUmap3d) {
        statusEl.textContent = "Loading 3D embedding…";
        return;
      }
      if (displayMode === "images") {
        const imgCount = spriteMeta ? Number(spriteMeta.count || normSamples.length || 300) : 300;
        const perClass = spriteMeta ? Number(spriteMeta.per_class || Math.round(imgCount / 10)) : 30;
        const engineTag = hasWebGL ? "WebGL" : "Canvas 2D";
        statusEl.textContent = `${engineTag} · ${imgCount.toLocaleString()} images (${perClass}/class) · Drag to orbit · Scroll to zoom`;
        return;
      }
      const total = currentUmap3d.count || 0;
      if (hasWebGL) {
        statusEl.textContent = `WebGL · ${total.toLocaleString()} pts · Drag to orbit · Scroll to zoom`;
      } else {
        statusEl.textContent = `Canvas 2D · ${fallbackPoints.length.toLocaleString()} pts · Drag to orbit`;
      }
    }

    function setDataset({ mode, atlasData, umap3dData }) {
      currentMode = mode || "digits";
      currentAtlas = atlasData || null;
      currentUmap3d = umap3dData || null;
      statusMessage = null;
      centroids = [];
      correctCount = 0;
      mistakeCount = 0;
      fallbackPoints = [];

      if (!currentAtlas || !currentUmap3d) {
        updateStatusBadge();
        render();
        return;
      }

      const b = currentUmap3d.bounds;
      const cx = (b.xmin + b.xmax) * 0.5;
      const cy = (b.ymin + b.ymax) * 0.5;
      const cz = (b.zmin + b.zmax) * 0.5;
      const span = Math.max(b.xmax - b.xmin, b.ymax - b.ymin, b.zmax - b.zmin, 1e-4);
      normParams = { cx, cy, cz, invHalfSpan: 2.0 / span };

      const count = Math.min(currentAtlas.count, currentUmap3d.count);
      const sumX = new Float64Array(10);
      const sumY = new Float64Array(10);
      const sumZ = new Float64Array(10);
      const clsCounts = new Int32Array(10);

      const rgbCache = classColors.map(hexToRgb01);
      const errRgb = hexToRgb01("#e5484d");

      // Separate correct and mistake indices so mistakes draw cleanly on top
      const correctIdx = [];
      const mistakeIdx = [];
      for (let i = 0; i < count; i++) {
        const t = currentAtlas.true[i];
        const p = currentAtlas.pred[i];
        const n = normalizeCoord(currentUmap3d.x[i], currentUmap3d.y[i], currentUmap3d.z[i]);
        sumX[t] += n.x;
        sumY[t] += n.y;
        sumZ[t] += n.z;
        clsCounts[t]++;
        if (t === p) correctIdx.push(i);
        else mistakeIdx.push(i);
      }

      for (let d = 0; d < 10; d++) {
        if (clsCounts[d] > 0) {
          centroids.push({
            cls: d,
            x: sumX[d] / clsCounts[d],
            y: sumY[d] / clsCounts[d],
            z: sumZ[d] / clsCounts[d],
          });
        }
      }

      if (hasWebGL && gl) {
        // Interleaved: [x, y, z, r, g, b, size, alpha] = 8 floats per vertex
        const STRIDE = 8;
        const data = new Float32Array(count * STRIDE);
        let cursor = 0;

        for (let k = 0; k < correctIdx.length; k++) {
          const i = correctIdx[k];
          const t = currentAtlas.true[i];
          const rgb = rgbCache[t] || [0.6, 0.6, 0.6];
          const n = normalizeCoord(currentUmap3d.x[i], currentUmap3d.y[i], currentUmap3d.z[i]);
          data[cursor++] = n.x;
          data[cursor++] = n.y;
          data[cursor++] = n.z;
          data[cursor++] = rgb[0];
          data[cursor++] = rgb[1];
          data[cursor++] = rgb[2];
          data[cursor++] = 4.1;
          data[cursor++] = 0.46;
        }

        for (let k = 0; k < mistakeIdx.length; k++) {
          const i = mistakeIdx[k];
          const n = normalizeCoord(currentUmap3d.x[i], currentUmap3d.y[i], currentUmap3d.z[i]);
          data[cursor++] = n.x;
          data[cursor++] = n.y;
          data[cursor++] = n.z;
          data[cursor++] = errRgb[0];
          data[cursor++] = errRgb[1];
          data[cursor++] = errRgb[2];
          data[cursor++] = 6.0;
          data[cursor++] = 0.94;
        }

        correctCount = correctIdx.length;
        mistakeCount = mistakeIdx.length;

        gl.bindBuffer(gl.ARRAY_BUFFER, pointVbo);
        gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
      } else {
        // Stratified 3k fallback for non-WebGL environments
        const perClassCap = 260;
        const perClassSeen = new Int32Array(10);
        for (let k = 0; k < correctIdx.length; k++) {
          const i = correctIdx[k];
          const t = currentAtlas.true[i];
          if (perClassSeen[t] >= perClassCap) continue;
          perClassSeen[t]++;
          const n = normalizeCoord(currentUmap3d.x[i], currentUmap3d.y[i], currentUmap3d.z[i]);
          fallbackPoints.push({
            x: n.x,
            y: n.y,
            z: n.z,
            color: classColors[t] + "77",
            isMistake: false,
          });
        }
        for (let k = 0; k < mistakeIdx.length && fallbackPoints.length < 3000; k++) {
          const i = mistakeIdx[k];
          const n = normalizeCoord(currentUmap3d.x[i], currentUmap3d.y[i], currentUmap3d.z[i]);
          fallbackPoints.push({
            x: n.x,
            y: n.y,
            z: n.z,
            color: "#e5484d",
            isMistake: true,
          });
        }
      }

      updateStatusBadge();
      rebuildNormSamples();
      render();
    }

    function setSpriteData({ meta, image }) {
      spriteMeta = meta || null;
      spriteImg = image || null;
      uploadSpriteTexture();
      rebuildNormSamples();
      updateStatusBadge();
      render();
    }

    function setDisplayMode(mode) {
      const next = mode === "images" ? "images" : "dots";
      if (displayMode === next) return;
      displayMode = next;
      updateStatusBadge();
      render();
    }

    function setLivePoints(points, activeIdx) {
      livePoints = Array.isArray(points) ? points : [];
      liveActiveIdx = activeIdx || 0;
      render();
    }

    function showMessage(text) {
      statusMessage = text;
      currentUmap3d = null;
      correctCount = 0;
      mistakeCount = 0;
      fallbackPoints = [];
      updateStatusBadge();
      rebuildNormSamples();
      render();
    }

    function resize() {
      const target = glCanvas || hudCanvas;
      if (!target) return;
      const rect = target.getBoundingClientRect();
      cssW = rect.width > 20 ? Math.round(rect.width) : 440;
      cssH = rect.height > 20 ? Math.round(rect.height) : Math.round((cssW * 10) / 16);
      dpr = Math.min(Math.max(window.devicePixelRatio || 1, 1), 2.5);
      const pw = Math.round(cssW * dpr);
      const ph = Math.round(cssH * dpr);

      if (glCanvas && (glCanvas.width !== pw || glCanvas.height !== ph)) {
        glCanvas.width = pw;
        glCanvas.height = ph;
      }
      if (hudCanvas && (hudCanvas.width !== pw || hudCanvas.height !== ph)) {
        hudCanvas.width = pw;
        hudCanvas.height = ph;
      }
      render();
    }

    function getMatrices() {
      const cosP = Math.cos(pitch);
      const eye = [
        distance * cosP * Math.sin(yaw),
        distance * Math.sin(pitch),
        distance * cosP * Math.cos(yaw),
      ];
      const view = mat4LookAt(eye, [0, 0, 0], [0, 1, 0]);
      const proj = mat4Perspective(FOV_RAD, cssW / Math.max(1, cssH), 0.02, 22.0);
      const mvp = mat4Multiply(proj, view);
      return { view, mvp };
    }

    function renderWebGL(view, mvp) {
      if (!gl) return;
      gl.viewport(0, 0, glCanvas.width, glCanvas.height);
      gl.clearColor(0.0588, 0.0588, 0.0627, 1.0); // #0f0f10
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

      // 1. Subtle wireframe bounding cube & axes
      gl.useProgram(lineProg);
      gl.uniformMatrix4fv(gl.getUniformLocation(lineProg, "uMvp"), false, mvp);
      gl.uniform4f(gl.getUniformLocation(lineProg, "uColor"), 0.93, 0.93, 0.93, 0.085);
      gl.bindBuffer(gl.ARRAY_BUFFER, lineVbo);
      const linePosLoc = gl.getAttribLocation(lineProg, "aPos");
      gl.enableVertexAttribArray(linePosLoc);
      gl.vertexAttribPointer(linePosLoc, 3, gl.FLOAT, false, 0, 0);
      gl.drawArrays(gl.LINES, 0, lineVertCount);
      gl.disableVertexAttribArray(linePosLoc);

      if (displayMode === "images") {
        if (!spriteProg || !spriteTexReady || spriteVertCount === 0 || !spriteMeta) return;
        gl.enable(gl.DEPTH_TEST);
        gl.depthMask(true);
        gl.disable(gl.BLEND);

        gl.useProgram(spriteProg);
        gl.uniformMatrix4fv(gl.getUniformLocation(spriteProg, "uMvp"), false, mvp);
        gl.uniformMatrix4fv(gl.getUniformLocation(spriteProg, "uView"), false, view);
        gl.uniform2f(
          gl.getUniformLocation(spriteProg, "uGridSize"),
          Number(spriteMeta.cols || 60),
          Number(spriteMeta.rows || 50)
        );
        gl.uniform1f(
          gl.getUniformLocation(spriteProg, "uTileWorldSize"),
          normSamples.length > 600 ? 0.056 : 0.088
        );

        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, spriteTex);
        gl.uniform1i(gl.getUniformLocation(spriteProg, "uSpriteTex"), 0);

        gl.bindBuffer(gl.ARRAY_BUFFER, spriteVbo);
        const SPRITE_STRIDE = 10 * 4;
        const locCenter = gl.getAttribLocation(spriteProg, "aCenter");
        const locCorner = gl.getAttribLocation(spriteProg, "aCorner");
        const locCR = gl.getAttribLocation(spriteProg, "aTileCR");
        const locBorder = gl.getAttribLocation(spriteProg, "aBorderColor");

        gl.enableVertexAttribArray(locCenter);
        gl.vertexAttribPointer(locCenter, 3, gl.FLOAT, false, SPRITE_STRIDE, 0);
        gl.enableVertexAttribArray(locCorner);
        gl.vertexAttribPointer(locCorner, 2, gl.FLOAT, false, SPRITE_STRIDE, 3 * 4);
        gl.enableVertexAttribArray(locCR);
        gl.vertexAttribPointer(locCR, 2, gl.FLOAT, false, SPRITE_STRIDE, 5 * 4);
        gl.enableVertexAttribArray(locBorder);
        gl.vertexAttribPointer(locBorder, 3, gl.FLOAT, false, SPRITE_STRIDE, 7 * 4);

        gl.drawArrays(gl.TRIANGLES, 0, spriteVertCount);

        gl.disableVertexAttribArray(locCenter);
        gl.disableVertexAttribArray(locCorner);
        gl.disableVertexAttribArray(locCR);
        gl.disableVertexAttribArray(locBorder);
        gl.disable(gl.DEPTH_TEST);
        gl.enable(gl.BLEND);
        return;
      }

      if (displayMode !== "dots" || correctCount + mistakeCount === 0) return;

      // 2. 10,000 UMAP points
      gl.useProgram(pointProg);
      gl.uniformMatrix4fv(gl.getUniformLocation(pointProg, "uMvp"), false, mvp);
      gl.uniformMatrix4fv(gl.getUniformLocation(pointProg, "uView"), false, view);
      gl.uniform1f(gl.getUniformLocation(pointProg, "uDpr"), dpr);

      gl.bindBuffer(gl.ARRAY_BUFFER, pointVbo);
      const STRIDE_BYTES = 8 * 4;
      const locPos = gl.getAttribLocation(pointProg, "aPos");
      const locCol = gl.getAttribLocation(pointProg, "aColor");
      const locSize = gl.getAttribLocation(pointProg, "aSize");
      const locAlpha = gl.getAttribLocation(pointProg, "aAlpha");

      gl.enableVertexAttribArray(locPos);
      gl.vertexAttribPointer(locPos, 3, gl.FLOAT, false, STRIDE_BYTES, 0);
      gl.enableVertexAttribArray(locCol);
      gl.vertexAttribPointer(locCol, 3, gl.FLOAT, false, STRIDE_BYTES, 3 * 4);
      gl.enableVertexAttribArray(locSize);
      gl.vertexAttribPointer(locSize, 1, gl.FLOAT, false, STRIDE_BYTES, 6 * 4);
      gl.enableVertexAttribArray(locAlpha);
      gl.vertexAttribPointer(locAlpha, 1, gl.FLOAT, false, STRIDE_BYTES, 7 * 4);

      gl.depthMask(false);
      if (correctCount > 0) {
        gl.drawArrays(gl.POINTS, 0, correctCount);
      }
      if (mistakeCount > 0) {
        gl.drawArrays(gl.POINTS, correctCount, mistakeCount);
      }
      gl.depthMask(true);

      gl.disableVertexAttribArray(locPos);
      gl.disableVertexAttribArray(locCol);
      gl.disableVertexAttribArray(locSize);
      gl.disableVertexAttribArray(locAlpha);
    }

    function renderHud(mvp) {
      if (!hudCanvas) return;
      const ctx = hudCanvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, cssW, cssH);

      if (!hasWebGL) {
        ctx.fillStyle = "#0f0f10";
        ctx.fillRect(0, 0, cssW, cssH);
        if (displayMode === "dots") {
          const projected = [];
          for (let i = 0; i < fallbackPoints.length; i++) {
            const pt = fallbackPoints[i];
            const p = projectPoint(pt.x, pt.y, pt.z, mvp, cssW, cssH);
            if (p) projected.push({ sx: p.sx, sy: p.sy, z: p.ndcZ, color: pt.color, isMistake: pt.isMistake });
          }
          projected.sort((a, b) => b.z - a.z);
          for (let i = 0; i < projected.length; i++) {
            const p = projected[i];
            ctx.fillStyle = p.color;
            if (p.isMistake) {
              ctx.beginPath();
              ctx.arc(p.sx, p.sy, 2.0, 0, Math.PI * 2);
              ctx.fill();
            } else {
              ctx.fillRect(p.sx - 1.0, p.sy - 1.0, 2.0, 2.0);
            }
          }
        }
      }

      if (!currentUmap3d) {
        ctx.fillStyle = "#85858b";
        ctx.font = '12px "IBM Plex Mono", monospace';
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(statusMessage || "Loading 3D UMAP atlas…", cssW / 2, cssH / 2);
        return;
      }

      if (displayMode === "images" && !hasWebGL) {
        if (!spriteMeta || !spriteImg || !normSamples.length) {
          ctx.fillStyle = "#85858b";
          ctx.font = '12px "IBM Plex Mono", monospace';
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText("Loading sample images…", cssW / 2, cssH / 2);
          return;
        }
        const tileSize = spriteMeta.tile_size || 28;
        const projTiles = [];
        const limit = Math.min(300, normSamples.length);
        for (let i = 0; i < limit; i++) {
          const it = normSamples[i];
          const p = projectPoint(it.nx, it.ny, it.nz, mvp, cssW, cssH);
          if (p) projTiles.push({ ...it, ...p });
        }
        projTiles.sort((a, b) => b.ndcZ - a.ndcZ);

        for (let i = 0; i < projTiles.length; i++) {
          const tile = projTiles[i];
          const sz = clamp(42 / tile.w, 9, 54);
          const half = sz * 0.5;
          const dx = tile.sx - half;
          const dy = tile.sy - half;
          const isMistake = tile.t !== tile.p;

          ctx.fillStyle = "#0b0b0c";
          ctx.fillRect(dx, dy, sz, sz);
          ctx.drawImage(
            spriteImg,
            tile.col * tileSize,
            tile.row * tileSize,
            tileSize,
            tileSize,
            dx,
            dy,
            sz,
            sz
          );
          ctx.strokeStyle = isMistake ? "#e5484d" : (classColors[tile.t] || "#a1a1a6");
          ctx.lineWidth = 1.2;
          ctx.strokeRect(dx + 0.5, dy + 0.5, sz - 1, sz - 1);
        }
      } else if (displayMode === "images" && (!spriteMeta || !spriteImg || !normSamples.length)) {
        ctx.fillStyle = "#85858b";
        ctx.font = '12px "IBM Plex Mono", monospace';
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText("Loading 3,000 sample images…", cssW / 2, cssH / 2);
        return;
      }

      // Project & depth-sort 10 class centroid labels (back to front)
      const isFashion = currentMode === "fashion";
      const projCentroids = [];
      for (let i = 0; i < centroids.length; i++) {
        const c = centroids[i];
        const p = projectPoint(c.x, c.y, c.z, mvp, cssW, cssH);
        if (p) projCentroids.push({ ...c, ...p });
      }
      projCentroids.sort((a, b) => b.ndcZ - a.ndcZ);

      ctx.font = `${isFashion ? "700 11.5px" : "700 13px"} "IBM Plex Mono", monospace`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";

      for (let i = 0; i < projCentroids.length; i++) {
        const c = projCentroids[i];
        const label = getClassName ? getClassName(c.cls, currentMode) : String(c.cls);
        ctx.fillStyle = "rgba(15, 15, 16, 0.92)";
        ctx.strokeStyle = (classColors[c.cls] || "#a1a1a6") + "bb";
        ctx.lineWidth = 1.35;
        if (isFashion) {
          const bw = Math.max(34, Math.ceil(ctx.measureText(label).width) + 14);
          const bh = 19;
          ctx.fillRect(c.sx - bw / 2, c.sy - bh / 2, bw, bh);
          ctx.strokeRect(c.sx - bw / 2 + 0.5, c.sy - bh / 2 + 0.5, bw - 1, bh - 1);
        } else {
          ctx.beginPath();
          ctx.arc(c.sx, c.sy, 11.5, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
        }
        ctx.fillStyle = "#ffffff";
        ctx.fillText(label, c.sx, c.sy + 0.5);
      }

      // Live drawn 3D trajectory & active pin(s)
      if (!livePoints.length || !normParams) return;
      const mapped = [];
      for (let i = 0; i < livePoints.length; i++) {
        const pt = livePoints[i];
        if (typeof pt.x !== "number" || typeof pt.y !== "number" || typeof pt.z !== "number") continue;
        const n = normalizeCoord(pt.x, pt.y, pt.z);
        const p = projectPoint(n.x, n.y, n.z, mvp, cssW, cssH);
        if (p) mapped.push({ ...pt, ...p, origIdx: i });
      }
      if (!mapped.length) return;

      if (mapped.length > 1) {
        ctx.save();
        ctx.beginPath();
        ctx.setLineDash([4, 4]);
        ctx.strokeStyle = "rgba(237, 237, 237, 0.42)";
        ctx.lineWidth = 1.25;
        mapped.forEach((m, idx) => {
          if (idx === 0) ctx.moveTo(m.sx, m.sy);
          else ctx.lineTo(m.sx, m.sy);
        });
        ctx.stroke();
        ctx.restore();
      }

      const drawOrder = mapped
        .slice()
        .sort((a, b) => (a.origIdx === liveActiveIdx ? 1 : b.origIdx === liveActiveIdx ? -1 : b.ndcZ - a.ndcZ));

      for (let k = 0; k < drawOrder.length; k++) {
        const m = drawOrder[k];
        const isAct = m.origIdx === liveActiveIdx;

        if (displayMode === "images" && m.thumbCanvas) {
          const sz = isAct ? clamp(68 / m.w, 22, 72) : clamp(52 / m.w, 16, 56);
          const half = sz * 0.5;
          const dx = m.sx - half;
          const dy = m.sy - half;

          ctx.fillStyle = isAct ? "rgba(71, 168, 255, 0.34)" : "rgba(71, 168, 255, 0.2)";
          ctx.fillRect(dx - 3, dy - 3, sz + 6, sz + 6);

          ctx.fillStyle = "#0b0b0c";
          ctx.fillRect(dx, dy, sz, sz);
          ctx.drawImage(m.thumbCanvas, 0, 0, 28, 28, dx, dy, sz, sz);

          ctx.strokeStyle = "#47a8ff";
          ctx.lineWidth = isAct ? 2.2 : 1.5;
          ctx.strokeRect(dx - 0.5, dy - 0.5, sz + 1, sz + 1);
          if (isAct) {
            ctx.strokeStyle = "#ededed";
            ctx.lineWidth = 1;
            ctx.strokeRect(dx - 2, dy - 2, sz + 4, sz + 4);
          }

          const tag = `#${m.origIdx + 1}:${m.label}`;
          ctx.font = `${isAct ? "600" : "500"} ${isAct ? 10 : 9}px "IBM Plex Mono", monospace`;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          const tw = Math.ceil(ctx.measureText(tag).width) + 8;
          const th = isAct ? 14 : 13;
          const ly = Math.max(th * 0.5 + 2, dy - th * 0.5 - 5);
          ctx.fillStyle = "rgba(15, 15, 16, 0.9)";
          ctx.fillRect(m.sx - tw * 0.5, ly - th * 0.5, tw, th);
          ctx.strokeStyle = isAct ? "rgba(71, 168, 255, 0.85)" : "rgba(237, 237, 237, 0.45)";
          ctx.lineWidth = 1;
          ctx.strokeRect(m.sx - tw * 0.5 + 0.5, ly - th * 0.5 + 0.5, tw - 1, th - 1);
          ctx.fillStyle = isAct ? "#ededed" : "#b8b8be";
          ctx.fillText(tag, m.sx, ly + 0.5);
          continue;
        }

        const r = isAct ? 11.5 : 6;

        ctx.beginPath();
        ctx.arc(m.sx, m.sy, r, 0, Math.PI * 2);
        ctx.fillStyle = isAct ? "rgba(71, 168, 255, 0.28)" : "rgba(71, 168, 255, 0.16)";
        ctx.fill();

        ctx.beginPath();
        ctx.arc(m.sx, m.sy, isAct ? 7.2 : 4.2, 0, Math.PI * 2);
        ctx.strokeStyle = isAct ? "#ededed" : "rgba(237, 237, 237, 0.72)";
        ctx.lineWidth = isAct ? 2 : 1.2;
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(m.sx, m.sy, isAct ? 3.1 : 2, 0, Math.PI * 2);
        ctx.fillStyle = "#47a8ff";
        ctx.fill();

        ctx.font = `${isAct ? "600" : "500"} ${isAct ? 10 : 9}px "IBM Plex Mono", monospace`;
        ctx.fillStyle = isAct ? "#ededed" : "#a1a1a6";
        ctx.textAlign = "center";
        ctx.fillText(`#${m.origIdx + 1}:${m.label}`, m.sx, Math.max(12, m.sy - (isAct ? 15 : 10)));
      }
    }

    function render() {
      const { view, mvp } = getMatrices();
      if (hasWebGL) renderWebGL(view, mvp);
      renderHud(mvp);
    }

    function stopSpin() {
      if (!autoSpin) return;
      autoSpin = false;
      if (spinRafId) {
        cancelAnimationFrame(spinRafId);
        spinRafId = null;
      }
      if (onSpinChange) onSpinChange(false);
    }

    function spinStep(ts) {
      if (!autoSpin) return;
      if (lastSpinTs) {
        const dt = Math.min(0.05, (ts - lastSpinTs) / 1000);
        yaw += SPIN_RAD_PER_SEC * dt;
        render();
      }
      lastSpinTs = ts;
      spinRafId = requestAnimationFrame(spinStep);
    }

    function setAutoSpin(enabled) {
      const next = Boolean(enabled);
      if (next === autoSpin) return;
      autoSpin = next;
      if (autoSpin) {
        lastSpinTs = 0;
        spinRafId = requestAnimationFrame(spinStep);
      } else if (spinRafId) {
        cancelAnimationFrame(spinRafId);
        spinRafId = null;
      }
      if (onSpinChange) onSpinChange(autoSpin);
    }

    function resetView() {
      yaw = DEFAULT_CAMERA.yaw;
      pitch = DEFAULT_CAMERA.pitch;
      distance = DEFAULT_CAMERA.distance;
      render();
    }

    function zoomBy(scale) {
      stopSpin();
      distance = clamp(distance * scale, 0.28, 6.8);
      render();
    }

    // Orbit & zoom pointer handlers on glCanvas (supports mouse drag, wheel, and 2-finger pinch)
    const activePointers = new Map();
    let lastX = 0;
    let lastY = 0;
    let prevPinchDist = 0;

    function getPinchDistance() {
      const pts = Array.from(activePointers.values());
      if (pts.length < 2) return 0;
      const dx = pts[1].x - pts[0].x;
      const dy = pts[1].y - pts[0].y;
      return Math.hypot(dx, dy);
    }

    if (glCanvas) {
      glCanvas.addEventListener("pointerdown", (e) => {
        if (e.pointerType === "mouse" && e.button !== 0) return;
        stopSpin();
        activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
        glCanvas.classList.add("is-dragging");
        try {
          glCanvas.setPointerCapture(e.pointerId);
        } catch (_) {
          // ignore
        }
        if (activePointers.size === 1) {
          lastX = e.clientX;
          lastY = e.clientY;
        } else if (activePointers.size >= 2) {
          prevPinchDist = getPinchDistance();
        }
      });

      glCanvas.addEventListener("pointermove", (e) => {
        if (!activePointers.has(e.pointerId)) return;
        activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
        if (activePointers.size >= 2) {
          const dist = getPinchDistance();
          if (prevPinchDist > 4 && dist > 4) {
            distance = clamp(distance * (prevPinchDist / dist), 0.28, 6.8);
            render();
          }
          prevPinchDist = dist;
          return;
        }
        const dx = e.clientX - lastX;
        const dy = e.clientY - lastY;
        lastX = e.clientX;
        lastY = e.clientY;
        yaw -= dx * 0.0085;
        pitch = clamp(pitch + dy * 0.0085, -1.48, 1.48);
        render();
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
          glCanvas.classList.remove("is-dragging");
        }
      };
      glCanvas.addEventListener("pointerup", endDrag);
      glCanvas.addEventListener("pointercancel", endDrag);

      glCanvas.addEventListener(
        "wheel",
        (e) => {
          e.preventDefault();
          e.stopPropagation();
          stopSpin();
          distance = clamp(distance * (1 + e.deltaY * 0.0011), 0.28, 6.8);
          render();
        },
        { passive: false }
      );

      glCanvas.addEventListener("dblclick", () => {
        resetView();
      });
    }

    return {
      setDataset,
      setSpriteData,
      setDisplayMode,
      setLivePoints,
      resize,
      render,
      resetView,
      zoomBy,
      getCameraDistance: () => distance,
      setAutoSpin,
      isAutoSpinning: () => autoSpin,
      showMessage,
      isWebGL: () => hasWebGL,
    };
  }

  global.FeatureScopeUmap3D = {
    projectEmbedding3D,
    createUmap3DViewer,
  };
})(window);

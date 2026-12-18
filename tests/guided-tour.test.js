const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

class FakeElement {
  constructor(id = "") {
    this.id = id;
    this.children = [];
    this.dataset = {};
    this.hidden = false;
    this.listeners = {};
    this.parentNode = null;
    this.style = {};
    this.classList = {
      values: new Set(),
      add: (...names) => names.forEach((name) => this.classList.values.add(name)),
      remove: (...names) => names.forEach((name) => this.classList.values.delete(name)),
      toggle: (name, force) => {
        if (force === undefined) {
          if (this.classList.values.has(name)) {
            this.classList.values.delete(name);
            return false;
          }
          this.classList.values.add(name);
          return true;
        }
        if (force) this.classList.values.add(name);
        else this.classList.values.delete(name);
        return Boolean(force);
      },
      contains: (name) => this.classList.values.has(name),
    };
  }

  set innerHTML(value) {
    if (value === "") this.children = [];
  }

  appendChild(child) {
    if (child.parentNode) child.parentNode.removeChild(child);
    this.children.push(child);
    child.parentNode = this;
    return child;
  }

  append(...children) {
    children.forEach((child) => this.appendChild(child));
  }

  insertBefore(child, reference) {
    if (child.parentNode) child.parentNode.removeChild(child);
    const index = this.children.indexOf(reference);
    this.children.splice(index < 0 ? this.children.length : index, 0, child);
    child.parentNode = this;
    return child;
  }

  removeChild(child) {
    const index = this.children.indexOf(child);
    if (index >= 0) this.children.splice(index, 1);
    child.parentNode = null;
  }

  addEventListener(type, callback) {
    (this.listeners[type] ||= []).push(callback);
  }

  dispatch(type, event = {}) {
    (this.listeners[type] || []).forEach((callback) => callback(event));
  }

  setAttribute() {}
  querySelector() {
    return null;
  }
  querySelectorAll() {
    return [];
  }
  focus() {}
}

function createTourHarness() {
  const elements = new Map();
  const timers = new Map();
  let nextTimerId = 0;
  const getElement = (id) => {
    if (!elements.has(id)) elements.set(id, new FakeElement(id));
    return elements.get(id);
  };
  const home = new FakeElement("home");
  const portalIds = [
    "canvas-panel-head",
    "canvas-frame",
    "canvas-brush-controls",
    "block-presets",
    "block-seg-strip",
    "block-distort",
    "panel-duel",
    "duel-probs-wrap",
    "xray-digit-pills",
    "fashion-stage-controls",
    "xray-specialist-note",
    "decomp-strip",
    "nn-graph-wrap",
    "conv1-grid-block",
    "conv2-grid-block",
    "conv3-grid-block",
    "umap-block",
    "atlas-toolbar",
    "dual-atlas-grid",
  ];
  portalIds.forEach((id) => {
    const element = getElement(id);
    element.parentNode = home;
    home.children.push(element);
  });

  const document = {
    body: getElement("body"),
    getElementById: getElement,
    createElement: (tag) => new FakeElement(tag),
    createComment: (text) => new FakeElement(text),
  };
  const window = {
    addEventListener() {},
    requestAnimationFrame: (callback) => callback(),
  };
  const context = {
    window,
    document,
    requestAnimationFrame: window.requestAnimationFrame,
    setInterval: (callback) => {
      const id = ++nextTimerId;
      timers.set(id, callback);
      return id;
    },
    clearInterval: (id) => timers.delete(id),
    setTimeout: (callback) => {
      const id = ++nextTimerId;
      timers.set(id, callback);
      return id;
    },
    clearTimeout: (id) => timers.delete(id),
  };
  const source = fs.readFileSync(
    path.join(__dirname, "..", "web", "guided-tour.js"),
    "utf8"
  );
  vm.runInNewContext(source, context);

  return {
    document,
    window,
    home,
    portalIds,
  };
}

function createStudioMock() {
  return {
    getState: () => ({
      activeMode: "digits",
      hasInk: true,
      isFullscreen: false,
      isUmapFullscreen: false,
      isInspectorOpen: false,
      segmentedCount: 1,
      cfg: { itemSingular: "digit", itemPlural: "digits" },
    }),
    getUiComplexity: () => "beginner",
    computeActiveNeuronTrace: () => [],
    clearNeuronSelection() {},
    setUmapAutoSpin() {},
    setLeftDrawerTab() {},
    setStudioTab() {},
    setLenisEnabled() {},
    syncScrollLayout() {},
    scheduleInference() {},
    renderUmap() {},
    renderAtlas() {},
    revealFullStudio() {},
  };
}

test("5-phase tour starts at 01 / 05 with concept strip + dataset cards and no blocking interstitial", async () => {
  const { document, window } = createTourHarness();
  const tour = window.FeatureScopeTour;
  tour.init(createStudioMock());
  await tour.start();

  assert.equal(document.getElementById("tour-step-pill").textContent, "01 / 05");
  const bodyChildren = document.getElementById("tour-body").children;
  assert.equal(bodyChildren[0].className, "tour-concept-strip");
  assert.equal(bodyChildren[1].className, "tour-ds-grid");
  assert.equal(document.getElementById("tour-progress").children.length, 5);
});

test("Phase 2 merges Canvas + Distortion + Duel, Phase 3 merges Decomp + X-Ray, and stop restores all DOM homes", async () => {
  const { document, window, home, portalIds } = createTourHarness();
  const tour = window.FeatureScopeTour;
  tour.init(createStudioMock());
  await tour.start();

  // Advance directly to Phase 2 (no interstitial click needed)
  document.getElementById("tour-next-btn").dispatch("click");
  await Promise.resolve();
  assert.equal(document.getElementById("tour-step-pill").textContent, "02 / 05");
  assert.equal(document.getElementById("canvas-frame").parentNode.parentNode.parentNode.id, "tour-body");
  assert.equal(document.getElementById("block-distort").parentNode.parentNode.parentNode.id, "tour-body");
  assert.equal(document.getElementById("panel-duel").parentNode.parentNode.parentNode.id, "tour-body");
  assert.equal(document.getElementById("duel-probs-wrap").parentNode.parentNode.parentNode.id, "tour-body");

  // Advance directly to Phase 3 (merged Decomp + X-Ray)
  document.getElementById("tour-next-btn").dispatch("click");
  await Promise.resolve();
  assert.equal(document.getElementById("tour-step-pill").textContent, "03 / 05");
  assert.equal(document.getElementById("decomp-strip").parentNode.parentNode.id, "tour-body");
  assert.equal(document.getElementById("nn-graph-wrap").parentNode.parentNode.id, "tour-body");

  // Exit tour -> every portal node returns cleanly to its original home
  await tour.stop({ revealStudio: true, markSeen: false });
  portalIds.forEach((id) => {
    assert.equal(document.getElementById(id).parentNode, home, `${id} should be restored to home`);
  });
});

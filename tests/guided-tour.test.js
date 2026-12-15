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
    this.classList = {
      values: new Set(),
      add: (...names) => names.forEach((name) => this.classList.values.add(name)),
      remove: (...names) => names.forEach((name) => this.classList.values.delete(name)),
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
  ["studio-mode-bar", "canvas-panel-head", "canvas-frame", "canvas-brush-controls"].forEach(
    (id) => {
      const element = getElement(id);
      element.parentNode = home;
      home.children.push(element);
    }
  );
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
    flushTimers() {
      for (const [id, callback] of timers) {
        timers.delete(id);
        callback();
      }
    },
  };
}

test("the next phase switches in the background behind the interstitial once covered", async () => {
  const { document, window, flushTimers } = createTourHarness();
  const studio = {
    getState: () => ({
      activeMode: "digits",
      hasInk: true,
      isFullscreen: false,
      segmentedCount: 1,
      cfg: { itemSingular: "digit", itemPlural: "digits" },
    }),
    setLenisEnabled() {},
    syncScrollLayout() {},
  };
  const tour = window.FeatureScopeTour;

  tour.init(studio);
  await tour.start();

  const interstitialButton = document.getElementById("tour-interstitial-btn");
  interstitialButton.dispatch("click", { stopPropagation() {} });
  flushTimers();

  document.getElementById("tour-next-btn").dispatch("click");

  // While the interstitial is still fading in, phase 1 stays behind it (no flash)
  assert.equal(document.getElementById("tour-step-pill").textContent, "01 / 08");
  assert.equal(document.getElementById("tour-body").children[0].className, "tour-ds-grid");
  assert.equal(
    document.getElementById("tour-interstitial-title").textContent,
    "Draw or load a digit"
  );

  // Once the interstitial has fully faded in, phase 2 mounts in the background before clicking Continue
  flushTimers();
  assert.equal(document.getElementById("tour-step-pill").textContent, "02 / 08");
  assert.equal(document.getElementById("tour-body").children[0].className, "tour-two-col");
  assert.equal(document.getElementById("tour-interstitial").hidden, false);

  // Clicking Continue fades out the interstitial onto the already-switched phase 2
  interstitialButton.dispatch("click", { stopPropagation() {} });
  assert.equal(document.getElementById("tour-step-pill").textContent, "02 / 08");
  flushTimers();
  assert.equal(document.getElementById("tour-interstitial").hidden, true);
});

test("clicking Continue early switches phases immediately before fade-out", async () => {
  const { document, window, flushTimers } = createTourHarness();
  const studio = {
    getState: () => ({
      activeMode: "digits",
      hasInk: true,
      isFullscreen: false,
      segmentedCount: 1,
      cfg: { itemSingular: "digit", itemPlural: "digits" },
    }),
    setLenisEnabled() {},
    syncScrollLayout() {},
  };
  const tour = window.FeatureScopeTour;

  tour.init(studio);
  await tour.start();

  const interstitialButton = document.getElementById("tour-interstitial-btn");
  interstitialButton.dispatch("click", { stopPropagation() {} });
  flushTimers();

  document.getElementById("tour-next-btn").dispatch("click");
  assert.equal(document.getElementById("tour-step-pill").textContent, "01 / 08");

  // Dismissing before the 450ms cover timer fires still switches before fade-out starts
  interstitialButton.dispatch("click", { stopPropagation() {} });
  assert.equal(document.getElementById("tour-step-pill").textContent, "02 / 08");
  assert.equal(document.getElementById("tour-body").children[0].className, "tour-two-col");
  flushTimers();
  assert.equal(document.getElementById("tour-interstitial").hidden, true);
});

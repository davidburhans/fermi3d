// Frontend render tests for showcase/index.html — run with: node tests/frontend/render_test.mjs
//
// History: the 2.5 s job poll first rebuilt the whole gallery DOM every time
// (destroying each <model-viewer>, resetting its camera). The first fix
// persisted the card elements but kept calling appendChild per poll — and
// appendChild on an attached node DETACHES+REATTACHES it, re-firing
// model-viewer's connected/disconnected callbacks and resetting the camera
// anyway. This stub models real move semantics (attach counts) so that class
// of bug fails here instead of in someone's browser.

import { readFileSync, writeFileSync, mkdtempSync } from 'fs';
import { dirname, join } from 'path';
import { fileURLToPath } from 'url';
import { tmpdir } from 'os';

const here = dirname(fileURLToPath(import.meta.url));
const html = readFileSync(join(here, '..', '..', 'showcase', 'index.html'), 'utf8');

// --- extract the render functions and their state from the page source -------
const names = ['renderJobs', 'renderGallery', 'makeCard', 'jobsSignature', 'updateElapsed',
               'escapeHtml', 'openModal', 'closeModal', 'enlargeJob'];
const parts = [
  html.match(/let lastJobsSig = .*?\n/)[0],
  html.match(/const galleryCards = .*?\n/)[0],
  html.match(/const galleryJobs = .*?\n/)[0],
  html.match(/let openJobId = .*?\n/)[0],
];
for (const name of names) {
  const m = html.match(new RegExp(`function ${name}\\(.*?\\n\\}\\n`, 's'));
  if (!m) throw new Error(`could not extract function ${name} from index.html`);
  parts.push(m[0]);
}
parts.push(`export { ${names.join(', ')} };`);
const modPath = join(mkdtempSync(join(tmpdir(), 'fermi3d-fe-')), 'render_funcs.mjs');
writeFileSync(modPath, parts.join('\n'));

// --- mini DOM with REAL move semantics ----------------------------------------
// insertBefore/appendChild detach the node from its old parent first (like the
// real DOM) and count every attach. A card that is merely polled must show
// zero additional attaches.
const stats = { attaches: 0, detaches: 0, innerHTMLSets: {}, creates: 0 };

class MiniNode {
  constructor(tag) {
    this.tagName = String(tag).toUpperCase();
    this.parentNode = null;
    this.children = [];
    this.style = {};
    this.textContent = '';
    this.className = '';
    this._innerHTML = '';
  }
  get previousElementSibling() {
    if (!this.parentNode) return null;
    const i = this.parentNode.children.indexOf(this);
    return i > 0 ? this.parentNode.children[i - 1] : null;
  }
  get nextElementSibling() {
    if (!this.parentNode) return null;
    const sibs = this.parentNode.children;
    const i = sibs.indexOf(this);
    return i >= 0 && i < sibs.length - 1 ? sibs[i + 1] : null;
  }
  get firstElementChild() { return this.children[0] || null; }
  appendChild(node) { this.insertBefore(node, null); return node; }
  insertBefore(node, ref) {
    if (node.parentNode) { // real DOM: a move is a detach followed by an insert
      node.parentNode.children.splice(node.parentNode.children.indexOf(node), 1);
      node.parentNode = null;
      stats.detaches++;
    }
    node.parentNode = this;
    if (ref) {
      const i = this.children.indexOf(ref);
      if (i === -1) throw new Error('insertBefore: reference node is not a child');
      this.children.splice(i, 0, node);
    } else {
      this.children.push(node);
    }
    stats.attaches++;
    return node;
  }
  remove() {
    if (!this.parentNode) return;
    this.parentNode.children.splice(this.parentNode.children.indexOf(this), 1);
    this.parentNode = null;
    stats.detaches++;
  }
  set innerHTML(v) {
    this._innerHTML = v;
    this.children = []; // markup parsing is out of scope; cards are built via createElement
    stats.innerHTMLSets[this.id || this.tagName] = (stats.innerHTMLSets[this.id || this.tagName] || 0) + 1;
  }
  get innerHTML() { return this._innerHTML; }
  addEventListener() {}
  getAttribute(name) { return this._attrs ? (this._attrs[name] ?? null) : null; }
  setAttribute(name, value) { (this._attrs ||= {})[name] = String(value); }
  hasAttribute(name) { return this._attrs != null && name in this._attrs; }
  removeAttribute(name) { if (this._attrs) delete this._attrs[name]; }
  querySelector() { return null; }
}

const byId = {};
function el(id) {
  if (!byId[id]) { const n = new MiniNode('div'); n.id = id; byId[id] = n; }
  return byId[id];
}
globalThis.document = {
  getElementById: el,
  createElement: (tag) => { stats.creates++; return new MiniNode(tag); },
  querySelector: () => null,
  body: new MiniNode('body'),
};
globalThis.window = {};
globalThis.$ = (id) => document.getElementById(id);

const { renderJobs, renderGallery, openModal, closeModal, enlargeJob } = await import(modPath);

const job = (over = {}) => ({
  id: 'abc123', kind: 'single', photos: ['t1'], low_vram: true, status: 'done',
  created: 1000, updated: 2000, elapsed: 0, client_id: 'c', error: '',
  model: 'abc123_core.glb', ...over,
});

let failures = 0;
function check(name, ok, detail = '') {
  console.log(`${name}: ${ok ? 'PASS' : 'FAIL'}${detail ? ` (${detail})` : ''}`);
  if (!ok) failures++;
}

// Card identity comes from the model src inside the card's innerHTML — the
// page itself sets no test hooks.
const cardKey = (c) => (c._innerHTML.match(/models\/([^."]+)/) || [, '?'])[1];

const gallery = el('gallery');
const jobsArea = el('jobsArea');

// --- jobs table: signature gating ---------------------------------------------
const j1 = [job()];
renderJobs(j1);
const setsAfterFirst = stats.innerHTMLSets.jobsArea || 0;
renderJobs(j1);
renderJobs(j1);
check('identical-poll table skip', (stats.innerHTMLSets.jobsArea || 0) === setsAfterFirst);

renderJobs([job({ status: 'running', elapsed: 5 })]);
check('status-change rerender', (stats.innerHTMLSets.jobsArea || 0) > setsAfterFirst);

const beforeElapsed = stats.innerHTMLSets.jobsArea;
renderJobs([job({ status: 'running', elapsed: 9 })]);
check('elapsed-tick skip', stats.innerHTMLSets.jobsArea === beforeElapsed);

// --- gallery: the regression that survived round one ---------------------------
// The API returns jobs newest-first (store.all_jobs sorts by created desc) and
// renderGallery preserves the order it is given; it does not sort itself.
const g1 = [job({ id: 'g2', model: 'g2.glb', created: 1001 }),
            job({ id: 'g1', model: 'g1.glb', created: 1000 })];
renderGallery(g1);
check('first render creates two cards', stats.creates === 2, `creates=${stats.creates}`);
const attachesAfterFirst = stats.attaches;
const detachesAfterFirst = stats.detaches;

// Identical polls: ZERO DOM mutation of any kind on the gallery.
renderGallery(g1);
renderGallery(g1);
renderGallery(g1);
check('identical poll: no attaches', stats.attaches === attachesAfterFirst,
  `attaches ${attachesAfterFirst} -> ${stats.attaches}`);
check('identical poll: no detaches', stats.detaches === detachesAfterFirst,
  `detaches ${detachesAfterFirst} -> ${stats.detaches}`);
check('identical poll: no new cards', stats.creates === 2);

check('gallery order follows the API (newest first)',
  gallery.children.map(cardKey).join(',') === 'g2,g1',
  gallery.children.map(cardKey).join(','));

// A NEWER job arrives at the head of the API list; it attaches once and the
// existing cards are not moved.
const g2 = [job({ id: 'g3', model: 'g3.glb', created: 1002 }), ...g1];
const beforeAdd = stats.attaches;
renderGallery(g2);
check('new card attaches exactly once', stats.attaches - beforeAdd === 1,
  `delta=${stats.attaches - beforeAdd}`);
check('new card prepended, old cards untouched',
  gallery.children.map(cardKey).join(',') === 'g3,g2,g1',
  gallery.children.map(cardKey).join(','));

// Deleting the MIDDLE job must not move the survivors (deletions happen first).
const g3 = [g2[0], g2[2]]; // [g3, g1] — g2 deleted
const beforeDel = stats.attaches;
renderGallery(g3);
check('middle deletion: no survivor moves', stats.attaches === beforeDel,
  `delta=${stats.attaches - beforeDel}`);
check('middle deletion: order correct',
  gallery.children.map(cardKey).join(',') === 'g3,g1',
  gallery.children.map(cardKey).join(','));

// A model change rebuilds only that card.
const beforeRebuild = stats.creates;
renderGallery([job({ id: 'g3', model: 'g3-v2.glb', created: 1002 }), g1[1]]);
check('model change rebuilds one card', stats.creates === beforeRebuild + 1);
check('model change: order kept',
  gallery.children.map(cardKey).join(',') === 'g3-v2,g1',
  gallery.children.map(cardKey).join(','));

// Full teardown.
const beforeEmpty = stats.detaches;
renderGallery([]);
check('empty list detaches every card', gallery.children.length === 0);

// --- error-text changes re-render the table ------------------------------------
renderJobs([job({ id: 'e1', status: 'failed', error: 'boom' })]);
const beforeErr = stats.innerHTMLSets.jobsArea;
renderJobs([job({ id: 'e1', status: 'failed', error: 'boom2' })]);
check('error-change rerender', stats.innerHTMLSets.jobsArea > beforeErr);

// --- modal: persistent, zoom-preserving, delete-aware ---------------------------
renderGallery(g1); // repopulate the gallery (and galleryJobs) with g2 (newest), g1
const modalJob = { id: 'g1', kind: 'single', photos: ['t'], low_vram: true, status: 'done',
                   created: 1000, updated: 2000, elapsed: 0, client_id: 'c', error: '',
                   model: 'g1.glb' };
enlargeJob('g1');
check('enlarge opens the modal with the right model',
  el('modal').hidden === false && el('bigViewer').getAttribute('src') === '/models/g1.glb');
check('body scroll locked while open', document.body.style.overflow === 'hidden');

// Polling must not touch the modal or its viewer (the flicker lesson, applied
// to the modal: a rebuilt viewer would lose the user's zoom every 2.5 s).
const modalSetsBefore = stats.innerHTMLSets['modal'] || 0;
const attachesBeforeModal = stats.attaches;
renderGallery(g1);
check('poll keeps the modal open', el('modal').hidden === false);
check('poll does not rebuild modal markup', (stats.innerHTMLSets['modal'] || 0) === modalSetsBefore);
check('poll does not move modal DOM', stats.attaches === attachesBeforeModal);

// Re-opening the SAME model must not change src (no reload, no flicker).
const srcBefore = el('bigViewer').getAttribute('src');
closeModal();
enlargeJob('g1');
check('re-open same model: src unchanged', el('bigViewer').getAttribute('src') === srcBefore);

// Opening a DIFFERENT model swaps src once.
enlargeJob('g2');
check('different model swaps src', el('bigViewer').getAttribute('src') === '/models/g2.glb');

// Deleting the open job (from another tab, or here) closes the modal.
renderGallery([g1[0]]); // only g2 remains; g1... wait g2 is open. Delete g2 instead:
renderGallery([g1[1]]); // only g1 remains; the open job g2 is gone
check('deleting the open job closes the modal', el('modal').hidden === true);
check('body scroll restored', document.body.style.overflow === '');

// enlargeJob on an unknown id is a no-op, not a crash.
closeModal();
enlargeJob('does-not-exist');
check('enlarge unknown id is a no-op', el('modal').hidden === true);

process.exit(failures === 0 ? 0 : 1);
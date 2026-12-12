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
               'escapeHtml', 'openModal', 'closeModal', 'enlargeJob',
               'repushEntry', 'retryOutbox'];
// A missing declaration must name itself. Indexing a failed match threw a bare
// TypeError at this line, which reads as a broken harness rather than as the
// page having drifted away from what the tests extract.
const declare = (pattern) => {
  const m = html.match(pattern);
  if (!m) throw new Error(`could not extract declaration ${pattern} from index.html`);
  return m[0];
};
const parts = [
  declare(/let lastJobsSig = .*?\n/),
  declare(/const galleryCards = .*?\n/),
  declare(/const galleryJobs = .*?\n/),
  declare(/let openJobId = .*?\n/),
  // The re-entrancy flag belongs to the retry loop, so it is extracted with it
  // rather than stubbed: the guard is only meaningful as real per-page state.
  declare(/let repushInFlight = .*?\n/),
];
for (const name of names) {
  // The optional `async ` prefix matters: repushEntry/retryOutbox are async, and
  // dropping the keyword would emit a function body containing `await`.
  const m = html.match(new RegExp(`(async\\s+)?function ${name}\\(.*?\\n\\}\\n`, 's'));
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

const { renderJobs, renderGallery, openModal, closeModal, enlargeJob,
        retryOutbox } = await import(modPath);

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

// --- a note on a live job is not a failure -------------------------------------
// An OOM retry writes its explanation into `error` while the job is still queued.
// Painting that red made a job that went on to succeed look failed for two
// minutes (2026-12-11 22:43). Only terminal states may render .err.
renderJobs([job({ id: 'n1', status: 'queued', error: 'ran out of GPU memory; retrying' })]);
check('queued job with a note uses .notice, not .err',
  el('jobsArea').innerHTML.includes('class="notice"') &&
  !el('jobsArea').innerHTML.includes('class="err"'),
  el('jobsArea').innerHTML.slice(0, 160));
renderJobs([job({ id: 'n1', status: 'running', error: 'ran out of GPU memory; retrying' })]);
check('running job with a note uses .notice, not .err',
  el('jobsArea').innerHTML.includes('class="notice"') &&
  !el('jobsArea').innerHTML.includes('class="err"'));
renderJobs([job({ id: 'n1', status: 'failed', error: 'boom' })]);
check('failed job still uses .err',
  el('jobsArea').innerHTML.includes('class="err"') &&
  !el('jobsArea').innerHTML.includes('class="notice"'));
renderJobs([job({ id: 'n1', status: 'done', error: '', model: 'n1.glb' })]);
check('done job with no error renders neither',
  !el('jobsArea').innerHTML.includes('class="err"') &&
  !el('jobsArea').innerHTML.includes('class="notice"'));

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

// --- outbox: the splice(-1) data-loss regression -------------------------------
// retryOutbox walks a SNAPSHOT of the outbox and awaits a fetch per entry.
// Anything that mutates the outbox during that await — deleteJob removing by
// client_id, or a fresh submit being pushed — makes indexOf return -1, and
// splice(-1, 1) removes the LAST element. An unconfirmed submission then
// vanishes without ever being retried: the exact loss the outbox exists to
// prevent. Reproduced 2026-12-11 by interleaving a stale snapshot with a
// concurrent drain.
globalThis.outbox = [];
globalThis.saveOutbox = () => {};
globalThis.banner = () => {};
globalThis.hideBannerIfEmpty = () => {};
globalThis.refreshJobs = () => {};
const tick = () => new Promise((resolve) => setTimeout(resolve, 0));

// A gate every in-flight fetch parks on, opened for ALL waiters at once. A
// per-call resolver would leave the first caller awaiting a promise nothing
// ever settles, and the suite would hang instead of failing.
let gateOpen = false;
let gateWaiters = [];
let fetches = 0;
const openGate = () => {
  gateOpen = true;
  gateWaiters.splice(0).forEach((resolve) => resolve());
};
const holdFetches = () => {
  gateOpen = false;
  gateWaiters = [];
  fetches = 0;
  globalThis.fetch = async () => {
    fetches++;
    if (!gateOpen) await new Promise((resolve) => gateWaiters.push(resolve));
    return { ok: true };
  };
};

// (a) An entry removed mid-repush must not splice away an unrelated one.
holdFetches();
globalThis.outbox = [{ client_id: 'A' }];
const runA = retryOutbox();
await tick();
globalThis.outbox = [{ client_id: 'C' }];   // A deleted elsewhere; C just submitted
openGate();
await runA;
check('a removed entry does not splice away an unrelated submission',
  globalThis.outbox.some((e) => e.client_id === 'C'),
  `outbox=${JSON.stringify(globalThis.outbox)}`);

// (b) A second call while one is in flight must be skipped, not double-sent.
holdFetches();
globalThis.outbox = [{ client_id: 'D' }];
const runD = retryOutbox();
await tick();
// Bounded: with the guard missing this call blocks on the same held fetch, and
// an unbounded await would hang the suite rather than report a failure.
const secondReturned = await Promise.race([
  retryOutbox().then(() => true, () => false),
  new Promise((resolve) => setTimeout(() => resolve(false), 300)),
]);
check('overlapping retry is skipped instead of double-sent',
  secondReturned && fetches === 1, `fetches=${fetches}, returned=${secondReturned}`);
openGate();
await runD;
await tick();

// (c) The guard must clear afterwards, or nothing would ever retry again.
globalThis.outbox = [{ client_id: 'E' }];
globalThis.fetch = async () => ({ ok: true });
await retryOutbox();
check('re-entrancy guard clears after a completed retry', globalThis.outbox.length === 0,
  JSON.stringify(globalThis.outbox));

process.exit(failures === 0 ? 0 : 1);
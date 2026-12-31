// Run with: node --test src/bin/ai/serve/app_file_preview.test.cjs
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const { test } = require("node:test");
const html = fs.readFileSync(path.join(__dirname, "app.html"), "utf8");
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const markdown = script.slice(script.indexOf("// --- markdown"), script.indexOf("function sessionTitle("));
class EventSource {
  constructor() { this.listeners = new Map(); }
  addEventListener(type, listener) {
    if (!this.listeners.has(type)) this.listeners.set(type, new Set());
    this.listeners.get(type).add(listener);
  }
  removeEventListener(type, listener) {
    const listeners = this.listeners.get(type);
    listeners?.delete(listener);
    if (!listeners?.size) this.listeners.delete(type);
  }
  emit(type, event = {}) {
    event.type = type;
    event.preventDefault ??= () => {};
    for (const listener of [...(this.listeners.get(type) || [])]) listener(event);
  }
}
class Node {
  constructor() { this.children = []; this.dataset = {}; this.attributes = {}; this.style = {}; this.className = ""; this.open = false; this.isConnected = true; }
  get textContent() { return this.text || this.children.map((child) => child.textContent).join(""); }
  set textContent(value) { this.text = value; this.children = []; }
  get classList() { return { add: (name) => { this.className += " " + name; } }; }
  setAttribute(key, value) { this.attributes[key] = value; }
  removeAttribute(key) { if (key === "data-file-path") delete this.dataset.filePath; }
  append(...nodes) { for (const node of nodes) this.appendChild(node); }
  appendChild(node) { if (node.fragment) this.children.push(...node.children); else this.children.push(node); return node; }
  focus() { this.focused = true; }
  scrollIntoView(options) { this.scrolled = options; }
  showModal() { this.open = true; }
  close() { this.open = false; }
  closest() { return null; }
  setPointerCapture(id) { this.pointerId = id; }
  getBoundingClientRect() {
    const base = this.initialRect || { left: 100, top: 80, width: 900, height: 600 };
    return Object.fromEntries(Object.entries(base).map(([key, value]) => [key, parseFloat(this.style[key]) || value]));
  }
}
function harness() {
  const nodes = new Map(), reads = [], checks = [], jobs = [], copied = [], connection = {};
  const get = (id) => { if (!nodes.has(id)) nodes.set(id, new Node()); return nodes.get(id); };
  const context = vm.createContext({
    console, AbortController, URLSearchParams, sessionId: "session-a", NETWORK_READ_TIMEOUT_MS: 5000,
    esc: (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]),
    $: get, currentSessionConnection: () => connection,
    window: Object.assign(new EventSource(), { innerWidth: 1200, innerHeight: 900, matchMedia: () => ({ matches: false }) }),
    document: Object.assign(new EventSource(), { documentElement: { getAttribute: () => "light" }, createElement: () => new Node(),
      createDocumentFragment: () => Object.assign(new Node(), { fragment: true }) }),
    copyCodeText: async (text) => { copied.push(text); return true; },
    queueMicrotask: (job) => jobs.push(job),
    withReadDeadline: (_url, _timeout, read) => read(new AbortController().signal),
    api: (url, opts) => new Promise((resolve) => checks.push({ url, opts, resolve: (data) => resolve({ json: async () => data }) })),
    readJsonWithDeadline: (url, timeout, signal) => new Promise((resolve, reject) => reads.push({ url, timeout, signal, resolve, reject })),
  });
  vm.runInContext(markdown, context);
  // Exercise the modal with the clipboard boundary substituted, not the DOM fallback.
  context.copyCodeText = async (text) => { copied.push(text); return true; };
  return { context, get, reads, checks, jobs, copied, render: (text, preserve = false) => context.renderMarkdown(text, false, false, preserve) };
}
function trigger(path = "/workspace/src/main.rs", line = "12", end = line, sid = null) {
  const node = new Node();
  node.dataset = { filePath: path, fileLine: line, fileEnd: end };
  node.title = path + ":" + line + (end === line ? "" : "-" + end);
  node.closest = () => sid ? { dataset: { messageSession: sid } } : null;
  return node;
}
test("local Markdown citations render compact inactive labels until checked", () => {
  const h = harness();
  const rendered = h.render("[main.rs](/workspace/src/main.rs:12-14) and [guide](src/guide.md#L3-L5)");
  assert.doesNotMatch(rendered, /href="#file-preview"/);
  assert.match(rendered, /data-file-path="\/workspace\/src\/main.rs" data-file-line="12" data-file-end="14"/);
  assert.match(rendered, />main.rs:12-14<\/a>/);
  assert.match(rendered, /data-file-path="src\/guide.md" data-file-line="3" data-file-end="5"/);
  assert.match(rendered, />guide:3-5<\/a>/);
});
test("inline path citations are candidates while ordinary code and fenced code stay literal", () => {
  const h = harness();
  assert.match(h.render("`main.rs:2`"), /<a data-file-path="main.rs"[^>]*>main.rs:2<\/a>/);
  assert.match(h.render("`src/under_score.rs:4`"), /data-file-path="src\/under_score.rs"/);
  assert.doesNotMatch(h.render("`main.rs` and `let x = 1;`"), /data-file-path/);
  assert.doesNotMatch(h.render("```rust\n[main.rs](/workspace/main.rs:2)\n```"), /data-file-path/);
});
test("path attributes and labels escape HTML, quotes, ampersands and angle destinations", () => {
  const h = harness();
  const rendered = h.render('[<img>](/workspace/a"&b.rs:2) [space](</workspace/a b.rs:3>)');
  assert.match(rendered, /data-file-path="\/workspace\/a&quot;&amp;b.rs"/);
  assert.match(rendered, /&lt;img&gt;:2<\/a>/);
  assert.match(rendered, /data-file-path="\/workspace\/a b.rs"/);
  assert.doesNotMatch(rendered, /<img/);
  assert.match(h.render("[under_score.rs](/workspace/under_score.rs:4)"), />under_score.rs:4<\/a>/);
  assert.match(h.render("[<https://example.org>](/workspace/main.rs:2)"), />&lt;https:\/\/example.org&gt;:2<\/a>/);
});
test("ordinary URLs and media stay browser links; unsafe schemes and invalid lines are not file links", () => {
  const h = harness();
  assert.match(h.render("[web](https://example.org/a_(b))"), /href="https:\/\/example.org\/a_\(b\)" target="_blank"/);
  assert.match(h.render("[audio](https://example.org/a.mp3)"), /<audio/);
  for (const destination of ["javascript:alert(1)", "file:///etc/passwd", "//host/a.rs:2", "/a.rs:0", "/a.rs:4-2", "/a.rs:9007199254740992", "mailto:a@b.rs"]) {
    assert.doesNotMatch(h.render(`[file](${destination})`), /data-file-path/, destination);
  }
  assert.doesNotMatch(h.render("\\[file](/workspace/main.rs:2)"), /data-file-path/);
  assert.doesNotMatch(h.render("![image](/workspace/image.png)"), /data-file-path/);
});
test("composer source-preserving rendering does not compact references or change code spans", () => {
  const h = harness();
  const rendered = h.render("[main.rs](/workspace/main.rs:2) `main.rs:2`", true);
  assert.doesNotMatch(rendered, /data-file-path/);
  assert.match(rendered, /\[main.rs\]\(\/workspace\/main.rs:2\)/);
  assert.match(rendered, /<code>main.rs:2<\/code>/);
});
test("citation checks batch unique paths and activate confirmed links in place", async () => {
  const h = harness();
  const first = trigger("settings.py", "1134", "1143", "source-session");
  const second = trigger("settings.py", "1120", "1128", "source-session");
  const missing = trigger("absent.py", "1", "1", "source-session");
  h.context.queueFileReferences({ querySelectorAll: () => [first, second, missing] });
  assert.equal(h.jobs.length, 1);
  const pending = h.jobs.shift()();
  assert.equal(first.href, undefined);
  assert.equal(h.checks[0].url, "/sessions/source-session/file-preview");
  assert.equal(h.checks[0].opts.method, "POST");
  assert.deepEqual(JSON.parse(h.checks[0].opts.body), ["settings.py", "absent.py"]);
  h.checks[0].resolve(["/workspace/aeolus_llm/settings.py", null]);
  await pending;
  assert.equal(first.href, "#file-preview");
  assert.equal(first.attributes["aria-haspopup"], "dialog");
  assert.equal(first.dataset.filePath, "/workspace/aeolus_llm/settings.py");
  assert.equal(first.title, "/workspace/aeolus_llm/settings.py:1134-1143");
  assert.equal(second.href, "#file-preview");
  assert.equal(second.dataset.fileLine, "1120");
  assert.equal(missing.href, undefined);
  assert.equal(missing.dataset.filePath, undefined);
});
test("citation validation cannot link a reference after the displayed session changes", async () => {
  const h = harness(), candidate = trigger("main.rs");
  h.context.queueFileReferences({ querySelectorAll: () => [candidate] });
  const pending = h.jobs.shift()();
  h.context.sessionId = "session-b";
  h.checks[0].resolve(["/workspace/main.rs"]);
  await pending;
  assert.equal(candidate.href, undefined);
});
test("preview reads the cited session endpoint and highlights the requested range as text", async () => {
  const h = harness(), link = trigger("/workspace/main.rs", "12", "13", "source-session");
  const pending = h.context.openFilePreview(link);
  assert.equal(h.get("file-preview").open, true);
  const url = new URL(h.reads[0].url, "https://host");
  assert.equal(url.pathname, "/sessions/source-session/file-preview");
  assert.equal(url.searchParams.get("path"), "/workspace/main.rs");
  assert.equal(url.searchParams.get("line"), "12");
  h.reads[0].resolve({ path: "/workspace/main.rs", content: "// context\nlet x = \"<script>\";\n\n", start_line: 11, truncated: true });
  await pending;
  const rows = h.get("file-preview-code").children;
  assert.equal(rows.length, 3);
  assert.equal(rows[0].children[0].textContent, "11");
  assert.match(rows[1].className, /selected/);
  assert.match(rows[2].className, /selected/);
  assert.equal(rows[1].scrolled.block, "center");
  assert.equal(rows[1].children[1].textContent, 'let x = "<script>";');
  assert.match(h.get("file-preview-status").textContent, /Current file · read-only · excerpt/);
  await h.get("file-preview-copy").onclick();
  assert.deepEqual(h.copied, ["/workspace/main.rs"]);
  h.context.closeFilePreview();
  assert.equal(h.reads[0].signal.aborted, true);
  assert.equal(link.focused, true);
});
test("a newer request, a closed modal or a switched session cannot receive a stale file", async () => {
  const h = harness();
  const first = h.context.openFilePreview(trigger("/workspace/old.rs"));
  const second = h.context.openFilePreview(trigger("/workspace/new.rs"));
  assert.equal(h.reads[0].signal.aborted, true);
  h.get("file-preview").onclose(); // A queued close event must not close the reopened modal.
  assert.equal(h.get("file-preview").open, true);
  h.reads[0].resolve({ path: "old.rs", content: "old", start_line: 1 });
  await first;
  assert.equal(h.get("file-preview-code").textContent, "");
  h.context.sessionId = "session-b";
  h.reads[1].resolve({ path: "new.rs", content: "new", start_line: 1 });
  await second;
  assert.equal(h.get("file-preview-code").textContent, "");
  h.context.closeFilePreview();
});
test("missing files, denied access and out-of-range lines produce visible messages", async () => {
  const h = harness();
  const pending = h.context.openFilePreview(trigger());
  h.reads[0].reject(new Error("403 File is outside the session directories"));
  await pending;
  assert.match(h.get("file-preview-status").textContent, /Cannot preview file: 403/);
  const retry = h.context.openFilePreview(trigger());
  h.reads[1].resolve({ path: "/workspace/main.rs", content: "short", start_line: 1 });
  await retry;
  assert.match(h.get("file-preview-status").textContent, /cited line is outside/);
});
test("click routing intercepts file references without changing ordinary links", () => {
  const h = harness(), calls = [], link = trigger();
  h.context.openFilePreview = (node) => calls.push(node);
  let prevented = 0;
  h.context.handlePreviewClick({ target: { closest: (selector) => selector === "a[href][data-file-path]" ? link : null }, preventDefault: () => prevented++ });
  h.context.handlePreviewClick({ target: { closest: () => null }, preventDefault: () => prevented++ });
  assert.equal(prevented, 1);
  assert.deepEqual(calls, [link]);
});
test("file preview uses an accessible native dialog, constrained viewport and read-only source", () => {
  assert.match(html, /<dialog id="file-preview" aria-labelledby="file-preview-title">/);
  assert.match(html, /id="file-preview-code" tabindex="0" aria-label="Read-only file contents"/);
  assert.match(html, /#file-preview::backdrop/);
  // The default desktop frame leaves room to move, and its grip stays above the scrollable source.
  assert.match(html, /height:min\(840px,80dvh\)/);
  assert.match(html, /width:min\(1100px,85vw\)/);
  assert.match(html, /#file-preview-resize \{[^}]*z-index:2[^}]*width:40px; height:40px[^}]*border:2px solid var\(--acc\)/);
  assert.match(script, /dialog\.oncancel = \(event\) => \{ event\.preventDefault\(\); closeFilePreview\(\); \}/);
});
test("phone file previews separate the path from actions and wrap source without changing desktop rules", () => {
  const phone = html.match(/@media \(max-width:700px\) \{([\s\S]*?)\n\}/)?.[1];
  assert.ok(phone, "phone media rules must exist");
  assert.match(phone, /\.file-preview-header \{[^}]*flex-wrap:wrap[^}]*gap:6px[^}]*padding:10px/);
  assert.match(phone, /#file-preview-title \{[^}]*flex:0 0 100%[^}]*font-size:12px[^}]*line-height:1\.35/);
  assert.match(phone, /\.file-preview-header button \{[^}]*min-height:44px[^}]*font-size:12px/);
  assert.match(phone, /#file-preview-code \{[^}]*font-size:12px[^}]*line-height:1\.5/);
  assert.match(phone, /\.file-preview-line \{[^}]*min-width:0[^}]*align-items:flex-start/);
  assert.match(phone, /\.file-preview-number \{[^}]*padding:0 6px/);
  assert.match(phone, /\.file-preview-text \{[^}]*flex:1 1 0[^}]*min-width:0[^}]*white-space:pre-wrap[^}]*overflow-wrap:anywhere/);
  assert.match(html, /\.file-preview-line \{ display:flex; min-width:max-content; \}/);
  assert.match(html, /\.file-preview-text \{ padding-right:16px; white-space:pre; \}/);
});

test("phone preview keeps the complete path, long source and selected line in the existing DOM", async () => {
  const h = harness();
  h.context.window.innerWidth = 360;
  h.context.window.innerHeight = 800;
  const file = "/data00/home/wangwenchao.129/rust_tools/src/bin/ai/driver/system_prompts/task_convergence.md";
  const longLine = "x".repeat(400);
  const pending = h.context.openFilePreview(trigger(file, "12", "12"));
  h.reads[0].resolve({ path: file, content: "before\n" + longLine + "\nafter", start_line: 11, end_line: 13 });
  await pending;
  assert.equal(h.get("file-preview-title").textContent, file);
  const rows = h.get("file-preview-code").children;
  assert.equal(rows.length, 3);
  assert.equal(rows[1].children[0].textContent, "12");
  const source = rows[1].children[1];
  const text = source.children.length
    ? source.children.map((token) => token.textContent).join("") : source.textContent;
  assert.equal(text, longLine);
  assert.match(rows[1].className, /selected/);
  assert.ok(parseFloat(h.get("file-preview").style.width) <= 336, "phone window stays inside viewport margins");
  h.context.closeFilePreview();
});

test("moving and resizing stay within the viewport including narrow phones", () => {
  const h = harness();
  const rect = h.context.clampFilePreviewGeometry({ left: 9000, top: -100, width: 5000, height: 1 }, 1200, 900);
  assert.deepEqual(JSON.parse(JSON.stringify(rect)), { left: 12, top: 12, width: 1176, height: 240 });
  const phone = h.context.clampFilePreviewGeometry({ left: -10, top: 10000, width: 900, height: 600 }, 320, 200);
  assert.deepEqual(JSON.parse(JSON.stringify(phone)), { left: 12, top: 12, width: 296, height: 176 });
});
test("header dragging, corner resizing and arrow keys share bounded geometry and clean up", async () => {
  const h = harness(), pending = h.context.openFilePreview(trigger());
  const header = h.get("file-preview-header"), resize = h.get("file-preview-resize"), dialog = h.get("file-preview");
  let prevented = 0;
  header.onpointerdown({ button: 0, target: header, pointerId: 1, clientX: 100, clientY: 80, preventDefault: () => prevented++ });
  h.context.document.emit("pointermove", { pointerId: 2, clientX: 0, clientY: 0 });
  assert.equal(dialog.style.left, "90px");
  h.context.document.emit("pointermove", { pointerId: 1, clientX: 9000, clientY: 9000 });
  assert.equal(dialog.style.left, "168px");
  assert.equal(dialog.style.top, "168px");
  h.context.document.emit("pointerup", { pointerId: 1 });
  assert.equal(header.onpointermove, null);
  resize.onpointerdown({ button: 0, target: resize, pointerId: 3, clientX: 1000, clientY: 680, preventDefault: () => prevented++ });
  h.context.document.emit("pointermove", { pointerId: 3, clientX: 9000, clientY: 9000 });
  assert.equal(dialog.style.width, "1176px");
  assert.equal(dialog.style.height, "876px");
  h.context.document.emit("pointercancel", { pointerId: 3 });
  resize.onkeydown({ target: resize, key: "ArrowLeft", preventDefault: () => prevented++ });
  assert.equal(dialog.style.width, "1160px");
  assert.equal(prevented, 3);
  h.context.closeFilePreview();
  assert.equal(resize.onpointerdown, null);
  h.reads[0].resolve({ path: "ignored", content: "ignored" });
  await pending;
});

test("initial preview geometry leaves room to move in both directions", async () => {
  const h = harness(), dialog = h.get("file-preview");
  dialog.initialRect = { left: 12, top: 16, width: 1176, height: 868 };
  const pending = h.context.openFilePreview(trigger());
  assert.deepEqual(dialog.getBoundingClientRect(), { left: 90, top: 90, width: 1020, height: 720 });
  h.context.closeFilePreview();
  h.reads[0].resolve({ path: "ignored", content: "ignored" });
  await pending;
});

test("document drag and resize track the pointer outside handles and end on release, cancel or blur", async () => {
  const h = harness(), pending = h.context.openFilePreview(trigger());
  const header = h.get("file-preview-header"), resize = h.get("file-preview-resize"), dialog = h.get("file-preview");
  const before = dialog.getBoundingClientRect();
  // Tracking must not depend on a handle retaining native pointer capture.
  header.setPointerCapture = () => { throw new Error("pointer capture unavailable"); };
  assert.doesNotThrow(() => header.onpointerdown({ button: 0, target: header, pointerId: 7, clientX: 100, clientY: 80, preventDefault() {} }));
  h.context.document.emit("pointermove", { pointerId: 8, clientX: 120, clientY: 95 });
  assert.deepEqual(dialog.getBoundingClientRect(), before);
  h.context.document.emit("pointermove", { pointerId: 7, clientX: 120, clientY: 95, target: h.get("file-preview-code") });
  assert.equal(dialog.getBoundingClientRect().left, before.left + 20);
  assert.equal(dialog.getBoundingClientRect().top, before.top + 15);
  h.context.document.emit("pointerup", { pointerId: 8 });
  assert.ok(h.context.document.listeners.size);
  h.context.document.emit("pointerup", { pointerId: 7, clientX: 130, clientY: 100 });
  assert.equal(dialog.getBoundingClientRect().left, before.left + 30);
  assert.equal(h.context.document.listeners.size, 0);
  const moved = dialog.getBoundingClientRect();
  resize.onpointerdown({ button: 0, target: resize, pointerId: 9, clientX: 1000, clientY: 700, preventDefault() {} });
  h.context.document.emit("pointermove", { pointerId: 9, clientX: 980, clientY: 670 });
  assert.equal(dialog.getBoundingClientRect().width, moved.width - 20);
  assert.equal(dialog.getBoundingClientRect().height, moved.height - 30);
  h.context.document.emit("pointercancel", { pointerId: 9 });
  assert.equal(h.context.document.listeners.size, 0);
  resize.onpointerdown({ button: 0, target: resize, pointerId: 10, clientX: 980, clientY: 670, preventDefault() {} });
  h.context.window.emit("blur");
  assert.equal(h.context.document.listeners.size, 0);
  header.onpointerdown({ button: 0, target: header, pointerId: 11, clientX: 100, clientY: 80, preventDefault() {} });
  h.context.closeFilePreview();
  assert.equal(h.context.document.listeners.size, 0);
  assert.equal(h.context.window.listeners.size, 0);
  assert.equal(header.onpointerdown, null);
  h.reads[0].resolve({ path: "ignored", content: "ignored" });
  await pending;
});

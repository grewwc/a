// Run with: node --test src/bin/ai/serve/app_git_panel.test.cjs
// The checkpoint panel drives the same /git commands as the composer while
// rendering structured checkpoint state returned by the serve API.
const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const html = fs.readFileSync(path.join(__dirname, "app.html"), "utf8");
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
new vm.Script(script);

function between(start, end) {
  const a = script.indexOf(start), b = script.indexOf(end, a);
  assert.ok(a >= 0 && b > a, "missing page functions: " + start);
  return script.slice(a, b);
}
const marked = (name) => between("// BEGIN " + name, "// END " + name);
const settle = () => new Promise((resolve) => setImmediate(resolve));
const plain = (value) => JSON.parse(JSON.stringify(value));
const response = (body, status = 200) => ({
  ok: status >= 200 && status < 300,
  status,
  statusText: status === 200 ? "OK" : "Unavailable",
  json: async () => plain(body),
});

const checkpointState = (overrides = {}) => ({
  checkpoints: ["before", "older"],
  branches: ["main", "feature"],
  checkpoint_status: "main@before",
  checkpoint_items: [
    { name: "before", message: "Initial design", modified_at: "2026-12-29T10:00:00+08:00",
      size_bytes: 2048, storage_bytes: 1024, parent: null },
    { name: "older", message: null, modified_at: "2026-12-28T09:30:00+08:00",
      size_bytes: 512, storage_bytes: 512, parent: "before" },
  ],
  branch_items: [
    { name: "main", target: "before", is_dangling: false, is_current: true, can_delete: false },
    { name: "feature", target: "older", is_dangling: false, is_current: false, can_delete: true },
  ],
  head: { branch: "main", target: "before", detached: false },
  live_dirty: false,
  ...overrides,
});

function makeDocument() {
  const elements = new Map();
  const document = { activeElement: null, getElementById: (id) => elements.get(id) || null };
  function createElement(tag) {
    const classes = new Set();
    let textValue = "";
    const el = {
      tagName: tag.toUpperCase(),
      id: "", children: [], parentNode: null, dataset: {}, attrs: {}, style: {},
      hidden: false, disabled: false, checked: false, value: "", placeholder: "", type: "",
      get className() { return [...classes].join(" "); },
      set className(value) {
        classes.clear();
        String(value || "").split(/\s+/).filter(Boolean).forEach((name) => classes.add(name));
      },
      classList: {
        add: (...names) => names.forEach((name) => classes.add(name)),
        remove: (...names) => names.forEach((name) => classes.delete(name)),
        contains: (name) => classes.has(name),
      },
      get textContent() { return textValue + el.children.map((child) => child.textContent).join(""); },
      set textContent(value) {
        textValue = String(value == null ? "" : value);
        for (const child of el.children) child.parentNode = null;
        el.children = [];
      },
      appendChild(child) {
        if (child.parentNode) {
          child.parentNode.children = child.parentNode.children.filter((node) => node !== child);
        }
        child.parentNode = el;
        el.children.push(child);
        return child;
      },
      focus() { document.activeElement = el; },
      setAttribute(name, value) { el.attrs[name] = String(value); },
      getAttribute(name) { return el.attrs[name] == null ? null : el.attrs[name]; },
      closest(selector) {
        for (let node = el; node; node = node.parentNode) {
          if (selector === "[hidden]") { if (node.hidden) return node; continue; }
          if (selector.startsWith(".")) {
            if (node.classList.contains(selector.slice(1))) return node;
            continue;
          }
          if (node.tagName === selector.toUpperCase()) return node;
        }
        return null;
      },
      querySelectorAll(selector) {
        const parts = selector.split(",").map((part) => part.trim());
        const found = [];
        const walk = (parent) => {
          for (const child of parent.children) {
            const match = parts.some((part) => {
              if (part === '[tabindex="0"]') return child.attrs.tabindex === "0";
              if (part.startsWith(".")) return child.classList.contains(part.slice(1));
              return child.tagName === part.toUpperCase();
            });
            if (match) found.push(child);
            walk(child);
          }
        };
        walk(el);
        return found;
      },
    };
    return el;
  }
  document.createElement = createElement;
  return { document, elements, createElement };
}

function harness({ sid = "s1", respond } = {}) {
  const { document, elements, createElement } = makeDocument();
  const ids = [
    "prompt", "gitbtn", "git", "git-scrim", "gitpanel", "git-title", "git-head-label", "git-dirty-badge",
    "git-refresh", "git-close", "git-save-form", "git-save-name", "git-save-message", "git-save-submit",
    "git-notice", "git-checkpoints-section", "git-checkpoints", "git-checkpoints-count", "git-empty",
    "git-branches-section", "git-branches", "git-branches-empty", "git-new-branch", "git-clear",
    "git-footer", "git-footer-note",
    "git-dialog", "git-dialog-scrim", "git-dialog-panel", "git-dialog-title", "git-dialog-text",
    "git-dialog-field", "git-dialog-input-label", "git-dialog-input", "git-dialog-select-label",
    "git-dialog-select", "git-dialog-check", "git-dialog-switch", "git-dialog-check-text",
    "git-dialog-error", "git-dialog-actions", "git-dialog-cancel", "git-dialog-aux", "git-dialog-confirm",
    "gitconfirmwrap", "gitconfirmpanel", "gitconfirmtext", "gitcancel", "gitaccept",
  ];
  const tagFor = (id) => {
    if (id === "git-dialog-select") return "select";
    if (id === "git-dialog-input" || id === "git-dialog-switch") return "input";
    if (id === "git-dialog-cancel" || id === "git-dialog-aux" || id === "git-dialog-confirm") return "button";
    return "div";
  };
  for (const id of ids) {
    const node = createElement(tagFor(id));
    node.id = id;
    elements.set(id, node);
  }
  const el = (id) => elements.get(id);
  el("git").hidden = true;
  el("git-dialog").hidden = true;
  el("gitbtn").hidden = true;
  el("gitconfirmwrap").hidden = true;
  el("git").appendChild(el("git-scrim"));
  el("git").appendChild(el("gitpanel"));
  el("git").appendChild(el("git-dialog"));
  for (const id of ["git-refresh", "git-close", "git-save-form", "git-save-name", "git-save-message",
    "git-save-submit", "git-notice", "git-checkpoints", "git-empty", "git-branches", "git-branches-empty",
    "git-new-branch", "git-clear", "git-footer", "git-footer-note"]) el("gitpanel").appendChild(el(id));
  el("git-dialog").appendChild(el("git-dialog-scrim"));
  el("git-dialog").appendChild(el("git-dialog-panel"));
  for (const id of ["git-dialog-title", "git-dialog-text", "git-dialog-input-label", "git-dialog-input",
    "git-dialog-select-label", "git-dialog-select", "git-dialog-check", "git-dialog-switch",
    "git-dialog-check-text", "git-dialog-error", "git-dialog-cancel", "git-dialog-aux",
    "git-dialog-confirm"]) el("git-dialog-panel").appendChild(el(id));
  el("gitconfirmwrap").appendChild(el("gitconfirmpanel"));
  for (const id of ["gitconfirmtext", "gitcancel", "gitaccept"]) el("gitconfirmpanel").appendChild(el(id));
  const requests = [], calls = { loadHistory: 0, loadSessions: 0 };
  const handlers = new Map();
  const window = {
    addEventListener(type, handler) {
      if (!handlers.has(type)) handlers.set(type, []);
      handlers.get(type).push(handler);
    },
    dispatch(type, event) {
      for (const handler of handlers.get(type) || []) handler(event);
    },
  };
  const historyEntries = [{ base: true }], travel = [];
  let historyIndex = 0;
  const history = {
    get state() { return historyEntries[historyIndex]; },
    pushState(state) { historyEntries.splice(++historyIndex, historyEntries.length, state); },
    go(delta) { travel.push(delta); queueMicrotask(flushHistory); },
  };
  function flushHistory() {
    while (travel.length) {
      historyIndex += travel.shift();
      assert.ok(historyIndex >= 0 && historyIndex < historyEntries.length,
        "the checkpoint panel must not navigate away from the app");
      window.dispatch("popstate", { state: history.state });
    }
  }
  const context = vm.createContext({
    document, window, history, $: el, AbortController, TextDecoder, console,
    setTimeout, clearTimeout,
    sessionId: sid, pendingNew: null, store: { base: "https://a.test", token: "test-token" },
    localStorage: { getItem: () => null, setItem() {}, removeItem() {} },
    fetch: async (url, opts = {}) => {
      const request = {
        path: new URL(url).pathname,
        method: opts.method || "GET",
        body: opts.body ? JSON.parse(opts.body) : null,
        headers: opts.headers,
      };
      requests.push(request);
      if (respond) {
        const result = await respond(request);
        if (result) return result;
      }
      assert.fail("unexpected request: " + request.method + " " + request.path);
    },
    nativeBridgeReady: () => false,
    loadHistory: async () => { calls.loadHistory++; },
    loadSessions: async () => { calls.loadSessions++; },
    isPhoneLayout: () => false,
  });
  for (const code of [
    marked("session lifecycle"),
    between("function headers(", "const esc ="),
    marked("composer git command"),
    marked("git checkpoints panel"),
  ]) vm.runInContext(code, context);
  context.wireGit();
  const open = () => el("gitbtn").onclick({ stopPropagation() {} });
  const itemButton = (li, action) => li.querySelectorAll("button").find((button) => button.dataset.action === action);
  const back = () => { history.go(-1); flushHistory(); };
  return { context, document, el, elements, requests, calls, history, flushHistory, open, itemButton, back };
}

test("the Git button opens a structured view with HEAD, dirty badge, checkpoints and branches", async () => {
  const h = harness({ respond: () => response(checkpointState({ live_dirty: true })) });
  assert.equal(h.el("gitbtn").hidden, false);
  await h.open();
  assert.equal(h.el("git").hidden, false);
  assert.equal(h.el("gitbtn").getAttribute("aria-expanded"), "true");
  assert.equal(h.requests[0].method, "GET");
  assert.equal(h.requests[0].path, "/sessions/s1/checkpoints");
  assert.equal(h.document.activeElement, h.el("git-close"));
  assert.match(h.el("git-head-label").textContent, /main/);
  assert.match(h.el("git-head-label").textContent, /before/);
  assert.equal(h.el("git-dirty-badge").hidden, false);
  const checkpoints = h.el("git-checkpoints").children;
  assert.equal(checkpoints.length, 2);
  assert.equal(checkpoints[0].dataset.checkpoint, "before");
  assert.match(checkpoints[0].textContent, /Initial design/);
  assert.match(checkpoints[0].textContent, /HEAD/);
  assert.match(checkpoints[0].textContent, /latest/);
  assert.match(checkpoints[0].textContent, /2 KB/);
  assert.match(checkpoints[1].textContent, /from before/);
  assert.equal(h.el("git-checkpoints-count").textContent, "2");
  assert.equal(h.el("git-empty").hidden, true);
  const branches = h.el("git-branches").children;
  assert.equal(branches.length, 2);
  assert.match(branches[0].textContent, /current/);
  assert.equal(h.itemButton(branches[0], "switch"), undefined);
  assert.equal(h.itemButton(branches[0], "delete"), undefined);
  assert.ok(h.itemButton(branches[1], "switch"));
  assert.ok(h.itemButton(branches[1], "delete"));
  assert.equal(h.el("git-clear").disabled, false);
  h.el("gitpanel").onkeydown({ key: "Escape", preventDefault() {}, stopPropagation() {} });
  assert.equal(h.el("git").hidden, true);
  assert.equal(h.el("gitbtn").getAttribute("aria-expanded"), "false");
  assert.equal(h.document.activeElement, h.el("gitbtn"));
});

test("saving a checkpoint posts an escaped /git save command and clears the form", async () => {
  const saved = checkpointState({
    checkpoints: ["my-fix", "before", "older"],
    checkpoint_items: [
      { name: "my-fix", message: 'say "hi" \\ ok', modified_at: null,
        size_bytes: 100, storage_bytes: 100, parent: "before" },
      ...checkpointState().checkpoint_items,
    ],
  });
  let posts = 0;
  const h = harness({ respond: (request) => {
    if (request.method === "GET") return response(checkpointState());
    posts++;
    return response({ output: "Saved checkpoint 'my-fix'.\n", confirmation: null, ...saved });
  }});
  await h.open();
  h.el("git-save-name").value = "my fix";
  h.el("git-save-message").value = 'say "hi" \\ ok';
  await h.el("git-save-form").onsubmit({ preventDefault() {} });
  assert.equal(posts, 1);
  assert.equal(h.requests.at(-1).method, "POST");
  assert.deepEqual(h.requests.at(-1).body, {
    command: '/git save "my fix" -m "say \\"hi\\" \\\\ ok"',
    confirmed: false,
  });
  assert.equal(h.el("git-save-name").value, "");
  assert.equal(h.el("git-save-message").value, "");
  assert.match(h.el("git-notice").textContent, /Saved checkpoint/);
  assert.equal(h.el("git-notice").hidden, false);
  assert.equal(h.el("git-checkpoints").children.length, 3);
  assert.equal(h.el("git-dirty-badge").hidden, true);
});

test("checkout on a dirty live session offers save or discard and saves before switching", async () => {
  const dirty = checkpointState({ live_dirty: true });
  const switched = checkpointState({
    checkpoints: ["saved-work", "before", "older"],
    checkpoint_items: [
      { name: "saved-work", message: null, modified_at: null, size_bytes: 10, storage_bytes: 10, parent: "before" },
      ...checkpointState().checkpoint_items,
    ],
    head: { branch: null, target: "before", detached: true },
  });
  const h = harness({ respond: (request) => {
    if (request.method === "GET") return response(dirty);
    return response({
      output: "Checked out 'before'. Previous history preserved as 'saved-work'.\n",
      confirmation: null,
      ...switched,
    });
  }});
  await h.open();
  const row = h.el("git-checkpoints").children[0];
  assert.equal(h.itemButton(row, "checkout").onclick(), undefined);
  assert.equal(h.el("git-dialog").hidden, false);
  assert.equal(h.el("git-dialog-title").textContent, "Un-checkpointed changes");
  assert.equal(h.el("git-dialog-confirm").textContent, "Save & switch");
  assert.equal(h.el("git-dialog-aux").textContent, "Discard & switch");
  assert.match(h.el("git-dialog-input").value, /^before-switch-/);
  h.el("git-dialog-input").value = "saved-work";
  await h.el("git-dialog-confirm").onclick();
  assert.equal(h.el("git-dialog").hidden, true);
  assert.deepEqual(h.requests.at(-1).body, {
    command: '/git checkout --save "saved-work" "before"',
    confirmed: false,
  });
  assert.equal(h.calls.loadHistory, 1);
  assert.equal(h.calls.loadSessions, 1);
  assert.match(h.el("git-notice").textContent, /Checked out/);
  assert.equal(h.el("git-checkpoints").children.length, 3);
  assert.match(h.el("git-head-label").textContent, /detached/);
});

test("discard and switch uses the server confirmation before applying the switch", async () => {
  const dirty = checkpointState({ live_dirty: true });
  const switched = checkpointState({
    head: { branch: null, target: "before", detached: true },
  });
  let posts = 0;
  const h = harness({ respond: (request) => {
    if (request.method === "GET") return response(dirty);
    posts++;
    if (!request.body.confirmed) {
      return response({
        output: "",
        confirmation: "Live history has un-checkpointed changes. Switch to 'before'? (y/n): ",
        ...dirty,
      });
    }
    return response({
      output: "Checked out 'before' (un-checkpointed turns discarded).\n",
      confirmation: null,
      ...switched,
    });
  }});
  await h.open();
  const row = h.el("git-checkpoints").children[0];
  h.itemButton(row, "checkout").onclick();
  const pending = h.el("git-dialog-aux").onclick();
  assert.equal(h.el("git-dialog").hidden, true);
  await settle();
  assert.equal(h.el("gitconfirmwrap").hidden, false);
  assert.match(h.el("gitconfirmtext").textContent, /Switch to 'before'\?/);
  h.el("gitaccept").onclick();
  await pending;
  assert.equal(posts, 2);
  assert.deepEqual(h.requests.at(-1).body, {
    command: '/git checkout --discard "before"',
    confirmed: true,
  });
  assert.equal(h.el("gitconfirmwrap").hidden, true);
  assert.match(h.el("git-notice").textContent, /discarded/);
  assert.equal(h.calls.loadHistory, 1);
});

test("a checkout refusal for un-checkpointed changes still opens the dirty choice dialog", async () => {
  const h = harness({ respond: (request) => {
    if (request.method === "GET") return response(checkpointState({ live_dirty: false }));
    return response({
      output: "Cannot checkout 'before': live history has un-checkpointed changes "
        + "(live 3, target 1, 1 shared; 2 would be dropped). Save them first with `/git save <name>`, "
        + "or add `--discard` to discard them.\n",
      confirmation: null,
      ...checkpointState(),
    });
  }});
  await h.open();
  await h.itemButton(h.el("git-checkpoints").children[0], "checkout").onclick();
  assert.equal(h.el("git-dialog").hidden, false);
  assert.equal(h.el("git-dialog-title").textContent, "Un-checkpointed changes");
});

test("branch actions create and switch with a chosen start checkpoint", async () => {
  const created = checkpointState({
    branches: ["main", "feature", "experiment"],
    branch_items: [
      ...checkpointState().branch_items,
      { name: "experiment", target: "before", is_dangling: false, is_current: true, can_delete: true },
    ],
    head: { branch: "experiment", target: "before", detached: false },
  });
  const h = harness({ respond: (request) => {
    if (request.method === "GET") return response(checkpointState());
    return response({ output: "Switched to a new branch 'experiment'.\n", confirmation: null, ...created });
  }});
  await h.open();
  h.el("git-new-branch").onclick();
  assert.equal(h.el("git-dialog").hidden, false);
  assert.equal(h.el("git-dialog-title").textContent, "New branch");
  assert.equal(h.el("git-dialog-select").children.length, 3);
  assert.equal(h.el("git-dialog-switch").checked, true);
  h.el("git-dialog-input").value = "experiment";
  h.el("git-dialog-select").value = "before";
  await h.el("git-dialog-confirm").onclick();
  assert.deepEqual(h.requests.at(-1).body, {
    command: '/git checkout -b "experiment" "before"',
    confirmed: false,
  });
  assert.equal(h.calls.loadHistory, 1);
  // The checkpoint row's Branch action pre-fills its start checkpoint.
  const row = h.el("git-checkpoints").children.find((li) => li.dataset.checkpoint === "older");
  h.itemButton(row, "branch").onclick();
  assert.equal(h.el("git-dialog-select").value, "older");
  assert.match(h.el("git-dialog-text").textContent, /older/);
  h.el("git-dialog-input").value = "follow-up";
  h.el("git-dialog-switch").checked = false;
  await h.el("git-dialog-confirm").onclick();
  assert.deepEqual(h.requests.at(-1).body, {
    command: '/git branch "follow-up" "older"',
    confirmed: false,
  });
});

test("delete actions confirm first and clear all follows the server confirmation", async () => {
  const empty = checkpointState({
    checkpoints: [], branches: ["main"], checkpoint_status: null,
    checkpoint_items: [],
    branch_items: [{ name: "main", target: null, is_dangling: false, is_current: true, can_delete: false }],
    head: { branch: "main", target: null, detached: false },
  });
  const oneCheckpoint = checkpointState({
    checkpoints: ["older"],
    checkpoint_items: [checkpointState().checkpoint_items[1]],
  });
  const mainOnly = checkpointState({
    branches: ["main"],
    branch_items: [checkpointState().branch_items[0]],
  });
  const h = harness({ respond: (request) => {
    if (request.method === "GET") return response(checkpointState());
    if (request.body.command === '/git delete "before"') {
      return response({ output: "Deleted checkpoint 'before'.\n", confirmation: null, ...oneCheckpoint });
    }
    if (request.body.command === '/git branch -d "feature"') {
      return response({ output: "Deleted branch 'feature'. Checkpoints were kept.\n", confirmation: null, ...mainOnly });
    }
    if (request.body.command === "/git clear" && !request.body.confirmed) {
      return response({
        output: "",
        confirmation: "Permanently delete all 2 checkpoint(s)? Live history is untouched. (y/n): ",
        ...checkpointState(),
      });
    }
    if (request.body.command === "/git clear" && request.body.confirmed) {
      return response({ output: "Cleared 2 checkpoint(s).\n", confirmation: null, ...empty });
    }
    assert.fail("unexpected request: " + JSON.stringify(request.body));
  }});
  await h.open();
  // Deleting a checkpoint asks first; cancelling never posts.
  let pending = h.itemButton(h.el("git-checkpoints").children[0], "delete").onclick();
  await settle();
  assert.equal(h.el("gitconfirmwrap").hidden, false);
  assert.match(h.el("gitconfirmtext").textContent, /Delete checkpoint "before"/);
  h.el("gitcancel").onclick();
  await pending;
  assert.equal(h.requests.filter((request) => request.method === "POST").length, 0);
  pending = h.itemButton(h.el("git-checkpoints").children[0], "delete").onclick();
  await settle();
  h.el("gitaccept").onclick();
  await pending;
  assert.deepEqual(h.requests.at(-1).body, { command: '/git delete "before"', confirmed: false });
  assert.equal(h.el("git-checkpoints").children.length, 1);
  // Deleting a branch asks first as well.
  const feature = h.el("git-branches").children.find((li) => li.dataset.branch === "feature");
  pending = h.itemButton(feature, "delete").onclick();
  await settle();
  assert.match(h.el("gitconfirmtext").textContent, /Delete branch "feature"/);
  h.el("gitaccept").onclick();
  await pending;
  assert.deepEqual(h.requests.at(-1).body, { command: '/git branch -d "feature"', confirmed: false });
  // Clear all uses the server's confirmation prompt and re-posts confirmed.
  const clearing = h.el("git-clear").onclick();
  await settle();
  assert.equal(h.el("gitconfirmwrap").hidden, false);
  assert.match(h.el("gitconfirmtext").textContent, /Permanently delete all/);
  h.el("gitaccept").onclick();
  await clearing;
  assert.equal(h.requests.at(-1).body.command, "/git clear");
  assert.equal(h.requests.at(-1).body.confirmed, true);
  assert.equal(h.el("git-checkpoints").children.length, 0);
  assert.equal(h.el("git-empty").hidden, false);
  assert.equal(h.el("git-footer").hidden, true);
  assert.equal(h.el("git-clear").disabled, true);
  assert.match(h.el("git-notice").textContent, /Cleared 2 checkpoint/);
});

test("switching a branch posts /git switch and reloads the transcript", async () => {
  const switched = checkpointState({
    head: { branch: "feature", target: "older", detached: false },
    branch_items: [
      { name: "main", target: "before", is_dangling: false, is_current: false, can_delete: false },
      { name: "feature", target: "older", is_dangling: false, is_current: true, can_delete: true },
    ],
  });
  const h = harness({ respond: (request) => {
    if (request.method === "GET") return response(checkpointState());
    return response({ output: "Switched to branch 'feature'.\n", confirmation: null, ...switched });
  }});
  await h.open();
  const feature = h.el("git-branches").children.find((li) => li.dataset.branch === "feature");
  await h.itemButton(feature, "switch").onclick();
  assert.deepEqual(h.requests.at(-1).body, { command: '/git switch "feature"', confirmed: false });
  assert.equal(h.calls.loadHistory, 1);
  assert.match(h.el("git-head-label").textContent, /feature/);
});

test("a legacy name-only response still renders checkpoints and branches", async () => {
  const h = harness({ respond: () => response({
    checkpoints: ["before"], branches: ["main"], checkpoint_status: "main@before",
  }) });
  await h.open();
  assert.equal(h.el("git-checkpoints").children.length, 1);
  assert.equal(h.el("git-checkpoints").children[0].dataset.checkpoint, "before");
  assert.equal(h.el("git-branches").children.length, 1);
  assert.match(h.el("git-head-label").textContent, /main@before/);
});

test("the checkpoint panel ships desktop dialog and phone full-screen layouts", () => {
  assert.match(html, /<button id="gitbtn" type="button" aria-haspopup="dialog" aria-controls="gitpanel" aria-expanded="false" hidden>/);
  assert.match(html, /<div id="git" hidden>[\s\S]*?<section id="gitpanel" role="dialog" aria-modal="true" aria-labelledby="git-title">/);
  const style = html.match(/<style id="git-style">([\s\S]*?)<\/style>/)[1];
  const changesStyle = html.match(/<style id="changes-style">([\s\S]*?)<\/style>/)[1];
  assert.match(style, /#git \{ position:fixed; inset:0; z-index:19; display:grid; place-items:center; padding:24px; \}/);
  assert.match(style, /#git-sections \{ flex:1; min-height:0; display:grid; grid-template-columns:minmax\(220px, 280px\) minmax\(0,1fr\); grid-template-areas:"branches checkpoints"; \}/);
  assert.match(style, /@media \(max-width:700px\) \{[\s\S]*?#gitbtn \{ grid-column:4; grid-row:1; align-self:center; min-height:44px; min-width:44px; padding:0 9px; border-radius:12px; \}/);
  assert.match(changesStyle, /@media \(max-width:700px\) \{[\s\S]*?#changesbtn \{ grid-column:5; grid-row:1; min-height:44px; min-width:44px; \}/);
  assert.ok(html.indexOf('<button id="gitbtn"') < html.indexOf('<button id="changesbtn"'),
    "Git precedes Changes in the session bar");
  assert.match(style, /@media \(max-width:700px\) \{[\s\S]*?#gitpanel \{[\s\S]*?width:100%; height:100%; border:0; border-radius:0;/);
  assert.match(style, /@media \(max-width:700px\) \{[\s\S]*?\.git-save-fields \{ grid-template-columns:minmax\(0,1fr\) auto; grid-template-areas:"name save" "message message"; \}/);
  assert.match(style, /@media \(max-width:700px\) \{[\s\S]*?\.git-item-actions \.git-control \{ min-height:40px;/);
  assert.match(style, /@media \(max-width:700px\) \{[\s\S]*?\.git-branch \.git-item-actions \.git-control \{ flex:none;/);
});

test("in-app Back closes an open dialog before closing the checkpoint panel", async () => {
  const h = harness({ respond: () => response(checkpointState()) });
  await h.open();
  assert.equal(h.history.state.git.depth, 1);
  h.el("git-new-branch").onclick();
  assert.equal(h.el("git-dialog").hidden, false);
  assert.equal(h.history.state.git.depth, 2);
  h.back();
  assert.equal(h.el("git-dialog").hidden, true);
  assert.equal(h.el("git").hidden, false);
  assert.equal(h.history.state.git.depth, 1);
  h.back();
  assert.equal(h.el("git").hidden, true);
  assert.equal(h.el("gitbtn").getAttribute("aria-expanded"), "false");
  assert.equal(h.history.state.git, undefined);
});

test("closing the panel rewinds its history entry and allows reopening", async () => {
  const h = harness({ respond: () => response(checkpointState()) });
  await h.open();
  assert.equal(h.history.state.git.depth, 1);
  h.el("git-close").onclick();
  await settle();
  assert.equal(h.el("git").hidden, true);
  assert.equal(h.history.state.git, undefined);
  await h.open();
  assert.equal(h.el("git").hidden, false);
  assert.equal(h.history.state.git.depth, 1);
  h.el("git-new-branch").onclick();
  assert.equal(h.history.state.git.depth, 2);
  h.el("git-dialog-cancel").onclick();
  await settle();
  assert.equal(h.el("git-dialog").hidden, true);
  assert.equal(h.el("git").hidden, false);
  assert.equal(h.history.state.git.depth, 1);
});

test("a degraded checkpoint state response falls back to the legacy lists", async () => {
  const h = harness({ respond: () => response({
    checkpoints: ["before", "older"],
    branches: ["main", "feature"],
    checkpoint_status: "main@before",
    live_dirty: null,
  }) });
  await h.open();
  assert.match(h.el("git-head-label").textContent, /main/);
  assert.match(h.el("git-head-label").textContent, /before/);
  assert.equal(h.el("git-checkpoints").children.length, 2);
  assert.equal(h.el("git-branches").children.length, 2);
  const parsed = h.context.gitStateFromResponse({
    checkpoints: ["before"], branches: ["main"], checkpoint_status: "main@before",
    checkpoint_items: [], branch_items: [],
    head: { branch: null, target: null, detached: true },
  });
  assert.deepEqual(parsed.checkpointItems.map((item) => item.name), ["before"]);
  assert.deepEqual(parsed.branchItems.map((item) => item.name), ["main"]);
  assert.equal(parsed.head.branch, "main");
  assert.equal(parsed.head.target, "before");
});

test("checkpoint command failures without a standard prefix count as errors", () => {
  const h = harness({ respond: () => response(checkpointState()) });
  for (const output of [
    "Checkpoint 'missing' does not exist.",
    "No previous branch to switch to yet.",
    "Branch 'feature' not found.",
    "No checkpoints yet: save one first (`/git save <name>`).",
    "Already on unborn branch 'main': nothing was changed.",
  ]) assert.equal(h.context.gitOutputIsError(output), true, output);
  for (const output of [
    "Saved checkpoint 'before'.",
    "Switched to branch 'feature'.",
    "Already on branch 'main'.",
    "Canceled: nothing was changed.",
  ]) assert.equal(h.context.gitOutputIsError(output), false, output);
});

test("the git dialog traps Tab focus inside its own controls", async () => {
  const h = harness({ respond: () => response(checkpointState()) });
  await h.open();
  h.el("git-new-branch").onclick();
  assert.equal(h.el("git-dialog").hidden, false);
  const panel = h.el("git-dialog-panel");
  const stops = panel.querySelectorAll('button, input, select, textarea, [tabindex="0"]')
    .filter((node) => !node.disabled && !node.closest("[hidden]"));
  assert.ok(stops.length > 1, "the dialog needs multiple tab stops");
  stops.at(-1).focus();
  let prevented = 0;
  panel.onkeydown({
    key: "Tab", shiftKey: false, isComposing: false, keyCode: 9, target: stops.at(-1),
    preventDefault() { prevented++; }, stopPropagation() {},
  });
  assert.equal(prevented, 1);
  assert.equal(h.document.activeElement, stops[0], "Tab wraps to the first dialog control");
  panel.onkeydown({
    key: "Tab", shiftKey: true, isComposing: false, keyCode: 9, target: stops[0],
    preventDefault() {}, stopPropagation() {},
  });
  assert.equal(h.document.activeElement, stops.at(-1), "Shift+Tab wraps back to the last control");
});

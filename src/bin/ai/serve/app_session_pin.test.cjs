// Run with: node --test src/bin/ai/serve/app_session_pin.test.cjs
// Exercise server-owned pins through the real menu, metadata and paging paths.
const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const fixtureFile = path.join(__dirname, "app_mark.test.cjs");
const { harness, response, deferred, settle, html, css } = new vm.Script(
  fs.readFileSync(fixtureFile, "utf8") + "\n;({ harness, response, deferred, settle, html, css });",
  { filename: fixtureFile },
).runInNewContext({
  require: (name) => name === "node:test" ? { test() {} } : require(name),
  __dirname, __filename: fixtureFile, process, console, Buffer, AbortController, URL,
  URLSearchParams, TextEncoder, TextDecoder, setTimeout, clearTimeout,
  setInterval, clearInterval, setImmediate, queueMicrotask,
});
const plain = (value) => JSON.parse(JSON.stringify(value));
const run = (h, source) => vm.runInContext(source, h.context);
const ids = (h) => plain(h.elements.sesslist.querySelectorAll("[data-session-id]").map((row) => row.dataset.sessionId));
const pages = (h) => h.requests.filter((request) => request.path === "/sessions" && request.method === "GET");
const pins = (h) => h.requests.filter((request) => request.path.endsWith("/pin"));
const listState = (h) => plain(run(h, "({ items: lastItems, total: sessionsTotal, offset: sessionsPageOffset, hasMore: sessionsHasMore })"));
const groupState = (h) => plain(run(h, `(() => {
  const page = sessionGroupPages.get(sessionGroupPageKey("work"));
  return { ids: page.items.map((item) => item.id), total: page.total,
    offset: page.offset, hasMore: page.hasMore, loading: page.loading };
})()`));
const notes = (count, groupId = null) => Array.from({ length: count }, (_, index) => ({
  id: "note-" + index, summary: "Note " + index, group_id: groupId, size_bytes: 1024,
}));
async function setup({ mode = "list", ...options } = {}) {
  const h = harness({ cachedItems: [], ...options });
  await h.context.loadSessionGroups();
  h.context.setSessionViewMode(mode);
  await h.context.loadSessions({ preserveSelection: true });
  await settle();
  return h;
}
async function open(h, id) {
  await h.dispatch(h.row(id).querySelector(".session-menu"), "click").done;
  assert.equal(h.elements.sessionactions.hidden, false);
}
async function toggle(h, id) {
  await open(h, id);
  await h.dispatch(h.elements.sessionactionpin, "click").done;
}

test("pins have a dedicated accessible action and a visible metadata badge", () => {
  assert.match(html, /<button id="sessionactionpin" type="button">置顶会话<\/button>/);
  assert.match(css, /#sessions li\.session-pinned \.session-meta \{ display:flex;/);
  assert.match(css, /#sessions li \.session-pin \{[^}]*flex:0 0 auto;[^}]*white-space:nowrap;/);
});

for (const phone of [false, true]) for (const mode of ["list", "group"]) {
  test("menu pins and unpins without switching or starring (phone=" + phone + ", mode=" + mode + ")", async () => {
    const items = notes(3, "work");
    items[0].marked = true;
    const h = await setup({ phone, mode, sid: "note-2", items,
      groups: [{ id: "work", name: "Work", order: 0, pinned: false }],
      assignments: Object.fromEntries(items.map((item) => [item.id, "work"])),
    });
    assert.deepEqual(ids(h), ["note-2", "note-1", "note-0"]);
    const switchesBefore = h.switches.length;
    await open(h, "note-0");
    assert.equal(h.elements.sessionactionpin.textContent, "置顶会话");
    assert.equal(h.elements.sessionactionpin.getAttribute("aria-pressed"), "false");
    await h.dispatch(h.elements.sessionactionpin, "click").done;
    assert.equal(h.elements.sessionactions.hidden, true);
    assert.deepEqual(ids(h), ["note-0", "note-2", "note-1"]);
    assert.equal(h.context.sessionId, "note-2");
    assert.equal(h.switches.length, switchesBefore);
    assert.equal(h.row("note-0").classList.contains("session-marked"), true);
    assert.equal(h.row("note-0").classList.contains("session-pinned"), true);
    assert.equal(h.row("note-2").classList.contains("cur"), true);
    const badge = h.row("note-0").querySelector(".session-pin");
    assert.equal(badge.textContent, "📌 置顶");
    assert.equal(badge.getAttribute("aria-label"), "置顶会话");
    await open(h, "note-0");
    assert.equal(h.elements.sessionactionpin.textContent, "取消置顶");
    assert.equal(h.elements.sessionactionpin.getAttribute("aria-pressed"), "true");
    await h.dispatch(h.elements.sessionactionpin, "click").done;
    assert.deepEqual(ids(h), ["note-2", "note-1", "note-0"]);
    assert.equal(h.row("note-0").querySelector(".session-pin"), null);
    assert.equal(h.row("note-0").classList.contains("session-marked"), true);
    assert.equal(h.context.sessionId, "note-2");
    assert.deepEqual(plain(pins(h).map((request) => [request.path, request.method, request.body])), [
      ["/sessions/note-0/pin", "POST", { pinned: true }],
      ["/sessions/note-0/pin", "POST", { pinned: false }],
    ]);
    assert.equal(listState(h).total, 3);
    for (const request of pages(h)) assert.equal(request.searchParams.get("pinned_first"), "true");
  });
}

test("a fresh list uses server pins before pagination, including very old pins", async () => {
  const items = notes(30);
  items[0].pinned = true;
  items[4].pinned = true;
  const h = await setup({ items, sid: "note-29" });
  assert.deepEqual(ids(h), ["note-4", "note-0", ...Array.from({ length: 10 }, (_, index) => "note-" + (29 - index))]);
  assert.equal(listState(h).offset, 12);
  assert.equal(listState(h).total, 30);
  await h.context.loadOlderSessions();
  assert.equal(ids(h).length, 24);
  assert.equal(new Set(ids(h)).size, 24);
  assert.deepEqual(ids(h).slice(0, 2), ["note-4", "note-0"]);
  assert.equal(listState(h).offset, 24);
  assert.deepEqual(plain(pages(h).map((request) => request.searchParams.get("offset"))), ["0", "12"]);
  assert.equal([...h.stored.keys()].some((key) => /session.*pin/i.test(key)), false, "pins are not local preferences");
});

test("pins stay inside their groups and do not reveal hidden groups", async () => {
  const groups = [
    { id: "work", name: "Work", order: 0 },
    { id: "research", name: "Research", order: 1 },
    { id: "hidden", name: "Hidden", order: 2, pinned: true, hidden: true },
  ];
  const items = [
    { id: "old-work", summary: "Old work", group_id: "work" },
    { id: "old-research", summary: "Old research", group_id: "research", pinned: true },
    { id: "hidden-note", summary: "Hidden note", group_id: "hidden", pinned: true },
    { id: "new-work", summary: "New work", group_id: "work" },
    { id: "new-research", summary: "New research", group_id: "research" },
  ];
  const h = await setup({ mode: "group", items, groups, sid: "new-work",
    assignments: Object.fromEntries(items.map((item) => [item.id, item.group_id])),
  });
  assert.deepEqual(ids(h), ["new-work", "old-work", "old-research", "new-research"]);
  await toggle(h, "old-work");
  assert.deepEqual(ids(h), ["old-work", "new-work", "old-research", "new-research"]);
  assert.equal(h.row("hidden-note"), undefined);
  assert.deepEqual(plain(h.elements.sesslist.querySelectorAll(".session-group-name").map((head) => head.textContent)), ["Work", "Research", "Unassigned"]);
  assert.equal(h.context.sessionGroupId(h.context.sessionListItem("old-work")), "work");
  run(h, 'sessFilter = "Hidden note"');
  await h.context.loadSessions({ preserveSelection: true });
  assert.deepEqual(ids(h), ["hidden-note"], "search still finds matching hidden-group sessions");
  assert.equal(h.row("hidden-note").querySelector(".session-group-tag").textContent, "Hidden");
  assert.equal(run(h, 'sessionGroups.find((group) => group.id === "hidden").hidden'), true);
});

test("pin changes retain search, starred and archive filters", async () => {
  const items = [
    { id: "unmarked", summary: "Match note", pinned: true },
    { id: "archived", summary: "Match note", pinned: true, marked: true, archived: true },
    { id: "active", summary: "Match note", marked: true },
    { id: "other", summary: "Other note", pinned: true, marked: true },
  ];
  const h = await setup({ items, sid: "active" });
  run(h, 'sessFilter = "Match"; sessMarkedOnly = true;');
  await h.context.loadSessions({ preserveSelection: true });
  assert.deepEqual(ids(h), ["active"]);
  await toggle(h, "active");
  assert.deepEqual(ids(h), ["active"]);
  assert.deepEqual(plain(run(h, '({ query: sessFilter, marked: sessMarkedOnly, archived: sessionArchiveFilter() })')), { query: "Match", marked: true, archived: "exclude" });
  await h.context.setSessionArchiveFilter(true);
  assert.deepEqual(ids(h), ["archived"]);
  assert.equal(h.context.sessionId, "active");
  const request = pages(h).at(-1);
  assert.equal(request.searchParams.get("query"), "Match");
  assert.equal(request.searchParams.get("marked"), "true");
  assert.equal(request.searchParams.get("archived"), "only");
  assert.equal(request.searchParams.get("pinned_first"), "true");
});

for (const failure of ["write", "malformed"]) test("failed pin preserves metadata and pagination: " + failure, async () => {
  const h = await setup({ items: notes(3), sid: "note-2", pinPost: () => failure === "write"
    ? response({ error: "pin save unavailable" }, 500) : response({ pinned: "true" }),
  });
  const before = listState(h), requestsBefore = pages(h).length;
  await toggle(h, "note-0");
  assert.deepEqual(listState(h), before);
  assert.deepEqual(ids(h), ["note-2", "note-1", "note-0"]);
  assert.equal(h.row("note-0").classList.contains("session-pinned"), false);
  assert.match(h.elements.sesslist.textContent, /pin failed:/);
  assert.equal(pages(h).length, requestsBefore, "a failed mutation does not reset the cursor");
  await open(h, "note-0");
  assert.equal(h.elements.sessionactionpin.textContent, "置顶会话");
  assert.equal(h.elements.sessionactionpin.disabled, false);
});

test("duplicate pin presses share one request and reopened menus show pending state", async () => {
  const gate = deferred();
  const h = await setup({ items: notes(3), sid: "note-2", pinPost: async (request, serverItems) => {
    await gate.promise;
    const item = serverItems.find((item) => item.id === "note-0");
    item.pinned = request.body.pinned;
    return response({ id: item.id, pinned: item.pinned });
  } });
  await open(h, "note-0");
  const pending = h.dispatch(h.elements.sessionactionpin, "click").done;
  assert.equal(h.row("note-0").classList.contains("session-pinned"), false, "wait for server commit");
  await open(h, "note-0");
  assert.equal(h.elements.sessionactionpin.disabled, true);
  await h.dispatch(h.elements.sessionactionpin, "click").done;
  await h.context.toggleSessionPin(h.context.sessionListItem("note-0"));
  assert.equal(pins(h).length, 1);
  gate.resolve();
  await pending;
  assert.equal(h.elements.sessionactionpin.disabled, false);
  assert.equal(h.elements.sessionactionpin.textContent, "取消置顶");
  assert.deepEqual(ids(h), ["note-0", "note-2", "note-1"]);
});

for (const change of ["base", "token", "round-trip"]) test("late pin response cannot change another connection: " + change, async () => {
  const flight = deferred();
  const h = await setup({ items: notes(3), sid: "note-2", pinPost: () => flight.promise });
  await open(h, "note-0");
  const pending = h.dispatch(h.elements.sessionactionpin, "click").done;
  if (change === "token") h.context.store.token = "replacement-token";
  else h.context.store.base = "https://other.test";
  await h.context.loadSessions({ preserveSelection: true });
  if (change === "round-trip") {
    h.context.store.base = "https://serve.test";
    await h.context.loadSessions({ preserveSelection: true });
  }
  const before = listState(h), requestsBefore = pages(h).length;
  flight.resolve(response({ id: "note-0", pinned: true }));
  await pending;
  assert.deepEqual(listState(h), before);
  assert.deepEqual(ids(h), ["note-2", "note-1", "note-0"]);
  assert.equal(h.context.sessionListItem("note-0").pinned, undefined);
  assert.equal(pages(h).length, requestsBefore);
});

test("a pre-pin global page cannot overwrite the refreshed pin order", async () => {
  const h = await setup({ items: notes(3), sid: "note-2" });
  const oldItems = plain(h.context.lastItems), flight = deferred(), api = h.context.api;
  let intercept = true;
  h.context.api = (url, options) => {
    if (intercept && url.startsWith("/sessions?")) { intercept = false; return flight.promise; }
    return api(url, options);
  };
  const obsolete = h.context.loadSessions({ preserveSelection: true });
  await toggle(h, "note-0");
  const before = listState(h);
  flight.resolve(response(oldItems, 200, { "x-sessions-total": "3", "x-sessions-page-size": "3" }));
  await obsolete;
  assert.deepEqual(listState(h), before);
  assert.deepEqual(ids(h), ["note-0", "note-2", "note-1"]);
  assert.equal(h.context.sessionId, "note-2");
});

test("pin refresh retains loaded group windows and invalidates old group pages", async () => {
  const items = notes(30, "work");
  const h = await setup({ mode: "group", items, sid: "note-29",
    groups: [{ id: "work", name: "Work", order: 0 }],
    assignments: Object.fromEntries(items.map((item) => [item.id, "work"])),
  });
  // Group pages are smaller than the global page; expand beyond that window.
  const pageSize = run(h, "SESSION_GROUP_PAGE_SIZE"), window = 3 * pageSize;
  const target = "note-" + (items.length - window + 1);
  for (let page = 1; page < 3; ++page) await h.context.loadSessionGroupPage("work", true);
  assert.equal(groupState(h).offset, window);
  assert.equal(ids(h).length, window);
  const flight = deferred(), api = h.context.api;
  let intercept = true;
  h.context.api = (url, options) => {
    const params = new URL(url, "https://serve.test").searchParams;
    if (intercept && params.get("group") === "work" && params.get("offset") === String(window)) {
      intercept = false;
      return flight.promise;
    }
    return api(url, options);
  };
  const obsolete = h.context.loadSessionGroupPage("work", true);
  assert.equal(groupState(h).loading, true);
  await toggle(h, target);
  assert.equal(groupState(h).offset, window);
  assert.equal(groupState(h).loading, false);
  assert.equal(ids(h)[0], target);
  const refresh = pages(h).find((request) => request.searchParams.get("group") === "work"
    && request.searchParams.get("offset") === "0" && request.searchParams.get("limit") === String(window));
  assert.ok(refresh, "refresh keeps the three already loaded group pages");
  assert.equal(refresh.searchParams.get("pinned_first"), "true");
  const before = groupState(h);
  flight.resolve(response(items.slice(items.length - window - pageSize, items.length - window).reverse(),
    200, { "x-sessions-total": String(items.length), "x-sessions-page-size": String(pageSize) }));
  await obsolete;
  assert.deepEqual(groupState(h), before);
  while (groupState(h).hasMore) {
    const offset = groupState(h).offset;
    await h.context.loadSessionGroupPage("work", true);
    assert.ok(groupState(h).offset > offset, "each group page advances the cursor");
    assert.equal(new Set(ids(h)).size, ids(h).length);
  }
  assert.equal(groupState(h).offset, 30);
  assert.equal(ids(h).length, 30);
  assert.equal(new Set(ids(h)).size, 30);
  await toggle(h, target);
  assert.deepEqual(ids(h), items.slice().reverse().map((item) => item.id));
  assert.equal(groupState(h).offset, 30, "unpin also keeps the expanded window");
  assert.equal(groupState(h).hasMore, false);
  assert.equal(h.context.sessionId, "note-29");
});
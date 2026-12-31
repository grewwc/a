import json
import os
from pathlib import Path
import select
import sys
import time
import uuid


backend, scenario, fixture_dir, *args = sys.argv[1:]
root = Path(fixture_dir)
trae = backend == "traecli"
if scenario in ("serve-legacy", "worker-unsupported") or (root / "exec-fallback").exists():
    if args[0] == "app-server":
        if trae:
            assert "--session-source" in args, args
            print("error: unexpected argument '--session-source' found\n"
                  "\nUsage: traecli app-server [OPTIONS]", file=sys.stderr)
        else:
            print("unrecognized subcommand 'app-server'", file=sys.stderr)
        sys.exit(2)
    assert args[0] == "exec", args
    prompt = sys.stdin.read()
    with (root / "wire.jsonl").open("a") as log:
        log.write(json.dumps({"method": "exec", "prompt": prompt, "argv": args}) + "\n")
    if (root / "exec-thread-missing").exists() and args[1] == "resume":
        print(json.dumps({"type": "error", "message": "thread not found"}), flush=True)
        sys.exit(1)
    for message in [
        {"type": "thread.started", "thread_id": (root / "thread-id").read_text().strip()},
        {"type": "turn.started"},
        {"type": "item.completed", "item": {"type": "agent_message", "text": "Legacy reply"}},
        {"type": "turn.completed"},
    ]:
        print(json.dumps(message), flush=True)
    sys.exit()

paginated = scenario in (
    "same-turn-paginated", "serve-deferred-unwritten-paginated", "serve-disconnect-output-paginated",
    "serve-disconnect-output-delta-paginated",
)
server_args = ["app-server", "--listen", "stdio://"] + (
    ["--session-source", "exec"] if trae else ["--disable", "multi_agent", "--disable", "multi_agent_v2"]
)
fresh_thread_config = {} if trae else {"agents.enabled": False}
if scenario.startswith("worker-"):
    assert args[:len(server_args)] == server_args, args
    overrides = args[len(server_args):]
    assert len(overrides) == 2 and overrides[0] == "-c", args
    assert overrides[1].startswith("mcp_servers.") and "--session-mcp" in overrides[1], args
else:
    assert args == server_args, args
assert os.environ["AI_AGENT_COMMAND"] == "1"
assert os.environ["APP_SERVER_FIXTURE_ENV"] == "inherited"

cwd = os.getcwd()
thread_id = "019b53f0-4331-7f61-b447-d1f86679d9e7"
other_thread = "019b53f0-4331-7f61-b447-d1f86679d9e8"
active = "active-turn"


def emit(message):
    print(json.dumps(message), flush=True)


def receive(method):
    frame = json.loads(sys.stdin.readline())
    assert frame["method"] in ((method,) if isinstance(method, str) else method), frame
    assert isinstance(frame["id"], int), frame
    assert set(frame) == {"id", "method", "params"}, frame
    return frame


def reply(request, result):
    emit({"id": request["id"], "result": result})


def fail(request, message, **data):
    emit({"id": request["id"], "error": {"code": -32600, "message": message, "data": data}})


def notify(method, **params):
    emit({"method": method, "params": params})


def turn(turn_id, status):
    return {"id": turn_id, "status": status, "items": [], "error": None}


def turn_event(method, turn_id, status, thread=None):
    notify(method, threadId=thread or thread_id, turn=turn(turn_id, status))


def event(method, **params):
    notify(method, threadId=thread_id, turnId=active, **params)


def command_approval_fields():
    fields = {"startedAtMs": 0}
    if not trae:
        assert managed_human_approval, "Codex requires both initialize capabilities"
        fields.update(kind="humanCommand", availableDecisions=["accept", "decline", "cancel"])
    return fields


def usage(input_tokens, output_tokens, cached, reasoning):
    return {
        "inputTokens": input_tokens,
        "outputTokens": output_tokens,
        "cachedInputTokens": cached,
        "reasoningOutputTokens": reasoning,
        "totalTokens": input_tokens + output_tokens,
    }


def thread_result(model="fixture-default"):
    result = {
        "cwd": cwd,
        "sandbox": {"type": "dangerFullAccess"},
        "model": model,
        "thread": {"id": thread_id, "cwd": cwd, "ephemeral": False, "turns": []},
    }
    if not trae:
        result["thread"]["historyMode"] = "paginated" if paginated else "legacy"
    return result


def text_input(text):
    return {"type": "text", "text": text, "text_elements": []}


def image_input(name):
    return {"type": "localImage", "path": os.path.join(cwd, name)}


def serve_ok(request, item, turn_id=active):
    params = request["params"]
    result = {"turnId": turn_id}
    if trae:
        submission_id = params["submissionId"]
        assert uuid.UUID(submission_id).version == 4
        result["submissionResult"] = {
            "outcome": "steered",
            "submissionId": submission_id,
            "turnId": turn_id,
            "requestId": str(request["id"]),
            "inputOrigin": "human",
        }
    else:
        item["clientId"] = params["clientUserMessageId"]
    return result


def approval_turn(start, record):
    command_id = start["id"]
    file_id = str(command_id)
    all_requests = scenario in ("serve-confirm", "serve-confirm-unavailable")
    scope = {"threadId": thread_id, "turnId": active}
    command_method = "item/commandExecution/requestApproval"
    command = {
        "id": command_id,
        "method": command_method,
        "params": {**scope, **command_approval_fields(), "itemId": "cmd-approval", "command": "printf fixture",
                   "cwd": cwd, "reason": "exercise CLI approval"},
    }

    def read_response(id):
        response = record(json.loads(sys.stdin.readline()))
        assert type(response["id"]) is type(id) and response["id"] == id, response
        return response

    def ask(id, method, **params):
        emit({"id": id, "method": method, "params": params})
        return read_response(id)

    emit(command)
    if scenario == "serve-confirm":
        # Same-direction duplicates cannot answer the opposite-direction RPC
        # or present this approval twice.
        emit(command)
    turn_event("turn/started", active, "inProgress")
    if scenario not in ("serve-confirm-stop", "serve-confirm-shutdown", "serve-confirm-eof"):
        event("item/started", item={
            "type": "commandExecution", "id": "cmd-approval", "command": "printf fixture",
        })

    if scenario in ("serve-confirm-disconnect", "serve-confirm-resolved", "serve-confirm-completed"):
        deadline = time.monotonic() + 5
        while not (root / "release-approval").exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert (root / "release-approval").exists()
        if scenario == "serve-confirm-disconnect":
            return
        if scenario == "serve-confirm-completed":
            reply(start, {"turn": turn(active, "completed")})
            turn_event("turn/completed", active, "completed")
            for line in sys.stdin:
                record(json.loads(line))
            return
        notify("serverRequest/resolved", threadId=thread_id, requestId=command_id)
    else:
        early_interrupt = None
        if scenario in ("serve-confirm-stop", "serve-confirm-shutdown"):
            response = record(json.loads(sys.stdin.readline()))
            if response.get("method") == "turn/interrupt":
                early_interrupt = response
            else:
                assert response["id"] == command_id, response
            if early_interrupt is not None:
                read_response(command_id)
        else:
            read_response(command_id)

    # The first approval must be handled before the start reply is available.
    reply(start, {"turn": turn(active, "inProgress")})
    if scenario in ("serve-confirm-stop", "serve-confirm-shutdown"):
        interrupt = early_interrupt or record(receive("turn/interrupt"))
        reply(interrupt, {})
        turn_event("turn/completed", active, "interrupted")
        sys.stdin.read()
        return

    if all_requests or scenario in ("serve-confirm-resolved", "serve-confirm-local"):
        event("item/started", item={
            "type": "fileChange", "id": "patch", "status": "inProgress",
            "changes": [{"path": "fixture.txt", "kind": {"type": "add"}, "diff": "+fixture"}],
        })
        ask(file_id, "item/fileChange/requestApproval", **scope, itemId="patch", grantRoot=cwd)
    if all_requests:
        ask("command-denied", command_method, **scope, **command_approval_fields(),
            itemId="second-command", command="printf denied")
        event("item/started", item={"type": "commandExecution", "id": "legacy-command",
                                   "command": "printf legacy"})
        ask("legacy-command", "execCommandApproval", conversationId=thread_id,
            callId="legacy-command", command=["printf", "legacy"], cwd=cwd)
        event("item/started", item={"type": "fileChange", "id": "legacy-patch"})
        ask("legacy-patch", "applyPatchApproval", conversationId=thread_id,
            callId="legacy-patch", fileChanges={"old.txt": {"type": "delete", "content": ""}})
        ask("permissions", "item/permissions/requestApproval", **scope, itemId="permissions",
            cwd=cwd, permissions={"network": {"enabled": True}, "fileSystem": None})
        ask("wrong-turn", command_method, threadId=thread_id, turnId="another-turn",
            itemId="other", command="printf another")
        ask("input", "item/tool/requestUserInput", **scope)
        ask("elicitation", "mcpServer/elicitation/request", **scope)
        ask("unknown", "fixture/unknown", **scope)
    event("item/completed", item={"type": "agentMessage", "id": "final", "text": "Approval reply"})
    turn_event("turn/completed", active, "completed")
    for line in sys.stdin:
        record(json.loads(line))


def worker_fixture():
    global thread_id, active
    thread_id = (root / "thread-id").read_text().strip()

    def record(frame):
        with (root / "wire.jsonl").open("a") as log:
            log.write(json.dumps(frame) + "\n")
        return frame

    record(initialize)
    opening = record(receive(("thread/start", "thread/resume")))
    resumed = opening["method"] == "thread/resume"
    params = opening["params"]
    if resumed:
        active = "continued-turn"
    assert params["approvalsReviewer"] == "user" and "approvalPolicy" not in params, params
    assert params["model"] == "worker-model", params
    if resumed:
        assert params["threadId"] == thread_id and "config" not in params, params
    else:
        assert params["ephemeral"] is False, params
        config = params.get("config", {})
        assert config.get("agents.enabled") is fresh_thread_config.get("agents.enabled"), params
    saved_cwd = cwd
    if resumed and trae:
        assert "cwd" not in params, params
        saved_cwd = str(root / "working dir")
    else:
        assert params["cwd"] == cwd, params
    sandbox = {"danger-full-access": "dangerFullAccess",
               "workspace-write": "workspaceWrite", "read-only": "readOnly"}[params["sandbox"]]
    result = thread_result(model=params["model"])
    result["cwd"] = result["thread"]["cwd"] = saved_cwd
    result["sandbox"] = {"type": sandbox}
    if sandbox == "workspaceWrite" and not resumed:
        roots = params["config"]["sandbox_workspace_write"]["writable_roots"]
        assert str(root / "extra root") in roots, params
        result["sandbox"]["writableRoots"] = roots
    if sandbox == "readOnly":
        if not resumed and fresh_thread_config:
            assert params["config"] == fresh_thread_config, params
        else:
            assert "config" not in params, params
    result["approvalsReviewer"] = "user"
    if resumed:
        result["tokenUsage"] = {"total": usage(10, 5, 2, 1), "last": usage(3, 2, 1, 1)}
    reply(opening, result)

    def report_usage():
        baseline = (10, 5, 2, 1) if resumed else (0, 0, 0, 0)
        total = tuple(a + b for a, b in zip(baseline, (7, 3, 1, 1)))
        for _ in range(2):
            event("thread/tokenUsage/updated", tokenUsage={
                "total": usage(*total), "last": usage(7, 3, 1, 1),
            })

    start = record(receive("turn/start"))
    assert start["params"]["effort"] == "high", start
    assert start["params"]["threadId"] == thread_id, start
    user_input = start["params"]["input"]
    assert "Do the task." in user_input[0]["text"], start
    assert ("Inherited instructions." in user_input[0]["text"]) == (not resumed), start
    assert any(item["type"] == "localImage" for item in user_input) == (not resumed), start
    checkpoint = "<context_checkpoint>\nsummary: Saved work\nfixture evidence\n</context_checkpoint>"
    notify("item/completed", threadId=other_thread, turnId=active,
           item={"type": "agentMessage", "id": "foreign", "text": "foreign result"})
    turn_event("turn/started", active, "inProgress")
    notify("item/completed", threadId=thread_id, turnId="stale-turn",
           item={"type": "agentMessage", "id": "stale", "text": "stale result"})
    event("item/completed", item={"type": "agentMessage", "id": "checkpoint", "text": checkpoint})
    scope = {"threadId": thread_id, "turnId": active, "cwd": saved_cwd}
    emit({
        "id": start["id"], "method": "item/commandExecution/requestApproval",
        "params": {**scope, **command_approval_fields(), "itemId": "command", "command": "printf worker"},
    })
    (root / "awaiting-approval").touch()
    if scenario == "worker-disconnect":
        deadline = time.monotonic() + 5
        while not (root / "release-approval").exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        return

    response = record(json.loads(sys.stdin.readline()))
    if scenario in ("worker-stop-drain", "worker-stop-stalled"):
        if response.get("method") != "turn/interrupt":
            assert response["result"] == {"decision": "cancel"}, response
            response = record(receive("turn/interrupt"))
        assert response["params"] == {"threadId": thread_id, "turnId": active}, response
        checkpoint = "<context_checkpoint>\nsummary: Saved during stop\nqueued checkpoint\n</context_checkpoint>"
        event("item/completed", item={"type": "agentMessage", "id": "stop-checkpoint", "text": checkpoint})
        if scenario == "worker-stop-drain":
            reply(response, {})
            turn_event("turn/completed", active, "interrupted")
        event("item/completed", item={"type": "agentMessage", "id": "stop-report", "text": "Queued worker report"})
        if scenario == "worker-stop-drain":
            turn_event("turn/completed", active, "interrupted")
        report_usage()
        sys.stdin.read()
        return
    if response.get("method") == "turn/interrupt":
        reply(response, {})
        turn_event("turn/completed", active, "interrupted")
        return
    assert response["id"] == start["id"], response
    reply(start, {"turn": turn(active, "inProgress")})
    if scenario == "worker-approval":
        emit({
            "id": "patch", "method": "item/fileChange/requestApproval",
            "params": {**scope, "itemId": "file", "grantRoot": saved_cwd,
                       "changes": [{"path": "fixture.txt", "kind": {"type": "add"}}]},
        })
        assert record(json.loads(sys.stdin.readline()))["id"] == "patch"
        emit({
            "id": "cancel", "method": "item/commandExecution/requestApproval",
            "params": {**scope, **command_approval_fields(), "itemId": "second-command", "command": "printf second"},
        })
        assert record(json.loads(sys.stdin.readline()))["id"] == "cancel"
    event("item/completed", item={"type": "agentMessage", "id": "report", "text": "Worker report"})
    event("item/completed", item={"type": "agentMessage", "id": "final", "text": "Worker final"})
    event("item/completed", item={"type": "agentMessage", "id": "final", "text": "Duplicate final"})
    turn_event("turn/completed", active, "completed")
    report_usage()
    for line in sys.stdin:
        record(json.loads(line))


def serve_fixture():
    global thread_id
    thread_id = (root / "thread-id").read_text().strip()
    opened = root / "opened"
    persisted = root / "persisted.json"
    wire = root / "wire.jsonl"
    note_number = 0

    def record(frame):
        with wire.open("a") as log:
            log.write(json.dumps(frame) + "\n")
        return frame

    def read(method):
        return record(receive(method))

    def read_steer(turn_id=active):
        nonlocal note_number
        note_number += 1
        request = read("turn/steer")
        params = request["params"]
        assert params["threadId"] == thread_id and params["expectedTurnId"] == turn_id
        item = {"type": "userMessage", "id": f"user-{note_number}", "content": params["input"]}
        result = serve_ok(request, item, turn_id)
        for value in params["input"]:
            if value["type"] == "localImage":
                assert Path(value["path"]).read_bytes() == b"fixture image"
        return request, item, result

    resumed = opened.exists()
    missing_receipt = scenario in (
        "serve-steer-missing-receipt", "serve-steer-missing-submission-result",
    )
    unwritten = scenario.startswith("serve-deferred-unwritten")
    output_disconnect = scenario.startswith("serve-disconnect-output")
    command_only = scenario == "serve-disconnect-output-command-only"
    summary_then_full = scenario == "serve-disconnect-output-summary-to-full"
    missing_thread = root / "missing-thread"
    if missing_thread.exists() or (scenario == "serve-missing-thread" and not resumed):
        rejected = read("thread/resume")
        assert rejected["params"]["threadId"] != thread_id
        fail(rejected, "no rollout found for thread id " + rejected["params"]["threadId"])
        thread = read("thread/start")
        missing_thread.unlink(missing_ok=True)
    else:
        thread = read("thread/resume" if resumed else "thread/start")
    assert thread["params"]["sandbox"] == "danger-full-access"
    assert thread["params"]["cwd"] == cwd
    assert thread["params"]["model"] == "fixture-model"
    assert "approvalPolicy" not in thread["params"], thread
    if thread["method"] == "thread/resume":
        assert thread["params"]["threadId"] == thread_id
    opened.touch()
    reply(thread, thread_result("fixture-model"))

    if resumed and not (summary_then_full and (root / "confirmed-history").exists()) and (
        unwritten or output_disconnect or scenario in (
        "serve-disconnect", "serve-deferred-disconnect", "serve-reopen",
    )) and not trae:
        saved_turn = json.loads(persisted.read_text())
        if paginated:
            target = saved_turn["id"] if output_disconnect else None
            if target:
                turns = read("thread/turns/list")
                reply(turns, {"data": [saved_turn], "nextCursor": None})
            items = [{"turnId": saved_turn["id"], "item": item}
                     for item in reversed(saved_turn["items"])]
            page = read("thread/items/list")
            assert page["params"].get("turnId") == target
            reply(page, {"data": items[:2], "nextCursor": "older"})
            page = read("thread/items/list")
            assert page["params"]["cursor"] == "older" and page["params"].get("turnId") == target
            reply(page, {"data": items[2:], "nextCursor": None})
        else:
            request = read("thread/read")
            history = thread_result("fixture-model")
            if summary_then_full and not (root / "full-history").exists():
                assert saved_turn["items"][4]["type"] == "userMessage"
                saved_turn = {**saved_turn, "itemsView": "summary", "items": saved_turn["items"][:5]}
            elif summary_then_full:
                (root / "confirmed-history").touch()
            history["thread"]["turns"] = [saved_turn]
            reply(request, history)
        if scenario != "serve-reopen" and not (
            summary_then_full and (root / "next-submission").exists()
        ):
            sys.stdin.read()
            return

    if resumed:
        if scenario == "serve-continuation" and persisted.exists():
            lookup = read("thread/read")
            history = thread_result("fixture-model")
            history["thread"]["turns"] = [json.loads(persisted.read_text())]
            persisted.unlink()
            reply(lookup, history)
        start = read("turn/start")
        turn_id = "resumed-turn"
        reply(start, {"turn": turn(turn_id, "inProgress")})
        turn_event("turn/started", turn_id, "inProgress")
        drain = missing_receipt and start["params"]["input"][0]["text"] == "Drain queue"
        if missing_receipt and not drain:
            # Keep the resumed turn active across several steer polls.
            readable, _, _ = select.select([sys.stdin], [], [], 0.3)
            assert not readable, "unexpected request while steer delivery is pending"
        notify("item/completed", threadId=thread_id, turnId=turn_id,
               item={"type": "agentMessage", "id": "resumed-reply", "text": "Resumed reply"})
        note_count = 1 if drain else {"serve-steer-method-missing": 2, "serve-missing-thread": 1}.get(scenario, 0)
        for index in range(1, note_count + 1):
            steer, item, result = read_steer(turn_id)
            reply(steer, result)
            if not trae:
                notify("item/started", threadId=thread_id, turnId=turn_id, item=item)
            notify("item/completed", threadId=thread_id, turnId=turn_id, item={
                "type": "agentMessage", "id": f"resumed-note-reply-{index}", "text": f"Accepted note {index}",
            })
        turn_event("turn/completed", turn_id, "completed")
        sys.stdin.read()
        return

    start = read("turn/start")
    assert start["params"]["threadId"] == thread_id
    assert start["params"]["effort"] == "high"
    for index, value in enumerate(start["params"]["input"][1:]):
        assert value["type"] == "localImage", value
        image = Path(value["path"]).read_bytes()
        if scenario == "serve-inline-images":
            (root / f"image-{index}").write_bytes(image)
        else:
            assert image == b"fixture image", value
    if scenario.startswith("serve-confirm"):
        approval_turn(start, record)
        return
    if scenario in ("serve-local-compaction-only", "serve-local-command-only"):
        reply(start, {"turn": turn(active, "inProgress")})
        turn_event("turn/started", active, "inProgress")
        event("queue/status", operation="contextCompaction", state="queued")
        event("thread/compacted")
        if scenario == "serve-local-command-only":
            event("item/started", item={"type": "commandExecution", "id": "command",
                                       "command": "printf fixture"})
        turn_event("turn/completed", active, "completed")
        sys.stdin.read()
        return
    if scenario == "serve-missing-thread":
        # End the first turn before any queued note can be admitted.
        reply(start, {"turn": turn(active, "interrupted")})
        event("item/completed", item={"type": "agentMessage", "id": "preview", "text": "Preview 🧭"})
        sys.stdin.read()
        return
    if scenario == "serve-continuation":
        for index, step in enumerate(json.loads((root / "turns.json").read_text())):
            turn_id = f"follow-up-{index}" if index else active
            request = read("turn/start") if index else start
            terminal = turn(turn_id, step["status"])
            if step["status"] == "failed":
                terminal["error"] = {"message": f"Fixture failure {index}"}
            terminal_ack = step.get("terminalAck")
            result = {"turn": terminal if terminal_ack else turn(turn_id, "inProgress")}
            note = None
            if {"submissionId", "clientUserMessageId"} & request["params"].keys():
                note = {"type": "userMessage", "id": f"note-{index}", "content": request["params"]["input"]}
                admission = serve_ok(request, note, turn_id)
                if trae:
                    result["submissionResult"] = {**admission["submissionResult"], "outcome": "started"}
            if terminal_ack != "beforeItems":
                turn_event("turn/started", turn_id, "inProgress")
            if terminal_ack != "afterItems":
                reply(request, result)
            if note:
                notify("item/started", threadId=thread_id, turnId=turn_id, item=note)
            for method, params in step["events"]:
                notify(method, threadId=thread_id, turnId=turn_id, **params)
            if "steer" in step:
                steer, steered_note, admission = read_steer(turn_id)
                reply(steer, admission)
                if step["steer"] == "live":
                    notify("item/started", threadId=thread_id, turnId=turn_id, item=steered_note)
                for method, params in step["afterSteer"]:
                    notify(method, threadId=thread_id, turnId=turn_id, **params)
            if step.get("waitForInterrupt"):
                (root / f"interruptible-{index}").touch()
                interrupt = read("turn/interrupt")
                assert interrupt["params"] == {"threadId": thread_id, "turnId": turn_id}
                reply(interrupt, {})
            if terminal_ack == "afterItems":
                reply(request, result)
            elif not terminal_ack:
                notify("turn/completed", threadId=thread_id, turn=terminal)
            (root / f"turn-ended-{index}").touch()
            if step.get("steer") in ("history", "summary"):
                lookup = read("thread/read")
                before, after = (
                    [params["item"] for method, params in events if method in ("item/started", "item/completed")]
                    for events in (step["events"], step["afterSteer"])
                )
                prefix = [*before, steered_note]
                saved_turn = {**terminal, "itemsView": "full", "items": [*prefix, *after]}
                if step["steer"] == "summary":
                    persisted.write_text(json.dumps(saved_turn))
                    saved_turn = {**saved_turn, "itemsView": "summary", "items": prefix}
                history = thread_result("fixture-model")
                history["thread"]["turns"] = [saved_turn]
                reply(lookup, history)
        for line in sys.stdin:
            fail(record(json.loads(line)), "Unexpected request")
        return
    turn_event("turn/started", active, "inProgress")
    start_result = {"turn": turn(active, "inProgress")}
    if trae or scenario != "serve-live":
        reply(start, start_result)
    if scenario == "serve-phased-reply":
        event("item/started", item={"type": "agentMessage", "id": "p", "text": "", "phase": "commentary"})
        event("item/agentMessage/delta", itemId="p", delta="Preview 🧭")
        event("item/completed", item={"type": "agentMessage", "id": "p", "text": "Preview 🧭"})
        event("item/started", item={"type": "webSearch", "id": "search", "query": ""})
        event("item/completed", item={"type": "webSearch", "id": "search", "query": "fixture query"})
        tool = {"type": "dynamicToolCall", "id": "tool", "tool": "lookup", "arguments": {}}
        event("item/started", item={**tool, "status": "inProgress"})
        event("item/completed", item={"type": "agentMessage", "id": "a", "text": "Partial", "phase": "partial_answer"})
        event("item/completed", item={**tool, "status": "failed", "success": False})
        event("item/completed", item={"type": "agentMessage", "id": "f", "text": "Final", "phase": "final_answer"})
        turn_event("turn/completed", active, "completed")
        sys.stdin.read()
        return
    if scenario == "serve-long-command":
        command = (
            "/usr/bin/zsh -lc 'printf \"%s\\n\" \"quoted 'single' 中文 🧭\" "
            "&& cargo test --bin a -- --nocapture' -- --flag "
            + ("长参数🙂" * 900)
            + "\n# trailing 🚀"
        )
        (root / "long-command").write_text(command)
        event("item/started", item={"type": "commandExecution", "id": "cmd-long", "command": command})
        event("item/completed", item={
            "type": "commandExecution", "id": "cmd-long", "command": command,
            "status": "failed", "exitCode": 2,
        })
        event("item/completed", item={"type": "agentMessage", "id": "final", "text": "Done"})
        turn_event("turn/completed", active, "completed")
        sys.stdin.read()
        return
    if not command_only:
        event("item/agentMessage/delta", itemId="preview", delta="Preview ")
        event("item/agentMessage/delta", itemId="preview", delta="🧭")
        event("item/completed", item={"type": "agentMessage", "id": "preview", "text": "Preview 🧭"})
        event("item/started", item={"type": "commandExecution", "id": "cmd", "command": "printf preview"})
    (root / "preview").touch()

    if scenario == "serve-steer-commit-error":
        steer, note, result = read_steer()
        event("thread/tokenUsage/updated", context={"model": f"fixture-steer-usage-{backend}"},
              tokenUsage={"total": usage(25, 5, 2, 1), "last": usage(25, 5, 2, 1)})
        reply(steer, result)
        if not trae:
            event("item/started", item=note)
        sys.stdin.read()
        return

    if scenario in ("serve-phased-steer", "serve-phased-steer-repeat"):
        message = {"type": "agentMessage", "id": "after-note", "text": "Working 🧭"}
        event("item/started", item={**message, "text": "", "phase": "commentary"})
        steer, note, result = read_steer()
        reply(steer, result)
        event("item/started", item=note)
        if scenario == "serve-phased-steer-repeat":
            message["phase"] = "commentary"
        event("item/completed", item=message)
        turn_event("turn/completed", active, "completed")
        if scenario == "serve-phased-steer-repeat":
            follow_up = read("turn/start")
            reply(follow_up, {"turn": turn("continued", "inProgress")})
            turn_event("turn/started", "continued", "inProgress")
            notify("item/completed", threadId=thread_id, turnId="continued",
                   item={"type": "agentMessage", "id": "done", "text": "Done"})
            turn_event("turn/completed", "continued", "completed")
        sys.stdin.read()
        return

    if scenario in ("serve-upload", "serve-inline-images"):
        turn_event("turn/completed", active, "completed")
        sys.stdin.read()
        return

    if scenario == "serve-stop":
        interrupt = read("turn/interrupt")
        assert interrupt["params"] == {"threadId": thread_id, "turnId": active}
        turn_event("turn/completed", active, "interrupted")
        reply(interrupt, {})
        sys.stdin.read()
        return

    if scenario == "serve-steer-method-missing":
        assert trae
        steer, _, _ = read_steer()
        emit({"id": steer["id"], "error": {"code": -32601, "message": "Method not found"}})
        turn_event("turn/completed", active, "completed")
        sys.stdin.read()
        return

    if missing_receipt:
        assert trae
        steer, _, _ = read_steer()
        if scenario == "serve-steer-missing-submission-result":
            reply(steer, {"turnId": active})
        event("item/completed", item={"type": "agentMessage", "id": "final", "text": "Final"})
        turn_event("turn/completed", active, "completed")
        for line in sys.stdin:
            record(json.loads(line))
        return

    if output_disconnect or scenario.startswith("serve-history-output"):
        assert not trae
        steer, note, result = read_steer()
        before = {"type": "agentMessage", "id": "before-note", "text": "Before admission"}
        after = {"type": "agentMessage", "id": "after-note", "text": "After steer 🚀"}
        activity = {"type": "commandExecution", "id": "after-tool", "command": "printf after"}
        prefix = []
        if not command_only:
            if "-delta" in scenario:
                event("item/agentMessage/delta", itemId=before["id"], delta=before["text"])
            else:
                event("item/completed", item=before)
            prefix = [
                {"type": "agentMessage", "id": "preview", "text": "Preview 🧭"},
                {"type": "commandExecution", "id": "cmd", "command": "printf preview"},
                before,
            ]
            if summary_then_full:
                prefix.append({"type": "commandExecution", "id": "before-tool", "command": "printf before"})
                event("item/started", item=prefix[-1])
        reply(steer, result)
        suffix = []
        if not command_only:
            event("item/completed", item=after)
            suffix.append(after)
        event("item/started", item=activity)
        history = {**turn(active, "completed"), "itemsView": "full", "items": [
            *prefix, note, *suffix, activity,
        ]}
        if scenario.endswith("-partial"):
            history["itemsView"] = "summary"
            history["items"] = history["items"][:-2]
        if output_disconnect:
            persisted.write_text(json.dumps(history))
        else:
            turn_event("turn/completed", active, "completed")
            lookup = read("thread/read")
            thread_history = thread_result("fixture-model")
            thread_history["thread"]["turns"] = [history]
            reply(lookup, thread_history)
            sys.stdin.read()
        return

    if scenario in ("serve-disconnect", "serve-reopen"):
        steer, item, _ = read_steer()
        history = {**turn(active, "interrupted"), "itemsView": "full", "items": [item]}
        persisted.write_text(json.dumps(history))
        if scenario == "serve-reopen":
            (root / "submitted").touch()
            sys.stdin.read()
        return

    if unwritten or scenario in ("serve-race", "serve-race-failed", "serve-auth", "serve-deferred-disconnect",
                                 "serve-follow-up-steer", "serve-follow-up-history"):
        steer, _, result = read_steer()
        if scenario == "serve-auth":
            fail(steer, "Cannot obtain login state", status=401, reason="noActiveTurn")
            turn_event("turn/completed", active, "completed")
        else:
            status = "failed" if scenario == "serve-race-failed" else "completed"
            turn_event("turn/completed", active, status)
            if trae:
                result["submissionResult"].update(outcome="rejected", rejectionKind="expectedTurnMismatch")
            reply(steer, result)
            if paginated:
                turns = read("thread/turns/list")
                reply(turns, {"data": [turn(active, status)], "nextCursor": None})
                page = read("thread/items/list")
                assert page["params"]["turnId"] == active
                reply(page, {"data": [], "nextCursor": None})
            elif not trae:
                lookup = read("thread/read")
                history = thread_result("fixture-model")
                history["thread"]["turns"] = [{**turn(active, status), "itemsView": "full"}]
                reply(lookup, history)
            request = read("turn/start")
            next_turn = "queued-turn"
            assert request["params"]["input"] == steer["params"]["input"]
            item = {"type": "userMessage", "id": "queued-user", "content": request["params"]["input"]}
            result = {"turn": turn(next_turn, "inProgress")}
            if trae:
                assert request["params"]["submissionId"] != steer["params"]["submissionId"]
                submission = serve_ok(request, item, next_turn)["submissionResult"]
                result["submissionResult"] = {**submission, "outcome": "started"}
            else:
                assert request["params"]["clientUserMessageId"] == steer["params"]["clientUserMessageId"]
                serve_ok(request, item, next_turn)
            if unwritten:
                if "-acked" in scenario:
                    assert not trae and result["turn"]["items"] == []
                    reply(request, result)
                    turn_event("turn/started", next_turn, "inProgress")
                persisted.write_text(json.dumps({
                    **turn(active, "completed"),
                    "itemsView": "summary" if scenario.endswith("-partial") else "full",
                    "items": [{"type": "userMessage", "id": "explicit-input"}],
                }))
                return
            if scenario == "serve-deferred-disconnect":
                persisted.write_text(json.dumps({
                    **turn(next_turn, "interrupted"), "itemsView": "full", "items": [item],
                }))
                return
            reply(request, result)
            # A late start from the previous turn cannot claim the new turn.
            turn_event("turn/started", active, "inProgress")
            turn_event("turn/started", next_turn, "inProgress")
            if not trae and scenario != "serve-follow-up-history":
                notify("item/started", threadId=thread_id, turnId=next_turn, item=item)
            notify("item/completed", threadId=thread_id, turnId=next_turn,
                   item={"type": "agentMessage", "id": "queued-reply", "text": "Queued reply"})
            if scenario == "serve-follow-up-steer":
                (root / "follow-up-preview").touch()
                follow_up, item, response = read_steer(next_turn)
                notify("item/started", threadId=thread_id, turnId=next_turn, item=item)
                reply(follow_up, response)
                notify("item/completed", threadId=thread_id, turnId=next_turn,
                       item={"type": "agentMessage", "id": "steered-reply", "text": "Steered reply"})
            turn_event("turn/completed", next_turn, "completed")
            if scenario == "serve-follow-up-history":
                assert not trae
                lookup = read("thread/read")
                history = thread_result("fixture-model")
                history["thread"]["turns"] = [{
                    **turn(next_turn, "completed"), "itemsView": "full", "items": [item],
                }]
                reply(lookup, history)
        sys.stdin.read()
        return

    assert scenario == "serve-live", scenario
    for index in (1, 2, 3):
        steer, item, result = read_steer()
        if index == 1:
            event("item/started", item=item)
            reply(steer, result)
            if not trae:
                reply(start, start_result)
        else:
            reply(steer, result)
            event("item/started", item=item)
        event("item/completed", item=item)
        event("item/agentMessage/delta", itemId=f"reply-{index}", delta=f"Draft {index}")
        event("item/completed", item={
            "type": "agentMessage", "id": f"reply-{index}", "text": f"Reply {index} 🦀",
        })
        event("item/started", item={
            "type": "commandExecution", "id": f"cmd-{index}", "command": f"printf {index}",
        })
    event("thread/tokenUsage/updated", tokenUsage={
        "total": usage(10, 2, 1, 0), "last": usage(10, 2, 1, 0),
    })
    turn_event("turn/completed", active, "completed")
    for _ in range(2):
        event("thread/tokenUsage/updated", tokenUsage={
            "total": usage(20, 7, 3, 2), "last": usage(10, 5, 2, 2),
        })
    sys.stdin.read()


initialize = receive("initialize")
client = initialize["params"]["clientInfo"]
assert client["name"] == "a" and client["version"], client
capabilities = initialize["params"].get("capabilities", {})
managed_human_approval = (
    capabilities.get("experimentalApi") is True and capabilities.get("requiredHumanApproval") is True
)
if trae:
    assert set(initialize["params"]) == {"clientInfo"}, initialize
elif scenario != "managed-handshake-incomplete":
    assert set(initialize["params"]) == {"clientInfo", "capabilities"}, initialize
    assert managed_human_approval, initialize
print(json.dumps({
    "id": initialize["id"],
    "error": {"code": -1, "message": "stderr-only diagnostic"},
}), file=sys.stderr, flush=True)
if scenario.startswith("serve-confirm"):
    emit({
        "id": "initialize-approval", "method": "item/commandExecution/requestApproval",
        "params": {"threadId": (root / "thread-id").read_text().strip(), "turnId": active,
                   "itemId": "startup", "command": "printf startup"},
    })
    assert json.loads(sys.stdin.readline()) == {
        "id": "initialize-approval", "result": {"decision": "decline"},
    }
reply(initialize, {
    "userAgent": backend + "/fixture",
    "traeHome" if trae else "codexHome": os.path.dirname(cwd),
    "platformFamily": "unix",
    "platformOs": sys.platform,
})
assert json.loads(sys.stdin.readline()) == {"method": "initialized"}

if scenario == "managed-handshake-incomplete":
    start = receive("turn/start")
    assert not managed_human_approval
    result = turn(active, "failed")
    result["error"] = {"message": "The client did not opt into required human approval"}
    reply(start, {"turn": result})
    sys.stdin.read()
    sys.exit()

if scenario == "approval-turn-scope":
    first = receive("turn/start")
    reply(first, {"turn": turn("retired-turn", "completed")})
    # The next request arrives before any completion notification.
    next_start = receive("turn/start")
    assert next_start["params"]["threadId"] == thread_id

    def request_approval(id, turn_id):
        emit({"id": id, "method": "item/commandExecution/requestApproval",
              "params": {"threadId": thread_id, "turnId": turn_id, "itemId": id,
                         "command": "printf fixture", **command_approval_fields()}})

    request_approval("stale", "retired-turn")
    assert json.loads(sys.stdin.readline()) == {"id": "stale", "result": {"decision": "decline"}}
    turn_event("turn/started", "retired-turn", "inProgress")
    request_approval("unmatched", "unmatched-turn")
    request_approval("current", active)
    turn_event("turn/completed", "retired-turn", "completed")
    turn_event("turn/started", active, "inProgress")
    assert json.loads(sys.stdin.readline()) == {"id": "unmatched", "result": {"decision": "decline"}}
    assert json.loads(sys.stdin.readline()) == {"id": "current", "result": {"decision": "accept"}}
    emit({"id": "unscoped", "method": "execCommandApproval",
          "params": {"conversationId": thread_id, "callId": "retired-call",
                     "command": ["printf", "stale"]}})
    assert json.loads(sys.stdin.readline())["result"]["decision"].get("denied")
    reply(next_start, {"turn": turn(active, "inProgress")})
    sys.stdin.read()
    sys.exit()

if scenario.startswith("serve-"):
    serve_fixture()
    sys.exit()

if scenario.startswith("worker-"):
    worker_fixture()
    sys.exit()

if scenario == "resume-errors":
    requests = [
        ("no rollout found for thread id " + thread_id, {}),
        ("Cannot obtain login state", {"status": 401, "reason": "threadNotFound"}),
    ]
    for message, data in requests:
        fail(receive("thread/resume"), message, **data)
    for path, key, value in (
        ("thread", "id", other_thread),
        ("thread", "cwd", os.path.dirname(cwd)),
        ("sandbox", "type", "workspaceWrite"),
        ("thread", "ephemeral", True),
    ):
        wrong = thread_result()
        wrong[path][key] = value
        reply(receive("thread/resume"), wrong)
    sys.exit()


if scenario in ("eof", "malformed"):
    for method in ("first", "second"):
        receive(method)
    if scenario == "malformed":
        print("unexpected stdout", flush=True)
    sys.exit()


assert scenario in ("same-turn", "same-turn-paginated")
base_params = {
    "cwd": cwd,
    "sandbox": "danger-full-access",
    "approvalPolicy": "on-request",
    "config": {"sandbox_workspace_write": {
        "writable_roots": [os.path.join(os.path.dirname(cwd), "extra root")],
    }},
}
start_thread = receive("thread/start")
assert start_thread["params"] == {
    **base_params, "ephemeral": False,
    "config": {**base_params["config"], **fresh_thread_config},
}, start_thread
reply(start_thread, thread_result())
resume = receive("thread/resume")
resume_options = {"ephemeral": False} if trae else {"excludeTurns": True}
assert resume["params"] == {
    **base_params, **resume_options, "threadId": thread_id, "model": "fixture-model",
}, resume
resumed = thread_result("fixture-model")
if trae:
    resumed["tokenUsage"] = {"total": usage(10, 2, 1, 0), "last": usage(10, 2, 1, 0)}
reply(resume, resumed)

start = receive("turn/start")
assert start["params"] == {
    "threadId": thread_id,
    "input": [text_input("  first prompt\n🌱 "), image_input("initial image.png")],
    "effort": "high",
}, start
start_result = {"turn": turn(active, "inProgress")}
if trae:
    reply(start, start_result)
turn_event("turn/started", active, "inProgress")
event("item/agentMessage/delta", itemId="agent", delta="Draft 🦀")

# A server request may reuse the numeric ID of a pending client request.
emit({"id": start["id"], "method": "item/commandExecution/requestApproval", "params": {}})
assert json.loads(sys.stdin.readline()) == {"id": start["id"], "result": {"decision": "decline"}}
command = {"type": "commandExecution", "id": "cmd", "command": "printf preview"}
event("item/started", item={**command, "status": "inProgress"})
event("item/completed", item={**command, "status": "failed", "exitCode": 2})
event("item/started", item={
    "type": "fileChange", "id": "file",
    "changes": [{"path": os.path.join(cwd, "file.txt")}],
})
event("item/completed", item={
    "type": "mcpToolCall", "id": "mcp", "server": "fixture", "tool": "read", "status": "failed",
})

items = []
attempts = set()
for index in (1, 2):
    steer = receive("turn/steer")
    input_items = [text_input("duplicate text")]
    if index == 2:
        input_items.append(image_input("note 🦀.png"))
    expected = {"threadId": thread_id, "expectedTurnId": active, "input": input_items}
    item = {"type": "userMessage", "id": f"user-{index}", "content": input_items}
    result = {"turnId": active}
    if trae:
        submission = steer["params"]["submissionId"]
        assert uuid.UUID(submission).version == 4 and submission not in attempts, steer
        attempts.add(submission)
        expected["submissionId"] = submission
        result["submissionResult"] = {
            "outcome": "steered",
            "submissionId": submission,
            "turnId": active,
            "inputOrigin": "human",
            "requestId": str(steer["id"]),
        }
    else:
        expected["clientUserMessageId"] = f"delivery-{index}"
        item["clientId"] = expected["clientUserMessageId"]
    assert steer["params"] == expected, steer
    items.append(item)
    if index == 1:
        event("item/started", item=item)
        reply(steer, result)
    else:
        reply(steer, result)
        event("item/started", item=item)
    if not trae and index == 1:
        reply(start, start_result)

if trae:
    event("queue/status", operation="contextCompaction", state="queued")
    event("queue/status", operation="contextCompaction", state="ready")
event("item/started", item={"type": "contextCompaction", "id": "compact"})
event("thread/compacted")
event("error", error={"message": "fixture transient error"}, willRetry=True)
event("item/completed", item={"type": "agentMessage", "id": "agent", "text": "Final 🌱"})
event("thread/tokenUsage/updated", tokenUsage={
    "total": usage(20, 4, 2, 1), "last": usage(10, 2, 1, 1),
})
event("thread/tokenUsage/updated", tokenUsage={
    "total": usage(32, 9, 5, 3), "last": usage(12, 5, 3, 2),
})
turn_event("turn/completed", active, "failed", other_thread)
turn_event("turn/completed", "other-turn", "completed")
turn_event("turn/completed", active, "completed")

if scenario == "same-turn-paginated":
    params = {"threadId": thread_id, "turnId": active, "sortDirection": "desc", "limit": 64}
    def completed_turn_page():
        turns = receive("thread/turns/list")
        assert turns["params"] == {key: value for key, value in params.items() if key != "turnId"}
        reply(turns, {"data": [turn(active, "completed")]})

    for _ in range(3):
        completed_turn_page()
        page = receive("thread/items/list")
        assert page["params"] == params, page
        reply(page, {
            "data": [{
                "turnId": "other-turn",
                "item": {"type": "userMessage", "id": "other", "clientId": "wrong-turn"},
            }],
            "nextCursor": "next",
        })
        page = receive("thread/items/list")
        assert page["params"] == {**params, "cursor": "next"}, page
        reply(page, {
            "data": [{"turnId": active, "item": item} for item in reversed(items)],
            "nextCursor": None,
        })
    completed_turn_page()
    for request_params in (params, {**params, "cursor": "next"}):
        page = receive("thread/items/list")
        assert page["params"] == request_params, page
        reply(page, {"data": [], "nextCursor": "next"})
elif not trae:
    history = thread_result()
    history["thread"]["turns"] = [
        {"id": active, "items": items, "status": "completed", "itemsView": "full"},
        {"id": "other-turn", "items": [{"type": "userMessage", "id": "other", "clientId": "wrong-turn"}]},
    ]
    for _ in range(3):
        read = receive("thread/read")
        assert read["params"] == {"threadId": thread_id, "includeTurns": True}, read
        reply(read, history)

second = receive("turn/start")
assert second["params"] == {"threadId": thread_id, "input": [text_input("interrupt me")]}, second
reply(second, {"turn": turn("second-turn", "inProgress")})
turn_event("turn/started", "second-turn", "inProgress")
interrupt = receive("turn/interrupt")
assert interrupt["params"] == {"threadId": thread_id, "turnId": "second-turn"}, interrupt
turn_event("turn/completed", "second-turn", "interrupted")
reply(interrupt, {})

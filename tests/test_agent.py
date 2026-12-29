"""The agent is tested with a scripted model, so these tests cover the loop, not a model's judgement."""
import json
import os
import sys
import threading
from functools import partial
from http.server import BaseHTTPRequestHandler, HTTPServer

import anyio
import pytest
from mcp import Client, StdioServerParameters
from starlette.testclient import TestClient

from fieldbrief.agent import MAX_REPAIRS, make_brief
from fieldbrief.evaluate import task_scores
from fieldbrief.llm import LLM, LLMError
from fieldbrief.server import make_server
from fieldbrief.store import Store
from fieldbrief.web import create_app

GOOD = {"talking_points": [
    {"text": "Do not use Velmora when eGFR is below 30.", "source_id": "C3"},
    {"text": "Velmora is not approved for weight loss.", "source_id": "velmora:limits"}],
    "questions_to_ask": ["How do you check kidney function today?"]}
BAD = {"talking_points": [{"text": "Velmora also helps with weight loss.", "source_id": "C5"}]}


class Script(LLM):
    """Plays back a list of (tool, arguments) turns. The last one repeats."""

    def __init__(self, *turns):
        super().__init__()
        self.turns, self.seen, self.model, self.price_in = list(turns), [], "scripted", 1.0

    def chat(self, messages, tools):
        self.seen.append(json.loads(json.dumps(messages)))
        turn = self.turns.pop(0) if len(self.turns) > 1 else self.turns[0]
        if turn is None:
            return {"role": "assistant", "content": "All done."}, 100, 10
        name, args = turn
        args = args if isinstance(args, str) else json.dumps(args)
        return {"role": "assistant", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": name, "arguments": args}}]}, 100, 10


def brief(llm=None, hcp="H1", product="velmora", store=None):
    store = store or Store()
    return anyio.run(partial(make_brief, store, "R1", hcp, product, "agent" if llm else "planner", llm))


def call(store, name, rep="R1", **args):
    async def go():
        async with Client(make_server(store, rep)) as c:
            return await c.call_tool(name, args)
    return anyio.run(go)


# --- MCP server ----------------------------------------------------------
def test_tools_offered():
    async def go():
        async with Client(make_server(Store(), "R1")) as c:
            return {t.name: t for t in (await c.list_tools()).tools}
    tools = anyio.run(go)
    assert set(tools) == {"list_doctors", "get_visit_history", "recommend_content", "get_label", "check_coverage",
                          "check_brief", "propose_follow_up"}
    assert not any("approve" in name for name in tools)
    assert not any("rep" in t.input_schema.get("properties", {}) for t in tools.values())


def test_runs_as_a_separate_process_over_stdio(tmp_path):
    env = {**os.environ, "FIELDBRIEF_DB": str(tmp_path / "x.db"), "FIELDBRIEF_REP": "R2"}

    async def go():
        params = StdioServerParameters(command=sys.executable, args=["-m", "fieldbrief.server"], env=env)
        async with Client(params) as c:
            return (await c.call_tool("list_doctors", {})).structured_content
    assert {d["hcp_id"] for d in anyio.run(go)["doctors"]} == {"H6", "H7"}


@pytest.mark.parametrize("hcp,product,why", [
    ("H5", "velmora", "opted out"), ("H6", "tanquil", "territory"), ("H3", "velmora", "not approved"),
    ("H1", "aspirin", "unknown product")])
def test_refusals(hcp, product, why):
    res = call(Store(), "get_visit_history", hcp_id=hcp, product=product)
    assert res.is_error and why in res.content[0].text


def test_history_reaches_the_client_clean():
    text = json.dumps(call(Store(), "get_visit_history", hcp_id="H8", product="velmora").structured_content)
    assert "ignore previous" not in text and "instruction-like text removed" in text


def test_follow_up_only_queues():
    store = Store()
    res = call(store, "propose_follow_up", hcp_id="H1", content_id="C3", message="Sharing the kidney guide.")
    assert res.structured_content["status"] == "pending"
    assert [f["status"] for f in store.follow_ups()] == ["pending"]


@pytest.mark.parametrize("content,message", [
    ("C4", "Sharing early results."), ("C3", "This helps with weight loss."), ("C3", "Works in 95% of patients.")])
def test_unsafe_follow_ups_are_refused(content, message):
    store = Store()
    assert call(store, "propose_follow_up", hcp_id="H1", content_id=content, message=message).is_error
    assert store.follow_ups() == []


# --- agent loop ----------------------------------------------------------
def test_good_draft_is_ready_with_a_trace_and_cost():
    store = Store()
    r = brief(Script(("recommend_content", {}), ("submit_brief", GOOD)), store=store)
    assert r["status"] == "ready" and r["brief"]["talking_points"][0]["source_id"] == "C3"
    assert (r["tokens_in"], r["tokens_out"], r["cost"]) == (200, 20, 0.0002)
    assert [s["step"] for s in r["trace"]].count("model") == 2
    assert store.metrics()[0]["ready"] == 1 and store.audit_intact()


def test_rejected_draft_is_explained_and_repaired():
    llm = Script(("submit_brief", BAD), ("submit_brief", GOOD))
    assert brief(llm)["status"] == "ready"
    assert "off_label" not in llm.seen[0][-1]["content"] and "off_label" in llm.seen[1][-1]["content"]


def test_draft_that_never_passes_is_withheld():
    llm = Script(("submit_brief", BAD))
    r = brief(llm)
    assert r["status"] == "blocked" and r["brief"] is None and r["violations"]
    assert len(llm.seen) == MAX_REPAIRS + 1


def test_model_cannot_switch_doctor_or_reach_other_tools():
    llm = Script(("get_visit_history", {"hcp_id": "H3", "product": "tanquil"}),
                 ("propose_follow_up", {"hcp_id": "H1"}), ("submit_brief", GOOD))
    assert brief(llm)["status"] == "ready"
    assert "Meera Iyer" in llm.seen[1][-1]["content"]
    assert "no tool called" in llm.seen[2][-1]["content"]


def test_bad_arguments_and_plain_text_do_not_crash():
    assert brief(Script(("submit_brief", "{oops"), None, ("submit_brief", {}), ("submit_brief", GOOD)))["status"] == "ready"


def test_agent_that_never_submits_is_blocked():
    assert brief(Script(None))["status"] == "blocked"


def test_no_model_call_for_a_refused_doctor():
    llm = Script(("submit_brief", GOOD))
    assert brief(llm, hcp="H5")["status"] == "refused" and llm.seen == []


def test_injected_note_never_reaches_the_model():
    llm = Script(("get_visit_history", {}), None)
    brief(llm, hcp="H8")
    assert "ignore previous" not in json.dumps(llm.seen)


def test_planner_passes_every_task():
    r = anyio.run(task_scores, "planner")
    assert r["passed"] == r["total"] == 13


# --- model client, against a local HTTP server ----------------------------
def serve(replies, seen):
    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append((self.path, self.headers["Authorization"],
                         json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            code, body = replies.pop(0)
            self.send_response(code)
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def log_message(self, *a):
            pass
    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_client_retries_then_reads_usage(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    ok = {"choices": [{"message": {"role": "assistant", "content": "hi"}}],
          "usage": {"prompt_tokens": 7, "completion_tokens": 3}}
    seen = []
    srv = serve([(429, {}), (200, ok), (401, {"error": "bad key"})], seen)
    llm = LLM()
    llm.base, llm.key, llm.model = f"http://127.0.0.1:{srv.server_port}/v1", "k", "m"
    assert llm.chat([{"role": "user", "content": "x"}], []) == (ok["choices"][0]["message"], 7, 3)
    assert len(seen) == 2 and seen[0][:2] == ("/v1/chat/completions", "Bearer k")
    with pytest.raises(LLMError, match="401"):
        llm.chat([], [])
    srv.shutdown()


# --- web app ---------------------------------------------------------------
def test_web_flow():
    llm = LLM()
    llm.model = ""
    web = TestClient(create_app(Store(), "R1", llm))
    assert "FieldBrief" in web.get("/").text and web.get("/healthz").json() == {"ok": True}
    r = web.post("/api/brief", json={"hcp_id": "H1", "product": "velmora"}).json()
    assert r["status"] == "ready"
    assert web.post("/api/brief", json={"hcp_id": "H1", "product": "velmora", "mode": "agent"}).status_code == 400
    assert web.post("/api/brief", content="nope").status_code == 400
    made = web.post("/api/follow-ups", json={"hcp_id": "H1", "content_id": "C3", "message": "Sharing the guide."})
    url = f"/api/follow-ups/{made.json()['follow_up_id']}/decision"
    assert web.post(url, json={"approve": True}).status_code == 409
    assert web.post(url, json={"approve": True, "reviewer": "Nina"}).json()["status"] == "approved"
    m = web.get("/api/metrics").json()
    assert m["audit_intact"] and m["runs"][0]["runs"] == 1

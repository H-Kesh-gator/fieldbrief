"""Demo web app. It has no login, so it is for local use with the made-up data only."""
import os
from pathlib import Path

import uvicorn
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route

from .agent import make_brief
from .llm import LLM
from .store import Store

STATIC = Path(__file__).parent / "static"


def create_app(store: Store | None = None, rep_id: str | None = None, llm: LLM | None = None) -> Starlette:
    store = store or Store(os.getenv("FIELDBRIEF_DB", "fieldbrief.db"))
    rep_id, llm = rep_id or os.getenv("FIELDBRIEF_REP", "R1"), llm or LLM()

    async def body(request) -> dict:
        try:
            data = await request.json()
        except ValueError:
            return {}
        return data if isinstance(data, dict) else {}

    async def index(request):
        return FileResponse(STATIC / "index.html")

    async def setup(request):
        return JSONResponse({"rep": store.rep(rep_id), "doctors": store.hcps(rep_id), "agent_ready": llm.ready,
                             "products": {k: v["name"] for k, v in store.products.items()}})

    async def brief(request):
        d = await body(request)
        mode = d.get("mode", "planner")
        if mode not in ("planner", "agent") or not all(isinstance(d.get(k), str) for k in ("hcp_id", "product")):
            return JSONResponse({"error": "hcp_id, product and a valid mode are required"}, 400)
        if mode == "agent" and not llm.ready:
            return JSONResponse({"error": "set LLM_MODEL and LLM_API_KEY to use the agent"}, 400)
        return JSONResponse(await make_brief(store, rep_id, d["hcp_id"], d["product"], mode, llm))

    async def propose(request):
        from mcp import Client
        from .server import make_server
        d = await body(request)
        async with Client(make_server(store, rep_id)) as client:
            res = await client.call_tool("propose_follow_up", {k: str(d.get(k, "")) for k in
                                                               ("hcp_id", "content_id", "message")})
        if res.is_error:
            return JSONResponse({"error": res.content[0].text}, 400)
        return JSONResponse(res.structured_content, 201)

    async def follow_ups(request):
        return JSONResponse(store.follow_ups())

    async def decide(request):
        d = await body(request)
        if not isinstance(d.get("approve"), bool):
            return JSONResponse({"error": "approve must be true or false"}, 400)
        try:
            return JSONResponse(await run_in_threadpool(
                store.decide, request.path_params["id"], d["approve"], str(d.get("reviewer", ""))))
        except ValueError as e:
            return JSONResponse({"error": str(e)}, 409)

    async def metrics(request):
        return JSONResponse({"runs": store.metrics(), "audit_rows": len(store.audit()),
                             "audit_intact": store.audit_intact()})

    async def health(request):
        return JSONResponse({"ok": True})

    return Starlette(routes=[
        Route("/", index), Route("/healthz", health), Route("/api/setup", setup), Route("/api/metrics", metrics),
        Route("/api/brief", brief, methods=["POST"]),
        Route("/api/follow-ups", follow_ups), Route("/api/follow-ups", propose, methods=["POST"]),
        Route("/api/follow-ups/{id:int}/decision", decide, methods=["POST"]),
    ])


def main() -> None:
    uvicorn.run(create_app(), host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "8000")))


if __name__ == "__main__":
    main()

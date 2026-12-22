"""Proxy mode (integration path A, DESIGN_V0_1.md §4.1).

One process, three jobs: forward, record, persist. The agent keeps calling
the OpenAI API exactly as before - only base_url changes:

    client = OpenAI(base_url="http://localhost:8000/proxy/rollout/<rollout_id>/v1")

The rollout_id lives in the URL path (Agent Lightning pattern; some SDKs
cannot set custom headers). Header `X-Rollout-Id` is accepted as a fallback.
"""

import time
import uuid
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from easyagent.collector import TraceCollector
from easyagent.types import Trajectory

DEFAULT_UPSTREAM = "https://cccn.apac.bosch.com:37495/vm-model/v1"
DEFAULT_TIMEOUT = 120.0


class ProxyState:
    """Holds open collectors per rollout. Single-process, single-threaded
    event loop - no locking needed (matches v0.1 sequential collection)."""

    def __init__(self, upstream_base_url: str = DEFAULT_UPSTREAM, timeout: float = DEFAULT_TIMEOUT):
        self.upstream = upstream_base_url.rstrip("/")
        self.timeout = timeout
        self.collectors: dict[str, TraceCollector] = {}
        self.finished: dict[str, Trajectory] = {}

    def collector_for(self, rollout_id: str) -> TraceCollector:
        if rollout_id not in self.collectors:
            self.collectors[rollout_id] = TraceCollector(
                task_id=rollout_id, rollout_id=rollout_id
            )
        return self.collectors[rollout_id]

    def finish(self, rollout_id: str, final_output: str | None, status: str) -> Trajectory | None:
        from easyagent._invariants import check_inv06_finish_once

        check_inv06_finish_once(self.finished, rollout_id)
        collector = self.collectors.pop(rollout_id, None)
        if collector is None:
            return None
        trajectory = collector.finish(final_output=final_output, status=status)
        trajectory.task_id = trajectory.task_id  # task id == rollout id for proxy mode
        self.finished[rollout_id] = trajectory
        # INV-07 (no leak): finished implies removed from open dict
        assert rollout_id not in self.collectors
        return trajectory


def create_app(
    upstream_base_url: str = DEFAULT_UPSTREAM,
    timeout: float = DEFAULT_TIMEOUT,
    on_finish=None,
    verify: bool | str = True,
) -> FastAPI:
    """Build the proxy app. `on_finish(trajectory)` hook is for tests/persistence.

    `verify` is passed to httpx for upstream TLS verification. Set
    `verify=False` for self-signed corporate gateways, or point it to a CA
    bundle path. Prefer the CA path over disabling verification.
    """
    state = ProxyState(upstream_base_url, timeout)
    app = FastAPI(title="easy-agent-trl proxy")
    client = httpx.AsyncClient(base_url=state.upstream, timeout=timeout, verify=verify)

    def _rollout_id(request: Request, path_value: str | None) -> str | None:
        # real path value wins; "placeholder" markers fall back to the header
        # (AGL pattern: rollout_id in the URL; header as fallback for SDKs
        # that cannot template the path)
        if path_value and path_value != "placeholder":
            return path_value
        return request.headers.get("x-rollout-id") or path_value

    @app.post("/proxy/rollout/{rollout_id}/v1/chat/completions")
    @app.post("/proxy/rollout/{rollout_id}/v1/completions")
    async def proxy_completion(rollout_id: str, request: Request) -> Response:
        body = await request.body()
        rollout_key = _rollout_id(request, rollout_id)
        # Forward the headers that matter to OpenAI-compatible upstreams.
        # Content-Type is required (some gateways 404 without it); Accept and
        # API-key variants pass through; hop-by-hop headers are dropped.
        upstream_headers: dict[str, str] = {}
        for name in ("authorization", "content-type", "accept", "x-api-key"):
            value = request.headers.get(name)
            if value:
                upstream_headers[name] = value
        upstream_headers.setdefault("content-type", "application/json")

        collector = state.collector_for(rollout_key)
        try:
            payload: dict[str, Any] = json_loads(body)
        except Exception:
            payload = {}

        messages = payload.get("messages") or []
        tools = payload.get("tools")
        collector.begin_turn(request_messages=messages, tools=tools)

        # strip the /proxy/rollout/{id} prefix; also strip a leading /v1 when
        # the upstream base URL already ends with /v1 (double-prefix trap)
        upstream_path = request.url.path.replace(f"/proxy/rollout/{rollout_id}", "", 1)
        if state.upstream.endswith("/v1") and upstream_path.startswith("/v1/"):
            upstream_path = upstream_path[len("/v1"):]
        upstream_resp = await client.post(
            upstream_path,
            content=body,
            headers=upstream_headers,
            params=request.query_params,
        )

        try:
            resp_payload = json_loads(upstream_resp.content)
            choice0 = resp_payload.get("choices", [{}])[0]
            message = choice0.get("message", {})
            collector.end_turn(response_message=message)
        except Exception:
            collector.end_turn(response_message={"role": "assistant", "content": None})

        return Response(
            content=upstream_resp.content,
            status_code=upstream_resp.status_code,
            media_type=upstream_resp.headers.get("content-type", "application/json"),
        )

    @app.post("/rollout/{rollout_id}/finish")
    async def finish_rollout(rollout_id: str, request: Request) -> JSONResponse:
        payload = json_loads(await request.body()) if await request.body() else {}
        trajectory = state.finish(
            rollout_id,
            final_output=payload.get("final_output"),
            status=payload.get("status", "success"),
        )
        if trajectory is None:
            return JSONResponse({"error": f"unknown rollout {rollout_id}"}, status_code=404)
        if on_finish:
            on_finish(trajectory)
        return JSONResponse({"ok": True, "turns": len(trajectory.turns)})

    @app.get("/healthz")
    async def healthz() -> JSONResponse:
        return JSONResponse({"ok": True, "open_rollouts": len(state.collectors)})

    app.state.proxy_state = state
    return app


def json_loads(data: bytes | str) -> dict[str, Any]:
    import json

    if isinstance(data, str):
        return json.loads(data)
    return json.loads(data.decode("utf-8"))


def new_rollout_id() -> str:
    return f"proxy-{uuid.uuid4().hex[:8]}"


def run_proxy(  # pragma: no cover
    host: str = "127.0.0.1",
    port: int = 8000,
    upstream: str = DEFAULT_UPSTREAM,
    verify: bool | str = True,
) -> None:
    import uvicorn

    print(f"easy-agent-trl proxy: http://{host}:{port}/proxy/rollout/<rollout_id>/v1 -> {upstream}")
    uvicorn.run(
        create_app(upstream_base_url=upstream, verify=verify),
        host=host,
        port=port,
        log_level="warning",
    )


__all__ = ["create_app", "new_rollout_id", "run_proxy"]

_ = time  # keep import for future timing events

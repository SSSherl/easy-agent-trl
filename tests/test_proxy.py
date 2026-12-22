"""Tests for the recording proxy (integration path A)."""

import asyncio

import httpx
import pytest
import respx

fastapi = pytest.importorskip("fastapi")

from easyagent.adapter.proxy import create_app, new_rollout_id  # noqa: E402
from easyagent.storage import save_trajectories  # noqa: E402

UPSTREAM = "http://fake-upstream.test/v1"


def make_response(content="hi", tool_calls=None):
    message = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
        message["content"] = None
    return {
        "id": "chatcmpl-x",
        "object": "chat.completion",
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
    }


@pytest.fixture()
def app():
    finished = []
    app = create_app(
        upstream_base_url=UPSTREAM,
        on_finish=lambda traj: finished.append(traj),
    )
    app.state.finished = finished
    return app


@pytest.fixture()
def client(app):
    async def _run():
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://proxy.test"
        )

    class _SyncClient:
        def __init__(self, async_client):
            self._ac = async_client

        def request(self, method, url, **kwargs):
            return asyncio.get_event_loop().run_until_complete(
                self._ac.request(method, url, **kwargs)
            )

        def get(self, url, **kwargs):
            return self.request("GET", url, **kwargs)

        def post(self, url, **kwargs):
            return self.request("POST", url, **kwargs)

        def close(self):
            asyncio.get_event_loop().run_until_complete(self._ac.aclose())

    ac = asyncio.new_event_loop().run_until_complete(_run())
    return _SyncClient(ac)


@respx.mock
def test_proxy_records_and_forwards(client, app):
    route = respx.post(f"{UPSTREAM}/chat/completions").mock(
        return_value=httpx.Response(200, json=make_response(content="hello"))
    )
    rid = new_rollout_id()

    resp = client.post(
        f"/proxy/rollout/{rid}/v1/chat/completions",
        json={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert resp.status_code == 200
    assert resp.json()["choices"][0]["message"]["content"] == "hello"
    assert route.called

    # the upstream must receive Content-Type (real gateways 404 without it)
    forwarded = route.calls[-1].request
    assert forwarded.headers.get("content-type") == "application/json"

    # finish -> trajectory recorded with one turn
    fin = client.post(f"/rollout/{rid}/finish", json={"final_output": "hello", "status": "success"})
    assert fin.json()["turns"] == 1

    traj = app.state.finished[0]
    assert traj.rollout_id == rid
    assert traj.turns[0].request_messages == [{"role": "user", "content": "hi"}]
    assert traj.turns[0].response_message["content"] == "hello"


@respx.mock
def test_proxy_forwards_auth_header(client, app):
    route = respx.post(f"{UPSTREAM}/chat/completions").mock(
        return_value=httpx.Response(200, json=make_response(content="ok"))
    )
    rid = new_rollout_id()
    client.post(
        f"/proxy/rollout/{rid}/v1/chat/completions",
        json={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
        headers={"Authorization": "Bearer secret-key"},
    )
    assert route.calls[-1].request.headers.get("authorization") == "Bearer secret-key"


@respx.mock
def test_proxy_records_tools_and_multi_turn(client, app):
    tool_call = {"id": "c1", "type": "function", "function": {"name": "run_sql", "arguments": "{}"}}
    respx.post(f"{UPSTREAM}/chat/completions").mock(
        side_effect=[
            httpx.Response(200, json=make_response(tool_calls=[tool_call])),
            httpx.Response(200, json=make_response(content="<response>2</response>")),
        ]
    )
    rid = new_rollout_id()

    # turn 1: model requests tool
    client.post(
        f"/proxy/rollout/{rid}/v1/chat/completions",
        json={
            "model": "m",
            "messages": [{"role": "user", "content": "q"}],
            "tools": [{"type": "function"}],
        },
    )
    # turn 2: agent sends tool result back
    client.post(
        f"/proxy/rollout/{rid}/v1/chat/completions",
        json={
            "model": "m",
            "messages": [
                {"role": "user", "content": "q"},
                {"role": "tool", "tool_call_id": "c1", "content": "2"},
            ],
        },
    )
    client.post(f"/rollout/{rid}/finish", json={"final_output": "<response>2</response>"})

    traj = app.state.finished[0]
    assert len(traj.turns) == 2
    assert traj.turns[0].tools == [{"type": "function"}]
    # tool result is part of turn 2's context (proxy only records model calls)
    assert traj.turns[1].request_messages[-1]["role"] == "tool"


@respx.mock
def test_header_rollout_id_fallback(client, app):
    respx.post(f"{UPSTREAM}/chat/completions").mock(
        return_value=httpx.Response(200, json=make_response(content="ok"))
    )
    resp = client.post(
        "/proxy/rollout/placeholder/v1/chat/completions",
        json={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
        headers={"X-Rollout-Id": "hdr-rollout"},
    )
    assert resp.status_code == 200
    client.post("/rollout/hdr-rollout/finish", json={"final_output": "ok"})
    assert app.state.finished[0].rollout_id == "hdr-rollout"


def test_finish_unknown_rollout_404(client):
    resp = client.post("/rollout/nope/finish", json={"final_output": None})
    assert resp.status_code == 404


def test_healthz(client):
    resp = client.get("/healthz")
    assert resp.json()["ok"] is True


def test_saved_trajectories_loadable(client, app, tmp_path):
    respx.post(f"{UPSTREAM}/chat/completions").mock(
        return_value=httpx.Response(200, json=make_response(content="x"))
    )
    rid = new_rollout_id()
    client.post(
        f"/proxy/rollout/{rid}/v1/chat/completions",
        json={"model": "m", "messages": [{"role": "user", "content": "q"}]},
    )
    client.post(f"/rollout/{rid}/finish", json={"final_output": "x"})
    traj = app.state.finished[0]

    path = tmp_path / "out.jsonl"
    save_trajectories([traj], path)
    from easyagent.storage import load_trajectories

    loaded = load_trajectories(path)
    assert loaded[0].rollout_id == rid

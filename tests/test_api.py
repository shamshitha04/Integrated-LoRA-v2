"""Milestone 10 Automated API & Real-Time SSE Tests (`tests/test_api.py`).

Covers all PRD v4.2 / `plan10.md` acceptance checks:
- `GET /api/health` contract, adapter color metadata, queue depth & VRAM snapshot
- `POST /api/requests` + `GET /api/requests/{id}/events` SSE framing, JSON envelope, genuine ordering & replay
- Single-GPU FIFO serialization under concurrent requests (`max_in_flight == 1`, zero race conditions)
- Manual adapter override, `general_chat` & `fncall` `no_tool` Base-Model Fallback (`disable_adapter()`)
- Write-tool confirmation pause -> live SSE resume on `approved=True` / cancel on `approved=False` + `404`/`409`
- Validation retry telemetry (`validate` `ok: false`, `errors`, `retries`) + `clarify` fallback
- `422 Unprocessable Entity` on malformed inputs & localhost-only CORS enforcement
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
import torch
import uvicorn
from fastapi.testclient import TestClient

from src.api import create_app
from src.orchestrator import GenerationOutput, Orchestrator
from src.router import RouteDecision, build_deterministic_plan
from src.tools import create_isolated_store


class _StubRouter:
    def __init__(self, route_fn: Any) -> None:
        self._route_fn = route_fn

    def route(self, prompt: str, manual_override: list[str] | str | None = None):
        if manual_override is not None:
            raw = [manual_override] if isinstance(manual_override, str) else list(manual_override)
            tasks = [t for t in ("fncall", "summarize", "rewrite", "translate") if t in raw]
            use_base = ("general_chat" in raw or "base" in raw) and not tasks
            decision = RouteDecision(
                prompt=prompt,
                scores={lbl: (1.0 if lbl in (["general_chat"] if use_base else tasks) else 0.0) for lbl in ("fncall", "summarize", "rewrite", "translate", "general_chat")},
                thresholds={"fncall": 0.5, "summarize": 0.5, "rewrite": 0.5, "translate": 0.5, "general_chat": 0.5},
                active_labels=["general_chat"] if use_base else tasks,
                primary_label="general_chat" if use_base else tasks[0],
                use_base_fallback=use_base,
                fallback_reason="manual_override_base" if use_base else None,
                manual_override=raw,
                routing_latency_ms=0.8,
            )
            return decision, build_deterministic_plan(tasks, use_base_fallback=use_base)
        tasks, use_base = self._route_fn(prompt)
        decision = RouteDecision(
            prompt=prompt,
            scores={lbl: (0.92 if lbl in (["general_chat"] if use_base else tasks) else 0.04) for lbl in ("fncall", "summarize", "rewrite", "translate", "general_chat")},
            thresholds={"fncall": 0.5, "summarize": 0.5, "rewrite": 0.5, "translate": 0.5, "general_chat": 0.5},
            active_labels=["general_chat"] if use_base else tasks,
            primary_label="general_chat" if use_base else tasks[0],
            use_base_fallback=use_base,
            fallback_reason="general_chat_won" if use_base else None,
            manual_override=None,
            routing_latency_ms=1.5,
        )
        return decision, build_deterministic_plan([] if use_base else tasks, use_base_fallback=use_base)


class _TrackingBackend:
    """Thread-safe deterministic backend tracking concurrent GPU overlap & per-call adapter usage."""

    def __init__(self, responder: Any, delay_s: float = 0.0) -> None:
        self._responder = responder
        self._delay_s = delay_s
        self._lock = threading.Lock()
        self.in_flight = 0
        self.max_in_flight = 0
        self.execution_order: list[str] = []
        self.loaded_adapters = ("fncall", "summarize", "rewrite", "translate")

    def memory_snapshot_mb(self) -> dict[str, float]:
        return {
            "allocated_mb": 1624.24,
            "reserved_mb": 1736.0,
            "max_allocated_mb": 1779.05,
            "max_reserved_mb": 1864.0,
        }

    def generate(
        self,
        adapter_name: str,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int = 384,
        repetition_penalty: float = 1.0,
    ) -> GenerationOutput:
        with self._lock:
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
            self.execution_order.append(f"start:{adapter_name}:{messages[-1]['content'][:24]}")
        try:
            if self._delay_s > 0:
                time.sleep(self._delay_s)
            text = self._responder(adapter_name, messages)
        finally:
            with self._lock:
                self.execution_order.append(f"end:{adapter_name}:{messages[-1]['content'][:24]}")
                self.in_flight -= 1
        return GenerationOutput(
            text=text,
            token_count=max(1, len(text.split())),
            latency_ms=round(max(2.0, self._delay_s * 1000.0), 2),
            adapter_name=adapter_name,
            used_base_fallback=(adapter_name == "base"),
            vram_allocated_mb=1656.24,
            vram_peak_mb=1779.05,
            adapter_switch_ms=0.0 if adapter_name == "base" else 12.0,
        )


def _parse_sse_lines(raw_text: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for block in raw_text.split("\n\n"):
        line = block.strip()
        if not line or line.startswith(":"):
            continue
        assert line.startswith("data: "), f"Invalid SSE framing: {line!r}"
        payload = json.loads(line[len("data: ") :])
        for key in ("type", "ts", "request_id", "step", "data"):
            assert key in payload
        assert isinstance(payload["ts"], (int, float))
        events.append(payload)
    return events


def _wait_for_status(client: TestClient, request_id: str, targets: set[str], timeout_s: float = 5.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        snap = client.get(f"/api/requests/{request_id}").json()
        if snap["status"] in targets:
            return snap
        time.sleep(0.01)
    raise TimeoutError(f"Request {request_id} did not reach {targets}")


def test_health_cors_and_validation_errors(tmp_path: Path) -> None:
    store = create_isolated_store(tmp_path, seed=True)
    backend = _TrackingBackend(lambda a, m: "ok")
    app = create_app(
        orchestrator_factory=lambda: Orchestrator(_StubRouter(lambda p: ([], True)), backend, store)
    )

    with TestClient(app) as client:
        h = client.get("/api/health")
        assert h.status_code == 200
        body = h.json()
        assert body["status"] == "ok"
        assert body["router_device"] == "cpu"
        assert body["serving_backend"] == "hf_peft_bf16"
        assert body["loaded_adapters"] == ["fncall", "summarize", "rewrite", "translate"]
        colors = {a["name"]: a["color"] for a in body["adapters"]}
        assert colors["fncall"] == "#E5484D"
        assert colors["summarize"] == "#30A46C"
        assert colors["rewrite"] == "#F5A524"
        assert colors["translate"] == "#8E4EC6"
        assert body["vram_mb"]["max_allocated_mb"] == 1779.05

        # Localhost CORS allowed; external origin rejected
        cors_ok = client.options(
            "/api/requests",
            headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"},
        )
        assert cors_ok.headers.get("access-control-allow-origin") == "http://localhost:5173"

        cors_bad = client.options(
            "/api/requests",
            headers={"Origin": "https://evil.example.com", "Access-Control-Request-Method": "POST"},
        )
        assert "access-control-allow-origin" not in cors_bad.headers

        # Malformed payloads return 422 without enqueuing
        assert client.post("/api/requests", json={"prompt": "   "}).status_code == 422
        assert client.post("/api/requests", json={"prompt": "Hi", "extra_field": 1}).status_code == 422
        assert client.post("/api/requests", json={"prompt": "Hi", "manual_adapter": "drop_table"}).status_code == 422
        assert client.get("/api/requests/does-not-exist").status_code == 404
        assert client.get("/api/requests/does-not-exist/events").status_code == 404
        assert client.post("/api/requests/does-not-exist/confirm", json={"approved": True}).status_code == 404


def test_sse_stream_envelope_manual_override_and_base_fallbacks(tmp_path: Path) -> None:
    store = create_isolated_store(tmp_path, seed=True)

    def _route(prompt: str):
        if "photosynthesis" in prompt.lower():
            return ([], True)
        if "capital" in prompt.lower():
            return (["fncall"], False)
        return (["summarize"], False)

    def _respond(adapter: str, messages: list[dict[str, str]]) -> str:
        if adapter == "fncall":
            return json.dumps({"action": "no_tool", "reason": "General trivia"})
        if adapter == "base":
            return "Base fallback response."
        if adapter == "rewrite":
            return "Polished professional text."
        return "Concise summary."

    app = create_app(
        orchestrator_factory=lambda: Orchestrator(_StubRouter(_route), _TrackingBackend(_respond), store)
    )

    with TestClient(app) as client:
        # 1. Manual override to `rewrite` + SSE replay buffer verification
        post_res = client.post(
            "/api/requests",
            json={"prompt": "Rewrite: fix this now", "manual_adapter": "rewrite", "tone": "professional"},
        )
        assert post_res.status_code == 202
        req_id = post_res.json()["request_id"]
        _wait_for_status(client, req_id, {"completed"})

        sse_res = client.get(f"/api/requests/{req_id}/events")
        assert sse_res.status_code == 200
        assert "text/event-stream" in sse_res.headers["content-type"]
        assert sse_res.headers["cache-control"] == "no-cache"
        events = _parse_sse_lines(sse_res.text)
        assert [e["type"] for e in events] == ["input", "route", "plan", "step_start", "generate", "final"]
        assert all(e["request_id"] == req_id for e in events)
        assert events[-1]["data"]["output"] == "Polished professional text."
        assert events[-1]["data"]["adapter_badges"] == [{"name": "rewrite", "color": "#F5A524"}]

        # Duplicate/non-pending confirmation returns 409
        assert client.post(f"/api/requests/{req_id}/confirm", json={"approved": True}).status_code == 409

        # 2. `general_chat` Base-Model Fallback (`disable_adapter()`)
        r_gc = client.post("/api/requests", json={"prompt": "Explain photosynthesis."}).json()["request_id"]
        _wait_for_status(client, r_gc, {"completed"})
        gc_events = _parse_sse_lines(client.get(f"/api/requests/{r_gc}/events").text)
        assert any(e["type"] == "step_start" and e["data"].get("disable_adapter") is True for e in gc_events)
        assert gc_events[-1]["data"]["used_base_fallback"] is True

        # 3. `fncall` `no_tool` -> Base-Model Fallback (`disable_adapter()`)
        r_nt = client.post("/api/requests", json={"prompt": "What is the capital of India?"}).json()["request_id"]
        _wait_for_status(client, r_nt, {"completed"})
        nt_events = _parse_sse_lines(client.get(f"/api/requests/{r_nt}/events").text)
        gen_adapters = [e["data"]["adapter_name"] for e in nt_events if e["type"] == "generate"]
        assert gen_adapters == ["fncall", "base"]
        assert nt_events[-1]["data"]["used_base_fallback"] is True


def test_single_gpu_fifo_queue_serializes_concurrent_requests(tmp_path: Path) -> None:
    store = create_isolated_store(tmp_path, seed=True)
    backend = _TrackingBackend(lambda a, m: f"done:{m[-1]['content'][:12]}", delay_s=0.04)
    app = create_app(
        orchestrator_factory=lambda: Orchestrator(_StubRouter(lambda p: (["summarize"], False)), backend, store)
    )

    async def _run_concurrent() -> None:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
                posts = await asyncio.gather(
                    ac.post("/api/requests", json={"prompt": "REQ_1: summarize alpha"}),
                    ac.post("/api/requests", json={"prompt": "REQ_2: summarize beta"}),
                    ac.post("/api/requests", json={"prompt": "REQ_3: summarize gamma"}),
                )
                req_ids = [r.json()["request_id"] for r in posts]
                assert all(r.status_code == 202 for r in posts)

                # Consume all three SSE streams concurrently
                async def _consume(rid: str) -> list[dict[str, Any]]:
                    collected: list[dict[str, Any]] = []
                    async with ac.stream("GET", f"/api/requests/{rid}/events") as resp:
                        async for line in resp.aiter_lines():
                            if line.startswith("data: "):
                                collected.append(json.loads(line[6:]))
                    return collected

                streams = await asyncio.gather(*(_consume(rid) for rid in req_ids))
                for s in streams:
                    assert s[-1]["type"] == "final"
                    assert s[-1]["data"]["status"] == "completed"

    asyncio.run(_run_concurrent())
    # Strictly single-GPU serialized: never more than 1 model call in flight at once!
    assert backend.max_in_flight == 1
    assert len(backend.execution_order) == 6
    # Verify non-interleaved start/end pairs in FIFO order
    assert backend.execution_order[0].startswith("start:") and backend.execution_order[1].startswith("end:")
    assert backend.execution_order[2].startswith("start:") and backend.execution_order[3].startswith("end:")
    assert backend.execution_order[4].startswith("start:") and backend.execution_order[5].startswith("end:")


def test_write_confirmation_live_sse_approve_and_deny(tmp_path: Path) -> None:
    """Tests true incremental HTTP SSE streaming over a real local uvicorn socket."""
    store = create_isolated_store(tmp_path, seed=False)

    def _respond(adapter: str, messages: list[dict[str, str]]) -> str:
        return json.dumps(
            {
                "action": "tool_call",
                "tool_name": "create_reminder",
                "arguments": {"title": "Ship M10", "due_datetime": "2026-12-21T09:00:00", "priority": "high"},
            }
        )

    app = create_app(
        orchestrator_factory=lambda: Orchestrator(_StubRouter(lambda p: (["fncall"], False)), _TrackingBackend(_respond), store)
    )

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    async def _run_confirm_flows() -> None:
        config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
        server = uvicorn.Server(config)
        server_task = asyncio.create_task(server.serve())
        base_url = f"http://127.0.0.1:{port}"
        try:
            async with httpx.AsyncClient(base_url=base_url, timeout=10.0) as ac:
                for _ in range(100):
                    try:
                        if (await ac.get("/api/health")).status_code == 200:
                            break
                    except httpx.ConnectError:
                        await asyncio.sleep(0.02)

                # Flow A: Live SSE stays open on pause -> approve -> follow-up tool_call + final stream!
                r1 = (await ac.post("/api/requests", json={"prompt": "Remind me to Ship M10"})).json()["request_id"]
                seen_events: list[dict[str, Any]] = []
                paused_event = asyncio.Event()

                async def _listen_live() -> None:
                    async with ac.stream("GET", f"/api/requests/{r1}/events") as resp:
                        async for line in resp.aiter_lines():
                            if line.startswith("data: "):
                                ev = json.loads(line[6:])
                                seen_events.append(ev)
                                assert "confirmation_token" not in json.dumps(ev)
                                if ev["type"] == "tool_call" and ev["data"].get("status") == "awaiting_confirmation":
                                    paused_event.set()

                listener = asyncio.create_task(_listen_live())
                await asyncio.wait_for(paused_event.wait(), timeout=5.0)
                for _ in range(50):
                    if (await ac.get(f"/api/requests/{r1}")).json()["status"] == "awaiting_confirmation":
                        break
                    await asyncio.sleep(0.01)

                # Zero writes before approval
                assert store.count_reminders() == 0

                conf_ok = await ac.post(f"/api/requests/{r1}/confirm", json={"approved": True})
                assert conf_ok.status_code == 202
                # Duplicate confirm rejected immediately with 409
                conf_dup = await ac.post(f"/api/requests/{r1}/confirm", json={"approved": True})
                assert conf_dup.status_code == 409

                await asyncio.wait_for(listener, timeout=5.0)
                assert store.count_reminders() == 1
                assert any(e["type"] == "tool_call" and e["data"].get("confirmed") is True for e in seen_events)
                assert seen_events[-1]["type"] == "final" and seen_events[-1]["data"]["status"] == "completed"

                # Flow B: Pause -> deny (`approved=False`) -> zero writes + cancelled final event
                r2 = (await ac.post("/api/requests", json={"prompt": "Remind me again"})).json()["request_id"]
                for _ in range(100):
                    if (await ac.get(f"/api/requests/{r2}")).json()["status"] == "awaiting_confirmation":
                        break
                    await asyncio.sleep(0.01)
                deny_res = await ac.post(f"/api/requests/{r2}/confirm", json={"approved": False})
                assert deny_res.status_code == 202
                for _ in range(100):
                    if (await ac.get(f"/api/requests/{r2}")).json()["status"] == "cancelled":
                        break
                    await asyncio.sleep(0.01)

                assert store.count_reminders() == 1  # unchanged!
                ev2 = _parse_sse_lines((await ac.get(f"/api/requests/{r2}/events")).text)
                assert ev2[-1]["type"] == "final" and ev2[-1]["data"]["status"] == "cancelled"
        finally:
            server.should_exit = True
            await server_task

    asyncio.run(_run_confirm_flows())


def test_validation_retries_and_clarify_fallback_stream_over_sse(tmp_path: Path) -> None:
    store = create_isolated_store(tmp_path, seed=True)
    rem_before = store.count_reminders()
    bad_json = '{"action":"tool_call","tool_name":"send_email","arguments":{"to":["x@y.com"]}}'
    app = create_app(
        orchestrator_factory=lambda: Orchestrator(
            _StubRouter(lambda p: (["fncall"], False)),
            _TrackingBackend(lambda a, m: bad_json),
            store,
            max_fncall_retries=2,
        )
    )

    with TestClient(app) as client:
        rid = client.post("/api/requests", json={"prompt": "Send email now"}).json()["request_id"]
        _wait_for_status(client, rid, {"clarification_needed"})
        events = _parse_sse_lines(client.get(f"/api/requests/{rid}/events").text)

        val_events = [e for e in events if e["type"] == "validate"]
        assert len(val_events) == 3
        assert [e["data"]["retries"] for e in val_events] == [0, 1, 2]
        assert all(e["data"]["ok"] is False and len(e["data"]["errors"]) >= 1 for e in val_events)
        assert any(e["type"] == "clarify" for e in events)
        assert not any(e["type"] == "tool_call" for e in events)
        assert events[-1]["type"] == "final" and events[-1]["data"]["fncall_retries_used"] == 2
        assert store.count_reminders() == rem_before


@pytest.mark.skipif(
    os.environ.get("RUN_LIVE_SSE_SMOKE") != "1" or not torch.cuda.is_available(),
    reason="Live uvicorn real-GPU SSE smoke runs when RUN_LIVE_SSE_SMOKE=1 with CUDA available.",
)
def test_live_uvicorn_real_gpu_sse_smoke() -> None:
    """Launch real `uvicorn src.api:app --host 127.0.0.1 --port 8000` and verify live incremental SSE."""
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "runs" / "m10_api"
    out_dir.mkdir(parents=True, exist_ok=True)
    base_url = "http://127.0.0.1:8000"

    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "src.api:app", "--host", "127.0.0.1", "--port", "8000"],
        cwd=str(root),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    async def _run_smoke() -> dict[str, Any]:
        async with httpx.AsyncClient(base_url=base_url, timeout=120.0) as ac:
            # Wait for real model + 4 adapters + CPU router startup
            t_boot = time.perf_counter()
            health: dict[str, Any] = {}
            for _ in range(180):
                if proc.poll() is not None:
                    out = proc.stdout.read() if proc.stdout else ""
                    raise RuntimeError(f"uvicorn exited prematurely ({proc.returncode}):\n{out}")
                try:
                    r = await ac.get("/api/health")
                    if r.status_code == 200 and r.json().get("status") == "ok":
                        health = r.json()
                        break
                except httpx.ConnectError:
                    pass
                await asyncio.sleep(0.25)
            assert health.get("status") == "ok", "Server failed to become healthy in time"
            startup_s = round(time.perf_counter() - t_boot, 2)

            async def _stream_request(name: str, body: dict[str, Any]) -> dict[str, Any]:
                t0 = time.perf_counter()
                post = await ac.post("/api/requests", json=body)
                assert post.status_code == 202
                rid = post.json()["request_id"]
                events: list[dict[str, Any]] = []
                arrival_ms: list[dict[str, Any]] = []
                async with ac.stream("GET", f"/api/requests/{rid}/events") as resp:
                    assert resp.status_code == 200
                    assert "text/event-stream" in resp.headers["content-type"]
                    async for line in resp.aiter_lines():
                        if line.startswith("data: "):
                            ev = json.loads(line[6:])
                            events.append(ev)
                            arrival_ms.append(
                                {
                                    "type": ev["type"],
                                    "step": ev["step"],
                                    "arrived_at_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                                }
                            )
                total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                # Prove incremental streaming: `route` arrived well before `final`
                route_t = next(a["arrived_at_ms"] for a in arrival_ms if a["type"] == "route")
                final_t = arrival_ms[-1]["arrived_at_ms"]
                assert final_t > route_t + 100.0, f"SSE appeared buffered: route={route_t}ms final={final_t}ms"
                assert events[-1]["type"] == "final"
                return {
                    "name": name,
                    "request_id": rid,
                    "total_wall_ms": total_ms,
                    "route_arrived_ms": route_t,
                    "final_arrived_ms": final_t,
                    "incremental_gap_ms": round(final_t - route_t, 2),
                    "event_types": [e["type"] for e in events],
                    "final_data": events[-1]["data"],
                    "arrivals": arrival_ms,
                }

            results: list[dict[str, Any]] = []

            # 1. Single-task adapter (`summarize`)
            results.append(
                await _stream_request(
                    "single_summarize",
                    {
                        "prompt": (
                            "Summarize this project note:\n"
                            "Finance approved $45,000 for workstation upgrades and froze external vendor "
                            "contracts until January 15. Ananya will share the updated forecast by Friday."
                        ),
                        "manual_adapter": "summarize",
                    },
                )
            )
            assert results[-1]["final_data"]["status"] == "completed"

            # 2. `general_chat` Base-Model Fallback (`disable_adapter()`)
            results.append(
                await _stream_request(
                    "general_chat_base_fallback",
                    {"prompt": "What is photosynthesis? Answer in two short sentences."},
                )
            )
            assert results[-1]["final_data"]["status"] == "completed"
            assert results[-1]["final_data"]["used_base_fallback"] is True

            # 3. Write-tool pause -> confirm (`approved=False` then `approved=True`) over live SSE
            for approved_flag, label in ((False, "write_confirm_denied"), (True, "write_confirm_approved")):
                t0 = time.perf_counter()
                rid = (
                    await ac.post(
                        "/api/requests",
                        json={
                            "prompt": "Create a medium priority reminder titled 'M10 SSE Check' for 2026-12-23T11:00:00.",
                            "manual_adapter": "fncall",
                        },
                    )
                ).json()["request_id"]
                events: list[dict[str, Any]] = []
                arrivals: list[dict[str, Any]] = []
                paused = asyncio.Event()

                async def _listen() -> None:
                    async with ac.stream("GET", f"/api/requests/{rid}/events") as resp:
                        async for line in resp.aiter_lines():
                            if line.startswith("data: "):
                                ev = json.loads(line[6:])
                                events.append(ev)
                                arrivals.append(
                                    {"type": ev["type"], "arrived_at_ms": round((time.perf_counter() - t0) * 1000.0, 2)}
                                )
                                if ev["type"] == "tool_call" and ev["data"].get("status") == "awaiting_confirmation":
                                    paused.set()

                task = asyncio.create_task(_listen())
                await asyncio.wait_for(paused.wait(), timeout=60.0)
                for _ in range(100):
                    if (await ac.get(f"/api/requests/{rid}")).json()["status"] == "awaiting_confirmation":
                        break
                    await asyncio.sleep(0.05)

                c_resp = await ac.post(f"/api/requests/{rid}/confirm", json={"approved": approved_flag})
                assert c_resp.status_code == 202
                await asyncio.wait_for(task, timeout=30.0)
                expected_st = "completed" if approved_flag else "cancelled"
                assert events[-1]["type"] == "final" and events[-1]["data"]["status"] == expected_st
                results.append(
                    {
                        "name": label,
                        "request_id": rid,
                        "approved": approved_flag,
                        "total_wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                        "event_types": [e["type"] for e in events],
                        "final_data": events[-1]["data"],
                        "arrivals": arrivals,
                    }
                )

            # 4. Multi-step workflow (`query_notes_db -> summarize`)
            results.append(
                await _stream_request(
                    "multistep_query_notes_summarize",
                    {
                        "prompt": "Query my notes for API Latency Retrospective and summarize the key points.",
                        "manual_adapter": ["fncall", "summarize"],
                    },
                )
            )
            assert results[-1]["final_data"]["status"] == "completed"
            assert "tool_call" in results[-1]["event_types"]

            final_health = (await ac.get("/api/health")).json()
            return {
                "startup_s": startup_s,
                "initial_health": health,
                "final_health": final_health,
                "scenarios": results,
            }

    try:
        report = asyncio.run(_run_smoke())
        (out_dir / "live_sse_smoke.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)

"""Milestone 10: FastAPI Backend & Real-Time SSE for Integrated LoRA (PRD v4.2).

Exposes the M9 orchestrator (`src/orchestrator.py`), M8 CPU router (`src/router.py`),
M3/M9 local mock tools (`src/tools.py`), and shared frozen `Qwen/Qwen3.5-0.8B` (`bf16`
HF PEFT) + 4 LoRA adapters over local REST + real-time Server-Sent Events (SSE):
- `GET  /api/health`
- `POST /api/requests`                -> 202 Accepted (`{"request_id", "status": "queued"}`)
- `GET  /api/requests/{id}/events`    -> live `text/event-stream` with replay buffer
- `POST /api/requests/{id}/confirm`   -> explicit write-tool approve / cancel
- `GET  /api/requests/{id}`           -> current status & recorded event snapshot

All GPU work is serialized through a single-GPU async FIFO queue + dedicated single
worker thread so adapter switches never race and the asyncio loop stays responsive.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable, Literal

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.model import DEFAULT_BASE_MODEL_ID, DEFAULT_BASE_REVISION
from src.orchestrator import (
    ADAPTER_NAMES,
    MultiLoRAModelBackend,
    Orchestrator,
    OrchestratorResult,
    PipelineEvent,
    VLLMModelBackend,
    detect_script_language,
    extract_instruction_and_payload,
)
from src.router import CPURouter
from src.tools import LocalToolStore

LOCAL_CORS_ORIGINS: tuple[str, ...] = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
)

ADAPTER_METADATA: tuple[dict[str, str], ...] = (
    {"name": "fncall", "label": "Function Calling", "color": "#E5484D"},
    {"name": "summarize", "label": "Summarization", "color": "#30A46C"},
    {"name": "rewrite", "label": "Rewrite & Tone", "color": "#F5A524"},
    {"name": "translate", "label": "Translation", "color": "#8E4EC6"},
    {"name": "base", "label": "Base Fallback", "color": "#6B7280"},
)
ADAPTER_COLOR_MAP: dict[str, str] = {m["name"]: m["color"] for m in ADAPTER_METADATA}

AdapterChoice = Literal["fncall", "summarize", "rewrite", "translate", "base", "general_chat"]
ToneChoice = Literal["professional", "friendly", "polite", "assertive", "casual"]
LangChoice = Literal["EN", "HI", "TE"]
RequestStatus = Literal[
    "queued",
    "running",
    "awaiting_confirmation",
    "resuming",
    "completed",
    "clarification_needed",
    "cancelled",
    "failed",
]
TERMINAL_STATUSES: frozenset[str] = frozenset(
    {"completed", "clarification_needed", "cancelled", "failed"}
)


class ChatHistoryTurn(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=4000)


class CreateRequestBody(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    prompt: str = Field(..., min_length=1, max_length=12000, description="User prompt text.")
    manual_adapter: AdapterChoice | list[AdapterChoice] | None = Field(
        default=None, description="Optional manual adapter override bypassing CPU auto-routing."
    )
    tone: ToneChoice | None = Field(default=None, description="Optional rewrite tone.")
    source_language: LangChoice | None = Field(default=None, description="Optional source language.")
    target_language: LangChoice | None = Field(default=None, description="Optional target language.")
    translation_direction: str | None = Field(
        default=None, max_length=32, description="Optional explicit direction (e.g. 'HI->TE')."
    )
    pivot_mode: bool = Field(default=False, description="Enable 2-hop HI->EN->TE / TE->EN->HI pivot.")
    history: list[ChatHistoryTurn] | None = Field(
        default=None, max_length=12, description="Optional recent conversation turns for general chat context."
    )

    @field_validator("prompt")
    @classmethod
    def check_prompt_non_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("prompt must not be empty or whitespace.")
        return v


class ConfirmActionBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    approved: bool = Field(..., description="True to execute the pending write tool; False to cancel.")


@dataclass
class _RequestRecord:
    request_id: str
    prompt: str
    status: RequestStatus = "queued"
    events: list[dict[str, Any]] = field(default_factory=list)
    subscribers: set[asyncio.Queue[dict[str, Any] | None]] = field(default_factory=set)
    final_output: str = ""
    pending_confirmation: dict[str, Any] | None = None
    _confirmation_token: str | None = None
    used_base_fallback: bool = False
    fncall_retries_used: int = 0
    total_latency_ms: float = 0.0
    error: str | None = None
    created_ts: float = field(default_factory=time.time)

    def publish(self, event_dict: dict[str, Any]) -> None:
        self.events.append(event_dict)
        for q in list(self.subscribers):
            q.put_nowait(event_dict)

    def close_subscribers(self) -> None:
        for q in list(self.subscribers):
            q.put_nowait(None)

    def snapshot(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "status": self.status,
            "final_output": self.final_output,
            "pending_confirmation": self.pending_confirmation,
            "used_base_fallback": self.used_base_fallback,
            "fncall_retries_used": self.fncall_retries_used,
            "total_latency_ms": self.total_latency_ms,
            "error": self.error,
            "events": list(self.events),
        }


@dataclass
class _QueueJob:
    kind: Literal["run", "confirm"]
    request_id: str
    payload: dict[str, Any]


def _resolve_direction(body: CreateRequestBody) -> tuple[str, str] | str | None:
    if body.translation_direction:
        return body.translation_direction
    if body.source_language and body.target_language and body.source_language != body.target_language:
        return (body.source_language, body.target_language)
    if body.target_language:
        _, payload = extract_instruction_and_payload(body.prompt)
        src = detect_script_language(payload)
        if src != body.target_language:
            return (src, body.target_language)
    return None


def _sanitize_event_for_sse(ev: PipelineEvent) -> dict[str, Any]:
    """Convert an orchestrator `PipelineEvent` into the exact M10 SSE JSON envelope."""
    data = dict(ev.data)
    # Keep internal confirmation token strictly server-side; expose pending tool details cleanly
    data.pop("confirmation_token", None)
    if isinstance(data.get("pending_confirmation"), dict):
        pc = dict(data["pending_confirmation"])
        pc.pop("confirmation_token", None)
        data["pending_confirmation"] = pc
    if ev.type == "validate" and "attempt" in data and "retries" not in data:
        data["retries"] = max(0, int(data["attempt"]) - 1)
    return {
        "type": ev.type,
        "ts": round(time.time(), 4),
        "request_id": ev.request_id,
        "step": ev.step,
        "data": data,
    }


def _collect_adapter_badges(events: list[dict[str, Any]]) -> list[dict[str, str]]:
    seen: list[str] = []
    for ev in events:
        if ev.get("type") == "generate":
            name = ev.get("data", {}).get("adapter_name")
            if isinstance(name, str) and name not in seen:
                seen.append(name)
    return [{"name": n, "color": ADAPTER_COLOR_MAP.get(n, "#6B7280")} for n in seen]


def _default_orchestrator_factory() -> Orchestrator:
    router = CPURouter.from_disk()
    vllm_url = os.environ.get("VLLM_BASE_URL", "").strip()
    if vllm_url:
        base_model_name = os.environ.get("VLLM_BASE_MODEL_NAME", DEFAULT_BASE_MODEL_ID).strip()
        backend: Any = VLLMModelBackend(base_url=vllm_url, base_model_name=base_model_name)
    else:
        backend = MultiLoRAModelBackend()
    store = LocalToolStore()
    store.seed_demo_data(force=False)
    return Orchestrator(router=router, backend=backend, store=store)


class RuntimeManager:
    """Owns the loaded Orchestrator, single-GPU FIFO queue, worker thread, and SSE replay logs."""

    def __init__(
        self,
        orchestrator_factory: Callable[[], Orchestrator],
        *,
        max_queue_size: int = 64,
        max_retained_requests: int = 200,
        sse_keepalive_s: float = 15.0,
    ) -> None:
        self._orchestrator_factory = orchestrator_factory
        self.orchestrator: Orchestrator | None = None
        self._queue: asyncio.Queue[_QueueJob] = asyncio.Queue(maxsize=max_queue_size)
        self._records: OrderedDict[str, _RequestRecord] = OrderedDict()
        self._max_retained = max_retained_requests
        self._sse_keepalive_s = sse_keepalive_s
        self._executor: ThreadPoolExecutor | None = None
        self._worker_task: asyncio.Task[None] | None = None
        self._active_jobs: int = 0
        self._loop: asyncio.AbstractEventLoop | None = None

    async def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="integrated-lora-gpu")
        # Load models/router on the dedicated single worker thread without blocking startup loop
        self.orchestrator = await self._loop.run_in_executor(self._executor, self._orchestrator_factory)
        self._worker_task = asyncio.create_task(self._worker_loop(), name="gpu-fifo-worker")

    async def stop(self) -> None:
        if self._worker_task is not None:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
            self._worker_task = None
        for rec in self._records.values():
            rec.close_subscribers()
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None

    def _evict_old_records(self) -> None:
        while len(self._records) > self._max_retained:
            oldest_id, oldest = next(iter(self._records.items()))
            if oldest.status in TERMINAL_STATUSES and not oldest.subscribers:
                self._records.pop(oldest_id, None)
            else:
                break

    def enqueue_request(self, body: CreateRequestBody) -> _RequestRecord:
        if self._queue.full():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Single-GPU request queue is full; please retry shortly.",
            )
        req_id = uuid.uuid4().hex
        rec = _RequestRecord(request_id=req_id, prompt=body.prompt, status="queued")
        self._records[req_id] = rec
        self._evict_old_records()
        self._queue.put_nowait(
            _QueueJob(
                kind="run",
                request_id=req_id,
                payload={
                    "prompt": body.prompt,
                    "manual_override": body.manual_adapter,
                    "translation_direction": _resolve_direction(body),
                    "pivot_mode": body.pivot_mode,
                    "rewrite_tone": body.tone,
                    "history": [t.model_dump() for t in body.history] if body.history else None,
                },
            )
        )
        return rec

    def enqueue_confirm(self, request_id: str, approved: bool) -> _RequestRecord:
        rec = self._records.get(request_id)
        if rec is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Unknown request_id: {request_id}")
        if rec.status != "awaiting_confirmation" or not rec._confirmation_token:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Request {request_id} is not awaiting confirmation (status={rec.status}).",
            )
        if self._queue.full():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Single-GPU request queue is full; please retry shortly.",
            )
        # Atomically claim pending token on the single asyncio loop so duplicate confirms get 409
        token = rec._confirmation_token
        rec._confirmation_token = None
        rec.status = "resuming"
        self._queue.put_nowait(
            _QueueJob(
                kind="confirm",
                request_id=request_id,
                payload={"approved": approved, "confirmation_token": token},
            )
        )
        return rec

    def get_record(self, request_id: str) -> _RequestRecord:
        rec = self._records.get(request_id)
        if rec is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Unknown request_id: {request_id}")
        return rec

    def health_payload(self) -> dict[str, Any]:
        vram: dict[str, float] = {"allocated_mb": 0.0, "reserved_mb": 0.0, "max_allocated_mb": 0.0, "max_reserved_mb": 0.0}
        loaded_adapters: list[str] = list(ADAPTER_NAMES)
        serving_backend = "hf_peft_bf16"
        if self.orchestrator is not None:
            backend = self.orchestrator.backend
            if hasattr(backend, "memory_snapshot_mb"):
                vram = backend.memory_snapshot_mb()
            if hasattr(backend, "loaded_adapters"):
                loaded_adapters = list(backend.loaded_adapters)
            serving_backend = str(getattr(backend, "serving_backend_name", "hf_peft_bf16"))
        pending_count = sum(1 for r in self._records.values() if r.status == "awaiting_confirmation")
        return {
            "status": "ok" if self.orchestrator is not None else "starting",
            "base_model_id": DEFAULT_BASE_MODEL_ID,
            "base_revision": DEFAULT_BASE_REVISION,
            "serving_backend": serving_backend,
            "router_device": "cpu",
            "loaded_adapters": loaded_adapters,
            "adapters": list(ADAPTER_METADATA),
            "queue_depth": self._queue.qsize(),
            "active_jobs": self._active_jobs,
            "pending_confirmations": pending_count,
            "vram_mb": vram,
        }

    async def _worker_loop(self) -> None:
        assert self._loop is not None and self._executor is not None
        while True:
            job = await self._queue.get()
            rec = self._records.get(job.request_id)
            if rec is None or self.orchestrator is None:
                self._queue.task_done()
                continue
            self._active_jobs = 1
            try:
                if job.kind == "run":
                    await self._execute_run_job(rec, job.payload)
                else:
                    await self._execute_confirm_job(rec, job.payload)
            except Exception as exc:  # pragma: no cover - defensive runtime error surfacing
                rec.status = "failed"
                rec.error = f"{type(exc).__name__}: {exc}"
                rec.publish(
                    {
                        "type": "final",
                        "ts": round(time.time(), 4),
                        "request_id": rec.request_id,
                        "step": None,
                        "data": {"status": "failed", "error": rec.error, "output": ""},
                    }
                )
                rec.close_subscribers()
            finally:
                self._active_jobs = 0
                self._queue.task_done()

    async def _execute_run_job(self, rec: _RequestRecord, payload: dict[str, Any]) -> None:
        assert self._loop is not None and self._executor is not None and self.orchestrator is not None
        rec.status = "running"

        def _on_event(ev: PipelineEvent) -> None:
            # Publish authoritative enriched `final` once after `handle_request` returns
            if ev.type == "final":
                return
            sse_ev = _sanitize_event_for_sse(ev)
            self._loop.call_soon_threadsafe(rec.publish, sse_ev)  # type: ignore[union-attr]
            if ev.type == "clarify" and ev.data.get("kind") == "confirmation_required":
                # Emit genuine pending `tool_call` telemetry so M11 inspector renders confirmation card cleanly
                pending_tc = {
                    "type": "tool_call",
                    "ts": round(time.time(), 4),
                    "request_id": ev.request_id,
                    "step": ev.step,
                    "data": {
                        "tool_name": ev.data.get("tool_name"),
                        "arguments": ev.data.get("arguments"),
                        "requires_confirmation": True,
                        "status": "awaiting_confirmation",
                    },
                }
                self._loop.call_soon_threadsafe(rec.publish, pending_tc)  # type: ignore[union-attr]

        def _run_sync() -> OrchestratorResult:
            assert self.orchestrator is not None
            return self.orchestrator.handle_request(
                payload["prompt"],
                manual_override=payload["manual_override"],
                translation_direction=payload["translation_direction"],
                pivot_mode=payload["pivot_mode"],
                rewrite_tone=payload["rewrite_tone"],
                history=payload.get("history"),
                event_callback=_on_event,
                request_id=rec.request_id,
            )

        res = await self._loop.run_in_executor(self._executor, _run_sync)
        # Flush any queued thread-safe publishes before updating state / emitting final
        await asyncio.sleep(0)

        rec.final_output = res.final_output
        rec.used_base_fallback = res.used_base_fallback
        rec.fncall_retries_used = res.fncall_retries_used
        rec.total_latency_ms = res.total_latency_ms

        if res.status == "awaiting_confirmation" and res.pending_confirmation is not None:
            rec._confirmation_token = str(res.pending_confirmation["confirmation_token"])
            public_pc = dict(res.pending_confirmation)
            public_pc.pop("confirmation_token", None)
            rec.pending_confirmation = public_pc
            rec.status = "awaiting_confirmation"
            return

        rec.status = res.status if res.status in TERMINAL_STATUSES else "failed"
        self._publish_final(rec)
        rec.close_subscribers()

    async def _execute_confirm_job(self, rec: _RequestRecord, payload: dict[str, Any]) -> None:
        assert self._loop is not None and self._executor is not None and self.orchestrator is not None

        def _on_event(ev: PipelineEvent) -> None:
            if ev.type == "final":
                return
            sse_ev = _sanitize_event_for_sse(ev)
            self._loop.call_soon_threadsafe(rec.publish, sse_ev)  # type: ignore[union-attr]

        def _confirm_sync() -> OrchestratorResult:
            assert self.orchestrator is not None
            return self.orchestrator.confirm_action(
                rec.request_id,
                approved=bool(payload["approved"]),
                confirmation_token=payload["confirmation_token"],
                event_callback=_on_event,
            )

        res = await self._loop.run_in_executor(self._executor, _confirm_sync)
        await asyncio.sleep(0)

        rec.pending_confirmation = None
        rec.final_output = res.final_output
        rec.total_latency_ms = round(rec.total_latency_ms + res.total_latency_ms, 2)
        rec.status = "completed" if res.status == "completed" else ("cancelled" if res.status == "cancelled" else "failed")
        self._publish_final(rec)
        rec.close_subscribers()

    def _publish_final(self, rec: _RequestRecord) -> None:
        badges = _collect_adapter_badges(rec.events)
        peak_vram = self.health_payload()["vram_mb"].get("max_allocated_mb", 0.0)
        rec.publish(
            {
                "type": "final",
                "ts": round(time.time(), 4),
                "request_id": rec.request_id,
                "step": None,
                "data": {
                    "status": rec.status,
                    "output": rec.final_output,
                    "adapter_badges": badges,
                    "used_base_fallback": rec.used_base_fallback,
                    "fncall_retries_used": rec.fncall_retries_used,
                    "total_latency_ms": rec.total_latency_ms,
                    "vram_peak_mb": peak_vram,
                    "error": rec.error,
                },
            }
        )

    async def stream_events(self, request_id: str, request: Request) -> AsyncIterator[str]:
        rec = self.get_record(request_id)
        sub_q: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        # Snapshot existing replay events BEFORE registering subscriber to guarantee zero drops/dupes
        replay = list(rec.events)
        already_done = rec.status in TERMINAL_STATUSES
        if not already_done:
            rec.subscribers.add(sub_q)
        try:
            for ev in replay:
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
            if already_done:
                return
            while True:
                if await request.is_disconnected():
                    break
                try:
                    ev = await asyncio.wait_for(sub_q.get(), timeout=self._sse_keepalive_s)
                except asyncio.TimeoutError:
                    if rec.status in TERMINAL_STATUSES:
                        break
                    yield ": keep-alive\n\n"
                    continue
                if ev is None:
                    break
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
        finally:
            rec.subscribers.discard(sub_q)


def create_app(
    *,
    orchestrator_factory: Callable[[], Orchestrator] = _default_orchestrator_factory,
    max_queue_size: int = 64,
    sse_keepalive_s: float = 15.0,
) -> FastAPI:
    """Build the Integrated LoRA FastAPI application (supports DI for deterministic tests)."""
    manager = RuntimeManager(
        orchestrator_factory=orchestrator_factory,
        max_queue_size=max_queue_size,
        sse_keepalive_s=sse_keepalive_s,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await manager.start()
        try:
            yield
        finally:
            await manager.stop()

    application = FastAPI(
        title="Integrated LoRA Local Assistant API",
        version="0.10.0",
        lifespan=lifespan,
    )
    application.state.runtime = manager
    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(LOCAL_CORS_ORIGINS),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type"],
    )

    @application.get("/api/health")
    async def get_health() -> dict[str, Any]:
        return manager.health_payload()

    @application.post("/api/requests", status_code=status.HTTP_202_ACCEPTED)
    async def create_request(body: CreateRequestBody) -> dict[str, str]:
        rec = manager.enqueue_request(body)
        return {"request_id": rec.request_id, "status": rec.status}

    @application.get("/api/requests/{request_id}")
    async def get_request_status(request_id: str) -> dict[str, Any]:
        return manager.get_record(request_id).snapshot()

    @application.get("/api/requests/{request_id}/events")
    async def stream_request_events(request_id: str, request: Request) -> StreamingResponse:
        # Validate existence eagerly so unknown request IDs return clean 404 JSON
        manager.get_record(request_id)
        return StreamingResponse(
            manager.stream_events(request_id, request),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @application.post("/api/requests/{request_id}/confirm", status_code=status.HTTP_202_ACCEPTED)
    async def confirm_request_action(request_id: str, body: ConfirmActionBody) -> dict[str, Any]:
        rec = manager.enqueue_confirm(request_id, approved=body.approved)
        return {"request_id": rec.request_id, "status": rec.status, "approved": body.approved}

    return application


app = create_app()

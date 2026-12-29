import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { parseSseEventData } from "./api";
import { ChatPane } from "./components/ChatPane";
import { PipelineInspector } from "./components/PipelineInspector";
import { applyPipelineEvent, createInitialTrace, getAdapterBadge } from "./pipelineReducer";
import { ADAPTER_META, type HealthResponse, type ManualAdapterChoice, type PipelineEvent } from "./types";

describe("SSE envelope parser & adapter color mapping", () => {
  it("parses valid M10 SSE envelopes and rejects malformed JSON or unknown event types", () => {
    const valid = parseSseEventData(
      JSON.stringify({
        type: "route",
        ts: 1797227600.12,
        request_id: "req-123",
        step: null,
        data: { routing_latency_ms: 11.4 },
      })
    );
    expect(valid).not.toBeNull();
    expect(valid?.type).toBe("route");
    expect(valid?.request_id).toBe("req-123");

    expect(parseSseEventData("{not-json")).toBeNull();
    expect(
      parseSseEventData(
        JSON.stringify({ type: "fabricated_progress", ts: 1, request_id: "r", step: null, data: {} })
      )
    ).toBeNull();
  });

  it("enforces exact PRD v4.2 adapter badge colors", () => {
    expect(getAdapterBadge("fncall").color).toBe("#E5484D");
    expect(getAdapterBadge("summarize").color).toBe("#30A46C");
    expect(getAdapterBadge("rewrite").color).toBe("#F5A524");
    expect(getAdapterBadge("translate").color).toBe("#8E4EC6");
    expect(getAdapterBadge("base").color).toBe("#6B7280");
  });
});

describe("Pipeline state reducer (genuine SSE events)", () => {
  it("reduces multi-step + validation retry + write approval events deterministically", () => {
    const reqId = "req-multi-1";
    let trace = createInitialTrace(reqId, "Create reminder");
    const stream: PipelineEvent[] = [
      { type: "input", ts: 1.0, request_id: reqId, step: null, data: { prompt: "Create reminder" } },
      {
        type: "route",
        ts: 1.01,
        request_id: reqId,
        step: null,
        data: {
          scores: { fncall: 0.96, summarize: 0.02, rewrite: 0.01, translate: 0.01, general_chat: 0.01 },
          thresholds: { fncall: 0.5, summarize: 0.35, rewrite: 0.55, translate: 0.55, general_chat: 0.5 },
          active_labels: ["fncall"],
          primary_label: "fncall",
          use_base_fallback: false,
          fallback_reason: null,
          manual_override: null,
          routing_latency_ms: 12.3,
        },
      },
      {
        type: "plan",
        ts: 1.02,
        request_id: reqId,
        step: null,
        data: {
          steps: [{ step_index: 1, task: "fncall", adapter_name: "fncall", input_source: "user_prompt" }],
          use_base_fallback: false,
        },
      },
      {
        type: "step_start",
        ts: 1.03,
        request_id: reqId,
        step: 1,
        data: { task: "fncall", adapter_name: "fncall" },
      },
      {
        type: "validate",
        ts: 2.1,
        request_id: reqId,
        step: 1,
        data: { attempt: 1, retries: 0, ok: false, errors: ["due_datetime: invalid ISO datetime"] },
      },
      {
        type: "generate",
        ts: 3.1,
        request_id: reqId,
        step: 1,
        data: { adapter_name: "fncall", latency_ms: 980.5, tokens: 34, vram_mb: 1656.2, vram_peak_mb: 1780.0 },
      },
      {
        type: "validate",
        ts: 3.11,
        request_id: reqId,
        step: 1,
        data: { attempt: 2, retries: 1, ok: true, action: "tool_call", tool_name: "create_reminder", errors: [] },
      },
      {
        type: "clarify",
        ts: 3.12,
        request_id: reqId,
        step: 1,
        data: {
          kind: "confirmation_required",
          tool_name: "create_reminder",
          arguments: { title: "Demo", due_datetime: "2026-12-22T10:00:00", priority: "high" },
          question: "Confirm create_reminder?",
        },
      },
      {
        type: "tool_call",
        ts: 3.13,
        request_id: reqId,
        step: 1,
        data: {
          tool_name: "create_reminder",
          arguments: { title: "Demo", due_datetime: "2026-12-22T10:00:00", priority: "high" },
          requires_confirmation: true,
          status: "awaiting_confirmation",
        },
      },
    ];

    for (const ev of stream) {
      trace = applyPipelineEvent(trace, ev);
    }

    expect(trace.status).toBe("awaiting_confirmation");
    expect(trace.fncallRetriesUsed).toBe(1);
    expect(trace.validations).toHaveLength(2);
    expect(trace.validations[0].ok).toBe(false);
    expect(trace.pendingApproval?.toolName).toBe("create_reminder");
    expect(trace.pendingApproval?.decision).toBe("pending");
    expect(trace.steps[0].status).toBe("awaiting_confirmation");

    trace = applyPipelineEvent(trace, {
      type: "tool_call",
      ts: 5.0,
      request_id: reqId,
      step: 1,
      data: {
        tool_name: "create_reminder",
        arguments: { title: "Demo", due_datetime: "2026-12-22T10:00:00", priority: "high" },
        confirmed: true,
        result: { status: "created" },
      },
    });
    trace = applyPipelineEvent(trace, {
      type: "final",
      ts: 5.01,
      request_id: reqId,
      step: null,
      data: {
        status: "completed",
        output: "Reminder created.",
        adapter_badges: [{ name: "fncall", color: "#E5484D" }],
        total_latency_ms: 4000,
        vram_peak_mb: 1780.0,
      },
    });

    expect(trace.status).toBe("completed");
    expect(trace.pendingApproval?.decision).toBe("approved");
    expect(trace.toolCalls).toHaveLength(1);
    expect(trace.toolCalls[0].status).toBe("executed");
    expect(trace.adapterBadges[0].color).toBe("#E5484D");
  });
});

describe("ChatPane, Markdown rendering & 3D AdapterDrumPicker", () => {
  it("renders assistant Markdown cleanly, submits manual rewrite with tone, and handles approvals", async () => {
    const onSubmit = vi.fn().mockResolvedValue(undefined);
    const onConfirm = vi.fn().mockResolvedValue(undefined);
    const onMode = vi.fn();
    const onToggle = vi.fn();

    let mdTrace = createInitialTrace("req-md", "What is ML?");
    mdTrace = applyPipelineEvent(mdTrace, {
      type: "final",
      ts: 1,
      request_id: "req-md",
      step: null,
      data: {
        status: "completed",
        output: "**Machine Learning** enables systems to learn.",
        used_base_fallback: true,
        total_latency_ms: 420,
      },
    });

    let pendingTrace = createInitialTrace("req-write", "Draft an email");
    pendingTrace = applyPipelineEvent(pendingTrace, {
      type: "clarify",
      ts: 2,
      request_id: "req-write",
      step: 1,
      data: {
        kind: "confirmation_required",
        tool_name: "draft_email",
        arguments: { to: ["team@example.com"], subject: "Hello", body: "Draft body" },
        question: "Confirm draft_email?",
      },
    });

    render(
      <ChatPane
        traces={[mdTrace, pendingTrace]}
        selectedRequestId="req-write"
        onSelectRequest={vi.fn()}
        onSubmitPrompt={onSubmit}
        onConfirmAction={onConfirm}
        isSubmitting={false}
        globalError={null}
        routingMode="manual"
        selectedAdapters={["rewrite"] as ManualAdapterChoice[]}
        onRoutingModeChange={onMode}
        onToggleManualAdapter={onToggle}
      />
    );

    // Markdown bold renders as <strong>, never literal **asterisks**
    const strongEl = screen.getByText("Machine Learning");
    expect(strongEl.tagName).toBe("STRONG");

    // Approval actions fire cleanly
    fireEvent.click(screen.getByRole("button", { name: /Approve & Execute/i }));
    expect(onConfirm).toHaveBeenCalledWith("req-write", true);
    fireEvent.click(screen.getByRole("button", { name: /^Cancel$/i }));
    expect(onConfirm).toHaveBeenCalledWith("req-write", false);

    // Submit with friendly tone
    fireEvent.change(screen.getByLabelText("Rewrite Tone"), { target: { value: "friendly" } });
    fireEvent.change(screen.getByLabelText("Prompt Input"), { target: { value: "Fix this message." } });
    fireEvent.click(screen.getByRole("button", { name: "Send" }));

    await waitFor(() => {
      expect(onSubmit).toHaveBeenCalledWith({
        prompt: "Fix this message.",
        manual_adapter: "rewrite",
        tone: "friendly",
      });
    });
  });

  it("renders PipelineInspector with 3D Drum Picker, keyboard/click pinning, and CPU router telemetry", () => {
    const onPin = vi.fn();
    const health: HealthResponse = {
      status: "ok",
      base_model_id: "Qwen/Qwen3.5-0.8B",
      base_revision: "2fc06364",
      serving_backend: "vllm_bf16",
      router_device: "cpu",
      loaded_adapters: ["fncall", "summarize", "rewrite", "translate"],
      adapters: Object.values(ADAPTER_META),
      queue_depth: 0,
      active_jobs: 0,
      pending_confirmations: 0,
      vram_mb: { allocated_mb: 3961, reserved_mb: 3961, max_allocated_mb: 3961, max_reserved_mb: 3961 },
    };

    let trace = createInitialTrace("req-inspect", "Explain gravity");
    trace = applyPipelineEvent(trace, {
      type: "route",
      ts: 1,
      request_id: "req-inspect",
      step: null,
      data: {
        scores: { fncall: 0.01, summarize: 0.02, rewrite: 0.01, translate: 0.0, general_chat: 0.99 },
        thresholds: { fncall: 0.5, summarize: 0.35, rewrite: 0.55, translate: 0.55, general_chat: 0.5 },
        active_labels: ["general_chat"],
        primary_label: "general_chat",
        use_base_fallback: true,
        fallback_reason: "general_chat_won",
        manual_override: null,
        routing_latency_ms: 11.8,
      },
    });

    render(
      <PipelineInspector
        health={health}
        healthError={null}
        trace={trace}
        pinnedAdapter={null}
        onPinAdapter={onPin}
      />
    );

    expect(screen.getByTestId("health-status")).toHaveTextContent("vllm_bf16");
    expect(screen.getByTestId("adapter-drum-picker")).toBeInTheDocument();
    expect(screen.getByText(/11\.80 ms CPU/i)).toBeInTheDocument();
    expect(screen.getByText(/Base Fallback \(disable_adapter\)/i)).toBeInTheDocument();
    expect(screen.getByText("99.0%")).toBeInTheDocument();

    // Clicking a face on the 3D drum pins that adapter
    fireEvent.click(screen.getByTestId("drum-face-translate"));
    expect(onPin).toHaveBeenCalledWith("translate");

    // Keyboard navigation steps along the 3D drum
    const listbox = screen.getByRole("listbox", { name: /Select active LoRA adapter/i });
    fireEvent.keyDown(listbox, { key: "Home" });
    expect(onPin).toHaveBeenCalledWith("fncall");
  });
});

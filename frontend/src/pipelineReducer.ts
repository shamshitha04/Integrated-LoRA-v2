import {
  ADAPTER_META,
  type AdapterBadgeMeta,
  type AdapterName,
  type PipelineEvent,
  type PipelineTrace,
  type RouterLabel,
  type StepTrace,
} from "./types";

export function normalizeAdapterName(raw: unknown): AdapterName {
  if (
    raw === "fncall" ||
    raw === "summarize" ||
    raw === "rewrite" ||
    raw === "translate" ||
    raw === "base"
  ) {
    return raw;
  }
  return "base";
}

export function getAdapterBadge(name: unknown): AdapterBadgeMeta {
  return ADAPTER_META[normalizeAdapterName(name)];
}

export function createInitialTrace(requestId: string, prompt: string): PipelineTrace {
  return {
    requestId,
    prompt,
    status: "queued",
    router: null,
    steps: [],
    validations: [],
    toolCalls: [],
    clarification: null,
    pendingApproval: null,
    adapterBadges: [],
    usedBaseFallback: false,
    fncallRetriesUsed: 0,
    totalLatencyMs: null,
    vramPeakMb: null,
    output: "",
    error: null,
    events: [],
  };
}

function upsertAdapterBadge(list: AdapterBadgeMeta[], name: AdapterName): AdapterBadgeMeta[] {
  if (list.some((b) => b.name === name)) return list;
  return [...list, ADAPTER_META[name]];
}

export function applyPipelineEvent(trace: PipelineTrace, ev: PipelineEvent): PipelineTrace {
  const nextEvents = [...trace.events, ev];
  const d = ev.data;

  switch (ev.type) {
    case "input":
      return {
        ...trace,
        status: "running",
        events: nextEvents,
      };

    case "route": {
      const scores = (d.scores ?? {}) as Record<RouterLabel, number>;
      const thresholds = (d.thresholds ?? {}) as Record<RouterLabel, number>;
      return {
        ...trace,
        status: "running",
        router: {
          scores,
          thresholds,
          activeLabels: Array.isArray(d.active_labels) ? (d.active_labels as string[]) : [],
          primaryLabel: typeof d.primary_label === "string" ? d.primary_label : "general_chat",
          useBaseFallback: Boolean(d.use_base_fallback),
          fallbackReason: typeof d.fallback_reason === "string" ? d.fallback_reason : null,
          manualOverride: Array.isArray(d.manual_override) ? (d.manual_override as string[]) : null,
          routingLatencyMs: typeof d.routing_latency_ms === "number" ? d.routing_latency_ms : 0,
        },
        usedBaseFallback: Boolean(d.use_base_fallback),
        events: nextEvents,
      };
    }

    case "plan": {
      const rawSteps = Array.isArray(d.steps) ? (d.steps as Record<string, unknown>[]) : [];
      const steps: StepTrace[] = rawSteps.map((s, idx) => ({
        stepIndex: typeof s.step_index === "number" ? s.step_index : idx + 1,
        task: typeof s.task === "string" ? s.task : "general_chat",
        adapterName: normalizeAdapterName(s.adapter_name),
        status: "queued",
        inputSource: typeof s.input_source === "string" ? s.input_source : "user_prompt",
        latencyMs: null,
        tokens: null,
        vramMb: null,
        vramPeakMb: null,
        adapterSwitchMs: null,
      }));
      return {
        ...trace,
        steps,
        usedBaseFallback: trace.usedBaseFallback || Boolean(d.use_base_fallback),
        events: nextEvents,
      };
    }

    case "step_start": {
      const stepIdx = ev.step ?? 1;
      const adapterName = normalizeAdapterName(d.adapter_name);
      const pivotHop = typeof d.pivot_hop === "number" ? d.pivot_hop : undefined;
      const direction = typeof d.direction === "string" ? d.direction : undefined;
      const instruction = typeof d.instruction === "string" ? d.instruction : undefined;

      const existingIdx = trace.steps.findIndex(
        (s) => s.stepIndex === stepIdx && (pivotHop === undefined || s.pivotHop === pivotHop || s.pivotHop === undefined)
      );

      let steps: StepTrace[];
      if (existingIdx >= 0 && (pivotHop === undefined || trace.steps[existingIdx].pivotHop === undefined || trace.steps[existingIdx].pivotHop === pivotHop)) {
        steps = trace.steps.map((s, i) =>
          i === existingIdx
            ? {
                ...s,
                adapterName,
                status: "running",
                direction: direction ?? s.direction,
                pivotHop: pivotHop ?? s.pivotHop,
                instruction: instruction ?? s.instruction,
              }
            : s
        );
      } else {
        steps = [
          ...trace.steps,
          {
            stepIndex: stepIdx,
            task: typeof d.task === "string" ? d.task : adapterName,
            adapterName,
            status: "running",
            inputSource: typeof d.input_source === "string" ? d.input_source : "upstream",
            latencyMs: null,
            tokens: null,
            vramMb: null,
            vramPeakMb: null,
            adapterSwitchMs: null,
            direction,
            pivotHop,
            instruction,
          },
        ];
      }

      return {
        ...trace,
        status: "running",
        usedBaseFallback: trace.usedBaseFallback || Boolean(d.disable_adapter),
        steps,
        events: nextEvents,
      };
    }

    case "generate": {
      const stepIdx = ev.step ?? 1;
      const adapterName = normalizeAdapterName(d.adapter_name);
      const pivotHop = typeof d.pivot_hop === "number" ? d.pivot_hop : undefined;
      const vramPeak = typeof d.vram_peak_mb === "number" ? d.vram_peak_mb : trace.vramPeakMb;
      const badges = upsertAdapterBadge(trace.adapterBadges, adapterName);

      // Update the matching running step (or last matching stepIndex)
      let matchIdx = -1;
      for (let i = trace.steps.length - 1; i >= 0; i--) {
        const s = trace.steps[i];
        if (s.stepIndex === stepIdx && (pivotHop === undefined || s.pivotHop === pivotHop)) {
          matchIdx = i;
          break;
        }
      }

      const steps =
        matchIdx >= 0
          ? trace.steps.map((s, i) =>
              i === matchIdx
                ? {
                    ...s,
                    adapterName,
                    status: "completed" as const,
                    latencyMs: typeof d.latency_ms === "number" ? d.latency_ms : s.latencyMs,
                    tokens: typeof d.tokens === "number" ? d.tokens : s.tokens,
                    vramMb: typeof d.vram_mb === "number" ? d.vram_mb : s.vramMb,
                    vramPeakMb: typeof d.vram_peak_mb === "number" ? d.vram_peak_mb : s.vramPeakMb,
                    adapterSwitchMs:
                      typeof d.adapter_switch_ms === "number" ? d.adapter_switch_ms : s.adapterSwitchMs,
                    outputPreview:
                      typeof d.output_preview === "string"
                        ? d.output_preview
                        : typeof d.raw_output === "string"
                          ? d.raw_output
                          : s.outputPreview,
                  }
                : s
            )
          : trace.steps;

      return {
        ...trace,
        steps,
        adapterBadges: badges,
        usedBaseFallback: trace.usedBaseFallback || Boolean(d.used_base_fallback),
        vramPeakMb: vramPeak,
        events: nextEvents,
      };
    }

    case "validate": {
      const attempt = typeof d.attempt === "number" ? d.attempt : trace.validations.length + 1;
      const retries = typeof d.retries === "number" ? d.retries : Math.max(0, attempt - 1);
      const errors = Array.isArray(d.errors) ? (d.errors as string[]) : [];
      return {
        ...trace,
        fncallRetriesUsed: Math.max(trace.fncallRetriesUsed, retries),
        validations: [
          ...trace.validations,
          {
            step: ev.step,
            attempt,
            retries,
            ok: Boolean(d.ok),
            action: typeof d.action === "string" ? d.action : null,
            toolName: typeof d.tool_name === "string" ? d.tool_name : null,
            errors,
          },
        ],
        events: nextEvents,
      };
    }

    case "clarify": {
      const kind = typeof d.kind === "string" ? d.kind : "model_clarify";
      const question = typeof d.question === "string" ? d.question : "Clarification needed.";
      if (kind === "confirmation_required") {
        const toolName = typeof d.tool_name === "string" ? d.tool_name : "write_tool";
        const args = (d.arguments && typeof d.arguments === "object"
          ? d.arguments
          : {}) as Record<string, unknown>;
        const steps = trace.steps.map((s) =>
          s.stepIndex === (ev.step ?? 1) ? { ...s, status: "awaiting_confirmation" as const } : s
        );
        return {
          ...trace,
          status: "awaiting_confirmation",
          steps,
          pendingApproval: {
            requestId: ev.request_id,
            toolName,
            arguments: args,
            question,
            decision: "pending",
          },
          events: nextEvents,
        };
      }
      return {
        ...trace,
        clarification: question,
        events: nextEvents,
      };
    }

    case "tool_call": {
      const toolName = typeof d.tool_name === "string" ? d.tool_name : "unknown_tool";
      const args = (d.arguments && typeof d.arguments === "object"
        ? d.arguments
        : {}) as Record<string, unknown>;
      const isPending = d.status === "awaiting_confirmation";
      const tc = {
        step: ev.step,
        toolName,
        arguments: args,
        requiresConfirmation: Boolean(d.requires_confirmation),
        status: isPending ? ("awaiting_confirmation" as const) : ("executed" as const),
        confirmed: typeof d.confirmed === "boolean" ? d.confirmed : undefined,
        result: d.result && typeof d.result === "object" ? (d.result as Record<string, unknown>) : undefined,
      };

      const steps = trace.steps.map((s) =>
        s.stepIndex === (ev.step ?? 1)
          ? { ...s, status: isPending ? ("awaiting_confirmation" as const) : ("completed" as const) }
          : s
      );

      let pendingApproval = trace.pendingApproval;
      if (isPending && !pendingApproval) {
        pendingApproval = {
          requestId: ev.request_id,
          toolName,
          arguments: args,
          question: `Please confirm write action '${toolName}'.`,
          decision: "pending",
        };
      } else if (!isPending && pendingApproval && d.confirmed === true) {
        pendingApproval = { ...pendingApproval, decision: "approved" };
      }

      // Replace matching pending tool_call in-place when confirmed so no stale awaiting badge remains
      const pendingIdx = !isPending
        ? trace.toolCalls.findIndex(
            (item) => item.toolName === toolName && item.status === "awaiting_confirmation"
          )
        : -1;
      const nextToolCalls =
        pendingIdx >= 0
          ? trace.toolCalls.map((item, idx) => (idx === pendingIdx ? tc : item))
          : [...trace.toolCalls, tc];

      return {
        ...trace,
        status: isPending ? "awaiting_confirmation" : "running",
        steps,
        pendingApproval,
        toolCalls: nextToolCalls,
        events: nextEvents,
      };
    }

    case "final": {
      const finalStatus =
        d.status === "completed" ||
        d.status === "clarification_needed" ||
        d.status === "cancelled" ||
        d.status === "failed"
          ? d.status
          : "completed";

      let badges = trace.adapterBadges;
      if (Array.isArray(d.adapter_badges) && d.adapter_badges.length > 0) {
        badges = (d.adapter_badges as { name?: string }[]).map((b) => getAdapterBadge(b.name));
      } else if (badges.length === 0 && (Boolean(d.used_base_fallback) || trace.usedBaseFallback)) {
        badges = [ADAPTER_META.base];
      }

      let pendingApproval = trace.pendingApproval;
      if (pendingApproval) {
        if (finalStatus === "cancelled") {
          pendingApproval = { ...pendingApproval, decision: "cancelled" };
        } else if (finalStatus === "completed" && pendingApproval.decision !== "approved") {
          pendingApproval = { ...pendingApproval, decision: "approved" };
        }
      }

      const steps = trace.steps.map((s) => {
        if (finalStatus === "cancelled" && s.status === "awaiting_confirmation") {
          return { ...s, status: "cancelled" as const };
        }
        if (finalStatus === "failed" && s.status === "running") {
          return { ...s, status: "error" as const };
        }
        return s;
      });

      const toolCalls =
        finalStatus === "cancelled"
          ? trace.toolCalls.map((tc) =>
              tc.status === "awaiting_confirmation" ? { ...tc, status: "cancelled" as const } : tc
            )
          : trace.toolCalls;

      return {
        ...trace,
        status: finalStatus,
        steps,
        toolCalls,
        pendingApproval,
        adapterBadges: badges,
        usedBaseFallback: trace.usedBaseFallback || Boolean(d.used_base_fallback),
        fncallRetriesUsed:
          typeof d.fncall_retries_used === "number"
            ? d.fncall_retries_used
            : trace.fncallRetriesUsed,
        totalLatencyMs:
          typeof d.total_latency_ms === "number" ? d.total_latency_ms : trace.totalLatencyMs,
        vramPeakMb: typeof d.vram_peak_mb === "number" ? d.vram_peak_mb : trace.vramPeakMb,
        output: typeof d.output === "string" ? d.output : trace.output,
        error: typeof d.error === "string" ? d.error : trace.error,
        events: nextEvents,
      };
    }

    default:
      return { ...trace, events: nextEvents };
  }
}

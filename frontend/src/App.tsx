import React, { useEffect, useRef, useState } from "react";
import {
  confirmRequest,
  createRequest,
  fetchHealth,
  subscribeRequestEvents,
} from "./api";
import { ChatPane } from "./components/ChatPane";
import { PipelineInspector } from "./components/PipelineInspector";
import { applyPipelineEvent, createInitialTrace } from "./pipelineReducer";
import type {
  AdapterName,
  ChatHistoryTurn,
  CreateRequestPayload,
  HealthResponse,
  ManualAdapterChoice,
  PipelineTrace,
} from "./types";

function adapterToManualChoice(name: AdapterName): ManualAdapterChoice {
  return name === "base" ? "general_chat" : name;
}

function manualChoicesToPinned(
  mode: "auto" | "manual",
  choices: ManualAdapterChoice[]
): AdapterName | null {
  if (mode !== "manual" || choices.length === 0) return null;
  const first = choices[0];
  return first === "general_chat" ? "base" : first;
}

export const App: React.FC = () => {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [traces, setTraces] = useState<PipelineTrace[]>([]);
  const [selectedRequestId, setSelectedRequestId] = useState<string | null>(null);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [globalError, setGlobalError] = useState<string | null>(null);

  // Unified routing state shared between Composer and 3D Drum Picker
  const [routingMode, setRoutingMode] = useState<"auto" | "manual">("auto");
  const [selectedAdapters, setSelectedAdapters] = useState<ManualAdapterChoice[]>(["summarize"]);

  const subscriptionsRef = useRef<Map<string, () => void>>(new Map());

  const refreshHealth = async () => {
    try {
      const h = await fetchHealth();
      setHealth(h);
      setHealthError(null);
    } catch (err) {
      setHealth(null);
      setHealthError(
        err instanceof Error
          ? `${err.message}. Start backend via: bash scripts/start_local_stack.sh`
          : "Unable to reach local FastAPI backend."
      );
    }
  };

  useEffect(() => {
    void refreshHealth();
    const timer = window.setInterval(() => {
      void refreshHealth();
    }, 10000);
    return () => {
      window.clearInterval(timer);
      for (const unsub of subscriptionsRef.current.values()) {
        unsub();
      }
      subscriptionsRef.current.clear();
    };
  }, []);

  const updateTrace = (
    requestId: string,
    updater: (current: PipelineTrace) => PipelineTrace
  ) => {
    setTraces((prev) =>
      prev.map((item) => (item.requestId === requestId ? updater(item) : item))
    );
  };

  const handleToggleManualAdapter = (choice: ManualAdapterChoice) => {
    if (choice === "general_chat") {
      setSelectedAdapters(["general_chat"]);
      return;
    }
    setSelectedAdapters((prev) => {
      const withoutBase = prev.filter((x) => x !== "general_chat");
      if (withoutBase.includes(choice)) {
        const next = withoutBase.filter((x) => x !== choice);
        return next.length > 0 ? next : [choice];
      }
      return [...withoutBase, choice];
    });
  };

  const handlePinAdapterFromDrum = (adapter: AdapterName | null) => {
    if (adapter === null) {
      setRoutingMode("auto");
      return;
    }
    setRoutingMode("manual");
    setSelectedAdapters([adapterToManualChoice(adapter)]);
  };

  const handleSubmitPrompt = async (payload: CreateRequestPayload) => {
    setGlobalError(null);
    setIsSubmitting(true);
    try {
      // Attach recent completed turns for conversational follow-up context
      const history: ChatHistoryTurn[] = [];
      for (const t of traces.slice(-4)) {
        if (t.status === "completed" && t.prompt && t.output) {
          history.push({ role: "user", content: t.prompt.slice(0, 1200) });
          history.push({ role: "assistant", content: t.output.slice(0, 1200) });
        }
      }
      const reqPayload: CreateRequestPayload =
        history.length > 0 ? { ...payload, history } : payload;

      const accepted = await createRequest(reqPayload);
      const reqId = accepted.request_id;
      const initial = createInitialTrace(reqId, payload.prompt);
      setTraces((prev) => [...prev, initial]);
      setSelectedRequestId(reqId);

      const unsub = subscribeRequestEvents(reqId, {
        onEvent: (ev) => {
          updateTrace(reqId, (cur) => applyPipelineEvent(cur, ev));
          if (ev.type === "final") {
            subscriptionsRef.current.delete(reqId);
            void refreshHealth();
          }
        },
        onError: (msg) => {
          subscriptionsRef.current.delete(reqId);
          updateTrace(reqId, (cur) =>
            cur.status === "completed" || cur.status === "cancelled"
              ? cur
              : { ...cur, status: "failed", error: msg }
          );
        },
      });
      subscriptionsRef.current.set(reqId, unsub);
    } catch (err) {
      setGlobalError(err instanceof Error ? err.message : "Failed to send request.");
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleConfirmAction = async (requestId: string, approved: boolean) => {
    setGlobalError(null);
    updateTrace(requestId, (cur) =>
      cur.pendingApproval
        ? {
            ...cur,
            pendingApproval: { ...cur.pendingApproval, decision: "submitting" },
          }
        : cur
    );
    try {
      await confirmRequest(requestId, approved);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Confirmation request failed.";
      setGlobalError(msg);
      updateTrace(requestId, (cur) =>
        cur.pendingApproval
          ? {
              ...cur,
              error: msg,
              pendingApproval: { ...cur.pendingApproval, decision: "pending" },
            }
          : cur
      );
    }
  };

  const selectedTrace =
    traces.find((t) => t.requestId === selectedRequestId) ??
    (traces.length > 0 ? traces[traces.length - 1] : null);

  const pinnedAdapter = manualChoicesToPinned(routingMode, selectedAdapters);

  return (
    <div className="workbench-shell">
      <header className="topbar">
        <div className="topbar-left">
          <span className="brand-wordmark">Integrated LoRA</span>
          <span className="topbar-sep">/</span>
          <span className="topbar-meta">
            {health ? health.base_model_id : "Qwen/Qwen3.5-0.8B"}
          </span>
        </div>

        <div className="topbar-right">
          <span className="topbar-meta">
            {routingMode === "auto"
              ? "Auto-Route · CPU"
              : `Pinned · ${selectedAdapters.join(" + ")}`}
          </span>
          {health && (
            <>
              <span className="topbar-sep">·</span>
              <span className="topbar-meta tabular">
                {health.vram_mb.allocated_mb.toFixed(0)} MB VRAM
              </span>
            </>
          )}
        </div>
      </header>

      <ChatPane
        traces={traces}
        selectedRequestId={selectedTrace?.requestId ?? null}
        onSelectRequest={setSelectedRequestId}
        onSubmitPrompt={handleSubmitPrompt}
        onConfirmAction={handleConfirmAction}
        isSubmitting={isSubmitting}
        globalError={globalError}
        routingMode={routingMode}
        selectedAdapters={selectedAdapters}
        onRoutingModeChange={setRoutingMode}
        onToggleManualAdapter={handleToggleManualAdapter}
      />

      <PipelineInspector
        health={health}
        healthError={healthError}
        trace={selectedTrace}
        pinnedAdapter={pinnedAdapter}
        onPinAdapter={handlePinAdapterFromDrum}
      />
    </div>
  );
};

export default App;

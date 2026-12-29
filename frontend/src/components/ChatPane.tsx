import React, { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { ArrowUp, Check, X } from "lucide-react";
import {
  ADAPTER_META,
  type CreateRequestPayload,
  type LangCode,
  type ManualAdapterChoice,
  type PipelineTrace,
  type ToneChoice,
} from "../types";

interface ChatPaneProps {
  traces: PipelineTrace[];
  selectedRequestId: string | null;
  onSelectRequest: (requestId: string) => void;
  onSubmitPrompt: (payload: CreateRequestPayload) => Promise<void>;
  onConfirmAction: (requestId: string, approved: boolean) => Promise<void>;
  isSubmitting: boolean;
  globalError: string | null;
  routingMode: "auto" | "manual";
  selectedAdapters: ManualAdapterChoice[];
  onRoutingModeChange: (mode: "auto" | "manual") => void;
  onToggleManualAdapter: (choice: ManualAdapterChoice) => void;
}

const MANUAL_OPTIONS: { value: ManualAdapterChoice; label: string; color: string }[] = [
  { value: "fncall", label: "fncall", color: ADAPTER_META.fncall.color },
  { value: "summarize", label: "summarize", color: ADAPTER_META.summarize.color },
  { value: "rewrite", label: "rewrite", color: ADAPTER_META.rewrite.color },
  { value: "translate", label: "translate", color: ADAPTER_META.translate.color },
  { value: "general_chat", label: "base", color: ADAPTER_META.base.color },
];

const TONES: ToneChoice[] = ["professional", "friendly", "polite", "assertive", "casual"];
const LANGS: LangCode[] = ["EN", "HI", "TE"];

const EXAMPLE_PROMPTS: { tag: string; color: string; prompt: string }[] = [
  {
    tag: "fncall",
    color: ADAPTER_META.fncall.color,
    prompt: "Show all my pending reminders.",
  },
  {
    tag: "chain",
    color: ADAPTER_META.translate.color,
    prompt: "Query my notes for Q4 Budget, summarize them, and translate the summary to Hindi.",
  },
  {
    tag: "rewrite",
    color: ADAPTER_META.rewrite.color,
    prompt: "Rewrite this in a polite tone: The report has several errors and needs to be fixed immediately.",
  },
  {
    tag: "write gate",
    color: ADAPTER_META.summarize.color,
    prompt: "Create a high priority reminder titled 'Architecture sync' for 2026-12-28T14:30:00.",
  },
];

export const ChatPane: React.FC<ChatPaneProps> = ({
  traces,
  selectedRequestId,
  onSelectRequest,
  onSubmitPrompt,
  onConfirmAction,
  isSubmitting,
  globalError,
  routingMode,
  selectedAdapters,
  onRoutingModeChange,
  onToggleManualAdapter,
}) => {
  const [prompt, setPrompt] = useState("");
  const [tone, setTone] = useState<ToneChoice>("professional");
  const [sourceLang, setSourceLang] = useState<LangCode>("EN");
  const [targetLang, setTargetLang] = useState<LangCode>("HI");
  const [pivotMode, setPivotMode] = useState(false);

  const bottomRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (traces.length > 0 && typeof bottomRef.current?.scrollIntoView === "function") {
      bottomRef.current.scrollIntoView({ behavior: "smooth", block: "end" });
    }
  }, [traces.length]);

  const showRewriteOptions = routingMode === "manual" && selectedAdapters.includes("rewrite");
  const showTranslateOptions = routingMode === "manual" && selectedAdapters.includes("translate");
  const canUsePivot =
    showTranslateOptions &&
    ((sourceLang === "HI" && targetLang === "TE") || (sourceLang === "TE" && targetLang === "HI"));

  const handleSubmit = async (e?: React.FormEvent) => {
    e?.preventDefault();
    const trimmed = prompt.trim();
    if (!trimmed || isSubmitting) return;

    const payload: CreateRequestPayload = { prompt: trimmed };
    if (routingMode === "manual") {
      payload.manual_adapter =
        selectedAdapters.length === 1 ? selectedAdapters[0] : selectedAdapters;
      if (showRewriteOptions) {
        payload.tone = tone;
      }
      if (showTranslateOptions && sourceLang !== targetLang) {
        payload.source_language = sourceLang;
        payload.target_language = targetLang;
        payload.pivot_mode = canUsePivot && pivotMode;
      }
    }

    setPrompt("");
    await onSubmitPrompt(payload);
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      void handleSubmit();
    }
  };

  return (
    <section className="chat-column" aria-label="Assistant Chat">
      <div className="chat-scroll">
        <div className="chat-measure">
          {globalError && (
            <div className="inline-alert" role="alert">
              <span className="alert-label">ERROR</span>
              <span>{globalError}</span>
            </div>
          )}

          {traces.length === 0 ? (
            <div className="empty-editorial">
              <h2 className="editorial-headline">
                One frozen backbone, four specialized adapters.
              </h2>
              <p className="editorial-sub">
                Routes on CPU in ~20 ms with zero GPU overhead, hot-swaps bf16 LoRAs on demand,
                and gates every local write behind explicit confirmation.
              </p>

              <div className="example-list">
                {EXAMPLE_PROMPTS.map((ex) => (
                  <button
                    key={ex.tag}
                    type="button"
                    className="example-row"
                    onClick={() => setPrompt(ex.prompt)}
                  >
                    <span className="example-tag">
                      <span
                        className="status-dot-sm"
                        style={{ backgroundColor: ex.color }}
                      />
                      {ex.tag}
                    </span>
                    <span className="example-prompt">{ex.prompt}</span>
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="turn-stream">
              {traces.map((trace) => {
                const isSelected = trace.requestId === selectedRequestId;
                const chainBadges =
                  trace.adapterBadges.length > 0
                    ? trace.adapterBadges
                    : trace.usedBaseFallback
                      ? [ADAPTER_META.base]
                      : [];

                return (
                  <article
                    key={trace.requestId}
                    className={`turn-entry ${isSelected ? "selected" : ""}`}
                    onClick={() => onSelectRequest(trace.requestId)}
                  >
                    {/* User Prompt */}
                    <div className="turn-user">
                      <span className="mono-label">YOU</span>
                      <p className="turn-user-text">{trace.prompt}</p>
                    </div>

                    {/* Assistant Output */}
                    <div className="turn-assistant">
                      <div className="turn-meta-line">
                        <div className="adapter-chain-inline">
                          {chainBadges.length > 0 ? (
                            chainBadges.map((b, idx) => (
                              <React.Fragment key={b.name}>
                                {idx > 0 && <span className="chain-sep">→</span>}
                                <span className="mono-tag" style={{ color: b.color }}>
                                  <span
                                    className="status-dot-sm"
                                    style={{ backgroundColor: b.color }}
                                  />
                                  {b.label}
                                </span>
                              </React.Fragment>
                            ))
                          ) : (
                            <span className="mono-tag muted-tag">
                              {trace.status.replace("_", " ")}
                            </span>
                          )}
                        </div>

                        <div className="turn-meta-right">
                          {trace.fncallRetriesUsed > 0 && (
                            <span className="mono-tag warn-tag">
                              {trace.fncallRetriesUsed}{" "}
                              {trace.fncallRetriesUsed === 1 ? "retry" : "retries"}
                            </span>
                          )}
                          {trace.totalLatencyMs !== null && (
                            <span className="mono-num">
                              {(trace.totalLatencyMs / 1000).toFixed(2)}s
                            </span>
                          )}
                        </div>
                      </div>

                      {trace.pendingApproval && (
                        <div
                          className={`approval-block decision-${trace.pendingApproval.decision}`}
                          data-testid="approval-card"
                          onClick={(e) => e.stopPropagation()}
                        >
                          <div className="approval-head">
                            <span className="approval-heading">
                              Write Confirmation · <code>{trace.pendingApproval.toolName}</code>
                            </span>
                            <span className="mono-tag">
                              {trace.pendingApproval.decision === "pending" && "awaiting approval"}
                              {trace.pendingApproval.decision === "submitting" && "submitting…"}
                              {trace.pendingApproval.decision === "approved" && "approved"}
                              {trace.pendingApproval.decision === "cancelled" && "cancelled"}
                            </span>
                          </div>
                          <pre className="mono-pre">
                            {JSON.stringify(trace.pendingApproval.arguments, null, 2)}
                          </pre>
                          {(trace.pendingApproval.decision === "pending" ||
                            trace.pendingApproval.decision === "submitting") && (
                            <div className="approval-actions">
                              <button
                                type="button"
                                className="btn-primary-sm"
                                disabled={trace.pendingApproval.decision === "submitting"}
                                onClick={() => void onConfirmAction(trace.requestId, true)}
                              >
                                <Check size={13} aria-hidden="true" />
                                <span>Approve &amp; Execute</span>
                              </button>
                              <button
                                type="button"
                                className="btn-ghost-sm"
                                disabled={trace.pendingApproval.decision === "submitting"}
                                onClick={() => void onConfirmAction(trace.requestId, false)}
                              >
                                <X size={13} aria-hidden="true" />
                                <span>Cancel</span>
                              </button>
                            </div>
                          )}
                        </div>
                      )}

                      {trace.status === "clarification_needed" && (
                        <div className="clarify-note" role="status">
                          <span className="mono-label">CLARIFICATION</span>
                          <p>{trace.clarification || trace.output}</p>
                        </div>
                      )}

                      {trace.error && (
                        <div className="inline-alert" role="alert">
                          <span className="alert-label">ERROR</span>
                          <span>{trace.error}</span>
                        </div>
                      )}

                      {trace.output && trace.status !== "clarification_needed" && (
                        <div className="assistant-prose">
                          <ReactMarkdown remarkPlugins={[remarkGfm]}>
                            {trace.output}
                          </ReactMarkdown>
                        </div>
                      )}

                      {(trace.status === "queued" || trace.status === "running") &&
                        !trace.output && (
                          <p className="streaming-copy">
                            Streaming pipeline ({trace.events.length} events)…
                          </p>
                        )}
                    </div>
                  </article>
                );
              })}
              <div ref={bottomRef} />
            </div>
          )}
        </div>
      </div>

      {/* Sticky Single-Surface Composer */}
      <div className="composer-dock">
        <div className="chat-measure">
          <form className="composer-surface" onSubmit={(e) => void handleSubmit(e)}>
            <div className="composer-input-row">
              <textarea
                aria-label="Prompt Input"
                rows={2}
                placeholder="Message Integrated LoRA — query notes, summarize, rewrite, or translate (EN / HI / TE)…"
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
                onKeyDown={handleKeyDown}
              />
              <button
                type="submit"
                className="btn-send-primary"
                aria-label="Send"
                disabled={isSubmitting || !prompt.trim()}
              >
                <ArrowUp size={16} aria-hidden="true" />
                <span>Send</span>
              </button>
            </div>

            <div className="composer-toolbar">
              <div className="mode-switch" role="group" aria-label="Routing Mode">
                <button
                  type="button"
                  className={routingMode === "auto" ? "active" : ""}
                  onClick={() => onRoutingModeChange("auto")}
                >
                  Auto-Route
                </button>
                <button
                  type="button"
                  className={routingMode === "manual" ? "active" : ""}
                  onClick={() => onRoutingModeChange("manual")}
                >
                  Manual Override
                </button>
              </div>

              {routingMode === "manual" && (
                <div className="inline-adapter-row" role="group" aria-label="Manual Adapter Selection">
                  {MANUAL_OPTIONS.map((opt) => {
                    const active = selectedAdapters.includes(opt.value);
                    return (
                      <button
                        key={opt.value}
                        type="button"
                        className={`inline-adapter-btn ${active ? "active" : ""}`}
                        style={active ? { color: opt.color } : undefined}
                        onClick={() => onToggleManualAdapter(opt.value)}
                      >
                        <span
                          className="status-dot-sm"
                          style={{
                            backgroundColor: active ? opt.color : "var(--fg-4)",
                          }}
                        />
                        {opt.label}
                      </button>
                    );
                  })}
                </div>
              )}

              {(showRewriteOptions || showTranslateOptions) && (
                <div className="inline-subopts">
                  {showRewriteOptions && (
                    <label className="inline-select">
                      <span>Tone</span>
                      <select
                        aria-label="Rewrite Tone"
                        value={tone}
                        onChange={(e) => setTone(e.target.value as ToneChoice)}
                      >
                        {TONES.map((t) => (
                          <option key={t} value={t}>
                            {t}
                          </option>
                        ))}
                      </select>
                    </label>
                  )}

                  {showTranslateOptions && (
                    <>
                      <label className="inline-select">
                        <span>From</span>
                        <select
                          aria-label="Source Language"
                          value={sourceLang}
                          onChange={(e) => setSourceLang(e.target.value as LangCode)}
                        >
                          {LANGS.map((l) => (
                            <option key={l} value={l}>
                              {l}
                            </option>
                          ))}
                        </select>
                      </label>
                      <label className="inline-select">
                        <span>To</span>
                        <select
                          aria-label="Target Language"
                          value={targetLang}
                          onChange={(e) => setTargetLang(e.target.value as LangCode)}
                        >
                          {LANGS.map((l) => (
                            <option key={l} value={l}>
                              {l}
                            </option>
                          ))}
                        </select>
                      </label>
                      {canUsePivot && (
                        <label className="inline-check">
                          <input
                            type="checkbox"
                            checked={pivotMode}
                            onChange={(e) => setPivotMode(e.target.checked)}
                          />
                          <span>2-hop Pivot</span>
                        </label>
                      )}
                    </>
                  )}
                </div>
              )}
            </div>
          </form>
        </div>
      </div>
    </section>
  );
};

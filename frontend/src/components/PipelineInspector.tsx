import React, { useState } from "react";
import { ChevronDown, ChevronRight } from "lucide-react";
import { AdapterDrumPicker } from "./AdapterDrumPicker";
import {
  ADAPTER_META,
  ROUTER_LABEL_COLORS,
  ROUTER_LABELS_ORDER,
  type AdapterName,
  type HealthResponse,
  type PipelineTrace,
} from "../types";

interface PipelineInspectorProps {
  health: HealthResponse | null;
  healthError: string | null;
  trace: PipelineTrace | null;
  pinnedAdapter?: AdapterName | null;
  onPinAdapter?: (adapter: AdapterName | null) => void;
}

export const PipelineInspector: React.FC<PipelineInspectorProps> = ({
  health,
  healthError,
  trace,
  pinnedAdapter = null,
  onPinAdapter,
}) => {
  const [showRawEvents, setShowRawEvents] = useState(false);

  return (
    <aside className="inspector-rail" aria-label="Live Pipeline Inspector">
      {/* Compact rail health bar (also satisfies standalone inspector rendering) */}
      <div className="rail-status-bar">
        <span className="mono-label">PIPELINE</span>
        {health ? (
          <span className="mono-status ok" data-testid="health-status">
            <span className="status-dot-sm ok" />
            {health.serving_backend} · {health.vram_mb.allocated_mb.toFixed(0)} MB
          </span>
        ) : healthError ? (
          <span className="mono-status err" data-testid="health-status">
            <span className="status-dot-sm err" />
            offline
          </span>
        ) : (
          <span className="mono-status" data-testid="health-status">
            connecting…
          </span>
        )}
      </div>

      {healthError && (
        <div className="rail-error" role="alert">
          {healthError}
        </div>
      )}

      {/* Pinned 3D Cylindrical Drum Picker — flex: none, never clips */}
      <AdapterDrumPicker
        health={health}
        trace={trace}
        pinnedAdapter={pinnedAdapter}
        onPinAdapter={onPinAdapter ?? (() => undefined)}
      />

      {/* Scrollable flat telemetry separated only by 1px hairlines */}
      <div className="rail-scroll">
        {!trace ? (
          <div className="rail-empty">
            <p className="rail-empty-copy">
              Send a message to inspect CPU routing scores, ordered execution steps, validation
              checks, and raw SSE frames.
            </p>
            {health && (
              <dl className="kv-flat">
                <div>
                  <dt>BASE</dt>
                  <dd>{health.base_model_id}</dd>
                </div>
                <div>
                  <dt>ROUTER</dt>
                  <dd>{health.router_device.toUpperCase()} · 0 MB VRAM</dd>
                </div>
                <div>
                  <dt>ADAPTERS</dt>
                  <dd>{health.loaded_adapters.length} loaded</dd>
                </div>
                <div>
                  <dt>QUEUE</dt>
                  <dd>
                    {health.queue_depth} queued · {health.active_jobs} active
                  </dd>
                </div>
              </dl>
            )}
          </div>
        ) : (
          <>
            {/* 1. Request Summary */}
            <section className="rail-section">
              <div className="section-head">
                <span className="mono-label">REQUEST</span>
                <span className={`mono-tag status-text-${trace.status}`}>
                  {trace.status.replace("_", " ")}
                </span>
              </div>
              <dl className="kv-flat">
                <div>
                  <dt>ID</dt>
                  <dd>{trace.requestId.slice(0, 10)}</dd>
                </div>
                <div>
                  <dt>LATENCY</dt>
                  <dd>
                    {trace.totalLatencyMs !== null ? `${trace.totalLatencyMs.toFixed(1)} ms` : "—"}
                  </dd>
                </div>
                <div>
                  <dt>PEAK VRAM</dt>
                  <dd>
                    {trace.vramPeakMb !== null ? `${trace.vramPeakMb.toFixed(0)} MB` : "—"}
                  </dd>
                </div>
                <div>
                  <dt>RETRIES</dt>
                  <dd>{trace.fncallRetriesUsed}</dd>
                </div>
              </dl>
            </section>

            {/* 2. CPU Router Scores */}
            <section className="rail-section">
              <div className="section-head">
                <span className="mono-label">CPU ROUTER · 0 VRAM</span>
                {trace.router && (
                  <span className="mono-num">
                    {trace.router.routingLatencyMs.toFixed(2)} ms CPU
                  </span>
                )}
              </div>

              {!trace.router ? (
                <p className="rail-muted">Waiting for route event…</p>
              ) : (
                <>
                  {(trace.router.manualOverride || trace.router.useBaseFallback) && (
                    <div className="flag-line">
                      {trace.router.manualOverride && (
                        <span className="mono-tag">
                          override: {trace.router.manualOverride.join(", ")}
                        </span>
                      )}
                      {trace.router.useBaseFallback && (
                        <span className="mono-tag">
                          Base Fallback (disable_adapter):{" "}
                          {trace.router.fallbackReason ?? "general_chat"}
                        </span>
                      )}
                    </div>
                  )}

                  <div className="score-table">
                    {ROUTER_LABELS_ORDER.map((label) => {
                      const score = trace.router?.scores[label] ?? 0;
                      const threshold = trace.router?.thresholds[label] ?? 0.5;
                      const pct = Math.max(0, Math.min(100, score * 100));
                      const threshPct = Math.max(0, Math.min(100, threshold * 100));
                      const color = ROUTER_LABEL_COLORS[label];
                      const active = trace.router?.activeLabels.includes(label) ?? false;
                      return (
                        <div key={label} className={`score-line ${active ? "active" : ""}`}>
                          <span className="score-name">
                            <span
                              className="status-dot-sm"
                              style={{ backgroundColor: active ? color : "var(--fg-4)" }}
                            />
                            {label}
                          </span>
                          <div className="score-track">
                            <div
                              className="score-fill"
                              style={{
                                transform: `scaleX(${(pct / 100).toFixed(4)})`,
                                backgroundColor: active ? color : "var(--fg-4)",
                              }}
                            />
                            <span
                              className="score-tick"
                              style={{ left: `${threshPct}%` }}
                              title={`Threshold ${threshold.toFixed(2)}`}
                            />
                          </div>
                          <span className="score-pct">{(score * 100).toFixed(1)}%</span>
                        </div>
                      );
                    })}
                  </div>
                </>
              )}
            </section>

            {/* 3. Execution Plan */}
            <section className="rail-section">
              <div className="section-head">
                <span className="mono-label">EXECUTION PLAN</span>
                <span className="mono-num">{trace.steps.length} / 4</span>
              </div>
              {trace.steps.length === 0 ? (
                <p className="rail-muted">Waiting for plan…</p>
              ) : (
                <ol className="plan-rows">
                  {trace.steps.map((step, idx) => {
                    const meta = ADAPTER_META[step.adapterName];
                    return (
                      <li
                        key={`${step.stepIndex}-${step.pivotHop ?? idx}`}
                        className="plan-row"
                        style={{ borderLeftColor: meta.color }}
                      >
                        <div className="plan-row-top">
                          <span className="plan-row-name">
                            <span className="mono-num">{step.stepIndex}.</span> {meta.label}
                            {step.direction && (
                              <span className="mono-sub"> {step.direction}</span>
                            )}
                            {step.pivotHop !== undefined && (
                              <span className="mono-sub"> hop {step.pivotHop}</span>
                            )}
                          </span>
                          <span className={`mono-tag status-text-${step.status}`}>
                            {step.status.replace("_", " ")}
                          </span>
                        </div>
                        <div className="plan-row-metrics">
                          <span>
                            {step.latencyMs !== null ? `${step.latencyMs.toFixed(1)} ms` : "—"}
                          </span>
                          <span>{step.tokens !== null ? `${step.tokens} tok` : "—"}</span>
                          {step.adapterSwitchMs !== null && step.adapterSwitchMs > 0 && (
                            <span>{step.adapterSwitchMs.toFixed(1)} ms swap</span>
                          )}
                        </div>
                      </li>
                    );
                  })}
                </ol>
              )}
            </section>

            {/* 4. Schema Validation */}
            {trace.validations.length > 0 && (
              <section className="rail-section">
                <div className="section-head">
                  <span className="mono-label">VALIDATION</span>
                  <span className="mono-num">{trace.validations.length}</span>
                </div>
                <div className="flat-list">
                  {trace.validations.map((v, i) => (
                    <div key={i} className="flat-item">
                      <div className="plan-row-top">
                        <span className="mono-num">
                          #{v.attempt} (retries: {v.retries}
                          {v.toolName ? ` · ${v.toolName}` : ""})
                        </span>
                        <span
                          className="mono-tag"
                          style={{
                            color: v.ok ? ADAPTER_META.summarize.color : ADAPTER_META.fncall.color,
                          }}
                        >
                          {v.ok ? `OK (${v.action ?? "valid"})` : "REJECTED"}
                        </span>
                      </div>
                      {v.errors.length > 0 && (
                        <ul className="flat-errors">
                          {v.errors.map((err, ei) => (
                            <li key={ei}>{err}</li>
                          ))}
                        </ul>
                      )}
                    </div>
                  ))}
                </div>
              </section>
            )}

            {/* 5. Tool Executions */}
            {trace.toolCalls.length > 0 && (
              <section className="rail-section">
                <div className="section-head">
                  <span className="mono-label">TOOLS</span>
                  <span className="mono-num">{trace.toolCalls.length}</span>
                </div>
                <div className="flat-list">
                  {trace.toolCalls.map((tc, i) => (
                    <div key={i} className="flat-item">
                      <div className="plan-row-top">
                        <code className="tool-name-code">{tc.toolName}</code>
                        <span className="mono-tag">{tc.status.replace("_", " ")}</span>
                      </div>
                      <pre className="mono-pre">{JSON.stringify(tc.arguments, null, 2)}</pre>
                      {tc.result && (
                        <pre className="mono-pre result-pre">
                          {JSON.stringify(tc.result, null, 2)}
                        </pre>
                      )}
                    </div>
                  ))}
                </div>
              </section>
            )}

            {/* 6. Raw SSE Stream */}
            <section className="rail-section">
              <button
                type="button"
                className="section-toggle"
                onClick={() => setShowRawEvents((s) => !s)}
              >
                <span className="mono-label icon-inline">
                  {showRawEvents ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
                  RAW SSE STREAM
                </span>
                <span className="mono-num">{trace.events.length}</span>
              </button>
              {showRawEvents && (
                <div className="raw-stream">
                  {trace.events.map((ev, idx) => (
                    <details key={idx} className="raw-row">
                      <summary>
                        <code>{ev.type}</code>
                        {ev.step !== null && <span className="mono-sub">step {ev.step}</span>}
                        <span className="raw-time">
                          {new Date(ev.ts * 1000).toLocaleTimeString()}
                        </span>
                      </summary>
                      <pre className="mono-pre">{JSON.stringify(ev, null, 2)}</pre>
                    </details>
                  ))}
                </div>
              )}
            </section>
          </>
        )}
      </div>
    </aside>
  );
};
